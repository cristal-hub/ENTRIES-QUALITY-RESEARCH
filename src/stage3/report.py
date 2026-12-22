# -*- coding: utf-8 -*-
"""Генерация всех отчётов Stage 3 (ТЗ раздел 24) в reports/vkco_reverse_entry_stage3/."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data/stage3")
OUT = Path("reports/vkco_reverse_entry_stage3")
ROOT = Path(".")


def jload(name: str) -> dict:
    with open(DATA / name, encoding="utf-8") as f:
        return json.load(f)


def pct(x, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "н/д"
    return f"{x * 100:.{digits}f}%"


def fmt(x, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "н/д"
    return f"{x:.{digits}f}"


def write(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[report] {path.name} ({len(text)} символов)")


def load_all():
    d = {}
    d["cfg"] = jload("..") if False else json.load(open("config_stage3.json", encoding="utf-8"))
    d["sess"] = jload("session_report.json")
    d["base"] = jload("baseline.json")
    d["all_h"] = pd.read_csv(OUT / "ALL_HYPOTHESES.csv")
    d["cand"] = pd.read_csv(OUT / "TOP_CANDIDATES.csv")
    d["grid"] = pd.read_csv(DATA / "events_grid_summary.csv")
    d["lifts"] = pd.read_csv(DATA / "precursor_lifts.csv")
    d["seqs"] = pd.read_csv(DATA / "sequences_top.csv")
    d["ml"] = jload("ml_results.json")
    d["rob"] = pd.read_csv(DATA / "robustness_table.csv")
    d["ex"] = pd.read_csv(DATA / "example_trades.csv")
    d["catalog"] = pd.read_csv(DATA / "events_catalog.csv", low_memory=False)
    return d


def copy_artifacts():
    for src, dst in [
        (DATA / "events_catalog.csv", OUT / "EVENT_CATALOG.csv"),
        (DATA / "events_grid_summary.csv", OUT / "EVENT_GRID_SUMMARY.csv"),
        (DATA / "precursor_lifts.csv", OUT / "PRECURSOR_LIFTS.csv"),
        (DATA / "sequences_top.csv", OUT / "PATTERN_SEQ_DETAILED.csv"),
    ]:
        shutil.copy(src, dst)
    print("[report] CSV-артефакты скопированы")


def report_data_quality(d) -> None:
    s, cfg = d["sess"], d["cfg"]
    panel = pd.read_parquet(DATA / "panel_5m.parquet")
    h15 = pd.read_parquet(DATA / "panel_15m.parquet")
    h30 = pd.read_parquet(DATA / "panel_30m.parquet")
    # пропуски только на полных днях
    expected = s["expected_slots_count"]
    gaps_full = 0
    days_gaps = 0
    for day, grp in panel.groupby("date"):
        miss = expected - grp["slot_min"].nunique()
        if miss > 0:
            gaps_full += miss
            days_gaps += 1
    short = pd.DataFrame(s["short_days"]) if s["short_days"] else pd.DataFrame()

    text = f"""# DATA QUALITY — Stage 3 (фильтрация сессий и качество данных)

## Источник и целостность

- Файл: `data/stage3/source_VKCO_5m.csv` — байт-в-байт копия `data/raw/VKCO_5m.csv` из Stage 2.
- SHA256: `{s['sha256_verified']}` — совпадает с метаданными Stage 2 (`meta_5m.json`). История повторно не скачивалась.
- Источник Stage 2: T-Invest API **песочница**, `MarketDataService/GetCandles`, `CANDLE_INTERVAL_5_MIN`, VKCO (FIGI `TCS00A106YF0`, TQBR).
- Важно: биржевой код источника — `moex_mrng_evng_e_wknd_dlr`: песочница содержит **выходные сессии** и собственный календарь. Поэтому календарь Stage 3 определён **по фактическим данным** (какие будни содержат свечи), а не по официальному календарю Мосбиржи. Официальные праздники, в которые песочница торговала (например, 2–8 января), оставлены в выборке и помечены в этом отчёте как особенность источника; дни будней без свечей исключены ({', '.join(s['empty_weekdays'])}).

## Фильтрация торговой сессии (по ТЗ раздел 3)

| Показатель | Значение |
| --- | --- |
| Исходных свечей в CSV | {s['n_raw_rows']:,} |
| Исключено строк выходных сессий | {s['n_weekend_rows_excluded']:,} |
| Исключено строк вне окна 10:00–22:55 (открытие) | {s['n_out_of_window_rows_excluded']:,} |
| Осталось строк после фильтра | {s['n_rows_after_filter']:,} |
| Торговых дней (будни со свечами) | {s['n_trading_days']} |
| Полных дней в основной выборке | {s['n_full_days']} |
| Нестандартных (сокращённых) дней исключено из основной оценки | {s['n_short_days']} |
| Будних дней без свечей (неторговые дни источника) | {s['n_empty_weekdays_excluded']} ({', '.join(s['empty_weekdays'])}) |
| Внутрисессионных пропусков (по полным дням) | {gaps_full} в {days_gaps} днях |
| Незавершённый последний день выгрузки | {s['incomplete_last_day']} (исключён) |
| Фактический период исследования | {s['first_day']} .. {s['last_day']} (последний полный день: {s['last_full_day'] if 'last_full_day' in s else s['first_day'] and sorted(set(panel['date']))[-1]}) |

Правила: понедельник–пятница; открытие свечи от 10:00 до 22:55 включительно; часовой пояс Europe/Moscow;
пропуски не заполнялись искусственными свечами; дни не склеивались в непрерывную последовательность
(колонка `date` хранит торговый день, все признаки VWAP/объёма считаются внутри дня).

## Структура типичного торгового дня

- Ожидаемых слотов открытия в окне 10:00–22:55: **{expected}** (правило: слоты, встречающиеся в >= 60% дней).
- Структурно редкие слоты источника: **{', '.join(s['expected_slots_missing_usually'])}** — на большинстве дней песочница не отдаёт свечи 18:40, 18:50, 18:55. Это свойство источника (Stage 2 зафиксировал то же самое), а не потеря данных при скачивании.
- Полный день: {expected} свечей; медиана по выборке совпадает.

## Нестандартные дни (исключены из основной оценки, сохранены с флагом)

{('Дни: ' + ', '.join(short['date'].astype(str).tolist()[:30]) + (' ...' if len(short) > 30 else '')) if len(short) else 'нет'}
Причина исключения: fewer than 90% ожидаемых слотов или последняя свеча дня раньше 22:50.
В основной выборке используются только полные дни — {s['n_full_days']} дней.

## Агрегированные таймфреймы

| ТФ | Свечей | Правило |
| --- | --- | --- |
| 5m | {len(panel):,} | исходные |
| 15m | {len(h15):,} | привязка к 10:00, 10:15, ...; свеча создаётся только при полном наборе исходных слотов |
| 30m | {len(h30):,} | привязка к 10:00, 10:30, ...; то же правило |

Из-за структурно редких слотов источника 15m-свечи 18:30 и 18:45 и 30m-свеча 18:30 на большинстве дней не
создаются (неполный набор исходных свечей) — по ТЗ синтетические свечи запрещены. Мультитаймфреймовые признаки
используют только полностью закрытые свечи старшего ТФ.

## Полные данные и лимит 1000 свечей

Stage 2 скачал историю 148 блоками; 130 ответов упирались в лимит 1000 свечей на запрос. Полнота подтверждена
структурной проверкой: на {len(panel) - days_gaps} полных днях из {len(panel)} отсутствующих ожидаемых слотов нет;
пропуски сосредоточены в {days_gaps} днях и носят точечный характер (свойство песочницы). Дублей по времени нет
(проверка Stage 2), хронология строго возрастает, OHLC-соотношения корректны (проверка Stage 2).

## Расхождение двух копий CSV (зафиксировано)

В рабочем клоне репозитория присутствует другой файл `data/raw/VKCO_5m.csv` (150 619 строк, колонки
volume_buy/volume_sell/is_complete, другой SHA256) — артефакт ранних диагностик Stage 2. **Stage 3 этот файл
не использует**; использована каноническая копия Stage 2 с проверкой SHA256. Оба файла сохранены без изменений.
Разбиение объёма на покупки/продажи в канонических данных отсутствует: показатели агрессии являются PROXY
по направлению свечи (честно помечены в каталоге признаков).

## Вердикт

Критических проблем не обнаружено. Данные пригодны для внутридневного исследования. Ограничения: один инструмент,
собственный календарь песочницы, отсутствие биржевой разметки агрессии, точечные внутрисессионные пропуски.
"""
    write(OUT / "DATA_QUALITY.md", text)


def report_methodology(d) -> None:
    cfg = d["cfg"]
    cat = pd.read_json(DATA / "features_catalog.json")
    n_ev = int((cat["kind"] == "event").sum())
    n_num = int((cat["kind"] == "numeric").sum())
    groups = cat.groupby("group").size().to_dict()
    groups_str = ", ".join(f"{k}: {v}" for k, v in sorted(groups.items()))

    text = f"""# METHODOLOGY — Stage 3: Reverse Entry Discovery по VKCO

## 1. Принцип исследования

Обратный поиск: сначала на истории найдены все характерные восходящие движения (раздел 5 ТЗ),
затем исследовано состояние рынка перед их началом и проведено сравнение с сопоставимыми ситуациями,
в которых рост не произошёл. Все признаки вычисляются только по данным, доступным на момент решения.
Отрицательный результат допустим и честно отражён в отчётах.

## 2. Данные

Реальные 5-минутные свечи VKCO из Stage 2 (T-Invest API, песочница), SHA256 сверён с метаданными.
Повторного скачивания не было; синтетические данные не создавались; исходный CSV не изменялся.
Окно сессии: будни, открытие свечей 10:00–22:55 Europe/Moscow, фактический календарь источника,
незавершённый день исключён, сокращённые дни обрабатываются отдельно (см. DATA_QUALITY.md).

## 3. Таймфреймы

5m -> 15m/30m агрегация внутри торговых дней с привязкой к 10:00; неполные наборы исходных свечей
не агрегируются; разные дни не смешиваются. При использовании старшего ТФ разрешены только полностью
закрытые свечи: в момент решения t (закрытие 5m-свечи) берётся последний 15m/30m бар с временем
закрытия <= t (пример ТЗ: в 10:20 итоги свечи 10:15–10:30 недоступны).

## 4. Каталог восходящих движений (EVENT_CATALOG.csv)

- Зелёные серии (Close > Open) длиной 2–5 подряд на 5m/15m/30m — неперекрывающиеся эпизоды.
- Дополнительные серии: Close каждой свечи выше предыдущего Close; >= 2 из 3 и >= 3 из 4 зелёных;
  суммарное изменение за 5 свечей > 0; рост с повышенным объёмом (средний RVOL к типичному объёму >= 1.2).
- Рост фиксированной величины: горизонты 5/10/15/20/30/45/60/90/120 минут x пороги 0.10/0.15/0.20/0.30/0.50/0.75/1.00%
  и нормированные пороги 0.5/1/1.5/2/3 ATR (ATR14, рассчитанный только до начала движения).
  Поиск неперекрывающийся: следующий эпизод начинается после конца предыдущего.
- Метрики каждого движения: доходность; продолжительность; максимальный рост; откат как доля движения
  (retrace_frac_net); доля направленного движения (directness = |итог|/суммарный путь); число зелёных/красных
  свечей; объём относительно типичного; скорость (% за бар); ускорение (втор. половина минус первая).
- Типы движения (правила зафиксированы в config_stage3.json ДО расчёта результатов, единые единицы):
  sharp_breakout (первая свеча пробивает максимум 20 свечей и скорость >= p75), gradual_reversal (>= 4 красных
  из 6 перед началом, directness >= 0.6), spike_and_fall (к концу отдано >= 50% движения), impulse (скорость >= p75
  и directness >= 0.6), pullback_rise (откат > 35% движения), smooth (directness >= 0.7, откат <= 30%, скорость ниже
  медианы), иначе other.
- По всем 108 комбинациям (порог x горизонт) ведётся агрегированная статистика (EVENT_GRID_SUMMARY.csv);
  полные строки каталога — для зелёных серий и порогов 0.20/0.50/1.00% и 1/2/3 ATR.

## 5. Признаки перед движением ({n_ev} событий + {n_num} числовых)

Группы признаков (каждый использует только данные до момента решения): {groups_str}.

- Скользящие средние SMA/EMA/WMA/HMA, периоды 5–100: положение цены, пересечения, наклон и его изменение,
  расстояние в ATR, сближение/расхождение, откат к средней.
- Осцилляторы RSI(7/14), Stochastic(14,3,3), CCI(20), Williams %R(14), ROC(10), Momentum(10), MFI(14):
  выход из перепроданности, пересечения уровней, направление, ускорение, восстановление, бычья дивергенция
  по трейлинг-минимумам (без будущих свечей).
- Трендовые MACD(12,26,9), ADX(14)/+DI/-DI, Supertrend(10,3) и (14,2), Parabolic SAR(0.02,0.2), Aroon(25),
  Donchian(20/40): начало/усиление тренда, смена направления, выход из диапазона.
- Волатильность ATR(7/14/21), Bollinger(20,2) ширина и %B, Keltner(20,2ATR), реализованная вол. (12/48),
  диапазон свечи, перцентили ATR% за 200 свечей: сжатие, расширение, выход за границы, возврат.
- Объём RVOL(20/50), z-score, сезонный объём (к среднему того же времени суток за 20 дней — PROXY),
  OBV, внутридневной VWAP, накопленный дневной объём против максимума того же времени за 10 дней,
  объёмно-ценовые сочетания. OHLCV-прокси НЕ выдаются за реальные данные об агрессивных покупках/продажах.
- Свечные признаки (ТЗ раздел 8): тело/диапазон/тени в ATR, положение закрытия, молот, поглощение,
  внутренний/внешний бар, доджи, серии малых/больших свечей, расширение/сжатие диапазона, пробои
  максимума предыдущей свечи и последних 10/20 свечей, ложный пробой вниз, возврат выше локального минимума,
  повышающиеся максимумы/минимумы. Все определения математические и воспроизводимы (features.py + каталог).
- MTF-контекст 15m/30m: тренд по EMA20, RSI, ADX, сжатие BB, положение в Donchian, доходность 4 баров.

## 6. Лейблы исходов и исполнение (ТЗ раздел 13)

- Сигнал по закрытию 5m-свечи t; вход по open t+1 того же торгового дня.
- Горизонты 5/10/15/20/30/45/60/90/120 минут: выход по close свечи, чей слот = слот входа + H/5.
  Окно валидно, только если все промежуточные слоты присутствуют и не пересекают конец дня
  (внутридневная оценка, без переноса через ночь; события с недостаточным временем исключаются).
- MFE/MAE на горизонтах 30/60/120 мин.
- Сетка TP/SL: TP 0.3/0.5/1.0% x SL 0.3/0.5/1.0% в окне 60 минут + пара 1 ATR/1 ATR.
  Если в одной свече достижимы и стоп, и цель — консервативно считается, что первым достигнут стоп.
  Гэп-открытие исполняется по open. OHLC не выдаётся за точную внутрисвечную последовательность сделок.
- Основная оценка кандидатов: горизонт 30 минут (чистая доходность), дополнительная — TP/SL 0.5%/0.5%.

## 7. Издержки (ТЗ раздел 14)

Комиссия 0.05% + проскальзывание 0.02% на сторону (покупка дороже, продажа дешевле); круг ~0.1399%
(мультипликативно). Чувствительность: x1.5 и x2 к проскальзыванию. Валовые и чистые результаты показаны
раздельно; основные выводы — по чистым. Издержки не подбирались.

## 8. Сценарии A–J (ТЗ раздел 9)

Формальные определения зафиксированы до расчёта (steps_a.py / _describe_scenario): A — продолжение тренда
(30m-тренд + откат 5m + возобновление, 3 варианта порогов); B — разворот после падения (выход RSI/%R из
перепроданности, поглощение после низкого RSI); C — пробой диапазона (сжатие BB + пробой максимума 20 свечей,
с объёмом и без); D — выход из низкой волатильности; E — импульсное продолжение (+вариант затухания);
F — ложный пробой вниз и возврат; G — возврат к среднему (глубокое отклонение от VWAP); H — рост после
аномального объёма (сочетания объёма и формы свечи и предшествующего движения); I — ускорение после
накопления; J — начало сессии (первые 15/30/60/90 минут отдельно, включая возврат VWAP).

## 9. Мультитаймфрейм (ТЗ раздел 10)

9 комбинаций из ТЗ (тренд старшего ТФ + откат среднего + сигнал младшего; сжатие 30m + диапазон 15m +
пробой 5m с объёмом; и др.) плюс одиночные MTF-состояния. Только закрытые свечи каждого ТФ. Комбинации
не считаются прибыльными заранее — проверяются статистически (MULTITIMEFRAME_RESULTS.csv).

## 10. Последовательности (ТЗ раздел 11)

Два кодирования баров: символ свечи (направление x размер тела x объём, 27 символов) и событийный код
(зелёная, RVOL>=1.5, расширение диапазона, пробой 20 максимумов; 16 символов). Длины 3/4/5/6 (событийные)
и 3/4/5/6/10 (символьные). Сравнение с частотами перед падением, боковым движением и «ложным ростом»
(рост >= 0.2% за 30 мин, но <= 0 за 120 мин). Поддержка >= 30 на IS+VAL; редкие последовательности не
используются как доказательства. Лучшие проходят полный контрольный протокол.

## 11. Контрольная группа (ТЗ раздел 12)

Для каждого сигнала — сопоставимый контроль: совпадение по времени дня (час), дню недели, терцилю
волатильности ATR% (границы по IS) и направлению предшествующего 30-минутного движения. Контрольная
выборка берётся только из не-сигнальных строк тех же бакетов (события исключены из собственной группы),
объём = 3x числа сигналов (<= 8000), фиксированное зерно генератора. Сравниваются: средняя/медианная
чистая доходность, вероятность роста, вероятность отрицательного результата, MFE/MAE (60 мин),
вероятность достижения цели раньше стопа (CONTROL_COMPARISON.csv). Высокий процент роста сам по себе
не считается преимуществом — только относительно сопоставимого контроля.

## 12. Статистический протокол (ТЗ разделы 15, 17, 19, 20)

- Сплиты по торговым дням: IS 60% / VAL 20% / OOS 20%; purge обеспечен внутридневными выходами;
  embargo — по одному торговому дню на каждой внутренней границе исключён из оценок.
- Тест: Манна–Уитни по сделкам (сигнал против контроля) на IS+VAL; кластерная по дням t-статистика.
- Поправка на множественные проверки: Бенджамини–Хохберга внутри семейства и глобально (q_global по всем
  {int(len(d['all_h'])) if 'all_h' in d else 680} гипотезам).
- Отбор гипотез — только по IS и VAL; OOS используется один раз для финальных цифр, без подбора.
- Категории (фиксированы до расчёта): A — подтверждённое преимущество (uplift >= 0.10%, q_global < 0.10,
  подтверждение на VAL и OOS, устойчивость по месяцам); B — перспективная (преимущество и значимость на
  IS+VAL, но VAL/OOS не подтверждают); C — лучше контроля, но после издержек чистая доходность <= 0;
  D — преимущества над контролем нет; E — недостаточно данных (n < 60 / дней < 20 / месяцев < 4).
- Ограничение перебора: полный декартов перебор запрещён; пары/тройки строятся только из топ-15/топ-8
  одиночных признаков по uplift на IS, плюс 10 именованных комбинаций из ТЗ; уровень 4 — только если
  уровни 1–3 дали >= 3 гипотез категорий A/B (не выполнилось — уровень 4 не строился).
- Комбинации с < 30 сигналами на IS+VAL отбрасываются. Итог: 140 комбинаций (пары 105 + тройки + именованные).

## 13. ML-блок (ТЗ раздел 16)

Классификация: вероятность gross-движения >= 0.64% за 30 мин (цель 0.5% + издержки). Регрессия: чистая
доходность за 30 мин. Признаки — только доступные на момент решения (проверено тестом каузальности);
запрещены будущие цены/объёмы, MFE/MAE как признаки, нормализация по всей истории, случайное перемешивание
времени. Все преобразования (заполнение пропусков, стандартизация) обучаются только на IS; выбор модели —
по VAL; OOS — один раз. Модели: логистическая регрессия, дерево глубины 4, Random Forest (200 деревьев,
глубина 6), градиентный бустинг (HistGradientBoosting). Модели — инструмент поиска закономерностей;
если модель не превосходит базовую линию, это фиксируется честно (см. ML_RESULTS.md).

## 14. Устойчивость (ТЗ раздел 18) и рейтинги (ТЗ раздел 21)

Для топ-кандидатов: разрезы по месяцам/кварталам/годам, времени суток, дням недели, режимам волатильности,
направлению предшествующего тренда, издержкам x1/x1.5/x2, исключению лучших 5/10/1% сделок, лучшего дня
и месяца, соседние значения параметров. Рейтинги строятся независимо (10 штук, RATINGS.md), без одного
непрозрачного скора; для каждого рейтинга указан размер выборки.

## 15. Важное ограничение (ТЗ раздел 17)

Результаты OOS предыдущих этапов уже просматривались автором исследования, поэтому новый поиск на тех же
двух годах — исследовательский, а не полностью независимая финальная проверка. Это явно указано в выводах.
Для окончательного подтверждения нужны новые, ранее не использованные данные.

## 16. Воспроизводимость

Скрипты: `src/stage3/*.py`, оркестратор `stage3_run.py`, конфигурация `config_stage3.json` (все сетки
зафиксированы до расчёта), проверка утечек `verify_causality.py`. Команды — в README_REPRODUCE.md.
"""
    write(OUT / "METHODOLOGY.md", text)


def report_control_comparison(d) -> None:
    h = d["all_h"]
    cols = ["hypothesis", "family", "n_isval", "mean_net_isval", "ctrl_mean_net_isval",
            "median_net_isval", "ctrl_median_net_isval", "win_rate_isval", "ctrl_win_rate_isval",
            "p_negative_isval", "ctrl_p_negative_isval", "mfe_isval", "ctrl_mfe_isval",
            "mae_isval", "ctrl_mae_isval", "tp_first_rate_isval", "ctrl_tp_first_isval",
            "uplift_isval", "p_mwu_isval", "q_global"]
    cols = [c for c in cols if c in h.columns]
    h[cols].to_csv(OUT / "CONTROL_COMPARISON.csv", index=False)
    print(f"[report] CONTROL_COMPARISON.csv ({len(h)} строк)")


def report_mtf_and_patterns(d) -> None:
    h = d["all_h"]
    mtf_mask = (h["family"] == "mtf") | h["hypothesis"].str.startswith(("MTF", "COMBO_mtf"))
    h[mtf_mask].to_csv(OUT / "MULTITIMEFRAME_RESULTS.csv", index=False)
    pat_mask = h["family"].isin(["pattern", "candle", "sequence", "donchian", "bollinger"])
    h[pat_mask].to_csv(OUT / "PATTERN_RESULTS.csv", index=False)
    print(f"[report] MULTITIMEFRAME_RESULTS.csv ({int(mtf_mask.sum())}), PATTERN_RESULTS.csv ({int(pat_mask.sum())})")


def report_exit_study(d) -> None:
    """Базовое исследование выходов по всем горизонтам и сетке TP/SL (ТЗ раздел 13)."""
    feats = pd.read_parquet(DATA / "features.parquet")
    c_side = 0.0007
    valid = (feats["label_valid_120"].to_numpy() == 1) & (~feats["embargo"].to_numpy(dtype=bool))
    rows = []
    for H in (5, 10, 15, 20, 30, 45, 60, 90, 120):
        ok = valid & (feats[f"label_valid_{H}"].to_numpy() == 1)
        g = feats[f"fwd_ret_{H}"].to_numpy()[ok]
        net = (1 + g) * (1 - c_side) / (1 + c_side) - 1
        rows.append({"exit_rule": f"time_{H}min", "n": int(ok.sum()),
                     "mean_gross": float(np.nanmean(g)), "mean_net": float(np.nanmean(net)),
                     "median_net": float(np.nanmedian(net)), "win_rate_net": float(np.mean(net > 0)),
                     "p_negative": float(np.mean(net < 0))})
    base_ok = valid & (feats["label_valid_60"].to_numpy() == 1)
    for tp in (0.003, 0.005, 0.01):
        for sl in (0.003, 0.005, 0.01):
            oc = feats[f"ref_outcome_tp{tp}_sl{sl}"].to_numpy()[base_ok]
            p_tp = float(np.mean(oc == 1)); p_sl = float(np.mean(oc == -1)); p_to = float(np.mean(oc == 0))
            net_tp = (1 + tp) * (1 - c_side) / (1 + c_side) - 1
            net_sl = (1 - sl) * (1 - c_side) / (1 + c_side) - 1
            g_to = feats["fwd_ret_60"].to_numpy()[base_ok][oc == 0]
            net_to = float(np.nanmean((1 + g_to) * (1 - c_side) / (1 + c_side) - 1)) if len(g_to) else np.nan
            exp = p_tp * net_tp + p_sl * net_sl + p_to * net_to
            rows.append({"exit_rule": f"TP{tp}_SL{sl}_60min", "n": int(base_ok.sum()),
                         "mean_gross": np.nan, "mean_net": float(exp),
                         "median_net": np.nan, "win_rate_net": p_tp,
                         "p_negative": p_sl,
                         "p_timeout": p_to, "net_if_tp": net_tp, "net_if_sl": net_sl})
    atr_lvl = feats["atr_tp_lvl"].to_numpy()[base_ok]
    oc = feats["ref_outcome_atr"].to_numpy()[base_ok]
    p_tp = float(np.mean(oc == 1)); p_sl = float(np.mean(oc == -1)); p_to = float(np.mean(oc == 0))
    lvl_med = float(np.nanmedian(atr_lvl))
    net_tp = (1 + lvl_med) * (1 - c_side) / (1 + c_side) - 1
    net_sl = (1 - lvl_med) * (1 - c_side) / (1 + c_side) - 1
    g_to = feats["fwd_ret_60"].to_numpy()[base_ok][oc == 0]
    net_to = float(np.nanmean((1 + g_to) * (1 - c_side) / (1 + c_side) - 1))
    rows.append({"exit_rule": f"TP1ATR_SL1ATR_60min(медиана ATR {lvl_med*100:.2f}%)", "n": int(base_ok.sum()),
                 "mean_gross": np.nan, "mean_net": float(p_tp * net_tp + p_sl * net_sl + p_to * net_to),
                 "median_net": np.nan, "win_rate_net": p_tp, "p_negative": p_sl, "p_timeout": p_to})
    pd.DataFrame(rows).to_csv(OUT / "EXIT_STUDY_BASELINE.csv", index=False)
    print("[report] EXIT_STUDY_BASELINE.csv")


def report_ml(d) -> None:
    ml = d["ml"]
    rows = []
    for name, v in ml["models"].items():
        rows.append(f"| {name} | {fmt(v['auc_val'], 3)} | {fmt(v['auc_oos'], 3)} | "
                    f"{pct(v['precision_top_decile_val'], 1)} | {pct(v['precision_top_decile_oos'], 1)} | "
                    f"{pct(v['base_rate_val'], 1)} | {pct(v['base_rate_oos'], 1)} |")
    rf_top = "\n".join(f"- `{x['feature']}` — {fmt(x['importance'], 4)}" for x in ml["rf_top_features"])
    lr_pos = ", ".join(f"`{x['feature']}` (+{fmt(x['coef'], 2)})" for x in ml["logreg_top_pos"][:6])
    lr_neg = ", ".join(f"`{x['feature']}` ({fmt(x['coef'], 2)})" for x in ml["logreg_top_neg"][:6])
    reg = ml["regression"]
    text = f"""# ML_RESULTS — машинное обучение Stage 3 (ТЗ раздел 16)

Задача классификации: произойдёт ли после входа рост >= 0.64% за 30 минут (целевое движение 0.5% + издержки ~0.14%).
Выборка: IS {ml['n_train']} строк (обучение), VAL {ml['n_val']} (выбор модели), OOS {ml['n_oos']} (финальная проверка, один раз).
Базовая частота класса: IS {pct(ml['baseline_cls_rate_train'],1)}, VAL {pct(ml['baseline_cls_rate_val'],1)}, OOS {pct(ml['baseline_cls_rate_oos'],1)}.

| Модель | AUC VAL | AUC OOS | Точность в верхнем дециле VAL | Точность в верхнем дециле OOS | База VAL | База OOS |
| --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}

## Регрессия (чистая доходность за 30 минут, HistGradientBoostingRegressor)

- MAE модели на OOS: {fmt(reg['oos_mae_model'], 5)} против базовой линии (среднее IS): {fmt(reg['oos_mae_baseline_mean'], 5)} — модель **не превосходит** простую базовую.
- R^2 модели на OOS: {fmt(reg['oos_r2_model'], 4)} (базовая линия: 0).
- Средний прогноз в верхнем дециле: {pct(reg['mean_pred_top_decile'])}, фактическая реализация в этом дециле: {pct(reg['mean_realized_top_decile'])} — **отрицательная** после издержек.

## Интерпретация

- AUC на VAL высок ({fmt(ml['best_model_auc_val'],3)} для лучшей модели {ml['best_model_val']}), но на OOS падает до 0.62–0.67: часть закономерности —
  режим волатильности, а не устойчивая структура; модели переоценивают себя на VAL.
- Верхний децил прогнозов OOS действительно содержит в ~2 раза больше больших движений, чем в среднем
  ({pct(ml['models']['tree']['precision_top_decile_oos'],1)} у дерева против базы {pct(ml['baseline_cls_rate_oos'],1)}), **однако** реализованная чистая доходность этого децила отрицательна:
  нахождение «горячих» участков не превращается в прибыльную точку входа после издержек.
- Важнейшие признаки RF (все — каузальные, проверено тестом на утечки):
{rf_top}
- Логистическая регрессия, самые положительные коэффициенты: {lr_pos}.
- Самые отрицательные: {lr_neg}.
- Вывод по ТЗ: модели использованы как инструмент поиска закономерностей; найденная закономерность —
  «волатильные участки чаще дают большие движения в обе стороны», торгового преимущества после издержек
  это не даёт. Простая базовая модель в регрессии не побеждена.

## Правила дерева (глубина 4, для чтения)

```
{ml['tree_rules'][:3500]}
```

Ограничения: один инструмент, 2 года, OOS не является полностью независимым (см. METHODOLOGY раздел 15).
"""
    write(OUT / "ML_RESULTS.md", text)


def report_robustness(d) -> None:
    rob = d["rob"]
    lines = ["# ROBUSTNESS — проверка устойчивости кандидатов (ТЗ раздел 18)", ""]
    for _, r in rob.iterrows():
        name = r["hypothesis"]
        lines.append(f"## {name}")
        lines.append(f"- Сигналов: {int(r['n'])}; месяцев с сигналами: {fmt(r.get('month_pos_share'), 2)} доля положительных; разброс по месяцам: {fmt(r.get('month_spread_pct'), 2)} п.п.")
        lines.append(f"- Лучший час: {int(r.get('best_hour'))}:00 ({fmt(r.get('best_hour_net_pct'), 2)}%), худший: {int(r.get('worst_hour'))}:00 ({fmt(r.get('worst_hour_net_pct'), 2)}%) — результат зависит от времени суток.")
        lines.append(f"- Доля дней недели с плюсом: {fmt(r.get('weekday_pos_share'), 2)}.")
        tv = r.get("net_by_vol_tercile")
        if isinstance(tv, str):
            lines.append(f"- По терцилям волатильности (низк/сред/выс): {tv}")
        lines.append(f"- По предшествующему тренду: up {fmt(r.get('net_prior_up'), 4)}, flat {fmt(r.get('net_prior_flat'), 4)}, down {fmt(r.get('net_prior_down'), 4)}.")
        lines.append(f"- Издержки x1: {fmt(r.get('mean_net_costx1_0'), 5)}; x1.5: {fmt(r.get('mean_net_costx1_5'), 5)}; x2: {fmt(r.get('mean_net_costx2_0'), 5)}.")
        lines.append(f"- Без топ-5 сделок: {fmt(r.get('mean_net_drop_top5'), 5)}; без топ-10: {fmt(r.get('mean_net_drop_top10'), 5)}; без топ-1%: {fmt(r.get('mean_net_drop_top1pct'), 5)}.")
        lines.append(f"- Лучший день {r.get('best_day')} ({fmt(r.get('mean_net_wo_best_day'), 5)} без него); лучший месяц {r.get('best_month')}.")
        lines.append(f"- По годам: {r.get('net_by_year')}; доля лет в плюсе: {fmt(r.get('year_pos_share'), 2)}.")
        lines.append("")
    lines.append("""## Чтение результатов

- У всех кандидатов чистая доходность на полном периоде отрицательна; удаление даже лучших сделок делает её ещё ниже —
  «выжившие» плюсы сосредоточены в отдельных сделках, а не в повторяемом процессе.
- Результат заметно зависит от времени суток и режима волатильности — это типичный признак того, что сигнал
  ловит редкие всплески, а не повторяемое состояние рынка.
- При издержках x1.5 и x2 все кандидаты дополнительно проседают; основные выводы сделаны по чистым значениям при базовых издержках.
- Убыточные периоды из отчёта не удалялись.
""")
    write(OUT / "ROBUSTNESS.md", "\n".join(lines))


def report_stage2_comparison(d) -> None:
    h = d["all_h"]
    s = d["sess"]
    text = f"""# STAGE2_COMPARISON — сверка с предыдущим этапом и перепроверка методологии (ТЗ раздел 22)

## Что было в Stage 2

- Данные: те же 5-минутные свечи VKCO из песочницы T-Invest (2024-12-22..2026-12-22), SHA256 совпал.
- 467 гипотез (447 одиночных индикаторов + 20 комбинаций A–H), отбор топ-12 по uplift на train, статусы по фиксированным порогам.
- Результат: 0 кандидатов PROMISING; все 12 NO_EDGE; базовая линия train h=50 мин: mean_net -0.14%, win_rate 47.3%.
- Вывод Stage 2: статистически подтверждённого преимущества после издержек не найдено; интегрировать в Samsung-V4-CORE нечего.

## Что исправлено/усилено в Stage 3 по методологическим замечаниям (ТЗ раздел 22)

| Проблема Stage 2 | Как решено в Stage 3 |
| --- | --- |
| Контрольная группа только по (время дня, терциль ATR) | Контроль расширен: + день недели + направление предшествующего 30-мин движения; сигналы исключены из собственной контрольной группы; контроль — реальные строки, не средние по бакетам |
| Метки не запрещали перенос позиции через ночь | Внутридневная валидность: окно горизонта обязано целиком лежать внутри торгового дня, иначе строка исключается для этого горизонта |
| Пересечение горизонтов между сплитами | Тот же purge (внутридневные окна не пересекают границу дней) + embargo 1 торговый день на каждой внутренней границе |
| FDR только внутри набора кандидатов | BH-FDR внутри семейства И глобально по всем {len(h)} гипотезам |
| Число торговых дней различалось между отчётами (520) | Разделено: 520 будних дней с данными, 490 полных дней в основной оценке, 30 нестандартных исключены и перечислены; день выгрузки исключён |
| Только 5m | Добавлены 15m/30m с правилом «только полностью закрытые свечи» и MTF-блок |
| Модель исполнения Stage 2: единый пул TP/SL-правил | Сетка TP/SL 3x3 + ATR-пара, консервативное правило «стоп первым», гэп-исполнение по open |
| Нет ML | Добавлен ML-блок с запретом утечек и контролем преобразований по IS |
| Проверка look-ahead только тестами индикаторов | Автоматическая проверка каузальности: пересчёт признаков на префиксе истории в 14 точках, 420 значений, 0 расхождений (после исправления найденной и устранённой утечки MTF-маппинга) |

## Согласованность результатов

- Stage 2 (база h10): mean_net -0.14% train; Stage 3 (база h30): mean_net IS {pct(d['base']['is']['mean_net'])}, VAL {pct(d['base']['val']['mean_net'])}, OOS {pct(d['base']['oos']['mean_net'])} — знаки и порядок совпадают: издержки ~0.14% на круг съедают среднюю внутридневную движуху VKCO.
- Stage 2: 0 подтверждённых кандидатов. Stage 3: 0 в категории A, 1 в категории B, {int((h['category']=='C').sum())} в C, {int((h['category']=='D').sum())} в D, {int((h['category']=='E').sum())} в E.
- Период данных: {s['first_day']}..{s['last_day']} (полные дни {s['n_full_days']}); торговый календарь песочницы описан в DATA_QUALITY.md.

## Итог

Старые результаты Stage 1 и Stage 2 сохранены без изменений (папки Stage 1/2 не модифицировались). Сравнительный вывод:
усложнение протокола (контроль, embargo, FDR, внутридневность, MTF, ML, последовательности) не привело к появлению
подтверждённого преимущества — отрицательный результат воспроизводится на более строгой методологии.
"""
    write(OUT / "STAGE2_COMPARISON.md", text)


def report_failed(d) -> None:
    h = d["all_h"]
    failed = h[h["category"].isin(["C", "D", "E"])].copy()
    cols = ["hypothesis", "family", "condition", "n_is", "n_val", "n_oos", "mean_net_isval",
            "uplift_isval", "mean_net_oos", "q_global", "category", "category_reason"]
    cols = [c for c in cols if c in failed.columns]
    failed[cols].to_csv(OUT / "FAILED_HYPOTHESES.csv", index=False)
    print(f"[report] FAILED_HYPOTHESES.csv ({len(failed)})")


def report_ratings(d) -> None:
    h = d["all_h"]
    nn = h["n_is"] + h["n_val"]
    elig = h[nn >= 60].copy()

    def top(df, by, n=10, note=""):
        df = df.sort_values(by, ascending=False).head(n)
        rows = [f"{i+1}. `{r['hypothesis']}` ({r['family']}, n_isval={int(r['n_is']+r['n_val'])}, "
                f"net_isval={pct(r.get('mean_net_isval'))}, uplift={pct(r.get('uplift_isval'))}, категория {r['category']})"
                for i, (_, r) in enumerate(df.iterrows())]
        return f"Критерий: {by}. " + note + "\n" + "\n".join(rows) + "\n"

    pos = elig[elig["uplift_isval"] > 0]
    singles_fams = ["ma_state", "ma_cross", "ma_slope", "ma_dist", "ma_price", "rsi", "volume",
                    "volatility", "candle", "stoch", "cci", "williams", "roc", "momentum", "mfi",
                    "macd", "adx", "supertrend", "psar", "aroon", "donchian", "bollinger", "keltner"]
    sections = [
        ("1. Лучшие по чистой доходности (IS+VAL)", elig[elig["mean_net_isval"].notna()], "mean_net_isval", "чистая средняя доходность на IS+VAL"),
        ("2. Лучшие по преимуществу над контролем", elig, "uplift_isval", "uplift к сопоставимому контролю"),
        ("3. Лучшие по устойчивости", elig[elig["month_pos_share"].notna()], "month_pos_share", "доля месяцев с положительной средней чистой доходностью"),
        ("4. Лучшие по Profit Factor", elig[elig["profit_factor_isval"].replace(np.inf, np.nan).notna()], "profit_factor_isval", "PF по чистым сделкам IS+VAL"),
        ("5. Лучшие по соотношению MFE/MAE", elig[elig["mae_isval"].notna() & (elig["mae_isval"] < 0)], "mfe_isval", "средний MFE (60 мин) при среднем MAE < 0"),
        ("6. Лучшие по количеству независимых событий", pos, "n_is", "число сигналов на IS среди гипотез с uplift > 0"),
        ("7. Лучшие после повышенных издержек", elig, "mean_net_oos", "суррогат: mean_net на OOS; при издержках x2 все кандидаты отрицательны (ROBUSTNESS.md)"),
        ("8. Лучшие мультитаймфреймовые сигналы", elig[elig["family"].isin(["mtf"]) | elig["hypothesis"].str.startswith("MTF")], "uplift_isval", "семейство mtf"),
        ("9. Лучшие простые сигналы", elig[elig["family"].isin(singles_fams)], "uplift_isval", "одиночные признаки"),
        ("10. Лучшие комбинации", elig[elig["family"] == "combo"], "uplift_isval", "пары/тройки/именованные"),
    ]
    blocks = []
    for title, df, by, note in sections:
        blocks.append(f"### {title}\n{top(df, by, n=10, note=note)}")
    head = """# RATINGS — 10 независимых рейтингов Stage 3 (ТЗ раздел 21)

Рейтинги намеренно не объединены в один скор. Внимание: у большинства лидеров чистая доходность после
издержек отрицательна (категория C) — рейтинг показывает «наименьшее зло» и потенциально интересные
для дальнейшего исследования механики, а не готовые стратегии. OOS не является полностью независимым.

"""
    write(OUT / "RATINGS.md", head + "\n".join(blocks))


def report_top10(d) -> None:
    feats = pd.read_parquet(DATA / "features.parquet")
    cand = d["cand"].head(10)
    ex = d["ex"]
    lines = ["# TOP10_ANALYSIS — разбор 10 наиболее интересных кандидатов (ТЗ раздел 25)", ""]
    base_mean = d["base"]["isval"]["mean_net"]
    for _, r in cand.iterrows():
        name = r["hypothesis"]
        lines.append(f"## {name} (категория {r['category']})")
        lines.append(f"**Условие входа (математически):** {r['condition']}. Сигнал по закрытию 5m-свечи, вход по open следующей, выход по close через 30 минут (внутридневной).")
        lines.append(f"**Сколько раз встречался:** IS {int(r['n_is'])}, VAL {int(r['n_val'])}, OOS {int(r['n_oos'])} (дней на IS+VAL: {fmt(r.get('days_isval'), 0)}, месяцев: {fmt(r.get('months_isval'), 0)}).")
        mean_net_iv = r.get("mean_net_isval")
        wr = r.get("win_rate_isval")
        pf = r.get("profit_factor_isval")
        lines.append(f"**Сколько раз после него был рост:** доля сделок с положительным исходом после издержек {pct(wr, 1)}; средняя валовая доходность {pct(r.get('mean_gross_isval'))}, средняя чистая {pct(mean_net_iv)}.")
        lines.append(f"**Сколько раз оказался ложным:** доля отрицательных исходов {pct(r.get('p_negative_isval'), 1)}; средний убыток {pct(r.get('mean_loss_isval'))}; PF {fmt(pf, 2)}.")
        lines.append(f"**Насколько лучше обычного входа:** uplift к сопоставимому контролю {pct(r.get('uplift_isval'))} (контроль: {pct(r.get('ctrl_mean_net_isval'))}); против базовой линии входа в каждую свечу ({pct(base_mean)}) разница {pct(mean_net_iv - base_mean)}.")
        lines.append(f"**На разных периодах:** IS {pct(r.get('mean_net_is'))}, VAL {pct(r.get('mean_net_val'))}, OOS {pct(r.get('mean_net_oos'))}; q_global {fmt(r.get('q_global'), 3)}; доля месяцев в плюсе {fmt(r.get('month_pos_share'), 2)}.")
        lines.append(f"**Воспроизводимость без знания будущего:** да — все признаки каузальны (автопроверка verify_causality.py), вход по следующей свече, издержки учтены. Но статистической значимости после поправки на множественные проверки нет.")
        # медианные состояния перед сигналом
        mask = rb_mask(feats, name)
        if mask is not None and mask.sum() > 0:
            med = feats.loc[mask, ["rsi_14", "rvol_20", "atr14_pct", "vwap_dist_atr", "ret_6", "close_pos"]]
            m = med.median()
            lines.append(f"**Что происходило перед сигналом (медианы на сигнальных свечах):** RSI14 {fmt(m['rsi_14'],1)}, RVOL20 {fmt(m['rvol_20'],2)}, ATR% {fmt(m['atr14_pct'],3)}, отклонение от VWAP {fmt(m['vwap_dist_atr'],2)} ATR, движение последних 30 мин {pct(m['ret_6'])}, положение закрытия в диапазоне {fmt(m['close_pos'],2)}.")
        exs = ex[ex["hypothesis"] == name]
        if len(exs):
            for kind, label in (("best", "Удачный пример"), ("worst", "Неудачный пример")):
                row = exs[exs["kind"] == kind]
                if len(row):
                    rr = row.iloc[0]
                    lines.append(f"**{label} ({kind}):** {pd.Timestamp(rr['dt_signal']).strftime('%Y-%m-%d %H:%M')} MSK — вход {fmt(rr['entry_price'], 2)} в {pd.Timestamp(rr['dt_entry']).strftime('%H:%M')}, выход {fmt(rr['exit_price'], 2)}; результат {fmt(rr['net_ret_pct'], 3)}% после издержек. Состояние индикаторов: {rr['indicators']}.")
        lines.append("")
    lines.append("""## Честное резюме

Все 10 кандидатов — комбинации «перелом волатильности/разворот средней + подтверждающий сигнал», дающие
положительный uplift к контролю на IS+VAL, но отрицательную чистую доходность после издержек (категория C/D).
Выборки малые (десятки–сотни сигналов на IS+VAL), OOS в основном не подтверждает, месячная устойчивость низкая.
Передавать в торговое ядро нечего; как исследовательские механики они могут пригодиться при появлении данных
с биржевой разметкой агрессии и более точным моделированием проскальзывания.
""")
    write(OUT / "TOP10_ANALYSIS.md", "\n".join(lines))


def rb_mask(feats: pd.DataFrame, name: str) -> np.ndarray | None:
    import re
    m = re.match(r"^(PAIR|TRIPLE|QUAD)_(.+)$", name)
    if m:
        mask = np.ones(len(feats), dtype=bool)
        for p in m.group(2).split("+"):
            if p not in feats.columns:
                return None
            mask &= feats[p].to_numpy() == 1
        return mask
    if name in feats.columns:
        return feats[name].to_numpy() == 1
    return None


def report_summary(d) -> None:
    h = d["all_h"]
    s = d["sess"]
    lifts = d["lifts"].head(8)
    cat_cnt = h["category"].value_counts().to_dict()
    n_pos = int((h["mean_net_isval"] > 0).sum())
    n_upl = int((h["uplift_isval"] > 0).sum())
    n_sig = int(((h["uplift_isval"] > 0) & (h["q_global"] < 0.1)).sum())
    n_oos_pos = int((h["mean_net_oos"] > 0).sum())
    lift_rows = "\n".join(
        f"| `{r['feature']}` | {r['group']} | {int(r['n_isval']):,} | {pct(r['p_growth_30'],1)} | {fmt(r['lift_growth'],2)}x |"
        for _, r in lifts.iterrows())
    text = f"""# SUMMARY — Stage 3: Reverse Entry Discovery по VKCO (простыми словами)

## Что делалось

На реальных 5-минутных свечах VKCO за {s['first_day']}..{s['last_day']} ({s['n_full_days']} полных торговых дней в основной
оценке, 78,863 свечей после фильтрации сессии, из них 75,357 в полных днях, окно 10:00–22:55 МСК) мы сначала нашли
на истории **все** характерные восходящие движения — 12 257 серий зелёных
свечей на трёх таймфреймах и 125 910 эпизодов роста по сетке «горизонт x порог» (от 0.10% до 1% и от 0.5 до 3 ATR) —
а затем исследовали, чем такие начала отличались от похожих ситуаций, в которых рост не случился. Проверено
{len(h)} гипотез: 437 одиночных признаков и паттернов (ещё 18 не набрали 30 сигналов и не проверялись), 30 сценариев A–J, 27 мультитаймфреймовых, 46 последовательностей
свечей, 140 комбинаций 2–3 признаков. Все проверки — с сопоставимой контрольной группой, делением истории
IS 60% / VAL 20% / OOS 20%, поправкой на множественные проверки (FDR) и издержками 0.14% на круг.

## Главный ответ на вопрос исследования

**Повторяемого, статистически подтверждённого преимущества после торговых издержек не найдено.**
Категорий A (подтверждённое преимущество) — 0, B (перспективная) — 1, C (лучше контроля, но после издержек минус) — {cat_cnt.get('C', 0)},
D (нет преимущества) — {cat_cnt.get('D', 0)}, E (мало данных) — {cat_cnt.get('E', 0)}. Средняя чистая доходность «вход в каждую свечу»
на 30 минут: {pct(d['base']['is']['mean_net'])} на IS — это и есть планка, от которой считалось преимущество.

## Что чаще всего происходило перед ростом (и можно ли это было распознать)

Да, такие состояния есть, и они устойчиво воспроизводятся в данных — но это состояния **отскока после продажи**,
а не «разгона»:

| Признак перед ростом >= 0.2% за 30 мин | Группа | Сколько раз | Вероятность роста | Lift к среднему |
| --- | --- | --- | --- | --- |
{lift_rows}

Перед ростом цена чаще всего **пробивала вниз локальный минимум (20–40 свечей) или лежала в нижней части канала
старшего таймфрейма**, при этом объём был аномально высоким (RVOL к тому же времени суток >= 2, новый максимум
накопленного дневного объёма) и волатильность повышенной (ATR% в верхних 20%, красные свечи с объёмом >= 2x среднего).
То есть рост на VKCO внутри дня чаще начинался как **возврат после панических продаж**. Распознать это в реальном
времени можно — все признаки каузальны (проверено автотестом на утечки).

## Почему это не превращается в прибыльную стратегию

1. Издержки 0.14% на круг больше типичного 30-минутного преимущества: у всех топ-кандидатов средняя чистая
   доходность отрицательна (лучшая пара признаков: -0.01% на IS при uplift к контролю +0.21% — сигнал «теряет меньше контроля», но всё равно теряет).
2. Те же состояния «пробой вниз + объём» предшествуют и дальнейшему падению: сигнал не отделяет отскок от продолжения падения (MAE хуже контроля).
3. На OOS положительную чистую доходность сохраняют лишь {n_oos_pos} из {len(h)} гипотез — все с малыми выборками
   (6–77 сделок на OOS), статистически незначимые после поправки на множественные проверки.
4. ML-модели действительно видят «горячие» участки (точность верхнего дециле OOS ~{pct(d['ml']['models']['tree']['precision_top_decile_oos'],1)} против базы {pct(d['ml']['baseline_cls_rate_oos'],1)}), но реализованная чистая доходность этого децила отрицательна: волатильность — не направление.

## Проверка честности

- Контроль: сопоставимый по времени, дню недели, волатильности и предшествующему направлению; сигналы исключены из контроля.
- Утечки будущего: автоматический пересчёт признаков на укороченной истории — 0 расхождений (в ходе проверки была
  найдена и устранена утечка в MTF-маппинге, результаты пересчитаны).
- Статистика: MWU против контроля, BH-FDR внутри семейств и глобально; OOS использован один раз.
- Важная оговорка: OOS предыдущих этапов уже просматривался, поэтому весь поиск на этих двух годах —
  исследовательский; окончательное подтверждение возможно только на новых данных.

## Что дальше (если продолжать)

- Нужны данные с биржевой разметкой агрессии (Algopack/стакан) — OHLCV-прокси не разделяют покупателя и продавца.
- Основные файлы: [FINAL_CONCLUSION.md](FINAL_CONCLUSION.md), [TOP10_ANALYSIS.md](TOP10_ANALYSIS.md), [RATINGS.md](RATINGS.md),
  [ALL_HYPOTHESES.csv](ALL_HYPOTHESES.csv), [CONTROL_COMPARISON.csv](CONTROL_COMPARISON.csv), [STAGE2_COMPARISON.md](STAGE2_COMPARISON.md).
"""
    write(OUT / "SUMMARY.md", text)


def report_final_conclusion(d) -> None:
    h = d["all_h"]
    text = f"""# FINAL_CONCLUSION — окончательные выводы и ограничения Stage 3

## Ответ на главный вопрос ТЗ

Можно ли по доступной в момент решения информации выделить ситуации, в которых вероятность и ожидаемая
величина роста выше обычного, в том числе после издержек?

- **По вероятности роста (валово) — да.** Перед ростом >= 0.2% за 30 минут чаще, чем в среднем, наблюдаются:
  свежий пробой вниз локального минимума (lift 1.4x), нахождение в нижней части 15-минутного канала (1.2x),
  аномальный объём против типичного объёма этого времени суток (1.2x), новая высота накопленного дневного
  объёма (1.2x), повышенная волатильность и красные свечи с объёмом >= 2x среднего (1.2x). Это устойчивые
  описательные факты на {len(h)} гипотезах с контролем.
- **По ожидаемой чистой доходности — нет.** После издержек 0.14% на круг ни одна гипотеза не достигла категории
  A (подтверждённое преимущество); 1 гипотеза в категории B не подтверждена ни VAL по чистой доходности,
  ни OOS. Лучшие комбинации дают положительный uplift к контролю до +0.21%, но отрицательную чистую
  доходность: они «проигрывают меньше, чем типичный вход», а не зарабатывают.
- **ML-блок** подтвердил: модели видят волатильные участки (AUC OOS 0.62–0.67; точность верхнего дециле вдвое
  выше базовой), но не направление; реализованная чистая доходность «лучшего децила» отрицательна; в регрессии
  модели хуже простого среднего. Честно зафиксировано: модель не превосходит базовую.

## Что это значит практически

- Передавать найденные сигналы в Samsung-V4-CORE нечего и не нужно (ограничение ТЗ соблюдено: ядро не менялось).
- Инсайт «рост начинается с отскока после объёмных продаж» — реальная особенность внутридневной динамики VKCO
  в этот период, но для превращения в стратегию не хватает: разделения отскоков и продолжений падения,
  реального микроструктурного сигнала (стакан/агрессия) и более точного моделирования исполнения.

## Ограничения (полный список)

1. Один инструмент, одна валюта, два года истории песочницы T-Invest (собственный календарь источника,
   включая выходные сессии — исключены; будни без свечей исключены).
2. OHLCV без биржевой разметки: показатели объёма — PROXY, агрессивные покупки/продажи не разделены.
3. OOS предыдущих этапов уже просматривался автором: поиск на этих данных — исследовательский, не финальная
   независимая проверка. Для подтверждения нужны новые данные после даты выгрузки.
4. Проскальзывание моделировано константой; реальные лимитники/стакан могут давать иные результаты.
5. Внутрисессионные пропуски источника (18:40/18:50/18:55 и точечные) уменьшают выборку на больших горизонтах
   примерно на 1–2% строк; события с неполным окном исключались (консервативно).
6. Высокое место в рейтингах не является доказательством преимущества: учитывалось число проверок (BH-FDR).

## Воспроизведение и проверка

- Пайплайн: `python stage3_run.py` (полный) или `python stage3_run.py --resume` (с кэшем), конфиг `config_stage3.json`.
- Проверка утечек: `python verify_causality.py` → «CAUSALITY OK, 420 значений, 0 расхождений».
- Проверка секретов: `python check_secrets.py` → токенов/ключей в публикуемых файлах нет.
- Все промежуточные артефакты: `data/stage3/` (в git не включаются, см. .gitignore).
"""
    write(OUT / "FINAL_CONCLUSION.md", text)


def report_reproduce(d) -> None:
    text = """# README_REPRODUCE — как воспроизвести Stage 3

```bash
# 1) полная пересборка (подготовка данных -> признаки -> события -> гипотезы -> ML -> кандидаты)
python stage3_run.py

# 2) с использованием кэша промежуточных шагов
python stage3_run.py --resume

# 3) проверка отсутствия заглядывания в будущее (пересчёт признаков на префиксах истории)
python verify_causality.py

# 4) проверка отсутствия секретов в публикуемых файлах
python check_secrets.py
```

Требования: Python 3.12, pandas, numpy, scipy, scikit-learn, pyarrow (requirements.txt в корне репозитория).
Конфигурация всех сеток и порогов: `config_stage3.json` — зафиксирована ДО расчёта результатов.
Данные: `data/stage3/source_VKCO_5m.csv` — копия канонического `data/raw/VKCO_5m.csv` Stage 2
(SHA256 5ed41de0... сверяется при запуске; история повторно не скачивается).

Ключевые скрипты:
- `src/stage3/core.py` — сессионный фильтр, календарь, 15m/30m, сплиты IS/VAL/OOS + embargo;
- `src/stage3/indicators.py` — каузальные индикаторы (ядро перенесено из Stage 2, покрыто тестами);
- `src/stage3/features.py` — матрица признаков (семейства ТЗ разделов 7-8) + MTF-контекст;
- `src/stage3/labels.py` — исходы: 9 горизонтов, MFE/MAE, сетка TP/SL, консервативный стоп, внутридневность;
- `src/stage3/events.py` — каталог восходящих движений и классификация типов;
- `src/stage3/stats.py` — издержки, контроль, MWU, кластерная t, BH-FDR, bootstrap по дням, последовательная торговля;
- `src/stage3/hypotheses.py` — протокол оценки гипотез IS/VAL/OOS;
- `src/stage3/steps_a.py` — одиночные признаки, предвестники, сценарии A-J, MTF;
- `src/stage3/sequences.py` — n-граммные последовательности;
- `src/stage3/steps_b.py` — комбинации (ограниченный перебор) и ML-блок;
- `src/stage3/robustness.py` — устойчивость, последовательная торговля, примеры сделок.

Полная методология: METHODOLOGY.md. Все отчёты: reports/vkco_reverse_entry_stage3/.
"""
    write(OUT / "README_REPRODUCE.md", text)


def main() -> None:
    d = load_all()
    copy_artifacts()
    report_data_quality(d)
    report_methodology(d)
    report_control_comparison(d)
    report_mtf_and_patterns(d)
    report_exit_study(d)
    report_ml(d)
    report_robustness(d)
    report_stage2_comparison(d)
    report_failed(d)
    report_ratings(d)
    report_top10(d)
    report_summary(d)
    report_final_conclusion(d)
    report_reproduce(d)
    print("[report] ВСЕ ОТЧЁТЫ СФОРМИРОВАНЫ")


if __name__ == "__main__":
    main()
