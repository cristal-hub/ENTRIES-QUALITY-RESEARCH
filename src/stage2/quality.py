# -*- coding: utf-8 -*-
"""Контроль качества загруженных 5-минутных свечей VKCO (ТЗ Stage 2, раздел 5).

Проверяются: количество свечей/дней, дубликаты, пропущенные интервалы внутри торгового дня,
нулевые/отрицательные цены, корректность OHLC, отрицательный объём, незавершённые свечи,
хронологическая последовательность, структура торговых сессий, существенные ценовые разрывы.

Выходные и праздничные дни НЕ считаются пропуском автоматически: для VKCO существуют
выходные торговые сессии MOEX, поэтому пропуски оцениваются только ВНУТРИ фактических
торговых дней, а дни без свечей перечисляются отдельно (праздники).

Рыночные данные не исправляются выдуманными значениями — только факты и их причины.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.util import df_to_md

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
FINAL_CSV = RAW / "VKCO_5m.csv"
S2_PROCESSED = ROOT / "data" / "processed" / "stage2"
S2_REPORTS = ROOT / "reports" / "vkco_5m_stage2"

HOLIDAY_HINTS = {
    "01-01": "Новый год", "01-02": "Новогодние каникулы", "01-03": "Новогодние каникулы",
    "01-04": "Новогодние каникулы", "01-05": "Новогодние каникулы", "01-06": "Новогодние каникулы",
    "01-07": "Рождество", "01-08": "Новогодние каникулы",
    "02-23": "День защитника Отечества", "03-08": "8 Марта", "05-01": "Праздник Весны и Труда",
    "05-09": "День Победы", "06-12": "День России", "11-04": "День народного единства",
    "12-31": "Канун Нового года",
}


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(FINAL_CSV, encoding="utf-8")
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S%z", utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def run_quality(cfg: dict) -> dict:
    df = load_raw()
    ts = df["timestamp"]
    dates = ts.dt.tz_convert("Europe/Moscow").dt.strftime("%Y-%m-%d")
    df["date"] = dates
    q: dict = {}

    # ---------- базовые объёмы
    q["rows_total"] = int(len(df))
    q["trading_days"] = int(dates.nunique())
    q["first_candle"] = str(ts.iloc[0].tz_convert("Europe/Moscow"))
    q["last_candle"] = str(ts.iloc[-1].tz_convert("Europe/Moscow"))
    q["duplicate_timestamps"] = int(ts.duplicated().sum())
    q["chronology_violations"] = int((ts.diff().dt.total_seconds() < 0).sum())

    # ---------- цены и объёмы
    for col in ("open", "high", "low", "close"):
        v = df[col]
        q[f"null_{col}"] = int(v.isna().sum())
    prices = df[["open", "high", "low", "close"]]
    q["zero_or_negative_prices"] = int((prices <= 0).any(axis=1).sum())
    q["min_close"] = float(df["close"].min())
    q["max_close"] = float(df["close"].max())
    ohlc_bad = ((df["high"] < df["low"]) | (df["high"] < df[["open", "close"]].max(axis=1))
                | (df["low"] > df[["open", "close"]].min(axis=1)))
    q["ohlc_violations"] = int(ohlc_bad.sum())
    if ohlc_bad.any():
        idx = df.index[ohlc_bad][:10]
        q["ohlc_violation_examples"] = df.loc[idx, ["timestamp", "open", "high", "low", "close"]] \
            .assign(timestamp=lambda x: x["timestamp"].dt.tz_convert("Europe/Moscow").astype(str)) \
            .to_dict(orient="records")
    q["negative_volume"] = int((df["volume"] < 0).sum())
    q["zero_volume"] = int((df["volume"] == 0).sum())
    q["null_volume"] = int(df["volume"].isna().sum())

    # ---------- незавершённые свечи
    incomplete = df[~df["is_complete"].astype(bool)] if "is_complete" in df.columns else df.iloc[:0]
    q["incomplete_candles"] = int(len(incomplete))
    if len(incomplete):
        q["incomplete_examples"] = incomplete["timestamp"].dt.tz_convert("Europe/Moscow") \
            .astype(str).head(10).tolist()
    # исследовательская выборка: только полные торговые дни (последний частичный день исключается)
    day_last = ts.groupby(dates).max().dt.tz_convert("Europe/Moscow")
    last_full_day = None
    if "is_complete" in df.columns:
        last_inc_day = incomplete["timestamp"].dt.tz_convert("Europe/Moscow").dt.strftime("%Y-%m-%d")
        bad_days = set(last_inc_day) if len(last_inc_day) else set()
        for d in sorted(day_last.index, reverse=True):
            if d not in bad_days:
                last_full_day = d
                break
        q["last_full_day"] = last_full_day
    else:
        q["last_full_day"] = str(day_last.index[-1])

    # ---------- структура торговых сессий
    hour = ts.dt.tz_convert("Europe/Moscow").dt.hour
    q["candles_by_hour"] = {int(h): int(c) for h, c in hour.value_counts().sort_index().items()}
    per_day_span = df.groupby("date")["timestamp"].agg(["min", "max"])
    span_min = per_day_span["min"].dt.tz_convert("Europe/Moscow").dt.strftime("%H:%M")
    span_max = per_day_span["max"].dt.tz_convert("Europe/Moscow").dt.strftime("%H:%M")
    q["session_start_distribution"] = {k: int(v) for k, v in span_min.value_counts().head(6).items()}
    q["session_end_distribution"] = {k: int(v) for k, v in span_max.value_counts().head(6).items()}
    wd = ts.dt.tz_convert("Europe/Moscow").dt.dayofweek
    q["candles_by_weekday"] = {int(k): int(v) for k, v in wd.value_counts().sort_index().items()}
    wd_days = dates.groupby(wd).nunique()
    q["trading_days_by_weekday"] = {int(k): int(v) for k, v in wd_days.items()}

    # ---------- дни без свечей (праздники) в пределах периода
    all_days = pd.date_range(dates.min(), dates.max(), freq="D").strftime("%Y-%m-%d")
    present = set(dates.unique())
    missing_days = [d for d in all_days if d not in present]
    q["days_without_candles"] = len(missing_days)
    q["days_without_candles_list"] = [
        {"date": d, "weekday": pd.Timestamp(d).day_name(), "probable_reason":
            HOLIDAY_HINTS.get(d[5:], "нет торгуемой сессии")}
        for d in missing_days[:20]]
    # пропущенные интервалы ВНУТРИ торговых дней
    gaps = []
    for d, g in df.groupby("date", sort=True):
        if len(g) < 2:
            continue
        t = g["timestamp"].to_numpy()
        dsec = np.diff(t).astype("timedelta64[s]").astype(int)
        for p in np.where(dsec > 300)[0]:
            gaps.append({"date": d,
                         "after": pd.Timestamp(t[p]).tz_convert("Europe/Moscow").isoformat(),
                         "next": pd.Timestamp(t[p + 1]).tz_convert("Europe/Moscow").isoformat(),
                         "minutes": int(dsec[p] / 60)})
    q["intraday_gaps"] = len(gaps)
    q["intraday_gaps_top"] = sorted(gaps, key=lambda x: -x["minutes"])[:20]
    q["intraday_gap_minutes_distribution"] = {}
    if gaps:
        gm = pd.Series([g["minutes"] for g in gaps]).value_counts().sort_index()
        q["intraday_gap_minutes_distribution"] = {int(k): int(v) for k, v in gm.items()}

    # ---------- существенные ценовые разрывы
    close = df["close"]
    prev_close = close.shift(1)
    same_day = dates == dates.shift(1)
    intraday_jump = close / prev_close - 1.0
    q["intraday_5m_moves_gt_5pct"] = int((intraday_jump[same_day].abs() > 0.05).sum())
    q["intraday_5m_moves_gt_10pct"] = int((intraday_jump[same_day].abs() > 0.10).sum())
    first_of_day = df.groupby("date").first()
    day_open = first_of_day["open"]
    prev_day_close = first_of_day["close"].shift(1)
    overnight_gap = day_open / prev_day_close - 1.0
    q["overnight_gap_gt_5pct"] = int((overnight_gap.abs() > 0.05).sum())
    q["overnight_gap_gt_10pct"] = int((overnight_gap.abs() > 0.10).sum())
    q["overnight_gap_p90_abs"] = float(overnight_gap.abs().quantile(0.9))
    if (intraday_jump[same_day].abs() > 0.05).any():
        idx = intraday_jump[same_day][intraday_jump[same_day].abs() > 0.05].index[:10]
        q["intraday_jump_examples"] = [
            {"timestamp": str(df.loc[i, "timestamp"].tz_convert("Europe/Moscow")),
             "close_prev": float(close[i - 1]), "close": float(close[i]),
             "move_pct": float(intraday_jump[i] * 100)} for i in idx]

    # ---------- вердикт
    critical = []
    warnings = []
    if q["duplicate_timestamps"] > 0:
        critical.append("дубликаты меток времени")
    if q["chronology_violations"] > 0:
        critical.append("нарушение хронологического порядка")
    if q["zero_or_negative_prices"] > 0 or q["null_open"] + q["null_high"] + q["null_low"] + q["null_close"] > 0:
        critical.append("нулевые/отрицательные/пустые цены")
    if q["ohlc_violations"] > 0:
        critical.append("нарушения OHLC")
    if q["negative_volume"] > 0 or q["null_volume"] > 0:
        critical.append("отрицательный/пустой объём")
    if q["intraday_5m_moves_gt_10pct"] > 0:
        warnings.append("движения 5m закрытия > 10% — проверьте, не ценовые ли артефакты (в отчёте примеры)")
    if q["zero_volume"] > 0:
        warnings.append("свечи с нулевым объёмом (не торгов, а отсутствие сделок в интервале)")
    q["critical_problems"] = critical
    q["warnings"] = warnings
    q["verdict"] = ("BLOCK" if critical else
                    "OK_WITH_WARNINGS" if warnings else "OK")

    S2_PROCESSED.mkdir(parents=True, exist_ok=True)
    (S2_PROCESSED / "quality_report.json").write_text(
        json.dumps(q, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    md = render_md(q, cfg)
    S2_REPORTS.mkdir(parents=True, exist_ok=True)
    (S2_REPORTS / "DATA_QUALITY.md").write_text(md, encoding="utf-8")
    (ROOT / "DATA_QUALITY_VKCO_5M.md").write_text(md, encoding="utf-8")
    print(f"[quality] вердикт: {q['verdict']} | критических: {len(critical)} | "
          f"предупреждений: {len(warnings)} | свечей: {q['rows_total']} | дней: {q['trading_days']}")
    return q


def render_md(q: dict, cfg: dict) -> str:
    L = []
    L.append("# Контроль качества 5-минутных данных VKCO (Stage 2)\n")
    L.append(f"Источник: **T-Invest API, песочница** (`sandbox-invest-public-api.tbank.ru`, "
             f"MarketDataService/GetCandles, `CANDLE_INTERVAL_5_MIN`), инструмент VKCO "
             f"(FIGI TCS00A106YF0, TQBR). Только реальные свечи биржи; искусственные свечи не создавались.\n")
    L.append(f"Период запроса: {cfg.get('stage2_from')} .. {cfg.get('stage2_till')} (Europe/Moscow). "
             f"Время в данных — Europe/Moscow (`+03:00`).\n")
    L.append("## Итоговые объёмы\n")
    L.append(f"- Свечей 5m: **{q['rows_total']:,}**; торговых дней: **{q['trading_days']}**".replace(",", " "))
    L.append(f"- Первая свеча: **{q['first_candle']}**, последняя: **{q['last_candle']}**")
    L.append(f"- Дней без свечей внутри периода: **{q['days_without_candles']}** "
             f"(праздники; см. таблицу ниже)\n")
    L.append("## Проверки целостности\n")
    L.append("| Проверка | Результат |")
    L.append("|---|---|")
    rows = [
        ("Дубликаты меток времени", q["duplicate_timestamps"]),
        ("Нарушения хронологии", q["chronology_violations"]),
        ("Пустые цены (open/high/low/close)",
         q["null_open"] + q["null_high"] + q["null_low"] + q["null_close"]),
        ("Нулевые/отрицательные цены", q["zero_or_negative_prices"]),
        ("Нарушения OHLC (high<low и т.п.)", q["ohlc_violations"]),
        ("Отрицательный объём", q["negative_volume"]),
        ("Свечи с нулевым объёмом", q["zero_volume"]),
        ("Незавершённые свечи (is_complete=false)", q["incomplete_candles"]),
        ("Пропуски 5m ВНУТРИ торговых дней", q["intraday_gaps"]),
        ("Движения 5m закрытия > 5%", q["intraday_5m_moves_gt_5pct"]),
        ("Движения 5m закрытия > 10%", q["intraday_5m_moves_gt_10pct"]),
        ("Гэп открытия дня > 5%", q["overnight_gap_gt_5pct"]),
        ("Гэп открытия дня > 10%", q["overnight_gap_gt_10pct"]),
    ]
    for name, v in rows:
        flag = "" if (v == 0 or name.startswith("Движ") or name.startswith("Гэп")
                      or name.startswith("Пропуски") or name.startswith("Незаверш") or name.startswith("Свечи с нул")) else " — **ПРОБЛЕМА**"
        L.append(f"| {name} | {v}{flag} |")
    L.append(f"\nДиапазон цен закрытия: {q['min_close']:.2f} .. {q['max_close']:.2f} руб.\n")
    L.append("## Торговые сессии\n")
    L.append("Свечей по часам (Europe/Moscow):\n")
    L.append("| Час | Свечей |\n|---|---|")
    for h, c in q["candles_by_hour"].items():
        L.append(f"| {h:02d}:00 | {c} |")
    L.append("\nНачала и завершения фактических торговых дней (мода распределения):")
    L.append(f"- начало дня: `{q['session_start_distribution']}`")
    L.append(f"- конец дня: `{q['session_end_distribution']}`")
    L.append(f"\nТорговых дней по дням недели: `{q['trading_days_by_weekday']}` "
             "(выходные торговые сессии MOEX для VKCO — реальность, не дефект данных).\n")
    if q["days_without_candles"]:
        L.append("## Дни без свечей (не считаются пропусками свечей)\n")
        L.append("| Дата | День недели | Вероятная причина |")
        L.append("|---|---|---|")
        for r in q["days_without_candles_list"]:
            L.append(f"| {r['date']} | {r['weekday']} | {r['probable_reason']} |")
        if q["days_without_candles"] > len(q["days_without_candles_list"]):
            L.append(f"_…и ещё {q['days_without_candles'] - len(q['days_without_candles_list'])} (полный список в "
                     "data/processed/stage2/quality_report.json)_\n")
    if q["intraday_gaps"]:
        L.append("## Обнаруженные пропуски внутри торговых дней\n")
        L.append(f"Всего пар подряд идущих свечей с зазором больше 5 минут: **{q['intraday_gaps']}**. "
                 "Распределение длительностей (минут -> количество):\n")
        L.append("`" + str(q["intraday_gap_minutes_distribution"]) + "`\n")
        L.append("| Дата | После свечи | Следующая свеча | Зазор, мин |")
        L.append("|---|---|---|---|")
        for g in q["intraday_gaps_top"][:15]:
            L.append(f"| {g['date']} | {g['after'][11:19]} | {g['next'][11:19]} | {g['minutes']} |")
        L.append("\nВероятные причины: отсутствие сделок в интервале (в 5m-данных ISS/T-Invest "
                 "свечи без сделок не создаются), краткие остановки торгов. "
                 "Рыночные данные не заполнялись выдуманными значениями.\n")
    if q.get("intraday_jump_examples"):
        L.append("## Примеры движений закрытия > 5% внутри дня\n")
        L.append("| Время | close пред. | close | Движение % |")
        L.append("|---|---|---|---|")
        for e in q["intraday_jump_examples"]:
            L.append(f"| {e['timestamp'][11:19]} | {e['close_prev']} | {e['close']} | {e['move_pct']:.2f} |")
        L.append("")
    L.append("## Исследовательская выборка\n")
    L.append(f"- Незавершённых свечей: {q['incomplete_candles']}; последний ПОЛНЫЙ торговый день: "
             f"**{q['last_full_day']}**.")
    L.append("- Для исследования используются свечи только до конца последнего полного дня "
             "(частичный текущий день исключён, чтобы не искажать суточные агрегаты). "
             "Полный файл как есть: `data/raw/VKCO_5m.csv`.\n")
    L.append("## Вердикт\n")
    L.append(f"- Критические проблемы: **{'; '.join(q['critical_problems']) if q['critical_problems'] else 'нет'}**")
    L.append(f"- Предупреждения: **{'; '.join(q['warnings']) if q['warnings'] else 'нет'}**")
    L.append(f"- Итог: **{q['verdict']}**. "
             + ("Исследование запускается." if q["verdict"] != "BLOCK"
                else "Исследование заблокировано до устранения проблем.") + "\n")
    L.append("_Примечание: выходные и праздники не считаются пропущенными свечами автоматически; "
             "для VKCO существуют выходные торговые сессии MOEX, и они отражены в данных._\n")
    return "\n".join(L)
