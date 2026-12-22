# -*- coding: utf-8 -*-
"""Дедупликация/сортировка выгрузки и контроль качества данных 5-минутных свечей
VKCO (ТЗ Stage 2, раздел 5).

Проверки: количество свечей и торговых дней; первая/последняя дата; дубликаты;
пропущенные интервалы внутри торговых сессий (выходные и праздники не считаются
пропусками автоматически — перечисляются отдельно); нулевые/отрицательные цены;
корректность OHLC; отрицательный объём; незавершённые свечи; хронология;
структура торговых сессий; существенные ценовые разрывы.

Данные не исправляются выдуманными значениями. Результат: DATA_QUALITY_VKCO_5M.md
(+ копия reports/vkco_5m_stage2/DATA_QUALITY.md) и data/processed/data_quality_5m.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
RAW = PROJ / "data" / "raw"
PROCESSED = PROJ / "data" / "processed"
REPORTS = PROJ / "reports" / "vkco_5m_stage2"
REPORTS.mkdir(parents=True, exist_ok=True)

CSV_PATH = RAW / "VKCO_5m.csv"
STATE_PATH = PROCESSED / "download_state.json"
META_PATH = RAW / "meta_5m.json"

BIG_GAP = 0.03          # существенный внутридневной разрыв, 3%
BIG_GAP_NIGHT = 0.10    # существенный межсессионный (ночной) разрыв, 10%


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    raw = pd.read_csv(CSV_PATH, dtype={"timestamp": str})
    n_raw = len(raw)
    dup_mask = raw["timestamp"].duplicated()
    n_dups = int(dup_mask.sum())
    df = raw.drop_duplicates(subset="timestamp", keep="first").copy()
    df["ts"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    df = df.sort_values("ts").reset_index(drop=True)
    df["msk"] = df["ts"].dt.tz_convert("Europe/Moscow")
    df["date"] = df["msk"].dt.strftime("%Y-%m-%d")
    df["hhmm"] = df["msk"].dt.strftime("%H:%M")
    df["dow"] = df["msk"].dt.dayofweek

    # ---------- базовые счётчики ----------
    n = len(df)
    dates = sorted(df["date"].unique())
    first_ts, last_ts = df["timestamp"].iloc[0], df["timestamp"].iloc[-1]
    problems, warnings = [], []

    tz_ok = bool(df["timestamp"].str.contains(r"\+03:00").all())

    # ---------- цены / OHLC / объём ----------
    price_cols = ["open", "high", "low", "close"]
    zero_prices = {c: int((df[c] <= 0).sum()) for c in price_cols}
    ohlc_bad = int(((df["high"] < df["low"]) |
                    (df["high"] < df[["open", "close"]].max(axis=1)) |
                    (df["low"] > df[["open", "close"]].min(axis=1))).sum())
    neg_vol = int((df["volume"] < 0).sum())
    zero_vol = int((df["volume"] == 0).sum())

    # ---------- хронология ----------
    mono = bool(df["ts"].is_monotonic_increasing)
    dt_min = df["ts"].diff().dt.total_seconds().dropna()
    n_5m = int((dt_min == 300).sum())

    # ---------- структура сессий: слоты свечей ----------
    slot_days = df.groupby("hhmm")["date"].nunique()
    common_slots = sorted(slot_days[slot_days >= max(1, int(0.6 * len(dates)))].index)
    extra_slots = sorted(set(df["hhmm"].unique()) - set(common_slots))

    # ---------- пропуски внутри торговых дней ----------
    gaps = []
    for d, g in df.groupby("date"):
        present = set(g["hhmm"])
        missing = [s for s in common_slots if s not in present]
        if missing:
            gaps.append({"date": d, "missing_slots": missing, "n_missing": len(missing)})
    gap_days = [g for g in gaps if g["n_missing"] > 0]

    # ---------- календарные дни без свечей (будни между первой и последней датой) ----------
    cal = pd.date_range(first_ts[:10], last_ts[:10], freq="D", tz="Europe/Moscow")
    cal_str = [d.strftime("%Y-%m-%d") for d in cal]
    weekdays_no_data = [d for d in cal_str
                        if pd.Timestamp(d).dayofweek < 5 and d not in set(dates)]

    # ---------- ценовые разрывы ----------
    df["prev_close"] = df["close"].shift(1)
    df["prev_date"] = df["date"].shift(1)
    df["gap_open_vs_prev_close"] = df["open"] / df["prev_close"] - 1.0
    same_day = df["date"] == df["prev_date"]
    intraday_gaps = df.loc[same_day & df["gap_open_vs_prev_close"].abs().gt(BIG_GAP),
                           ["timestamp", "gap_open_vs_prev_close"]]
    # межсессионный разрыв = первая свеча дня к закрытию последней свечи предыдущего дня
    session_breaks = df.loc[~same_day & df["gap_open_vs_prev_close"].abs().gt(BIG_GAP_NIGHT),
                            ["timestamp", "gap_open_vs_prev_close"]]

    # ---------- незавершённые свечи ----------
    last_day = dates[-1]
    last_hhmm = df["hhmm"].iloc[-1]
    typical_last = max(common_slots)
    partial_day = {
        "last_date": last_day,
        "last_candle_msk": last_hhmm,
        "typical_last_slot": typical_last,
        "is_partial": bool(last_hhmm != typical_last),
    }

    # ---------- распределение по дням ----------
    per_day = df.groupby("date").size()
    day_counts = {
        "min": int(per_day.min()), "max": int(per_day.max()),
        "mean": float(per_day.mean()), "median": float(per_day.median()),
    }

    # ---------- CSV-выгрузка: пост-обработка ----------
    if n_dups > 0:
        df_out = df[price_cols + ["volume"]].copy()
        df_out.insert(0, "timestamp", df["timestamp"].values)
        df_out.to_csv(CSV_PATH, index=False, encoding="utf-8")

    sha = sha256_of(CSV_PATH)

    # ---------- метаданные ----------
    st = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else {}
    meta = {
        "symbol": "VKCO", "figi": "TCS00A106YF0", "class_code": "TQBR",
        "source": "T-Invest API sandbox (MarketDataService/GetCandles)",
        "endpoint": "sandbox-invest-public-api.tbank.ru:443",
        "interval": "CANDLE_INTERVAL_5_MIN",
        "period_utc_from": "2024-12-22T00:00:00Z",
        "period_utc_to": "2026-12-22T21:00:00Z",
        "timezone_storage": "Europe/Moscow (ISO 8601, +03:00)",
        "rows_raw": int(n_raw), "duplicates_removed": n_dups, "rows_final": int(n),
        "n_trading_days": len(dates),
        "first_candle_msk": first_ts, "last_candle_msk": last_ts,
        "chunks": len(st.get("chunks", [])), "limit_1000_hits": st.get("limit_hits", 0),
        "api_requests": None, "csv_sha256": sha,
        "file": "data/raw/VKCO_5m.csv",
        "fetched_at": pd.Timestamp.utcnow().isoformat(),
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- статистика разрывов ----------
    gap_stats = {
        "intraday_open_vs_prev_close_median": float(df.loc[same_day, "gap_open_vs_prev_close"].median()),
        "intraday_gaps_ge_3pct": len(intraday_gaps),
        "overnight_gaps_ge_10pct": len(session_breaks),
        "intraday_gaps_list": intraday_gaps.head(20).to_dict(orient="records"),
        "overnight_gaps_list": session_breaks.head(20).to_dict(orient="records"),
    }

    # ---------- вердикты ----------
    if zero_prices and any(v > 0 for v in zero_prices.values()):
        problems.append(f"нерыночные цены (нулевые/отрицательные): {zero_prices}")
    if ohlc_bad > 0:
        problems.append(f"нарушение корректности OHLC в {ohlc_bad} свечах")
    if neg_vol > 0:
        problems.append(f"отрицательный объём в {neg_vol} свечах")
    if not mono:
        problems.append("нарушена хронологическая последовательность (после сортировки)")
    if not tz_ok:
        problems.append("метки времени без указания часового пояса")
    if len(gap_days) > 0:
        warnings.append(f"пропуски внутри торговых дней: {len(gap_days)} дней "
                        f"(подробности в data_quality_5m.json)")
    if len(intraday_gaps) > 0:
        warnings.append(f"внутридневные разрывы >= 3%: {len(intraday_gaps)}")
    if len(weekdays_no_data) > 0:
        warnings.append(f"будни без свечей (праздники/неторговые дни): {len(weekdays_no_data)}")
    if zero_vol > 0:
        warnings.append(f"свечи с нулевым объёмом: {zero_vol} (периоды без сделок)")

    summary = {
        "rows_raw": int(n_raw), "duplicates_removed": n_dups, "rows_final": int(n),
        "n_trading_days": len(dates), "first_candle_msk": first_ts, "last_candle_msk": last_ts,
        "first_date": dates[0], "last_date": dates[-1],
        "timezone_ok": tz_ok, "chronology_ok": mono, "n_5m_steps": n_5m,
        "zero_or_neg_prices": zero_prices, "ohlc_violations": ohlc_bad,
        "negative_volume": neg_vol, "zero_volume": zero_vol,
        "session_slots_common": common_slots, "session_slots_extra": extra_slots,
        "days_with_intra_day_gaps": gap_days, "n_days_with_intra_day_gaps": len(gap_days),
        "weekdays_without_data": weekdays_no_data,
        "day_counts": day_counts, "gap_stats": gap_stats,
        "partial_day": partial_day, "csv_sha256": sha,
        "problems": problems, "warnings": warnings,
    }
    (PROCESSED / "data_quality_5m.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- отчёт ----------
    L = []
    A = L.append
    A("# DATA QUALITY — VKCO, 5-минутные свечи (Stage 2)")
    A("")
    A("Источник: **T-Invest API, песочница** (`sandbox-invest-public-api.tbank.ru:443`, метод "
      "`MarketDataService/GetCandles`, `CANDLE_INTERVAL_5_MIN`). Инструмент: VKCO, FIGI "
      "`TCS00A106YF0` (TQBR). Синтетические свечи не создавались, данные не исправлялись.")
    A("")
    A("## Объём данных")
    A("")
    A(f"- Свечей (после удаления дублей на стыках блоков): **{n:,}** (в выгрузке {n_raw:,}, дублей удалено {n_dups})")
    A(f"- Торговых дней: **{len(dates)}**")
    A(f"- Первая свеча: **{first_ts}** (Europe/Moscow)")
    A(f"- Последняя свеча: **{last_ts}** (Europe/Moscow)")
    A(f"- Файл: `data/raw/VKCO_5m.csv` | SHA256: `{sha}`")
    A(f"- Блоков загрузки: {len(st.get('chunks', []))}; ответов, упёршихся в лимит 1000 свечей: {st.get('limit_hits', 0)}")
    A("")
    A("## Проверки")
    A("")
    A("| Проверка | Результат |")
    A("| --- | --- |")
    A(f"| Часовой пояс в метках времени (+03:00) | {'OK' if tz_ok else 'ПРОБЛЕМА'} |")
    A(f"| Хронологический порядок | {'OK' if mono else 'ПРОБЛЕМА'} |")
    A(f"| Шагов ровно 5 минут | {n_5m:,} |")
    A(f"| Нулевые/отрицательные цены | {zero_prices} |")
    A(f"| Нарушения OHLC (high>=low, охват open/close) | {ohlc_bad} |")
    A(f"| Отрицательный объём | {neg_vol} |")
    A(f"| Свечи с нулевым объёмом | {zero_vol} |")
    A(f"| Дубликаты по метке времени | {n_dups} (удалены) |")
    A("")
    A("## Структура торговых сессий (Europe/Moscow)")
    A("")
    slots_str = ", ".join(common_slots[:5]) + " ... " + ", ".join(common_slots[-5:])
    A(f"- Постоянные слоты свечей: {slots_str} (всего {len(common_slots)} слотов в день)")
    A(f"- Слоты, встречающиеся реже 60% дней: {', '.join(extra_slots) if extra_slots else 'нет'}")
    A(f"- Свечей в день: min {day_counts['min']}, медиана {day_counts['median']:.0f}, max {day_counts['max']}")
    A("")
    A("## Пропуски и разрывы")
    A("")
    A(f"- Дни с пропусками внутри сессии: **{len(gap_days)}** "
      + (f"(например: {'; '.join(g['date'] + ' — ' + str(g['n_missing']) + ' слотов' for g in gap_days[:5])})" if gap_days else ""))
    A(f"- Будни без свечей (праздники/неторговые дни, не считаются пропусками свечей): {len(weekdays_no_data)}"
      + (f": {', '.join(weekdays_no_data[:10])}" + (" ..." if len(weekdays_no_data) > 10 else "") if weekdays_no_data else ""))
    A(f"- Внутридневные разрывы open к предыдущему close >= 3%: **{gap_stats['intraday_gaps_ge_3pct']}**")
    A(f"- Межсессионные разрывы >= 10%: **{gap_stats['overnight_gaps_ge_10pct']}**")
    A(f"- Медиана внутридневного изменения open к предыдущему close: "
      f"{gap_stats['intraday_open_vs_prev_close_median']*100:.3f}%")
    A("")
    if gap_stats["intraday_gaps_list"]:
        A("Крупнейшие внутридневные разрывы:")
        A("")
        A("| Свеча (Europe/Moscow) | Разрыв |")
        A("| --- | --- |")
        for g in gap_stats["intraday_gaps_list"][:10]:
            A(f"| {g['timestamp']} | {g['gap_open_vs_prev_close']*100:+.2f}% |")
        A("")
    A("## Незавершённые свечи")
    A("")
    A(f"- Последний день выгрузки: {partial_day['last_date']}, последняя свеча {partial_day['last_candle_msk']} "
      f"(типичная последняя свеча дня: {partial_day['typical_last_slot']}).")
    A(f"- День частично загружен (торги шли в момент выгрузки): **{'да' if partial_day['is_partial'] else 'нет'}** — "
      "незавершённый день исключается из финальной выборки по меткам label_valid, свеча не удаляется.")
    A("")
    A("## Вердикт")
    A("")
    if problems:
        A("**Критические проблемы** (исследование не запускается до их устранения):")
        A("")
        for p in problems:
            A(f"- {p}")
        A("")
    if warnings:
        A("Некритические замечания:")
        A("")
        for w in warnings:
            A(f"- {w}")
        A("")
    if not problems:
        A("Критических проблем не обнаружено — данные пригодны для исследования. "
          "Отдельно отмечено: бесплатные рыночные данные без биржевых меток сделок не позволяют "
          "разделить объём на агрессивные покупки/продажи; производные показатели покупательского "
          "давления (если используются) являются помеченными PROXY-приближениями по направлению свечи.")
    else:
        A("**Исследование остановлено**: сначала устраните перечисленные критические проблемы.")
    A("")

    out_text = "\n".join(L)
    (PROJ / "DATA_QUALITY_VKCO_5M.md").write_text(out_text, encoding="utf-8")
    (REPORTS / "DATA_QUALITY.md").write_text(out_text, encoding="utf-8")

    print(f"[validate] свечей: {n:,} | дней: {len(dates)} | дублей удалено: {n_dups} | "
          f"проблем: {len(problems)} | замечаний: {len(warnings)}")
    print(f"[validate] SHA256(CSV): {sha}")
    for p in problems:
        print(f"[validate] ПРОБЛЕМА: {p}")
    for w in warnings:
        print(f"[validate] замечание: {w}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
