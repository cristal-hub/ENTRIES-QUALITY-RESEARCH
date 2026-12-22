# -*- coding: utf-8 -*-
"""Проверка качества данных и формирование processed-выборки.

Проверки по ТЗ: дубликаты, пропуски, часовой пояс, корректность OHLC, нулевые объёмы,
торговые сессии, выходные/неторговые дни, корпоративные действия и ценовые разрывы.
Исходные данные не изменяются: raw -> processed (новая таблица стандартной схемы).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.util import df_to_md, load_json, load_df, paths, save_df, save_json, Progress


def _read_raw_kind(raw_dir, kind_prefix: str) -> pd.DataFrame:
    frames = []
    for f in sorted(raw_dir.glob(kind_prefix)):
        d = load_df(f)
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run(cfg: dict) -> list:
    P = paths()
    raw_dir = P["raw"]
    meta = load_json(raw_dir / "meta.json", default={})
    tf_eff = meta.get("tf_effective", cfg["timeframe"])

    checks = {}
    records = []

    if tf_eff == "1d":
        raw = _read_raw_kind(raw_dir, "raw_daily_*.csv")
        if raw.empty:
            raise SystemExit("[validate] raw-данные дневной истории не найдены. Сначала выполните download.")
        df = pd.DataFrame({
            "datetime": raw["TRADEDATE"].astype(str),
            "open": pd.to_numeric(raw.get("OPEN"), errors="coerce"),
            "high": pd.to_numeric(raw.get("HIGH"), errors="coerce"),
            "low": pd.to_numeric(raw.get("LOW"), errors="coerce"),
            "close": pd.to_numeric(raw.get("CLOSE"), errors="coerce"),
            "volume": pd.to_numeric(raw.get("VOLUME"), errors="coerce"),
            "value": pd.to_numeric(raw.get("VALUE"), errors="coerce"),
            "numtrades": pd.to_numeric(raw.get("NUMTRADES"), errors="coerce"),
        })
        source_cols = list(raw.columns)
    else:
        raw = _read_raw_kind(raw_dir, "raw_candles_*.csv")
        if raw.empty:
            raise SystemExit("[validate] raw-данные свечей не найдены. Сначала выполните download.")
        dt = raw["begin"].astype(str)
        df = pd.DataFrame({
            "datetime": dt,
            "begin": dt,
            "end": raw.get("end", "").astype(str) if "end" in raw.columns else dt,
            "open": pd.to_numeric(raw.get("open"), errors="coerce"),
            "high": pd.to_numeric(raw.get("high"), errors="coerce"),
            "low": pd.to_numeric(raw.get("low"), errors="coerce"),
            "close": pd.to_numeric(raw.get("close"), errors="coerce"),
            "volume": pd.to_numeric(raw.get("volume"), errors="coerce"),
            "value": pd.to_numeric(raw.get("value"), errors="coerce"),
            "numtrades": np.nan,
        })
        source_cols = list(raw.columns)

    # дубликаты и сортировка
    dup_mask = df.duplicated(subset=["datetime"], keep="first")
    checks["duplicates_removed"] = int(dup_mask.sum())
    df = df[~dup_mask].sort_values("datetime").reset_index(drop=True)

    # базовые проверки
    ohlc_bad = (
        (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
        | (df["high"] < df["low"])
        | (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    )
    checks["ohlc_violations"] = int(ohlc_bad.sum())
    checks["zero_volume_rows"] = int((df["volume"] <= 0).sum())
    checks["null_ohlc_rows"] = int(df[["open", "high", "low", "close"]].isna().any(axis=1).sum())

    df["date"] = df["datetime"].str.slice(0, 10)
    df["is_weekend"] = pd.to_datetime(df["date"]).dt.weekday >= 5
    checks["weekend_sessions"] = int(df["is_weekend"].sum())
    checks["n_rows"] = int(len(df))
    checks["period_from"] = df["date"].iloc[0]
    checks["period_till"] = df["date"].iloc[-1]
    checks["n_days"] = int(df["date"].nunique())

    # неторговые будни (наблюдаемые пропуски — предполагаемые праздники)
    all_days = pd.date_range(df["date"].iloc[0], df["date"].iloc[-1], freq="D")
    traded = set(df["date"].unique())
    wd_missing = [d.strftime("%Y-%m-%d") for d in all_days
                  if d.weekday() < 5 and d.strftime("%Y-%m-%d") not in traded]
    checks["nontrading_weekdays"] = wd_missing
    checks["nontrading_weekdays_n"] = len(wd_missing)

    # дневные гэпы (кандидаты в корпоративные действия / остановки)
    if tf_eff == "1d":
        prev_close = df["close"].shift(1)
        prev_date = df["date"].shift(1)
        gap = (df["open"] / prev_close - 1.0).abs()
        big = gap > 0.10
        checks["overnight_gap_gt10pct"] = [
            {"from": prev_date[i], "to": df["date"][i], "open_gap_pct": round(gap[i] * 100, 2)}
            for i in df.index[big]
        ]
        day_ret = df["close"] / df["close"].shift(1) - 1.0
        checks["big_daily_moves_gt20pct"] = [
            {"date": df["date"][i], "ret_pct": round(day_ret[i] * 100, 2)} for i in df.index[day_ret.abs() > 0.20]
        ]
    else:
        # внутридневные пропуски и сессии
        dts = pd.to_datetime(df["datetime"])
        diffs = dts.diff().dt.total_seconds()
        cur_time = dts.dt.hour * 60 + dts.dt.minute
        prev_time = cur_time.shift(1)
        same_day = df["date"].shift(1) == df["date"]
        allowed = diffs <= 300
        break_clearing = same_day & (prev_time >= 13 * 60 + 50) & (cur_time <= 14 * 60 + 10) & (diffs <= 700)
        break_evening = same_day & (prev_time >= 18 * 60 + 30) & (cur_time <= 19 * 60 + 10) & (diffs <= 1900)
        bad_gap = same_day & ~allowed & ~break_clearing & ~break_evening
        gap_list = [
            {"datetime": df["datetime"][i], "gap_min": round(diffs[i] / 60.0, 1)}
            for i in df.index[bad_gap]
        ]
        checks["intraday_unscheduled_gaps"] = gap_list
        checks["intraday_unscheduled_gaps_n"] = len(gap_list)
        main = (cur_time >= 10 * 60) & (cur_time < 18 * 60 + 45)
        evening = cur_time >= 19 * 60
        checks["candles_main_session"] = int(main.sum())
        checks["candles_evening_session"] = int(evening.sum())

    # оборот и ликвидность
    if "value" in df.columns and df["value"].notna().any():
        daily_val = df.groupby("date")["value"].sum()
        checks["median_daily_turnover_rub"] = float(daily_val.median())
        checks["min_daily_turnover_rub"] = float(daily_val.min())
    if df["numtrades"].notna().any():
        checks["median_daily_numtrades"] = float(df.groupby("date")["numtrades"].sum().median())

    # часовой пояс
    checks["timezone_note"] = (
        "Данные ISS приходят в московском времени (UTC+3) и сохраняются как есть, без смещений."
    )
    checks["source_used"] = meta.get("source_used")
    checks["tf_effective"] = tf_eff
    checks["lot_size"] = meta.get("lot_size")
    checks["intraday_restriction"] = meta.get("intraday_restriction")

    if checks["ohlc_violations"] > 0 or checks["null_ohlc_rows"] > 0:
        records.append({"check": "OHLC", "status": "FAIL",
                        "note": "найдены строки с некорректным OHLC — исключите их или проверьте источник"})
        df = df[~ohlc_bad.fillna(False) & df[["open", "high", "low", "close"]].notna().all(axis=1)].reset_index(drop=True)
    else:
        records.append({"check": "OHLC", "status": "OK", "note": "нарушений не найдено"})
    records.append({"check": "duplicates", "status": "OK" if checks["duplicates_removed"] == 0 else "FIXED",
                    "note": f"удалено {checks['duplicates_removed']} дубликатов"})
    records.append({"check": "zero_volume", "status": "OK" if checks["zero_volume_rows"] == 0 else "WARN",
                    "note": f"строк с нулевым объёмом: {checks['zero_volume_rows']}"})
    records.append({"check": "nontrading_days", "status": "INFO",
                    "note": f"будних дней без свечей (праздники/остановки): {checks['nontrading_weekdays_n']}"})
    records.append({"check": "weekend_sessions", "status": "INFO",
                    "note": f"торговых дней на выходных: {checks['weekend_sessions']}"})
    if tf_eff != "1d":
        records.append({"check": "intraday_gaps", "status": "OK" if checks["intraday_unscheduled_gaps_n"] == 0 else "WARN",
                        "note": f"незапланированных пропусков внутри дня: {checks['intraday_unscheduled_gaps_n']}"})

    # сохранение processed
    out_cols = ["datetime", "open", "high", "low", "close", "volume", "value", "numtrades"]
    proc = df[[c for c in out_cols if c in df.columns]].copy()
    save_df(proc, P["processed"] / "candles.csv")

    # отчёт о качестве данных
    lines = [
        "# DATA QUALITY REPORT — VKCO (MOEX)",
        "",
        f"- Источник: {checks['source_used']} (официальный MOEX ISS)",
        f"- Таймфрейм фактически полученных данных: **{tf_eff}**",
        f"- Период: {checks['period_from']} .. {checks['period_till']} (дней с торговлей: {checks['n_days']}, строк: {checks['n_rows']})",
        f"- Часовой пояс: {checks['timezone_note']}",
        f"- Лот: {checks['lot_size']} шт.",
        "",
        "## Итоги проверок",
        "",
        df_to_md(pd.DataFrame(records), max_rows=20),
        "",
        "## Количественные метрики",
        "",
        f"- Дубликатов удалено: {checks['duplicates_removed']}",
        f"- Нарушений OHLC: {checks['ohlc_violations']}",
        f"- Строк с нулевым объёмом: {checks['zero_volume_rows']}",
        f"- Будних дней без свечей (праздники/остановки): {checks['nontrading_weekdays_n']}"
        + (f"; первые из них: {', '.join(checks['nontrading_weekdays'][:12])}" if checks["nontrading_weekdays_n"] else ""),
        f"- Торговых дней на выходных: {checks['weekend_sessions']}",
    ]
    if tf_eff != "1d":
        lines += [
            f"- Свечей основной сессии (10:00–18:45 МСК): {checks['candles_main_session']}",
            f"- Свечей вечерней сессии (19:00–23:50 МСК): {checks['candles_evening_session']}",
            f"- Незапланированных внутридневных пропусков: {checks['intraday_unscheduled_gaps_n']}",
        ]
        if checks["intraday_unscheduled_gaps"]:
            lines += ["", "### Примеры незапланированных пропусков",
                      "", df_to_md(pd.DataFrame(checks["intraday_unscheduled_gaps"]), max_rows=10)]
    else:
        og = checks.get("overnight_gap_gt10pct", [])
        lines.append(f"- Дневных гэпов открытия более 10%: {len(og)} (кандидаты в корп. действия)")
        if og:
            lines += ["", df_to_md(pd.DataFrame(og), max_rows=10)]
        bm = checks.get("big_daily_moves_gt20pct", [])
        lines.append(f"- Однодневных движений более 20%: {len(bm)}")
        if bm:
            lines += ["", df_to_md(pd.DataFrame(bm), max_rows=10)]
    if "median_daily_turnover_rub" in checks:
        lines.append(f"- Медианный дневной оборот: {checks['median_daily_turnover_rub']:,.0f} руб.")
        lines.append(f"- Минимальный дневной оборот: {checks['min_daily_turnover_rub']:,.0f} руб.")
    if checks.get("median_daily_numtrades"):
        lines.append(f"- Медианное число сделок за день: {checks['median_daily_numtrades']:,.0f}")

    lines += ["",
              "## Ограничения источника",
              "",
              "- Количество сделок и денежный оборот доступны для дневных данных ISS; "
              "для интрадей-свечей ISS количество сделок не передаётся (только value — денежный оборот).",
              "- Объёмы агрессивных покупок/продаж в бесплатном ISS недоступны (Algopack — платный сервис с авторизацией).",
              "- Использованные приближённые показатели покупательского давления помечены суффиксом PROXY "
              "в каталоге признаков и основаны на направлении свечи и положении закрытия в диапазоне.",
              "- Искусственные свечи для заполнения пропусков не создавались.",
              ]
    if meta.get("intraday_restriction"):
        lines += ["",
                  "## Зафиксированное гео-ограничение",
                  "",
                  f"Причина: {meta['intraday_restriction'].get('reason')}",
                  "",
                  "Интрадей-свечи ISS доступны с российских IP. Для полного исследования по ТЗ "
                  "выполните `py -3.11 run_research.py download` на машине с российским IP (ТФ 5m в config.json)."]

    report_path = P["reports"] / "DATA_QUALITY_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    save_json(P["processed"] / "validation_summary.json", checks)
    print(f"[validate] строк: {checks['n_rows']} | дней: {checks['n_days']} | дубликатов: {checks['duplicates_removed']} | OHLC-нарушений: {checks['ohlc_violations']}")
    return [P["processed"] / "candles.csv", report_path]
