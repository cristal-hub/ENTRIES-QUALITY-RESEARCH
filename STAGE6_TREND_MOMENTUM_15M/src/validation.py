# -*- coding: utf-8 -*-
"""Качество данных, сверка таймфреймов (ТЗ п.3.1) и разбиение выборок (ТЗ п.8)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TICK = 0.05


def load_candles(path, tf_min: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["dt"] = pd.to_datetime(df["time"], format="ISO8601", utc=True).dt.tz_convert(
        "Europe/Moscow").dt.tz_localize(None)          # naive MSK (wall time)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["is_complete"] = df["is_complete"].astype(int)
    df = df.sort_values("dt").reset_index(drop=True)
    df.attrs["tf_min"] = tf_min
    return df


def quality_checks(df: pd.DataFrame, tf_min: int, tf_name: str) -> dict:
    n = len(df)
    dup = int(df["dt"].duplicated().sum())
    bad_prices = int(((df[["open", "high", "low", "close"]] <= 0).any(axis=1)).sum())
    ohlc_hi = int((df["high"] < df[["open", "close"]].max(axis=1) - 1e-9).sum())
    ohlc_lo = int((df["low"] > df[["open", "close"]].min(axis=1) + 1e-9).sum())
    ohlc_range = int((df["high"] < df["low"] - 1e-9).sum())
    neg_vol = int((df["volume"] < 0).sum())
    incomplete = int((df["is_complete"] == 0).sum())
    zero_close = int((df["close"] <= 0).sum())

    days = df["dt"].dt.normalize()
    n_days = int(days.nunique())
    per_day = df.groupby(days).agg(first=("dt", "min"), last=("dt", "max"),
                                   n=("dt", "size"))
    full_range = pd.date_range(days.min(), days.max(), freq="D")
    cal_days = len(full_range)
    missing_days = [d.strftime("%Y-%m-%d") for d in full_range
                    if d not in set(days.unique()) and d.weekday() < 5]
    month_cov = df.groupby(df["dt"].dt.to_period("M")).size()
    first_open_mode = per_day["first"].dt.strftime("%H:%M").value_counts().idxmax()
    last_open_mode = per_day["last"].dt.strftime("%H:%M").value_counts().idxmax()
    # монотонность времени и шаг сетки
    gaps = df["dt"].diff().dropna()
    gap_hist = gaps.value_counts().head(8)
    return {
        "tf": tf_name, "rows": n, "n_days": n_days,
        "first": df["dt"].iloc[0], "last": df["dt"].iloc[-1],
        "duplicates": dup, "bad_prices": bad_prices, "zero_close": zero_close,
        "ohlc_high_violations": ohlc_hi, "ohlc_low_violations": ohlc_lo,
        "ohlc_range_violations": ohlc_range, "negative_volume": neg_vol,
        "incomplete_in_file": incomplete,
        "calendar_days": cal_days, "missing_weekdays": missing_days,
        "first_open_mode": first_open_mode, "last_open_mode": last_open_mode,
        "median_candles_per_day": float(per_day["n"].median()),
        "max_candles_per_day": int(per_day["n"].max()),
        "min_candles_per_day": int(per_day["n"].min()),
        "months": {str(k): int(v) for k, v in month_cov.items()},
        "top_gaps": {str(k): int(v) for k, v in gap_hist.items()},
    }


def aggregate_5m_to_15m(c5: pd.DataFrame) -> pd.DataFrame:
    """Агрегация 5m -> 15m по ПОЛНЫМ группам: группа = 3 подряд 5m свечи,
    выровненные к :00/:15/:30/:45, без пропусков внутри."""
    d = c5.copy()
    d["win"] = d["dt"].dt.floor("15min")
    d["in_win_offset"] = (d["dt"] - d["win"]).dt.total_seconds() / 60.0
    ok = d["in_win_offset"].isin([0.0, 5.0, 10.0])
    d = d[ok]
    g = d.groupby("win")
    agg = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                close=("close", "last"), volume=("volume", "sum"),
                n=("dt", "size"), first_dt=("dt", "min"), last_dt=("dt", "max"))
    complete = (agg["n"] == 3) & \
               (agg["first_dt"] == agg.index) & \
               (agg["last_dt"] == agg.index + pd.Timedelta(minutes=10))
    return agg[complete].reset_index().rename(columns={"win": "dt"})


def crosscheck_timeframes(c5: pd.DataFrame, c15: pd.DataFrame) -> dict:
    """Сверка 15m, построенных из 5m, с нативными 15m (только полные интервалы)."""
    agg = aggregate_5m_to_15m(c5)
    nat = c15[["dt", "open", "high", "low", "close", "volume"]].copy()
    merged = nat.merge(agg, on="dt", suffixes=("_nat", "_agg"), how="inner")
    res = {"n_native_15m": len(nat), "n_aggregated_complete": len(agg),
           "n_compared": len(merged)}
    if len(merged) == 0:
        res["status"] = "NO_MATCHING_INTERVALS"
        return res
    diffs = {}
    for f in ("open", "high", "low", "close"):
        d = (merged[f + "_nat"] - merged[f + "_agg"]).abs()
        diffs[f] = {"max_abs": float(d.max()),
                    "within_tick_pct": float((d <= TICK / 2 + 1e-9).mean() * 100.0),
                    "exact_pct": float((d <= 1e-9).mean() * 100.0),
                    "n_beyond_tick": int((d > TICK / 2 + 1e-9).sum())}
    dv = (merged["volume_nat"] - merged["volume_agg"]).abs()
    res["volume"] = {"exact_pct": float((dv == 0).mean() * 100.0),
                     "max_abs": float(dv.max()), "n_mismatch": int((dv > 0).sum())}
    res["price"] = diffs
    n_price_bad = sum(v["n_beyond_tick"] for v in diffs.values())
    n_bad = n_price_bad + res["volume"]["n_mismatch"]
    res["n_mismatched_bars"] = n_bad
    res["mismatch_rate_pct"] = float(n_bad / len(merged) * 100.0) if len(merged) else np.nan
    # материальность: единичные бары (<0.1% сравнённых интервалов) не считаются
    # существенными расхождениями; системная порча данных -> DISCREPANCIES_FOUND
    if n_bad == 0:
        res["status"] = "OK"
    elif res["mismatch_rate_pct"] < 0.1:
        res["status"] = "OK_WITH_MINOR_EXCEPTIONS"
    else:
        res["status"] = "DISCREPANCIES_FOUND"
    worst = []
    if res["status"] != "OK":
        bad = merged[
            (merged["open_nat"] - merged["open_agg"]).abs().gt(TICK / 2) |
            (merged["high_nat"] - merged["high_agg"]).abs().gt(TICK / 2) |
            (merged["low_nat"] - merged["low_agg"]).abs().gt(TICK / 2) |
            (merged["close_nat"] - merged["close_agg"]).abs().gt(TICK / 2) |
            (merged["volume_nat"] != merged["volume_agg"])]
        for _, r in bad.head(10).iterrows():
            worst.append({"dt": str(r["dt"]),
                          "nat": [r["open_nat"], r["high_nat"], r["low_nat"],
                                  r["close_nat"], r["volume_nat"]],
                          "agg": [r["open_agg"], r["high_agg"], r["low_agg"],
                                  r["close_agg"], r["volume_agg"]]})
    res["worst_mismatches"] = worst
    return res


def split_days(trading_days: list, cfg: dict) -> dict:
    """Хронологическое разбиение по торговым дням: 60% IS / 20% Val / 20% OOS."""
    days = sorted(pd.Timestamp(d) for d in trading_days)
    n = len(days)
    i1 = int(n * cfg["splits"]["is_frac"])
    i2 = int(n * (cfg["splits"]["is_frac"] + cfg["splits"]["val_frac"]))
    return {
        "IS": (days[0], days[i1 - 1], days[:i1]),
        "VAL": (days[i1], days[i2 - 1], days[i1:i2]),
        "OOS": (days[i2], days[-1], days[i2:]),
    }


def walk_forward_windows(trading_days: list, n_windows: int) -> list:
    days = sorted(pd.Timestamp(d) for d in trading_days)
    parts = np.array_split(np.array(days, dtype=object), n_windows)
    return [{"window": k + 1, "start": parts[k][0], "end": parts[k][-1],
             "days": set(pd.Timestamp(d) for d in parts[k])}
            for k in range(n_windows)]
