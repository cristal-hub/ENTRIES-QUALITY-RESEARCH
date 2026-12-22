# -*- coding: utf-8 -*-
"""Устойчивость Stage 6 (ТЗ п.12): блочный bootstrap по торговым дням,
контроль множественных сравнений (BH-FDR), помесячные/квартальные срезы,
результаты по времени сессии, исключение лучших сделок.

Bootstrap: seed = 42, 2000 повторений, блоки по 5 торговых дней (дни с
сделками конкретной комбинации; зависимость сделок внутри дня учитывается —
день переносится целиком). p-value — односторонний тест, доля реплик с
суммарным результатом <= 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def bootstrap_ci(trades_df: pd.DataFrame, cfg: dict) -> dict:
    b = cfg["bootstrap"]
    out = {"n_trades": len(trades_df), "n_days": 0, "n_blocks": 0,
           "mean_ret_ci": (np.nan, np.nan), "expectancy_ci": (np.nan, np.nan),
           "total_pnl_ci": (np.nan, np.nan), "p_value": np.nan,
           "note": ""}
    if len(trades_df) == 0:
        out["note"] = "нет сделок"
        return out
    if len(trades_df) < 30:
        out["note"] = "выборка мала (<30 сделок), интервалы неустойчивы"
    t = trades_df.copy()
    t["day"] = pd.to_datetime(t["entry_time"]).dt.normalize()
    days = np.array(sorted(t["day"].unique()))
    n_days = len(days)
    block = int(b["block_days"])
    n_blocks = n_days // block
    out["n_days"] = n_days
    out["n_blocks"] = n_blocks
    if n_blocks < 2:
        out["note"] = (out["note"] + " недостаточно торговых дней для блоков").strip()
        return out
    days = days[: n_blocks * block]                     # хвост без полных блоков отбрасывается
    by_day = {d: (g["return_pct"].values.astype(float),
                  g["net_pnl"].values.astype(float))
              for d, g in t.groupby("day")}
    ret_blocks, pnl_blocks = [], []
    for k in range(n_blocks):
        ds = days[k * block:(k + 1) * block]
        rs = np.concatenate([by_day[d][0] for d in ds]) if block else np.array([])
        ps = np.concatenate([by_day[d][1] for d in ds])
        ret_blocks.append(rs)
        pnl_blocks.append(ps)
    rng = np.random.default_rng(b["seed"])
    n_reps = int(b["n_repeats"])
    means, exps, totals = np.empty(n_reps), np.empty(n_reps), np.empty(n_reps)
    for j in range(n_reps):
        pick = rng.integers(0, n_blocks, n_blocks)
        rs = np.concatenate([ret_blocks[k] for k in pick])
        ps = np.concatenate([pnl_blocks[k] for k in pick])
        means[j] = rs.mean() if len(rs) else 0.0
        exps[j] = ps.mean() if len(ps) else 0.0
        totals[j] = ps.sum()
    q = b.get("ci_pct", 95)
    lo, hi = (100 - q) / 2, 100 - (100 - q) / 2
    out["mean_ret_ci"] = (float(np.percentile(means, lo)), float(np.percentile(means, hi)))
    out["expectancy_ci"] = (float(np.percentile(exps, lo)), float(np.percentile(exps, hi)))
    out["total_pnl_ci"] = (float(np.percentile(totals, lo)), float(np.percentile(totals, hi)))
    out["p_value"] = float((totals <= 0).mean())
    return out


def bh_fdr(pvals: list) -> list:
    """Процедура Бенджамини–Хохберга (контроль FDR). Возвращает q-значения."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(m)
    out[order] = q
    return list(out)


def monthly_table(trades_df: pd.DataFrame) -> pd.DataFrame:
    if len(trades_df) == 0:
        return pd.DataFrame(columns=["month", "trades", "net_pnl", "sum_return_pct",
                                     "win_rate_pct"])
    t = trades_df.copy()
    t["month"] = pd.to_datetime(t["entry_time"]).dt.to_period("M").astype(str)
    g = t.groupby("month").agg(
        trades=("net_pnl", "size"), net_pnl=("net_pnl", "sum"),
        sum_return_pct=("return_pct", "sum"),
        win_rate_pct=("net_pnl", lambda x: (x > 0).mean() * 100.0))
    return g.reset_index()


def quarter_table(trades_df: pd.DataFrame) -> pd.DataFrame:
    if len(trades_df) == 0:
        return pd.DataFrame(columns=["quarter", "trades", "net_pnl"])
    t = trades_df.copy()
    t["quarter"] = pd.to_datetime(t["entry_time"]).dt.to_period("Q").astype(str)
    g = t.groupby("quarter").agg(trades=("net_pnl", "size"), net_pnl=("net_pnl", "sum"))
    return g.reset_index()


SESSION_BUCKETS = [
    ("06:00-10:00", 6, 10), ("10:00-12:00", 10, 12), ("12:00-15:00", 12, 15),
    ("15:00-19:00", 15, 19), ("19:00-24:00", 19, 24),
]


def session_time_table(trades_df: pd.DataFrame) -> pd.DataFrame:
    if len(trades_df) == 0:
        return pd.DataFrame(columns=["bucket", "trades", "net_pnl", "avg_return_pct"])
    t = trades_df.copy()
    hour = pd.to_datetime(t["entry_time"]).dt.hour
    t["bucket"] = "unknown"
    for name, h1, h2 in SESSION_BUCKETS:
        t.loc[(hour >= h1) & (hour < h2), "bucket"] = name
    g = t.groupby("bucket").agg(trades=("net_pnl", "size"), net_pnl=("net_pnl", "sum"),
                                avg_return_pct=("return_pct", "mean"))
    return g.reset_index()


def top_trade_exclusion(trades_df: pd.DataFrame) -> dict:
    t = trades_df["net_pnl"].values.astype(float)
    order = np.sort(t)[::-1] if len(t) else np.array([])
    res = {}
    for k in (1, 5, 10):
        res[f"total_without_top_{k}"] = float(np.sum(order[k:])) if len(order) > k else \
            (float(order.sum()) if len(order) else 0.0)
    total = float(order.sum()) if len(order) else 0.0
    res["total_full"] = total
    res["top5_share_pct"] = (float(order[:5].sum() / total * 100.0)
                             if total > 0 and len(order) >= 5 else np.nan)
    return res
