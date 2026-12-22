# -*- coding: utf-8 -*-
"""Устойчивость (ТЗ 18), метрики кандидатов (ТЗ 19), рейтинги (ТЗ 21),
разбор топ-10 кандидатов с примерами сделок (ТЗ 25)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stage3.stats import bootstrap_ci_day, net_from_gross, sequential_trades, side_cost

PRIMARY_H = 30


def _mask_from_name(df: pd.DataFrame, name: str) -> np.ndarray:
    """Восстановить маску гипотезы по имени."""
    if name.startswith("PAIR_") or name.startswith("TRIPLE_") or name.startswith("QUAD_"):
        parts = name.split("_", 1)[1].split("+")
        mask = np.ones(len(df), dtype=bool)
        for p in parts:
            if p in df.columns:
                mask &= df[p].to_numpy() == 1
            else:
                return np.zeros(len(df), dtype=bool)
        return mask
    if name.startswith("COMBO_"):
        return np.zeros(len(df), dtype=bool)  # именованные: маски не сохранены, пропускаем в deep-dive
    if name.startswith("seq_"):
        return None  # последовательности восстанавливаются отдельно
    if name in df.columns:
        return df[name].to_numpy() == 1
    return np.zeros(len(df), dtype=bool)


def bootstrap_for(df: pd.DataFrame, mask: np.ndarray, cfg: dict, c_side: float) -> dict:
    valid = (df[f"label_valid_{PRIMARY_H}"].to_numpy() == 1) & (~df["embargo"].to_numpy(dtype=bool))
    isval = ((df["split"] == "IS") | (df["split"] == "VAL")).to_numpy()
    m = mask & valid & isval
    net = net_from_gross(df[f"fwd_ret_{PRIMARY_H}"].to_numpy(), c_side)
    return bootstrap_ci_day(net[m], df["date"].to_numpy()[m], cfg["hypotheses"]["bootstrap_iters"], cfg["seed"])


def monthly_table(df: pd.DataFrame, mask: np.ndarray, c_side: float) -> pd.DataFrame:
    valid = (df[f"label_valid_{PRIMARY_H}"].to_numpy() == 1) & (~df["embargo"].to_numpy(dtype=bool))
    m = mask & valid
    net = net_from_gross(df[f"fwd_ret_{PRIMARY_H}"].to_numpy(), c_side)
    sub = pd.DataFrame({"month": df["month"].to_numpy()[m], "net": net[m], "split": df["split"].to_numpy()[m]})
    if len(sub) == 0:
        return pd.DataFrame()
    g = sub.groupby("month")["net"].agg(["mean", "count"])
    g["mean"] *= 100
    return g.round(4)


def robustness_report(df: pd.DataFrame, mask: np.ndarray, name: str, cfg: dict) -> dict:
    """Разрезы ТЗ раздела 18 для одного кандидата."""
    c_side = side_cost(cfg)
    valid = (df[f"label_valid_{PRIMARY_H}"].to_numpy() == 1) & (~df["embargo"].to_numpy(dtype=bool))
    net = net_from_gross(df[f"fwd_ret_{PRIMARY_H}"].to_numpy(), c_side)
    m = mask & valid
    sub = df[m]
    r = {"hypothesis": name, "n": int(m.sum())}
    if len(sub) == 0:
        return r
    rn = net[m]
    # по времени суток
    by_h = pd.DataFrame({"h": sub["hour"].to_numpy(), "net": rn}).groupby("h")["net"].mean()
    r["best_hour"] = int(by_h.idxmax())
    r["best_hour_net_pct"] = float(by_h.max() * 100)
    r["worst_hour"] = int(by_h.idxmin())
    r["worst_hour_net_pct"] = float(by_h.min() * 100)
    # по дням недели
    by_wd = pd.DataFrame({"wd": sub["weekday"].to_numpy(), "net": rn}).groupby("wd")["net"].mean()
    r["weekday_pos_share"] = float((by_wd > 0).mean())
    # по режимам волатильности (терцили IS)
    atr_pct = sub["atr14_pct"].to_numpy()
    is_atr = df.loc[(df["split"] == "IS").to_numpy(), "atr14_pct"].to_numpy()
    q1, q2 = np.nanpercentile(is_atr, [33.3, 66.7])
    r["net_by_vol_tercile"] = [float(np.nanmean(rn[(atr_pct <= q1)])),
                               float(np.nanmean(rn[(atr_pct > q1) & (atr_pct <= q2)])),
                               float(np.nanmean(rn[(atr_pct > q2)]))]
    # по направлению предшествующего тренда
    for d in ("up", "flat", "down"):
        sel = sub["prior_dir"].to_numpy() == d
        r[f"net_prior_{d}"] = float(np.nanmean(rn[sel])) if sel.any() else np.nan
    # издержки x1.5, x2
    for mult in cfg["robustness"]["cost_multipliers"]:
        c_m = side_cost(cfg, mult)
        nm = net_from_gross(df[f"fwd_ret_{PRIMARY_H}"].to_numpy()[m], c_m)
        r[f"mean_net_costx{str(mult).replace('.', '_')}"] = float(np.nanmean(nm))
    # влияние лучших сделок
    order = np.argsort(rn)
    for k in cfg["robustness"]["drop_top_trades"]:
        r[f"mean_net_drop_top{k}"] = float(np.nanmean(rn[order[:-k]])) if len(rn) > k else np.nan
    k1 = max(1, int(len(rn) * cfg["robustness"]["drop_top_pct"]))
    r["mean_net_drop_top1pct"] = float(np.nanmean(rn[order[:-k1]]))
    # лучший день и лучший месяц
    day_df = pd.DataFrame({"d": sub["date"].to_numpy(), "net": rn})
    day_mean = day_df.groupby("d")["net"].mean()
    r["best_day"] = str(day_mean.idxmax())
    r["mean_net_wo_best_day"] = float(day_df[day_df["d"] != r["best_day"]]["net"].mean())
    mon = pd.DataFrame({"m": sub["month"].to_numpy(), "net": rn}).groupby("m")["net"].mean()
    r["best_month"] = str(mon.idxmax())
    r["month_pos_share"] = float((mon > 0).mean())
    r["month_spread_pct"] = float((mon.max() - mon.min()) * 100)
    # год
    yr = pd.DataFrame({"y": sub["month"].str.slice(0, 4).to_numpy(), "net": rn}).groupby("y")["net"].mean()
    r["net_by_year"] = {k: float(v) for k, v in yr.items()}
    r["year_pos_share"] = float((yr > 0).mean()) if len(yr) else np.nan
    # соседи параметров (для *_ge_X / *_lt_X / пороговых фич)
    r["neighbors"] = _neighbor_uplifts(df, name, cfg)
    return r


def _neighbor_uplifts(df: pd.DataFrame, name: str, cfg: dict) -> dict:
    """Соседние значения параметров: сравниваем одноимённые фичи с соседними порогами."""
    out = {}
    import re
    m = re.match(r"(.+)_ge_([\d_]+)$", name)
    if m:
        base, val = m.group(1), float(m.group(2).replace("_", "."))
        for v in (val * 0.8, val * 1.2):
            tag = str(round(v, 2)).replace(".", "_")
            cand = f"{base}_ge_{tag}"
            if cand in df.columns:
                out[cand] = float("nan")
    m2 = re.match(r"rsi(\d+)_(.+)$", name)
    if m2 and name in df.columns:
        for cand in (name.replace("_cross_up_30", "_cross_up_50"), name.replace("_cross_up_50", "_cross_up_30")):
            if cand in df.columns and cand != name:
                out[cand] = float("nan")
    return out


def sequential_report(df: pd.DataFrame, mask: np.ndarray, cfg: dict) -> dict:
    c_side = side_cost(cfg)
    tr = sequential_trades(df, mask & ((df["split"] != "XXX").to_numpy()), cfg, PRIMARY_H, c_side)
    if len(tr) == 0:
        return {"seq_n_trades": 0}
    return {
        "seq_n_trades": int(len(tr)),
        "seq_n_days": int(tr["dt_entry"].astype(str).str[:10].nunique()),
        "seq_mean_net": float(tr["net"].mean()),
        "seq_final_equity": float(tr["equity"].iloc[-1]),
        "seq_max_dd": float(tr["dd"].min()),
        "seq_median_bars_between": float(tr["i"].diff().median()) if len(tr) > 2 else np.nan,
    }


def example_trades(df: pd.DataFrame, mask: np.ndarray, name: str, n: int = 2,
                   c_side: float = 0.0007) -> pd.DataFrame:
    valid = (df[f"label_valid_{PRIMARY_H}"].to_numpy() == 1) & (~df["embargo"].to_numpy(dtype=bool))
    net = net_from_gross(df[f"fwd_ret_{PRIMARY_H}"].to_numpy(), c_side)
    m = mask & valid & np.isfinite(net)
    idx = np.where(m)[0]
    if len(idx) == 0:
        return pd.DataFrame()
    order = idx[np.argsort(net[idx])]
    sel = list(order[-n:]) + list(order[:n])  # лучшие и худшие
    ind_cols = [c for c in ("rsi_14", "rvol_20", "atr14_pct", "vwap_dist_atr", "close_pos",
                            "ret_6", "adx_14", "srvol_20", "bb_posb") if c in df.columns]
    rows = []
    for i in sel:
        row = df.iloc[i]
        kb = PRIMARY_H // 5
        exit_i = i + kb
        rows.append({
            "hypothesis": name,
            "kind": "best" if net[i] > 0 else "worst",
            "dt_signal": row["dt"], "dt_entry": df["dt"].iloc[i + 1],
            "entry_price": float(row["entry_price"]),
            "exit_price": float(df["close"].iloc[exit_i]) if exit_i < len(df) else np.nan,
            "net_ret_pct": float(net[i] * 100),
            "indicators": "; ".join(f"{c}={row[c]:.3g}" for c in ind_cols if pd.notna(row.get(c))),
        })
    return pd.DataFrame(rows)
