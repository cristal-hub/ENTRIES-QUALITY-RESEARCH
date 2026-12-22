# -*- coding: utf-8 -*-
"""Stage 4: импульсы, откаты, длительность, исходы продолжения (ТЗ разд. 12-14, 17).

Импульс = свинг с |net| >= 1.5*ATR14 старта (конфиг). Откат = следующий противоположный
свинг. Попытка продолжения = свинг после отката. Исходы - ретроспективное описание
(ТЗ разд. 18): continuation / failed_attempt / full_reversal / no_attempt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stage4.base import swings_zigzag  # noqa: E402


def impulse_mask(sw: pd.DataFrame, cfg: dict) -> np.ndarray:
    return (sw["net_atr"] >= cfg["impulse"]["min_size_atr"]) & (~sw["open"].to_numpy(dtype=bool))


def size_groups(sw: pd.DataFrame, imp: pd.DataFrame, splits: dict) -> tuple[pd.DataFrame, dict]:
    """Группы размера (weak/medium/strong/extreme) - квартили net_atr на IS своего (tf,dir).

    Границы фиксируются по IS и применяются ко всем периодам (ТЗ разд. 12).
    """
    bounds = {}
    is_dates = set(splits.loc[splits["split"] == "IS", "date"])
    m_is = imp["date"].isin(is_dates).to_numpy()
    for (tf, dr), grp in imp.groupby(["tf", "dir"]):
        x = grp["net_atr"].to_numpy(float)
        xs = x[m_is[grp.index.to_numpy()]] if m_is is not None else x
        xs = xs[np.isfinite(xs)]
        if len(xs) >= 20:
            b = np.percentile(xs, [25, 50, 75])
        else:
            b = np.percentile(x[np.isfinite(x)], [25, 50, 75])
        bounds[(tf, dr)] = b
    def grp_of(row):
        b = bounds.get((row["tf"], row["dir"]))
        if b is None:
            return "n/a"
        v = row["net_atr"]
        if not np.isfinite(v):
            return "n/a"
        return "weak" if v <= b[0] else "medium" if v <= b[1] else "strong" if v <= b[2] else "extreme"
    sw = sw.copy()
    sw["size_group"] = sw.apply(grp_of, axis=1)
    return sw, {f"{k[0]}_dir{k[1]}": list(map(float, v)) for k, v in bounds.items()}


def duration_group(n_bars: int, groups: list) -> str:
    for lo, hi in groups:
        if lo <= n_bars <= hi:
            return f"{lo}-{hi}" if hi < 9999 else f">{lo - 1}"
    return "n/a"


def build_triples(sw: pd.DataFrame, cfg: dict, splits: dict) -> pd.DataFrame:
    """Тройки импульс -> откат -> попытка на одном tf (внутри дней, по порядку свингов)."""
    sw = sw.sort_values(["date", "i_start"]).reset_index(drop=True)
    split_map = dict(zip(splits["date"], splits["split"]))
    W = None  # задаётся вызывающим кодом через cfg
    rows = []
    n = len(sw)
    for k in range(n - 1):
        imp = sw.iloc[k]
        if imp["dir"] == 0 or not imp.get("_is_impulse", False):
            continue
        pb = sw.iloc[k + 1] if k + 1 < n else None
        at = sw.iloc[k + 2] if k + 2 < n else None
        if pb is None or pb["dir"] != -imp["dir"] or pb["open"]:
            continue  # откат не завершился в пределах наблюдения
        same_day = pb["date"] == imp["date"]
        if not same_day:
            continue
        r = {
            "tf": imp["tf"], "date": imp["date"], "dir": imp["dir"],
            "split": split_map.get(imp["date"], ""),
            "imp_i_start": imp["i_start"], "imp_i_end": imp["i_end"],
            "imp_p_start": imp["p_start"], "imp_p_end": imp["p_end"],
            "imp_n_bars": imp["n_bars"], "imp_net_atr": imp["net_atr"],
            "imp_net_pct": imp["net_pct"], "imp_conf_lag": imp["conf_lag"],
            "imp_rvol": imp["rvol_window"], "imp_body": imp["body_to_range"],
            "imp_atr_chg": imp["atr_end_over_start"], "imp_size_group": imp["size_group"],
            "imp_i5_start": imp["i5_start"], "imp_i5_end": imp["i5_end"],
            "imp_i5_conf": imp["i5_conf"], "imp_open": bool(imp["open"]),
            "pb_i5_conf": pb["i5_conf"], "pb_i5_end": pb["i5_end"],
            "pb_i_end": pb["i_end"], "pb_p_end": pb["p_end"], "pb_n_bars": pb["n_bars"],
            "pb_conf_lag": pb["conf_lag"], "pb_rvol": pb["rvol_window"],
            "pb_vol_ratio": (pb["sum_volume"] / imp["sum_volume"])
            if imp["sum_volume"] > 0 else np.nan,
        }
        if imp["dir"] == 1:
            denom = imp["p_end"] - imp["p_start"]
            depth = (imp["p_end"] - pb["p_end"]) / denom if denom > 0 else np.nan
        else:
            denom = imp["p_start"] - imp["p_end"]
            depth = (pb["p_end"] - imp["p_end"]) / denom if denom > 0 else np.nan
        r["pb_depth"] = depth
        r["pb_depth_cat"] = depth_cat(depth, cfg)
        r["pb_max_atr_ratio"] = np.nan  # заполняется в enrich
        # исход (ретроспективно; полный разворот проверяется первым)
        if np.isfinite(depth) and depth > 1.0:
            r["outcome"] = "full_reversal"
        elif at is None or at["open"] or at["dir"] != imp["dir"] or at["date"] != imp["date"]:
            r["outcome"] = "no_attempt"
        else:
            beyond = (at["p_end"] > imp["p_end"]) if imp["dir"] == 1 else (at["p_end"] < imp["p_end"])
            r["outcome"] = "continuation" if beyond else "failed_attempt"
            r["attempt_n_bars"] = at["n_bars"]
            r["attempt_time_bars"] = at["i_end"] - imp["i_end"]
            r["attempt_rvol"] = at["rvol_window"]
        rows.append(r)
    return pd.DataFrame(rows)


def depth_cat(depth: float, cfg: dict) -> str:
    names = cfg["pullback"]["category_names"]
    edges = cfg["pullback"]["depth_categories_pct"]
    if not np.isfinite(depth):
        return "n/a"
    for i, e in enumerate(edges):
        if depth * 100 < e:
            return names[i]
    return names[-1]


def enrich_forward(tr: pd.DataFrame, tf: pd.DataFrame, W: int) -> pd.DataFrame:
    """Описательные метрики окна W баров после конца импульса (ретроспективно)."""
    h = tf["high"].to_numpy(float); l = tf["low"].to_numpy(float)
    c = tf["close"].to_numpy(float)
    rows = []
    for r in tr.itertuples():
        i0 = r.imp_i_end + 1
        i1 = min(i0 + W, len(tf) - 1)
        if i0 >= len(tf):
            rows.append((np.nan, np.nan, np.nan, np.nan))
            continue
        hh = np.max(h[i0:i1 + 1]); ll = np.min(l[i0:i1 + 1])
        if r.dir == 1:
            extra = np.max(c[i0:i1 + 1]) - r.imp_p_end
            mfe = hh / r.imp_p_end - 1.0
            mae = ll / r.imp_p_end - 1.0
        else:
            extra = r.imp_p_end - np.min(c[i0:i1 + 1])
            mfe = r.imp_p_end / hh - 1.0
            mae = r.imp_p_end / ll - 1.0
        rows.append((extra / r.imp_p_end if r.imp_p_end else np.nan, mfe, mae, float(i1 - i0 + 1)))
    tr = tr.copy()
    if len(tr):
        tr["fwd_extra_move_pct"], tr["fwd_mfe_pct"], tr["fwd_mae_pct"], tr["fwd_window_bars"] = \
            (np.array(rows, dtype=float)[:, i] for i in range(4))
    return tr


def max_atr_during_pullback(tr: pd.DataFrame, tf: pd.DataFrame) -> pd.Series:
    atr = tf["atr14"].to_numpy(float)
    out = []
    for r in tr.itertuples():
        seg = atr[r.imp_i_end: r.pb_i_end + 1]
        base = atr[r.imp_i_end]
        out.append(float(np.nanmax(seg) / base) if len(seg) and np.isfinite(base) and base > 0
                   else np.nan)
    return pd.Series(out, index=tr.index) if len(tr) else pd.Series(dtype=float)
