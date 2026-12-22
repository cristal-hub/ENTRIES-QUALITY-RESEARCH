# -*- coding: utf-8 -*-
"""Stage 4: статистические проверки (общие для сценариев/гипотез/кандидатов).

- двухдолевая z-статистика с блочным bootstrap-ДИ по торговым дням (кластеризация);
- MWU для непрерывных величин;
- BH-FDR внутри семейств;
- классификация выводов: описательный / статистически подтверждённый / потенциально
  торговый / неподтверждённый.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stage3.stats import benjamini_hochberg, mann_whitney_p  # noqa: E402


def prop_diff_ci(s1: np.ndarray, s2: np.ndarray, d1: np.ndarray, d2: np.ndarray,
                 iters: int, seed: int) -> dict:
    """Сравнение долей: точечная разность, z-тест и блочный bootstrap-ДИ (по дням).

    s1/s2 - значения бинарного признака группы 1/2; d1/d2 - даты сделок групп.
    """
    p1 = float(np.mean(s1)) if len(s1) else np.nan
    p2 = float(np.mean(s2)) if len(s2) else np.nan
    out = {"p1": p1, "p2": p2, "diff": p1 - p2, "n1": int(len(s1)), "n2": int(len(s2))}
    n1, n2 = len(s1), len(s2)
    if n1 < 10 or n2 < 10 or not np.isfinite(p1) or not np.isfinite(p2):
        out["z"] = np.nan
        return out
    pp = (s1.sum() + s2.sum()) / (n1 + n2)
    se = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    out["z"] = float((p1 - p2) / se) if se > 0 else np.nan
    days = np.array(sorted(set(d1) | set(d2)))
    dmap = {d: i for i, d in enumerate(days)}
    di1 = np.array([dmap[d] for d in d1])
    di2 = np.array([dmap[d] for d in d2])
    su1 = np.bincount(di1, weights=s1, minlength=len(days))
    ct1 = np.bincount(di1, minlength=len(days)).astype(float)
    su2 = np.bincount(di2, weights=s2, minlength=len(days))
    ct2 = np.bincount(di2, minlength=len(days)).astype(float)
    rng = np.random.default_rng(seed)
    n = len(days)
    diffs = np.empty(iters)
    for b in range(iters):
        pick = rng.integers(0, n, n)
        m1 = su1[pick].sum() / ct1[pick].sum() if ct1[pick].sum() > 0 else 0.0
        m2 = su2[pick].sum() / ct2[pick].sum() if ct2[pick].sum() > 0 else 0.0
        diffs[b] = m1 - m2
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    out["ci_lo"], out["ci_hi"] = float(lo), float(hi)
    out["ci_excludes_zero"] = bool(lo > 0 or hi < 0)
    return out


def mean_diff_ci(v1: np.ndarray, d1: np.ndarray, v2: np.ndarray, d2: np.ndarray,
                 iters: int, seed: int) -> dict:
    """Разность средних с блочным bootstrap-ДИ по дням (pooled, согласовано с точечной)."""
    out = {"m1": float(np.mean(v1)) if len(v1) else np.nan,
           "m2": float(np.mean(v2)) if len(v2) else np.nan,
           "n1": int(len(v1)), "n2": int(len(v2))}
    if out["n1"] == 0 or out["n2"] == 0:
        return out
    out["diff"] = out["m1"] - out["m2"]
    days = np.array(sorted(set(d1) | set(d2)))
    dmap = {d: i for i, d in enumerate(days)}
    di1 = np.array([dmap[d] for d in d1])
    di2 = np.array([dmap[d] for d in d2])
    s1 = np.bincount(di1, weights=v1, minlength=len(days))
    c1 = np.bincount(di1, minlength=len(days)).astype(float)
    s2 = np.bincount(di2, weights=v2, minlength=len(days))
    c2 = np.bincount(di2, minlength=len(days)).astype(float)
    rng = np.random.default_rng(seed)
    n = len(days)
    diffs = np.empty(iters)
    for b in range(iters):
        pick = rng.integers(0, n, n)
        m1 = s1[pick].sum() / c1[pick].sum() if c1[pick].sum() > 0 else 0.0
        m2 = s2[pick].sum() / c2[pick].sum() if c2[pick].sum() > 0 else 0.0
        diffs[b] = m1 - m2
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    out["ci_lo"], out["ci_hi"] = float(lo), float(hi)
    out["ci_excludes_zero"] = bool(lo > 0 or hi < 0)
    return out


def apply_fdr(df: pd.DataFrame, pcol: str, qcol: str) -> pd.DataFrame:
    p = df[pcol].to_numpy()
    df[qcol] = benjamini_hochberg(np.where(np.isfinite(p), p, 1.0))
    return df
