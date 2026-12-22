# -*- coding: utf-8 -*-
"""Статистический движок Stage 3 (ТЗ разделы 12, 14, 17, 19, 20).

- чистая доходность: комиссия 0.05% + проскальзывание 0.02% на сторону (мультипликативно);
- контрольная группа: сопоставление по (время дня, день недели, терциль ATR%,
  направление предшествующего движения), события исключаются из собственной группы;
- тесты: Манна-Уитни по сделкам, кластерная (по дням) t-статистика;
- поправка Бенджамини-Хохберга (внутри семейства и глобально);
- блочный bootstrap по торговым дням;
- категории A-E по правилам из config_stage3.json.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps


def side_cost(cfg: dict, mult: float = 1.0) -> float:
    return float(cfg["costs"]["commission_buy"] + cfg["costs"]["slippage_side"] * mult)


def net_from_gross(g, c_side: float):
    g = np.asarray(g, dtype=float)
    return (1.0 + g) * (1.0 - c_side) / (1.0 + c_side) - 1.0


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    ok = np.isfinite(p)
    q = np.full(n, np.nan)
    if ok.sum() == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    qq = np.empty(len(pv))
    qq[order] = np.clip(ranked, 0, 1)
    q[ok] = qq
    return q


def mann_whitney_p(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 10 or len(b) < 10:
        return np.nan
    try:
        return float(sps.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except ValueError:
        return np.nan


def clustered_t(sig: pd.DataFrame, col: str) -> float:
    """t-статистика среднего, кластеризованная по торговым дням."""
    r = sig[col].dropna()
    if len(r) < 20 or sig["date"].nunique() < 5:
        return np.nan
    day_mean = r.groupby(sig["date"]).mean()
    se = float(day_mean.std(ddof=1) / math.sqrt(len(day_mean))) if len(day_mean) > 1 else np.nan
    mean = float(day_mean.mean())
    if not se or se <= 0 or not np.isfinite(se):
        return np.nan
    t = mean / se
    return float(t) if np.isfinite(t) else np.nan


class ControlEngine:
    """Сопоставимая контрольная выборка по бакетам (ТЗ раздел 12)."""

    def __init__(self, df: pd.DataFrame, cfg: dict):
        self.keys = cfg["control"]["match_keys"]
        self.mult = cfg["control"]["sample_mult"]
        self.max_sample = cfg["control"]["max_sample"]
        self.seed = cfg["control"]["seed"]
        keys_df = df[self.keys].copy()
        self.bucket = keys_df.astype(str).agg("|".join, axis=1).to_numpy()
        self.idx_by_bucket = {}
        for b in np.unique(self.bucket):
            self.idx_by_bucket[b] = np.where(self.bucket == b)[0]

    def sample(self, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        sig_idx = np.where(mask)[0]
        if len(sig_idx) == 0:
            return np.array([], dtype=int)
        sig_by_bucket = {}
        for b in np.unique(self.bucket[sig_idx]):
            sig_by_bucket[b] = np.count_nonzero(self.bucket[sig_idx] == b)
        n_sig = len(sig_idx)
        budget = min(self.mult * n_sig, self.max_sample)
        ctrl_parts = []
        for b, ns in sig_by_bucket.items():
            pool = self.idx_by_bucket.get(b)
            if pool is None:
                continue
            pool = pool[~mask[pool]]  # события исключены из собственной контрольной группы
            if len(pool) == 0:
                continue
            k = min(len(pool), max(1, int(round(budget * ns / n_sig))))
            take = rng.choice(pool, size=k, replace=False)
            ctrl_parts.append(take)
        if not ctrl_parts:
            return np.array([], dtype=int)
        return np.concatenate(ctrl_parts)


def signal_stats(net: np.ndarray, df: pd.DataFrame, mask_idx: np.ndarray, c_side: float,
                 horizon: int) -> dict:
    """Метрики кандидата (ТЗ раздел 19) по массиву позиций."""
    out = {"n": len(mask_idx)}
    if len(mask_idx) == 0:
        return out
    sub = df.iloc[mask_idx]
    out["n_days"] = int(sub["date"].nunique())
    out["n_months"] = int(sub["month"].nunique())
    r = net[mask_idx] if net is not None and len(net) > max(mask_idx, default=-1) else None
    if r is None or len(r) == 0 or not np.isfinite(r).any():
        return out
    rr = r[np.isfinite(r)]
    out["mean_gross"] = float(np.nanmean(df[f"fwd_ret_{horizon}"].to_numpy()[mask_idx]))
    out["mean_net"] = float(np.mean(rr))
    out["median_net"] = float(np.median(rr))
    out["win_rate"] = float(np.mean(rr > 0))
    out["p_negative"] = float(np.mean(rr < 0))
    wins = rr[rr > 0]
    losses = rr[rr <= 0]
    out["mean_profit"] = float(np.mean(wins)) if len(wins) else 0.0
    out["mean_loss"] = float(np.mean(losses)) if len(losses) else 0.0
    gross_win = float(wins.sum())
    gross_loss = float(-losses.sum())
    out["profit_factor"] = gross_win / gross_loss if gross_loss > 0 else np.inf
    out["expectancy_net"] = out["mean_net"]
    mfe = df[f"mfe_{horizon if horizon in (30, 60, 120) else 60}"].to_numpy()[mask_idx]
    mae = df[f"mae_{horizon if horizon in (30, 60, 120) else 60}"].to_numpy()[mask_idx]
    out["mean_mfe"] = float(np.nanmean(mfe))
    out["mean_mae"] = float(np.nanmean(mae))
    return out


def evaluate_condition(df: pd.DataFrame, mask: np.ndarray, cfg: dict, ctrl: ControlEngine,
                       horizon: int, c_side: float, seed: int) -> dict:
    """Полная оценка условия: IS/VAL/OOS + контроль + тесты.

    mask — булев массив по строкам df. Embargo-дни исключаются из оценок.
    Возвращает словарь с блоками train (IS), val, oos, isval (объединённо).
    """
    H = horizon
    valid = df[f"label_valid_{H}"].to_numpy() == 1
    not_emb = ~df["embargo"].to_numpy(dtype=bool)
    base = mask & valid & not_emb
    net = net_from_gross(df[f"fwd_ret_{H}"].to_numpy(), c_side)
    split = df["split"].to_numpy()
    date = df["date"].to_numpy()
    out = {}
    ref = df["ref_outcome_tp0.005_sl0.005"].to_numpy()
    mfe60 = df["mfe_60"].to_numpy()
    mae60 = df["mae_60"].to_numpy()

    for tag, sel in (("is", split == "IS"), ("val", split == "VAL"), ("oos", split == "OOS"),
                     ("isval", (split == "IS") | (split == "VAL"))):
        m = base & sel
        idx = np.where(m)[0]
        st = signal_stats(net, df, idx, c_side, H)
        rng = np.random.default_rng(seed)
        ctrl_idx = ctrl.sample(m, rng)
        if len(ctrl_idx) > 0 and len(idx) > 0:
            ctrl_net = net[ctrl_idx]
            fin = np.isfinite(ctrl_net)
            st["ctrl_n"] = int(fin.sum())
            st["ctrl_mean_net"] = float(np.nanmean(ctrl_net)) if fin.any() else np.nan
            st["ctrl_median_net"] = float(np.nanmedian(ctrl_net)) if fin.any() else np.nan
            st["ctrl_win_rate"] = float(np.nanmean(ctrl_net > 0)) if fin.any() else np.nan
            st["ctrl_p_negative"] = float(np.nanmean(ctrl_net < 0)) if fin.any() else np.nan
            st["ctrl_mean_mfe"] = float(np.nanmean(mfe60[ctrl_idx])) if fin.any() else np.nan
            st["ctrl_mean_mae"] = float(np.nanmean(mae60[ctrl_idx])) if fin.any() else np.nan
            st["ctrl_tp_first_rate"] = float(np.mean(ref[ctrl_idx] == 1)) if fin.any() else np.nan
            st["uplift_ctrl"] = st["mean_net"] - st["ctrl_mean_net"]
            st["p_mwu"] = mann_whitney_p(net[idx], ctrl_net)
        else:
            st["ctrl_n"] = 0
            st["uplift_ctrl"] = np.nan
            st["p_mwu"] = np.nan
        if len(idx) > 0:
            st["tp_first_rate"] = float(np.mean(ref[idx] == 1))
            st["sl_first_rate"] = float(np.mean(ref[idx] == -1))
            if H == 30:
                tmp = pd.DataFrame({"r": pd.Series(net[idx]), "date": df["date"].to_numpy()[idx]})
                st["clustered_t"] = clustered_t(tmp, "r")
        out[tag] = st
    out["n_total"] = int((mask & valid).sum())
    return out


def _int(x) -> int:
    try:
        v = float(x)
        return int(v) if np.isfinite(v) else 0
    except (TypeError, ValueError):
        return 0


def assign_category(res: dict, cfg: dict, q_global: float | None) -> tuple[str, str]:
    """Категории A-E по правилам из конфига (ТЗ раздел 20)."""
    th = cfg["hypotheses"]["status_thresholds"]
    ms = cfg["hypotheses"]["min_signals"]
    is_ = res.get("is", {})
    val = res.get("val", {})
    oos = res.get("oos", {})
    n = _int(is_.get("n", 0)) + _int(val.get("n", 0))
    days = _int(is_.get("n_days", 0)) + _int(val.get("n_days", 0))
    months = _int(is_.get("n_months", 0)) + _int(val.get("n_months", 0))
    if n < ms["n"] or days < ms["days"] or months < ms["months"]:
        return "E", f"мало наблюдений (n={n}, дней={days}, месяцев={months})"
    uplift_iv = res.get("isval", {}).get("uplift_ctrl", np.nan)
    mean_net_iv = res.get("isval", {}).get("mean_net", np.nan)
    uplift_is = is_.get("uplift_ctrl", np.nan)
    uplift_val = val.get("uplift_ctrl", np.nan)
    if np.isfinite(uplift_iv) and uplift_iv >= th["uplift_promising"] and q_global is not None \
            and np.isfinite(q_global) and q_global < th["q_promising"]:
        if np.isfinite(uplift_val) and uplift_val > 0 and np.isfinite(oos.get("mean_net", np.nan)) \
                and oos["mean_net"] > 0:
            return "A", "преимущество подтверждено на IS/VAL/OOS, q_global < 0.1 (с оговоркой о не-независимом OOS)"
        return "B", "преимущество на IS+VAL с q_global < 0.1, но Validation или OOS не подтверждают"
    if np.isfinite(uplift_iv) and uplift_iv > 0 and np.isfinite(mean_net_iv) and mean_net_iv <= 0:
        return "C", "лучше контроля, но чистая доходность после издержек <= 0"
    if np.isfinite(uplift_is) and uplift_is >= th["uplift_weak"] and (q_global is None or not np.isfinite(q_global) or q_global >= th["q_weak"]):
        return "D", "uplift не выдерживает поправку на множественные проверки"
    return "D", "преимущество над контролем отсутствует"


def bootstrap_ci_day(net: np.ndarray, dates: np.ndarray, iters: int, seed: int) -> dict:
    """Блочный bootstrap по торговым дням."""
    r = net[np.isfinite(net)]
    d = dates[np.isfinite(net)]
    if len(r) < 20:
        return {}
    df = pd.DataFrame({"r": r, "date": d})
    groups = [g["r"].to_numpy() for _, g in df.groupby("date")]
    if len(groups) < 5:
        return {}
    rng = np.random.default_rng(seed)
    means = []
    arrs = groups
    for _ in range(iters):
        pick = rng.integers(0, len(arrs), len(arrs))
        sample = np.concatenate([arrs[i] for i in pick])
        means.append(sample.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"boot_ci_lo": float(lo), "boot_ci_hi": float(hi)}


def sequential_trades(df: pd.DataFrame, mask: np.ndarray, cfg: dict, horizon: int,
                      c_side: float) -> pd.DataFrame:
    """Последовательная торговля: одна позиция одновременно, выход по горизонту (внутрь дня).

    Возвращает список сделок (независимая статистика событий отличается от этой серии).
    """
    valid = df[f"label_valid_{horizon}"].to_numpy() == 1
    idx = np.where(mask & valid)[0]
    if len(idx) == 0:
        return pd.DataFrame()
    entry = df["entry_price"].to_numpy()
    # выход по close[i + kb] в тот же день: используем fwd_ret (уже с внутридневной валидностью)
    net = net_from_gross(df[f"fwd_ret_{horizon}"].to_numpy(), c_side)
    dt = df["dt"].to_numpy()
    rows = []
    busy_until = -1
    for i in idx:
        kb = horizon // 5
        if i <= busy_until:
            continue
        if i + kb >= len(df) or not np.isfinite(net[i]):
            continue
        rows.append({"i": int(i), "dt_signal": dt[i], "dt_entry": dt[i + 1],
                     "dt_exit": dt[i + kb], "net": float(net[i])})
        busy_until = i + kb
    tr = pd.DataFrame(rows)
    if len(tr):
        tr["equity"] = (1.0 + tr["net"]).cumprod()
        peak = tr["equity"].cummax()
        tr["dd"] = tr["equity"] / peak - 1.0
    return tr
