# -*- coding: utf-8 -*-
"""Статистика исследования (ТЗ, разделы 7, 12, 13).

- Чистая доходность учитывает комиссию 0.05% на сторону + проскальзывание на сторону
  (базово 0.02%; стресс-сценарии задаются отдельно).
- Сопоставимая контрольная выборка: строки с тем же временем дня (hour-бакет) и тем же
  терцилем волатильности ATR% (границы терцилей рассчитываются только на train).
- Статистическая неопределённость: кластерная (по торговым дням) t-статистика,
  поправка Бенджамини-Хохберга на множественные проверки, блочный bootstrap по дням.
- Статусы кандидатов: PROMISING / WEAK / UNSTABLE / NO_EDGE / INSUFFICIENT_DATA.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def side_cost(cfg: dict, slippage: float | None = None) -> float:
    c = cfg["costs"]
    s = c["slippage_base"] if slippage is None else slippage
    return float(c["commission_buy"] + s)  # на одну сторону


def net_from_gross(g: pd.Series | np.ndarray | float, c_side: float):
    """Грязная доходность exit/entry-1 -> чистая с учётом расходов на обе стороны."""
    return (1.0 + g) * (1.0 - c_side) / (1.0 + c_side) - 1.0


def gross_from_level(level: float) -> float:
    return level


def summarize(sig: pd.DataFrame, cfg: dict, c_side: float | None = None) -> dict:
    """Сводная статистика по строкам-сигналам (уже отфильтрованным по label_valid==1)."""
    if c_side is None:
        c_side = side_cost(cfg)
    out = {"n": int(len(sig))}
    if len(sig) == 0:
        out["n_days"] = 0
        return out
    out["n_days"] = int(sig["date"].nunique())
    out["n_months"] = int(sig["month"].nunique())
    h1 = int(cfg["primary_horizon"])
    out["mean_net"] = float(net_from_gross(sig[f"fwd_ret_{h1}"], c_side).mean()) if sig[f"fwd_ret_{h1}"].notna().any() else np.nan
    out["median_net"] = float(net_from_gross(sig[f"fwd_ret_{h1}"], c_side).median()) if sig[f"fwd_ret_{h1}"].notna().any() else np.nan
    g = sig[f"fwd_ret_{h1}"].dropna()
    if len(g) > 4:
        q = net_from_gross(g, c_side).quantile([0.25, 0.5, 0.75, 0.9]).to_dict()
        out["q25_net"], out["q75_net"], out["q90_net"] = q[0.25], q[0.75], q[0.9]
    out["win_rate"] = float((sig[f"fwd_ret_{h1}"] > 0).mean()) if sig[f"fwd_ret_{h1}"].notna().any() else np.nan
    out["mean_mfe"] = float(sig[f"mfe_{h1}"].mean())
    out["mean_mae"] = float(sig[f"mae_{h1}"].mean())
    out["p90_mfe"] = float(sig[f"mfe_{h1}"].quantile(0.9))
    out["p90_mae"] = float(sig[f"mae_{h1}"].quantile(0.9))
    out["mean_init_adverse_3"] = float(sig["init_adverse_3"].mean())
    out["p_init_adverse_gt_05"] = float((sig["init_adverse_3"] < -0.005).mean())
    tp1 = 0.005
    if f"tp_hit_{tp1}" in sig.columns:
        out["hit_05_rate"] = float(sig[f"tp_hit_{tp1}"].mean())
        hit_bars = sig.loc[sig[f"tp_hit_{tp1}"] == 1, f"ttp_{tp1}"]
        out["median_bars_to_05"] = float(hit_bars.median()) if len(hit_bars) else np.nan
    for tp, sl in cfg["reference_pairs"]:
        col = f"ref_outcome_tp{tp}_sl{sl}"
        if col in sig.columns:
            o = sig[col]
            p_win = float((o == 1).mean())
            net_tp = net_from_gross(tp, c_side)
            net_sl = net_from_gross(sl, c_side)
            tag = f"tp{abs(tp) * 100:.0f}_sl{abs(sl) * 100:.0f}"
            out[f"p_win_ref_{tag}"] = p_win
            out[f"exp_net_ref_{tag}"] = float(p_win * net_tp + (1 - p_win) * net_sl)
    h2 = int(cfg["secondary_horizon"])
    if f"fwd_ret_{h2}" in sig.columns and sig[f"fwd_ret_{h2}"].notna().any():
        out[f"mean_net_h{h2}"] = float(net_from_gross(sig[f"fwd_ret_{h2}"], c_side).mean())
        out[f"median_net_h{h2}"] = float(net_from_gross(sig[f"fwd_ret_{h2}"], c_side).median())
        out[f"win_rate_h{h2}"] = float((sig[f"fwd_ret_{h2}"] > 0).mean())
    # месячная устойчивость
    if "month" in sig.columns and len(sig):
        g = sig.groupby("month")[f"fwd_ret_{h1}"]
        mm = net_from_gross(g.mean(), c_side)
        cnt = g.size()
        pos = mm[mm > 0]
        out["months_with_signals"] = int((cnt > 0).sum())
        out["month_pos_share"] = float(len(pos) / len(mm)) if len(mm) else np.nan
        out["month_mean_spread"] = float(mm.max() - mm.min()) if len(mm) else np.nan
    # кластерная (по дням) t-статистика
    if sig[f"fwd_ret_{h1}"].notna().sum() > 4 and out["n_days"] >= 5:
        day_mean = net_from_gross(sig.groupby("date")[f"fwd_ret_{h1}"].mean(), c_side)
        se = float(day_mean.std(ddof=1) / math.sqrt(len(day_mean)))
        mean = float(day_mean.mean())
        t = mean / se if se > 0 else np.nan
        out["clustered_t"] = float(t) if np.isfinite(t) else np.nan
        out["clustered_se"] = se
        if np.isfinite(t):
            p = math.erfc(abs(t) / math.sqrt(2))  # двухсторонняя, нормальное приближение
            out["p_value"] = float(p)
    # начальное движение и время
    return out


def bucket_stats(panel: pd.DataFrame, c_side: float) -> pd.DataFrame:
    """Базовые метрики по бакетам (hour, tercil ATR%) — считаются один раз на train."""
    h1 = int(panel.attrs.get("primary_horizon", 10))
    g = panel.groupby(["tod_bucket", "vol_bucket"])
    st = g.agg(n=(f"fwd_ret_{h1}", "size"), mean_gross=(f"fwd_ret_{h1}", "mean"),
               win=(f"fwd_ret_{h1}", lambda s: (s > 0).mean()))
    st["mean_net"] = net_from_gross(st["mean_gross"], c_side)
    return st.reset_index()


def matched_control(panel: pd.DataFrame, mask: pd.Series, bstats: pd.DataFrame) -> dict:
    """Контрольная выборка: строки того же (tod_bucket, vol_bucket), не являющиеся сигналами."""
    sig = panel[mask]
    if len(sig) == 0:
        return {"n": 0}
    merged = sig.groupby(["tod_bucket", "vol_bucket"]).size().rename("sig_n").reset_index()
    merged = merged.merge(bstats, on=["tod_bucket", "vol_bucket"], how="left")
    merged = merged.dropna(subset=["mean_net"])
    if len(merged) == 0:
        return {"n": 0}
    w = merged["sig_n"] / merged["sig_n"].sum()
    return {
        "n_control_pool": int(merged["n"].sum()),
        "control_mean_net": float((merged["mean_net"] * w).sum()),
        "control_win_rate": float((merged["win"] * w).sum()),
    }


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(ranked, 0, 1)
    return q


def bootstrap_ci_day(sig: pd.DataFrame, cfg: dict, c_side: float, iters: int, seed: int) -> dict:
    """Блочный bootstrap: ресемплируем торговые дни целиком (учёт кластеризации)."""
    rng = np.random.default_rng(seed)
    h1 = int(cfg["primary_horizon"])
    r = net_from_gross(sig[f"fwd_ret_{h1}"].dropna(), c_side)
    if len(r) < 20:
        return {}
    days = sig.loc[r.index, "date"] if isinstance(r, pd.Series) else None
    df = pd.DataFrame({"r": r.values, "date": sig.loc[r.index, "date"].values})
    day_groups = {d: g["r"].to_numpy() for d, g in df.groupby("date")}
    keys = list(day_groups.keys())
    if len(keys) < 5:
        return {}
    means = []
    arrs = list(day_groups.values())
    for _ in range(iters):
        pick = rng.integers(0, len(arrs), len(arrs))
        sample = np.concatenate([arrs[i] for i in pick])
        means.append(sample.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"boot_ci_lo": float(lo), "boot_ci_hi": float(hi)}


def _fnum(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def assign_status(row: dict, cfg: dict, val_uplift: float | None = None) -> tuple:
    """Статус кандидата с объяснением (критерии зафиксированы в коде и README)."""
    th = cfg["status_thresholds"]
    ms = cfg["min_signals"]
    reasons = []
    n = int(row.get("n") or 0)
    n_days = int(row.get("n_days") or 0)
    months = int(row.get("months_with_signals") or 0)
    uplift = _fnum(row.get("uplift_ctrl"))
    q = _fnum(row.get("q_bh"))
    mps = _fnum(row.get("month_pos_share"))
    val = _fnum(val_uplift) if val_uplift is not None else np.nan
    if n < ms["n"] or n_days < ms["days"] or months < ms["months"]:
        reasons.append(f"мало независимых наблюдений (n={n}, дней={n_days}, "
                       f"месяцев={months} при минимумах n>={ms['n']}, "
                       f"дней>={ms['days']}, месяцев>={ms['months']})")
        return "INSUFFICIENT_DATA", reasons
    if not np.isfinite(uplift):
        reasons.append("не рассчитано преимущество относительно контроля")
        return "NO_EDGE", reasons
    if uplift >= th["promising_uplift"] and np.isfinite(q) and q < th["promising_q"]:
        if not np.isfinite(val) or val <= 0:
            reasons.append(f"преимущество на валидации отсутствует/не рассчитано ({val})")
            return "UNSTABLE", reasons
        if np.isfinite(mps) and mps < th["month_pos_share"]:
            reasons.append(f"устойчивость по месяцам низкая ({mps:.2f} < {th['month_pos_share']})")
            return "UNSTABLE", reasons
        reasons.append(f"uplift к контролю {uplift:.4f} >= {th['promising_uplift']}, "
                       f"q_BH={q:.3f} < {th['promising_q']}, валидация подтверждает, месяцы устойчивы")
        return "PROMISING", reasons
    if uplift >= th["weak_uplift"] and np.isfinite(q) and q < th["weak_q"]:
        if np.isfinite(val) and val < 0:
            reasons.append(f"слабое преимущество не подтверждено валидацией ({val})")
            return "UNSTABLE", reasons
        reasons.append(f"умеренный uplift {uplift:.4f} при q_BH={q:.3f}; "
                       f"эффект ниже порога PROMISING ({th['promising_uplift']})")
        return "WEAK", reasons
    if uplift >= th["weak_uplift"] and (not np.isfinite(q) or q >= th["unstable_q"]):
        reasons.append(f"uplift {uplift:.4f} не выдерживает поправку на множественные проверки (q_BH={q:.3f})")
        return "UNSTABLE", reasons
    reasons.append(f"преимущество к контролю отсутствует или пренебрежимо (uplift={uplift:.4f}, q_BH={q if np.isfinite(q) else '-'})")
    return "NO_EDGE", reasons
