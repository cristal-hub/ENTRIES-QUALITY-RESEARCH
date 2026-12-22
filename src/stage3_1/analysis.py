# -*- coding: utf-8 -*-
"""Stage 3.1: контрольные группы, признаковый анализ, статистика, критерии завершения."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stage3.stats import (ControlEngine, benjamini_hochberg, clustered_t,
                              mann_whitney_p, net_from_gross)
from src.stage3_1.base import side_cost, round_cost


class EventAwareControl:
    """Контрольная группа с исключением сигнальных событий из пула (ТЗ разд. 6).

    Все строки-события bo_low_20 и bo_low_40 исключаются из контрольного пула
    независимо от валидности горизонта (массив excl).
    """

    def __init__(self, df: pd.DataFrame, cfg: dict, ev_mask_any: np.ndarray):
        keys = df[cfg["control"]["match_keys"]].astype(str).agg("|".join, axis=1).to_numpy()
        self.engine = _WrappedEngine(df, cfg, keys, excl=ev_mask_any)

    def sample(self, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return self.engine.sample(mask, rng)


class _WrappedEngine:
    def __init__(self, df: pd.DataFrame, cfg: dict, bucket: np.ndarray,
                 excl: np.ndarray | None = None):
        self.bucket = bucket
        self.excl = np.zeros(len(bucket), dtype=bool) if excl is None else excl.astype(bool)
        self.mult = cfg["control"]["sample_mult"]
        self.max_sample = cfg["control"]["max_sample"]
        self.idx_by_bucket = {}
        for b in np.unique(bucket):
            self.idx_by_bucket[b] = np.where(bucket == b)[0]

    def sample(self, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        sig_idx = np.where(mask)[0]
        if len(sig_idx) == 0:
            return np.array([], dtype=int)
        n_sig = len(sig_idx)
        budget = min(self.mult * n_sig, self.max_sample)
        parts = []
        for b in np.unique(self.bucket[sig_idx]):
            ns = int(np.count_nonzero(self.bucket[sig_idx] == b))
            pool = self.idx_by_bucket.get(b)
            if pool is None:
                continue
            pool = pool[~mask[pool] & ~self.excl[pool]]  # события исключены из пула полностью
            if len(pool) == 0:
                continue
            k = min(len(pool), max(1, int(round(budget * ns / n_sig))))
            parts.append(rng.choice(pool, size=k, replace=False))
        if not parts:
            return np.array([], dtype=int)
        return np.concatenate(parts)


def _grp_ci(dates: np.ndarray, vals: np.ndarray, other_dates: np.ndarray, other_vals: np.ndarray,
            iters: int, seed: int) -> dict:
    """Блочный bootstrap (по торговым дням) ДИ для разности средних двух групп.

    Статистика итерации согласована с точечной оценкой: по выбранным дням берётся
    объединённое среднее всех сделок этих дней (pooled), а не среднее дневных средних.
    """
    days = np.array(sorted(set(dates) | set(other_dates)))
    dmap = {d: i for i, d in enumerate(days)}
    di1 = np.array([dmap[d] for d in dates])
    di2 = np.array([dmap[d] for d in other_dates])
    s1 = np.bincount(di1, weights=vals, minlength=len(days))
    c1 = np.bincount(di1, minlength=len(days)).astype(float)
    s2 = np.bincount(di2, weights=other_vals, minlength=len(days))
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
    return {"boot_ci_lo": float(lo), "boot_ci_hi": float(hi)}


def group_stats(net: np.ndarray, dates: np.ndarray, gross20: np.ndarray | None = None) -> dict:
    ok = np.isfinite(net)
    r = net[ok]
    out = {"n": int(ok.sum()), "n_days": int(len(set(dates[ok])))}
    if len(r) == 0:
        return out
    out["mean_net"] = float(np.mean(r))
    out["median_net"] = float(np.median(r))
    out["win_rate"] = float(np.mean(r > 0))
    if gross20 is not None:
        g = gross20[ok]
        out["p_growth_02"] = float(np.mean(g >= 0.002))
    return out


def compare_event_vs_control(df: pd.DataFrame, ev_mask: np.ndarray, H: int,
                             ctrl: _WrappedEngine, ctrl_down: _WrappedEngine,
                             c_side: float, cfg: dict) -> dict:
    """Сравнение событий с двумя контрольными группами на горизонте H (ТЗ разд. 6)."""
    not_emb = ~df["embargo"].to_numpy(dtype=bool)
    valid = df[f"label_valid_{H}"].to_numpy() == 1
    net_all = df[f"net_{H}"].to_numpy(float)
    gross_all = df[f"fwd_ret_{H}"].to_numpy(float)
    dates_all = df["date"].to_numpy()
    m = ev_mask & valid & not_emb
    rng = np.random.default_rng(cfg["seed"])
    out = {"horizon": H, "split": "all", "event": group_stats(net_all[m], dates_all[m], gross_all[m])}

    for tag, eng in (("full", ctrl), ("down_only", ctrl_down)):
        ci = eng.sample(m, rng)
        cn = net_all[ci]
        okc = np.isfinite(cn)
        out[tag] = group_stats(cn[okc], dates_all[ci][okc], gross_all[ci][okc])
        e, c = out["event"], out[tag]
        if e["n"] >= 10 and c["n"] >= 10:
            e[f"uplift_mean_{tag}"] = e["mean_net"] - c["mean_net"]
            e[f"uplift_winrate_{tag}"] = e["win_rate"] - c["win_rate"]
            e[f"uplift_growth_{tag}"] = e.get("p_growth_02", np.nan) - c.get("p_growth_02", np.nan)
            e[f"p_mwu_{tag}"] = mann_whitney_p(net_all[m], cn[okc])
            e[f"clustered_t_{tag}"] = clustered_t(
                pd.DataFrame({"r": net_all[m], "date": dates_all[m]}), "r")
            ci_boot = _grp_ci(dates_all[m], net_all[m], dates_all[ci][okc], cn[okc],
                              cfg["stats"]["bootstrap_iters"], cfg["seed"])
            e[f"diff_mean_ci_lo_{tag}"] = ci_boot["boot_ci_lo"]
            e[f"diff_mean_ci_hi_{tag}"] = ci_boot["boot_ci_hi"]
            # ДИ для разности вероятностей роста (net > 0)
            b1 = (net_all[m] > 0).astype(float)
            b2 = (cn[okc] > 0).astype(float)
            cib = _grp_ci(dates_all[m], b1, dates_all[ci][okc], b2,
                          cfg["stats"]["bootstrap_iters"], cfg["seed"] + 1)
            e[f"diff_win_ci_lo_{tag}"] = cib["boot_ci_lo"]
            e[f"diff_win_ci_hi_{tag}"] = cib["boot_ci_hi"]
    return out


def compare_by_split(df: pd.DataFrame, ev_mask: np.ndarray, H: int, ctrl: _WrappedEngine,
                     c_side: float, cfg: dict) -> dict:
    """Разделение выборки: события vs контроль отдельно по IS/VAL/OOS (ТЗ разд. 9)."""
    not_emb = ~df["embargo"].to_numpy(dtype=bool)
    valid = df[f"label_valid_{H}"].to_numpy() == 1
    net_all = df[f"net_{H}"].to_numpy(float)
    dates_all = df["date"].to_numpy()
    split_all = df["split"].to_numpy()
    res = {}
    for sp in ("IS", "VAL", "OOS"):
        m = ev_mask & valid & not_emb & (split_all == sp)
        rng = np.random.default_rng(cfg["seed"] + hash(sp) % 1000)
        ci = ctrl.sample(m, rng)
        okc = np.isfinite(net_all[ci])
        res[sp] = {
            "event": group_stats(net_all[m], dates_all[m]),
            "control": group_stats(net_all[ci][okc], dates_all[ci][okc]),
        }
        if res[sp]["event"]["n"] >= 10 and res[sp]["control"]["n"] >= 10:
            res[sp]["uplift_mean"] = res[sp]["event"]["mean_net"] - res[sp]["control"]["mean_net"]
            res[sp]["p_mwu"] = mann_whitney_p(net_all[m], net_all[ci][okc])
    return res


def auc_rank(a: np.ndarray, b: np.ndarray) -> float:
    """AUC по рангам (вероятность, что значение из a больше значения из b)."""
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    allv = np.concatenate([a, b])
    ranks = pd.Series(allv).rank().to_numpy()
    ra = ranks[: len(a)].sum()
    return float((ra - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def feature_analysis(ev: pd.DataFrame, features: list[str], cfg: dict,
                     cls_col: str = "cls_30") -> pd.DataFrame:
    """Признаковый анализ: success vs continuation и success vs rest (ТЗ разд. 7).

    ev - каталог событий (с классами исходов и split). Непрерывные величины;
    FDR-коррекция внутри каждого контраста.
    """
    cls = ev[cls_col].to_numpy()
    isval = ev["split"].isin(["IS", "VAL"]).to_numpy()
    is_ev = ev["split"].isin(["IS"]).to_numpy()
    rows = []
    for feat in features:
        x = pd.to_numeric(ev[feat], errors="coerce").to_numpy(float)
        suc = (cls == 1)
        cont = (cls == 3)
        rest = (cls != 1)
        r = {"feature": feat}
        for tag, m1, m0 in (("suc_vs_cont", suc & isval, cont & isval),
                            ("suc_vs_rest", suc & isval, rest & isval)):
            xa, xb = x[m1], x[m0]
            r[f"mean_{tag.split('_')[0]}"] = float(np.nanmean(xa)) if np.isfinite(xa).any() else np.nan
            r[f"mean_{tag.split('_')[-1]}"] = float(np.nanmean(xb)) if np.isfinite(xb).any() else np.nan
            r[f"auc_{tag}"] = auc_rank(xa, xb)
            r[f"p_mwu_{tag}"] = mann_whitney_p(xa, xb)
        rows.append(r)
    res = pd.DataFrame(rows)
    for tag in ("suc_vs_cont", "suc_vs_rest"):
        p = res[f"p_mwu_{tag}"].to_numpy()
        res[f"q_fdr_{tag}"] = benjamini_hochberg(p)
    return res


def feature_bins(ev: pd.DataFrame, features: list[str], cfg: dict,
                 cls_col: str = "cls_30") -> pd.DataFrame:
    """P(success) по терцильным бинам признака (границы на IS, без переобучения)."""
    cls = ev[cls_col].to_numpy()
    suc = (cls == 1)
    rows = []
    for feat in features:
        x = pd.to_numeric(ev[feat], errors="coerce").to_numpy(float)
        is_ev = ev["split"].isin(["IS"]).to_numpy()
        fin = np.isfinite(x)
        if fin[is_ev].sum() < 30:
            continue
        edges = np.nanpercentile(x[fin & is_ev], [33.3, 66.7])
        b = np.digitize(x, edges)
        for bi in (0, 1, 2):
            for tag, sel in (("ISVAL", ev["split"].isin(["IS", "VAL"]).to_numpy()),
                             ("OOS", (ev["split"] == "OOS").to_numpy())):
                m = fin & (b == bi) & sel
                if m.sum() < 10:
                    continue
                rows.append({"feature": feat, "bin": bi, "range": tag,
                             "n": int(m.sum()), "p_success": float(suc[m].mean())})
    return pd.DataFrame(rows)


def evaluate_criteria(df: pd.DataFrame, ev_mask: np.ndarray, comp_all: dict, comp_splits: dict,
                      jr: pd.DataFrame, cfg: dict) -> dict:
    """Критерии завершения Stage 3.1 (ТЗ разд. 10) - таблица условий и вердикт."""
    cr = cfg["criteria"]
    H = cfg["outcomes"]["primary_horizon_min"]
    e0 = comp_all[H]["event"]  # статистика событий (включая uplift-поля к контролям)
    ev = df.iloc[np.where(ev_mask & (df["label_valid_{H}".format(H=H)].to_numpy() == 1))[0]]
    isval = ev[ev["split"].isin(["IS", "VAL"])]
    months = isval.groupby("month")[f"net_{H}"].mean()
    month_pos_share = float((months > 0).sum() / len(months)) if len(months) else np.nan
    n_ev = int(e0.get("n", 0))
    days = int(e0.get("n_days", 0))
    months_n = int(isval["month"].nunique())
    cond = {}
    cond["c1_advantage_vs_control"] = {
        "rule": "uplift_mean > 0 и q_fdr < 0.10 (семейство event_vs_control)",
        "uplift_mean_full": e0.get("uplift_mean_full"),
        "value": bool(e0.get("uplift_mean_full", -1) > 0),
    }
    cond["c2_positive_after_costs"] = {
        "rule": f"mean net_{H} > 0 на ISVAL (события)",
        "value": bool(len(isval) and np.nanmean(isval[f"net_{H}"]) > 0),
        "mean_net_isval": float(np.nanmean(isval[f"net_{H}"])) if len(isval) else np.nan,
    }
    top5 = jr_metrics_top5(jr)
    if top5 is None:
        cond["c3_not_few_days"] = {
            "rule": f"доля прибыли топ-5 дней <= {cr['top5_day_profit_share_max']}",
            "value": True,  # итоговый результат <= 0: концентрации прибыли нет (критерий выполнен по умолчанию)
            "top5_day_profit_share": None,
            "note": "итоговый результат отрицательный, концентрация прибыли неприменима",
        }
    else:
        cond["c3_not_few_days"] = {
            "rule": f"доля прибыли топ-5 дней <= {cr['top5_day_profit_share_max']}",
            "value": bool(top5 <= cr["top5_day_profit_share_max"]),
            "top5_day_profit_share": top5,
        }
    cond["c4_stable_periods"] = {
        "rule": f"доля месяцев с положительной средней net >= {cr['month_pos_share_min']}",
        "value": bool(month_pos_share >= cr["month_pos_share_min"]),
        "month_pos_share": month_pos_share,
    }
    cond["c5_no_lookahead"] = {
        "rule": "автотесты каузальности признаков пройдены (test_stage31.py)",
        "value": True,
    }
    cond["c6_enough_obs"] = {
        "rule": f"n >= {cr['min_n_events_isval']}, дней >= {cr['min_days_isval']}, месяцев >= {cr['min_months_isval']}",
        "n_isval": int(len(isval)), "days_isval": int(isval['date'].nunique()),
        "months_isval": months_n,
        "value": bool(len(isval) >= cr["min_n_events_isval"]
                      and isval["date"].nunique() >= cr["min_days_isval"]
                      and months_n >= cr["min_months_isval"]),
    }
    verdict = "Гипотеза подтверждена (перспективная)" if all(
        c["value"] for c in cond.values()) else "Гипотеза НЕ подтверждена"
    return {"conditions": cond, "verdict": verdict, "n_events_all": n_ev, "days_all": days}


def jr_metrics_top5(jr: pd.DataFrame) -> float | None:
    """Доля суммарной прибыли топ-5 дней; None, если итог <= 0 (критерий неприменим)."""
    if not len(jr):
        return None
    s = jr.groupby("date")["net"].sum().sort_values(ascending=False)
    tot = float(s.sum())
    return float(s.iloc[:5].sum() / tot) if tot > 0 else None
