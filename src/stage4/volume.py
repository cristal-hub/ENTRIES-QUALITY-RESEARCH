# -*- coding: utf-8 -*-
"""Stage 4: объём в связи с движением цены (ТЗ разд. 16).

- 6 сочетаний (направление цены за 30 мин x состояние объёма) + исходы 15/30/60 мин;
- сезонность: параллельно srvol_20 (rvol к тому же времени суток);
- объём вокруг импульсов 5m: до / во время / откат / возобновление;
- 'большой объём без дальнейшего движения' - проверка затухания.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stage3_1.base import net_from_gross


def price_dir_mask(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Направление цены за 30 мин в ATR-единицах: +0.5 / -0.5 пороги (каузально, внутри дня)."""
    c = df["close"].to_numpy(float)
    date = df["date"].to_numpy()
    slot = df["slot_min"].to_numpy(np.int64)
    atr = df["atr_14"].to_numpy(float)
    n = len(df)
    ret6 = np.full(n, np.nan)
    for t in range(6, n):
        if date[t] == date[t - 6] and slot[t] == slot[t - 6] + 30:
            ret6[t] = c[t] / c[t - 6] - 1.0
    atr_pct = np.where(np.isfinite(atr) & (atr > 0), atr / c, np.nan)
    with np.errstate(all="ignore"):
        z = ret6 / atr_pct
    up = z >= 0.5
    dn = z <= -0.5
    flat = np.isfinite(z) & ~up & ~dn
    return up, dn, flat


def volume_state(rvol: np.ndarray) -> np.ndarray:
    """Состояние объёма: +1 (rvol>=1.2), -1 (rvol<=0.8), 0 иначе."""
    st = np.zeros(len(rvol), dtype=int)
    st[rvol >= 1.2] = 1
    st[rvol <= 0.8] = -1
    return st


def combos_table(df: pd.DataFrame, c_side: float, horizons=(15, 30, 60)) -> pd.DataFrame:
    """6 сочетаний цена x объём + исходы; сравнение с остальными строками (MWU) и baseline."""
    up, dn, flat = price_dir_mask(df)
    st = volume_state(df["rvol_20"].to_numpy(float))
    not_emb = ~df["embargo"].to_numpy(dtype=bool)
    valid30 = df["label_valid_30"].to_numpy() == 1
    base_ok = not_emb & valid30
    g30 = df["fwd_ret_30"].to_numpy(float)
    net30 = np.where(base_ok, net_from_gross(g30, c_side), np.nan)
    rows = []
    price_map = (("up", up), ("down", dn), ("flat", flat))
    vol_map = (("up", 1), ("down", -1))
    for pname, pmask in price_map:
        for vname, vs in vol_map:
            m = pmask & (st == vs) & base_ok
            m2 = pmask & (st == 0) & base_ok  # для справки нейтральный объём
            r = {"combo": f"{pname}_x_vol{vname}", "n": int(m.sum()),
                 "n_days": int(df.loc[m, "date"].nunique()) if m.sum() else 0}
            r["mean_net_30"] = float(np.nanmean(net30[m])) if m.sum() else np.nan
            r["p_growth_30"] = float(np.nanmean((g30[m] >= 0.002))) if m.sum() else np.nan
            r["mean_net_30_rest"] = float(np.nanmean(net30[base_ok & ~pmask])) if m.sum() else np.nan
            rows.append(r)
    out = pd.DataFrame(rows)
    # p-values MWU против остального рынка на 30 мин
    ps = []
    for _, r in out.iterrows():
        pname, vname = r["combo"].split("_x_vol")
        pmask = dict(price_map)[pname]
        vs = {"up": 1, "down": -1}[vname]
        m = pmask & (st == vs) & base_ok
        rest = base_ok & ~(pmask & (st == vs))
        a = net30[m]; b = net30[rest]
        a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
        from src.stage3.stats import mann_whitney_p
        ps.append(mann_whitney_p(a, b))
    out["p_mwu_30"] = ps
    from src.stage3.stats import benjamini_hochberg
    out["q_fdr_30"] = benjamini_hochberg(np.where(np.isfinite(out["p_mwu_30"]), out["p_mwu_30"], 1.0))
    return out


def around_impulse(df: pd.DataFrame, triples5: pd.DataFrame) -> dict:
    """Объём вокруг 5m импульсов: до старта, во время, на откате, при возобновлении."""
    rvol = df["rvol_20"].to_numpy(float)
    out = {}
    # до старта: средний rvol последних 3 баров перед i_start (i5_start - 1 .. -3)
    pre = []
    for r in triples5.itertuples():
        i0 = int(r.imp_i5_start) - 1 if np.isfinite(r.imp_i5_start) else None
        if i0 is not None and i0 >= 2:
            pre.append(float(np.mean(rvol[i0 - 2: i0 + 1])))
    out["pre_impulse_rvol_mean_of_means"] = float(np.mean(pre)) if pre else np.nan
    out["pre_impulse_n"] = len(pre)
    imp_rvol = triples5["imp_rvol"].dropna()
    out["impulse_rvol_median"] = float(imp_rvol.median()) if len(imp_rvol) else np.nan
    pb_ratio = triples5["pb_vol_ratio"].dropna()
    out["pullback_vol_ratio_median"] = float(pb_ratio.median()) if len(pb_ratio) else np.nan
    out["pullback_vol_ratio_q25"] = float(pb_ratio.quantile(0.25)) if len(pb_ratio) else np.nan
    out["pullback_vol_ratio_q75"] = float(pb_ratio.quantile(0.75)) if len(pb_ratio) else np.nan
    res_rvol = triples5.loc[triples5["outcome"] == "continuation", "attempt_rvol"].dropna()
    nores_rvol = triples5.loc[triples5["outcome"] == "failed_attempt", "attempt_rvol"].dropna()
    out["resumption_rvol_median_cont"] = float(res_rvol.median()) if len(res_rvol) else np.nan
    out["resumption_rvol_median_fail"] = float(nores_rvol.median()) if len(nores_rvol) else np.nan
    from src.stage3.stats import mann_whitney_p
    out["p_mwu_resumption_rvol"] = mann_whitney_p(res_rvol.to_numpy(), nores_rvol.to_numpy())
    return out


def big_volume_no_move(df: pd.DataFrame, c_side: float) -> dict:
    """Большой объём без движения: rvol>=2 и |тело|<=0.5 ATR -> исходы 30/60 (затухание?)."""
    rvol = df["rvol_20"].to_numpy(float)
    body = df["body_atr"].to_numpy(float)
    not_emb = ~df["embargo"].to_numpy(dtype=bool)
    m = (rvol >= 2.0) & (body <= 0.5) & not_emb & (df["label_valid_30"].to_numpy() == 1)
    g30 = df["fwd_ret_30"].to_numpy(float)
    g60 = df["fwd_ret_60"].to_numpy(float)
    n30 = np.where(m & np.isfinite(g30), net_from_gross(g30, c_side), np.nan)
    n60 = np.where(m & np.isfinite(g60), net_from_gross(g60, c_side), np.nan)
    base30 = df["fwd_ret_30"].to_numpy(float)
    base_ok = not_emb & (df["label_valid_30"].to_numpy() == 1)
    bn30 = np.where(base_ok, net_from_gross(base30, c_side), np.nan)
    from src.stage3.stats import mann_whitney_p
    a = n30[np.isfinite(n30)]
    b = bn30[np.isfinite(bn30)]
    return {
        "n": int(np.isfinite(n30).sum()),
        "mean_net_30": float(np.nanmean(n30)) if np.isfinite(n30).any() else np.nan,
        "mean_net_60": float(np.nanmean(n60)) if np.isfinite(n60).any() else np.nan,
        "p_growth_30": float(np.nanmean(g30[m])) if m.sum() else np.nan,
        "baseline_mean_net_30": float(np.nanmean(bn30)),
        "p_mwu_vs_baseline": mann_whitney_p(a, b),
    }
