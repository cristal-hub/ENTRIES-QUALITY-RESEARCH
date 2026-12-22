# -*- coding: utf-8 -*-
"""Оркестратор исследовательской части: события H1-H8, контроли, статистика.

Выход:
- events_all: все события с признаками и исходами (fwd returns от входа);
- hypothesis_results: статистика каждой семьи (uplift к контролю, bootstrap, FDR);
- H7: группировка 15m событий по часовому тренду.
"""
import numpy as np
import pandas as pd

from .regimes import add_regimes, hour_bucket
from .hypotheses import (Market5m, h1_impulse_pullback, h2_range_breakout, h3_retest,
                         h4_false_breakout, h5_capitulation, h6_morning, h7_hour_trend_filter,
                         h8_vol_expansion)
from .statsx import matched_control_pool, bootstrap_diff_by_day, bootstrap_mean_by_day, benjamini_hoffberg


def prepare_pools(tfs_bars):
    pools = {}
    for tf, b in tfs_bars.items():
        bb = add_regimes(b)
        pool = bb[bb["complete"] & bb["full"] & bb["atr"].notna()].reset_index(drop=True)
        pool["hour_bucket"] = pool["win_close"].map(hour_bucket)
        pools[tf] = pool
    return pools


def detect_all(pools, df_real):
    b15, b30, b60 = pools[15], pools[30], pools[60]
    evs = []
    evs.append(h1_impulse_pullback(b15, 15))
    evs.append(h1_impulse_pullback(b30, 30))
    h2_15 = h2_range_breakout(b15, 15)
    h2_30 = h2_range_breakout(b30, 30)
    h2_60 = h2_range_breakout(b60, 60)
    evs += [h2_15, h2_30, h2_60]
    for tf, h2ev, pool in ((15, h2_15, b15), (30, h2_30, b30)):
        r = h3_retest(pool, tf, h2ev)
        if len(r):
            evs.append(r)
    for tf, pool in ((15, b15), (30, b30)):
        e, no_rec = h4_false_breakout(pool, tf)
        evs.append(e)
        if len(no_rec):
            evs.append(no_rec)
    for tf, pool in ((15, b15), (30, b30)):
        evs.append(h5_capitulation(pool, tf))
    for tf, pool in ((15, b15), (30, b30)):
        e, nodir = h8_vol_expansion(pool, tf)
        evs.append(e)
    m6, q6 = h6_morning(df_real, None)
    evs += [m6, q6]
    events = pd.concat([e for e in evs if len(e)], ignore_index=True)
    events["h1h_trend"] = "n/a"
    events["h30_trend"] = "n/a"
    events["regime"] = ""
    # H7: тренд старшего ТФ для событий H1/H2 на 15m и 30m
    mask = events["tf"].isin([15, 30]) & events["family"].isin(["H1_impulse_pullback", "H2_range_breakout"])
    if mask.sum():
        sub = events[mask]
        events.loc[mask, "h1h_trend"] = h7_hour_trend_filter(sub.copy(), pools[60])["h1h_trend"].values
        events.loc[mask, "h30_trend"] = h7_hour_trend_filter(sub.copy(), pools[30])["h1h_trend"].values
    # режим из пула баров соответствующего ТФ (по decision_time)
    events["trend_dir"] = "unknown"
    events["vol_state"] = "unknown"
    for tf, pool in pools.items():
        m = events["tf"] == tf
        if m.any():
            mapping = dict(zip(pool["win_close"], pool["regime"]))
            events.loc[m, "regime"] = events.loc[m, "decision_time"].map(mapping).fillna("")
            tmap = {k: v.split("+")[0] for k, v in mapping.items()}
            vmap = {k: v.split("+")[1] if "+" in v else "unknown" for k, v in mapping.items()}
            events.loc[m, "trend_dir"] = events.loc[m, "decision_time"].map(tmap).fillna("unknown")
            events.loc[m, "vol_state"] = events.loc[m, "decision_time"].map(vmap).fillna("unknown")
    return events


def add_outcomes(events, mk):
    """Исходы присоединяем ПОЗИЦИОННО (без merge - у событий разных семей бывают
    одинаковые decision_time, merge размножил бы строки)."""
    rows = []
    for t in events["decision_time"].values:
        oc = mk.outcomes(t)
        rows.append(oc if oc is not None else {"decision_time": pd.Timestamp(t), "entry_ref": np.nan})
    oc_df = pd.DataFrame(rows).drop(columns=["decision_time"]).reset_index(drop=True)
    out = pd.concat([events.reset_index(drop=True), oc_df], axis=1)
    out["hour_bucket"] = out["decision_time"].map(hour_bucket)
    return out


def assign_splits(events, real_dates, is_frac=0.6, val_frac=0.2):
    dates = sorted(real_dates)
    n = len(dates)
    i_is = int(n * is_frac)
    i_val = int(n * (is_frac + val_frac))
    is_set = set(dates[:i_is])
    val_set = set(dates[i_is:i_val])

    def lab(d):
        if d in is_set:
            return "IS"
        if d in val_set:
            return "VAL"
        return "OOS"

    events["data_split"] = events["day"].map(lab)
    return events, {"is_end": str(dates[i_is - 1]), "val_end": str(dates[i_val - 1]),
                    "oos_start": str(dates[i_val])}


def run_family_stats(events, pools, mk, cfg, seed=42):
    """Статистика по каждой (family, tf, direction): uplift к контролю + тест против нуля."""
    n_iter = cfg["bootstrap"]["n_iter"]
    rows = []
    pairs_all = []
    families = sorted(events["family"].unique())
    for fam in families:
        sub_all = events[events["family"] == fam]
        if len(sub_all) == 0:
            continue
        for (tf, direction), s in sub_all.groupby(["tf", "direction"]):
            s = s[s["entry_ref"].notna()]
            if len(s) == 0:
                continue
            rec = {"family": fam, "tf": tf, "direction": direction,
                   "n_events": int(len(s)), "n_days": int(s["day"].nunique()),
                   "ev_ret60_mean": float(s["ret_60"].mean()),
                   "ev_ret120_mean": float(s["ret_120"].mean()),
                   "ev_success_rate": float(s["success_08_04"].mean()),
                   "ev_mfe120_mean": float(s["mfe_120"].mean()),
                   "ev_mae120_mean": float(s["mae_120"].mean())}
            m0 = bootstrap_mean_by_day(s, "ret_60", day_col="day", n_iter=min(n_iter, 500), seed=seed)
            rec["ev_ret60_vs0_mean"] = m0["mean"]
            rec["ev_ret60_vs0_p"] = m0["p_two_sided"]
            # контрольная группа
            if fam in ("H6_morning_impulse",):
                quiet = events[events["family"].isin(["H6_quiet_morning", "H6_other_day"])]
                if len(quiet):
                    ctrl_by_day = quiet.groupby("day")[["ret_60", "success_08_04"]].mean()
                    ev_by_day = s.groupby("day")[["ret_60", "success_08_04"]].mean()
                    j = ev_by_day.join(ctrl_by_day, rsuffix="_ctrl", how="inner").reset_index()
                    pairs = pd.DataFrame({"date": j["day"],
                                          "diff": j["ret_60"] - j["ret_60_ctrl"],
                                          "succ_diff": j["success_08_04"] - j["success_08_04_ctrl"]})
                else:
                    pairs = pd.DataFrame()
            elif tf in pools and tf is not None:
                pool = pools[tf]
                ev_pos = _positions_of(pool, s["decision_time"])
                if len(ev_pos) == 0:
                    pairs = pd.DataFrame()
                else:
                    m = matched_control_pool(pool, ev_pos,
                                             match_keys=["hour_bucket", "trend_dir", "vol_state"],
                                             fallback_keys=["hour_bucket", "trend_dir"],
                                             exclude_window=10, seed=seed)
                    ctrl_rows = []
                    ev_rows = []
                    wc_pos = pool["win_close"].values
                    for _, r in m.iterrows():
                        if r["control_pos"] < 0:
                            continue
                        t_ev = pd.Timestamp(wc_pos[int(r["event_pos"])])
                        t_ctrl = pd.Timestamp(wc_pos[int(r["control_pos"])])
                        oc_e = s[s["decision_time"] == t_ev]
                        if len(oc_e) == 0 or oc_e["entry_ref"].isna().all():
                            continue
                        oc_c = mk.outcomes(t_ctrl)
                        if oc_c is None or np.isnan(oc_c.get("entry_ref", np.nan)):
                            continue
                        ev_rows.append({"date": oc_e["day"].iloc[0],
                                        "ret": float(oc_e["ret_60"].iloc[0]),
                                        "succ": float(oc_e["success_08_04"].iloc[0])})
                        ctrl_rows.append({"date": oc_e["day"].iloc[0],
                                          "ret": oc_c["ret_60"], "succ": oc_c["success_08_04"]})
                    if ev_rows:
                        pe = pd.DataFrame(ev_rows).groupby("date")[["ret", "succ"]].mean()
                        pc = pd.DataFrame(ctrl_rows).groupby("date")[["ret", "succ"]].mean()
                        j = pe.join(pc, lsuffix="_ev", rsuffix="_ctrl", how="inner").reset_index()
                        pairs = pd.DataFrame({"date": j["date"],
                                              "diff": j["ret_ev"] - j["ret_ctrl"],
                                              "succ_diff": j["succ_ev"] - j["succ_ctrl"]})
                        rec["n_matched"] = int(len(ev_rows))
                        rec["ctrl_ret60_mean"] = float(pc["ret"].mean())
                        rec["ctrl_success_rate"] = float(pc["succ"].mean())
                    else:
                        pairs = pd.DataFrame()
                        rec["n_matched"] = 0
            else:
                pairs = pd.DataFrame()
                rec["n_matched"] = 0
            if len(pairs):
                r1 = bootstrap_diff_by_day(pairs, value_col="diff", n_iter=n_iter, seed=seed)
                r2 = bootstrap_diff_by_day(pairs, value_col="succ_diff", n_iter=n_iter, seed=seed + 1)
                rec.update({
                    "n_pairs": r1["n_pairs"], "n_days_uplift": r1["n_days"],
                    "uplift_ret60": r1["mean_diff"], "uplift_ci_low": r1["ci_low"],
                    "uplift_ci_high": r1["ci_high"], "uplift_p": r1["p_two_sided"],
                    "success_uplift": r2["mean_diff"], "success_uplift_p": r2["p_two_sided"],
                })
                pairs_all.append(pairs.assign(family=fam, tf=tf, direction=direction))
            else:
                rec.update({"n_pairs": 0, "uplift_ret60": np.nan, "uplift_ci_low": np.nan,
                            "uplift_ci_high": np.nan, "uplift_p": np.nan,
                            "success_uplift": np.nan, "success_uplift_p": np.nan})
            rows.append(rec)
    res = pd.DataFrame(rows)
    # FDR по всем тестам uplift
    if len(res) and res["uplift_p"].notna().any():
        mask = res["uplift_p"].notna()
        res.loc[mask, "uplift_q"] = benjamini_hoffberg(res.loc[mask, "uplift_p"].values)
    else:
        res["uplift_q"] = np.nan
    pairs_df = pd.concat(pairs_all, ignore_index=True) if pairs_all else pd.DataFrame()
    return res, pairs_df


def apply_verdicts(res, cfg):
    min_ev = cfg["stats"]["min_events"]
    min_days = cfg["stats"]["min_days"]

    def verdict(r):
        if r["n_events"] < min_ev or r["n_days"] < min_days:
            return "INSUFFICIENT_DATA"
        u = r.get("uplift_ret60")
        p = r.get("uplift_p")
        q = r.get("uplift_q")
        if pd.isna(p):
            return "NO_CONTROL"
        if p < 0.05 and q < 0.10 and (u > 0):
            return "CONFIRMED_STAT"
        if p < 0.05 and q < 0.10 and (u < 0):
            return "CONFIRMED_NEGATIVE"
        if p < 0.05 and (u > 0):
            return "DESCRIPTIVE"
        return "NOT_CONFIRMED"

    res["verdict"] = res.apply(verdict, axis=1)
    return res


def h7_analysis(events):
    """Сравнение 15m событий H1+H2 (up) по группам часового тренда."""
    sub = events[(events["tf"] == 15) &
                 (events["family"].isin(["H1_impulse_pullback", "H2_range_breakout"])) &
                 (events["direction"] == "up") & events["entry_ref"].notna()]
    if len(sub) == 0:
        return pd.DataFrame()
    g = sub.groupby("h1h_trend").agg(
        n_events=("ret_60", "size"),
        ret60_mean=("ret_60", "mean"),
        ret120_mean=("ret_120", "mean"),
        success_rate=("success_08_04", "mean"),
        mfe120_mean=("mfe_120", "mean"),
        mae120_mean=("mae_120", "mean"),
    ).reset_index()
    # попарные uplift'ы: with vs without (pooled neutral+against), etc.
    return g


def _positions_of(pool, decision_times):
    wc = pool["win_close"].values
    pos = []
    for t in decision_times:
        t64 = np.datetime64(pd.Timestamp(t), "m")
        i = np.searchsorted(wc, t64)
        if i < len(wc) and wc[i] == t64:
            pos.append(int(i))
    return pos
