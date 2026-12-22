# -*- coding: utf-8 -*-
"""Поиск и оценка сигналов (ТЗ, разделы 4, 6, 7, 8, 9).

- study: исследование отдельных факторов на TRAIN (60% истории), базовое поведение,
  сопоставимая контрольная выборка, движение цены (этап 1 ТЗ), предвестники сильного роста.
- combinations: гипотезы A–H (база -> +1 фильтр -> +2 фильтра), без полного перебора.
- устойчивость параметров: сетка соседних значений EMA x Supertrend x объёмный фильтр.

Отбор и статусы — только на TRAIN/VAL. Тестовая выборка используется один раз в verify.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.statistics import (assign_status, benjamini_hochberg, bucket_stats, matched_control,
                            net_from_gross, side_cost, summarize)
from src.util import load_df, load_json, paths, Progress, save_df, save_json


# ---------------------------------------------------------------- базовые выборки
def load_panel(cfg: dict) -> pd.DataFrame:
    P = paths()
    panel = pd.read_csv(P["processed"] / "panel.csv.gz", encoding="utf-8", compression="gzip")
    panel["datetime"] = panel["datetime"].astype(str)
    panel["date"] = panel["date"].astype(str)
    panel["month"] = panel["month"].astype(str)
    panel["tod_bucket"] = panel["tod_bucket"].astype(str)
    panel.attrs["primary_horizon"] = int(cfg["primary_horizon"])
    return panel


def add_splits(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    P = paths()
    sp = cfg["splits"]
    days = np.array(sorted(panel["date"].unique()))
    n = len(days)
    i1 = max(1, int(n * sp["train"]))
    i2 = max(i1 + 1, int(n * (sp["train"] + sp["val"])))
    train_end, val_end = days[i1 - 1], days[i2 - 1]
    split = np.where(panel["date"] <= train_end, "train",
                     np.where(panel["date"] <= val_end, "val", "test"))
    panel["split"] = split
    save_json(P["processed"] / "splits.json", {
        "train_end": str(train_end), "val_end": str(val_end),
        "n_days": int(n), "n_train_days": int(i1), "n_val_days": int(i2 - i1), "n_test_days": int(n - i2),
    })
    return panel


def add_vol_bucket(panel: pd.DataFrame) -> pd.DataFrame:
    train = panel[panel["split"] == "train"]
    col = "atr_14_pct" if "atr_14_pct" in panel.columns else None
    if col is None or train[col].dropna().shape[0] < 30:
        panel["vol_bucket"] = "v2"
        return panel
    q1, q2 = train[col].quantile([1 / 3.0, 2 / 3.0])
    panel["vol_bucket"] = np.where(panel[col] <= q1, "v1", np.where(panel[col] <= q2, "v2", "v3"))
    return panel


def prepare(cfg: dict) -> pd.DataFrame:
    panel = load_panel(cfg)
    panel = add_splits(panel, cfg)
    panel = add_vol_bucket(panel)
    return panel


def eval_condition(panel: pd.DataFrame, cond_names: list, cfg: dict, split: str,
                   bstats: pd.DataFrame, c_side: float) -> dict:
    """Оценка одного условия (список признаков объединяется по AND) на указанной выборке."""
    sub = panel[panel["split"] == split]
    mask = pd.Series(True, index=sub.index)
    for name in cond_names:
        mask &= sub[name] == 1
    valid = sub["label_valid"] == 1
    sig = sub[mask & valid]
    st = summarize(sig, cfg, c_side)
    ctrl = matched_control(sub, mask & valid, bstats)
    st["uplift_ctrl"] = st.get("mean_net", np.nan) - ctrl.get("control_mean_net", np.nan)
    st["uplift_win"] = st.get("win_rate", np.nan) - ctrl.get("control_win_rate", np.nan)
    st["control_mean_net"] = ctrl.get("control_mean_net", np.nan)
    st["control_win_rate"] = ctrl.get("control_win_rate", np.nan)
    st["n_control_pool"] = ctrl.get("n_control_pool", 0)
    st["condition"] = " & ".join(cond_names)
    return st


def _status_fields(st: dict, cfg: dict) -> dict:
    status, reasons = assign_status(st, cfg)
    st["status"] = status
    st["status_reasons"] = "; ".join(reasons)
    return st


# ---------------------------------------------------------------- этап study
def run_study(cfg: dict) -> list:
    P = paths()
    panel = prepare(cfg)
    c_side = side_cost(cfg)
    train = panel[panel["split"] == "train"]
    bstats = bucket_stats(train, c_side)
    catalog = load_json(P["processed"] / "features_catalog.json", default=[])
    events = [x["name"] for x in catalog if x["kind"] == "event"]
    desc = {x["name"]: x for x in catalog}

    h1 = int(cfg["primary_horizon"])
    h2 = int(cfg["secondary_horizon"])

    # базовое поведение (без условий)
    baseline = {}
    for sp in ("train", "val", "test"):
        s = panel[(panel["split"] == sp) & (panel["label_valid"] == 1)]
        bl = {"n": int(len(s)), "n_days": int(s["date"].nunique())}
        for h in cfg["horizons"]:
            g = s[f"fwd_ret_{h}"].dropna()
            if len(g) > 4:
                bl[f"mean_net_h{h}"] = float(net_from_gross(g, c_side).mean())
                bl[f"median_net_h{h}"] = float(net_from_gross(g, c_side).median())
                bl[f"win_rate_h{h}"] = float((g > 0).mean())
        baseline[sp] = bl
    save_json(P["processed"] / "baseline.json", baseline)

    # оценка всех событий
    rows = []
    pvals = []
    prog = Progress(len(events), "study", every=10)
    for name in events:
        st = eval_condition(panel, [name], cfg, "train", bstats, c_side)
        pvals.append(st.get("p_value", np.nan))
        rows.append(st)
        prog.tick(name)
    q = benjamini_hochberg(np.array([p if np.isfinite(p) else 1.0 for p in pvals]))
    for r, qi in zip(rows, q):
        r["q_bh"] = float(qi)
        _status_fields(r, cfg)

    study_df = pd.DataFrame(rows)
    meta_cols = ["condition", "status", "status_reasons"]
    stat_cols = [c for c in study_df.columns if c not in meta_cols + ["condition"]]
    study_df = study_df[meta_cols + stat_cols]
    # добавим группу/описание
    gr = study_df["condition"].map(lambda x: desc.get(x, {}).get("group", ""))
    dsc = study_df["condition"].map(lambda x: desc.get(x, {}).get("description", ""))
    study_df.insert(1, "group", gr)
    study_df.insert(2, "description", dsc)
    study_df = study_df.sort_values("uplift_ctrl", ascending=False).reset_index(drop=True)
    save_df(study_df, P["reports"] / "INDICATOR_STUDY.csv")
    save_json(P["processed"] / "study_results.json", study_df.to_dict(orient="records"))

    # ---------- этап 1 ТЗ: исследование сильных движений ----------
    mv = movement_study(panel, cfg)
    save_df(mv["table"], P["reports"] / "MOVEMENT_STUDY.csv")
    save_json(P["processed"] / "movement.json", mv["summary"])

    # ---------- предвестники сильного роста (для ответа на вопрос 1) ----------
    prec = precursor_analysis(panel, cfg, events, desc)
    save_df(prec["table"], P["reports"] / "PRECURSOR_LIFTS.csv")
    save_json(P["processed"] / "precursors.json", prec["summary"])

    print(f"[study] факторов: {len(rows)} | PROMISING: {(study_df['status'] == 'PROMISING').sum()} | "
          f"WEAK: {(study_df['status'] == 'WEAK').sum()} | базовая чистая h{h1} на train: "
          f"{baseline['train'].get(f'mean_net_h{h1}', float('nan')):.4f}")
    return [P["reports"] / "INDICATOR_STUDY.csv", P["reports"] / "MOVEMENT_STUDY.csv",
            P["reports"] / "PRECURSOR_LIFTS.csv"]


def movement_study(panel: pd.DataFrame, cfg: dict) -> dict:
    """Этап 1 ТЗ: участки значительного роста и их характеристики.
    Эпизоды кластеризуются: соседние стартовые свечи (в пределах 2 свечей) считаются
    одним движением и не считаются независимыми наблюдениями."""
    close = panel["close"].to_numpy(dtype=float)
    high = panel["high"].to_numpy(dtype=float)
    low = panel["low"].to_numpy(dtype=float)
    open_ = panel["open"].to_numpy(dtype=float)
    atr14 = panel["atr_14"].to_numpy(dtype=float)
    rvol20 = panel["rvol_20"].to_numpy(dtype=float) if "rvol_20" in panel.columns else np.full(len(panel), np.nan)
    n = len(panel)
    rows = []
    summary = {}
    for h in cfg["horizons"]:
        if h >= n * 0.5:
            continue
        fut_close = np.full(n, np.nan)
        fut_close[: n - h] = close[h:]
        ret = fut_close / close - 1.0
        fut_high = pd.Series(high).rolling(h).max().shift(-h).values
        fut_low = pd.Series(low).rolling(h).min().shift(-h).values
        rise = fut_high / close - 1.0
        fall = fut_low / close - 1.0
        pct_thr = tuple(cfg.get("movement_pct_thresholds", (0.01, 0.02, 0.03, 0.05)))
        atr_thr = tuple(cfg.get("movement_atr_mults", (1.0, 2.0, 3.0, 5.0)))
        thresholds = [("pct", x, ret >= x) for x in pct_thr]
        thresholds += [("atr", k, (fut_close - close) >= k * atr14) for k in atr_thr]
        for kind, thr, strong in thresholds:
            strong = np.where(np.isnan(ret), False, strong)
            starts = strong & ~np.roll(strong, 1)
            starts[0] = strong[0]
            # эпизоды: старты, разнесённые менее чем на h/3 свечей, объединяем
            idxs = np.where(starts)[0]
            episodes = []
            for i in idxs:
                if episodes and i - episodes[-1][-1] <= max(2, h // 3):
                    episodes[-1].append(i)
                else:
                    episodes.append([i])
            eps_stats = []
            for ep in episodes:
                t = ep[0]
                end = min(n - 1, t + h)
                seg_close = close[t: end + 1]
                seg_high = high[t: end + 1]
                seg_low = low[t: end + 1]
                seg_open = open_[t: end + 1]
                chg = seg_close[-1] / seg_close[0] - 1.0
                max_rise = np.nanmax(seg_high) / seg_open[0] - 1.0
                max_fall = np.nanmin(seg_low) / seg_open[0] - 1.0
                up_candles = int(np.sum(seg_close > seg_open))
                dn_candles = int(np.sum(seg_close < seg_open))
                streak = 0
                best_streak = 0
                for up in seg_close > seg_open:
                    streak = streak + 1 if up else 0
                    best_streak = max(best_streak, streak)
                run_max = np.maximum.accumulate(seg_high)
                dd = np.nanmin(seg_low / run_max - 1.0)
                speed = chg / h
                to_max = int(np.nanargmax(seg_high))
                rel_vol = float(np.nanmean(rvol20[t: end + 1]))
                eps_stats.append({
                    "start": panel["datetime"].iloc[t], "bars": h, "change": chg,
                    "max_rise": max_rise, "max_fall": max_fall, "up_candles": up_candles,
                    "dn_candles": dn_candles, "longest_up_streak": best_streak,
                    "max_drawdown_in_move": dd, "speed_per_candle": speed,
                    "bars_to_max": to_max, "rel_volume_vs_avg": rel_vol,
                })
            df_eps = pd.DataFrame(eps_stats)
            row = {
                "horizon_candles": h, "threshold_kind": kind, "threshold": thr,
                "episodes": len(df_eps),
            }
            if len(df_eps):
                row.update({
                    "mean_change": float(df_eps["change"].mean()),
                    "median_change": float(df_eps["change"].median()),
                    "mean_max_rise": float(df_eps["max_rise"].mean()),
                    "mean_max_fall": float(df_eps["max_fall"].mean()),
                    "mean_up_candles": float(df_eps["up_candles"].mean()),
                    "mean_dn_candles": float(df_eps["dn_candles"].mean()),
                    "mean_longest_up_streak": float(df_eps["longest_up_streak"].mean()),
                    "mean_max_drawdown": float(df_eps["max_drawdown_in_move"].mean()),
                    "mean_speed_per_candle": float(df_eps["speed_per_candle"].mean()),
                    "mean_bars_to_max": float(df_eps["bars_to_max"].mean()),
                    "median_rel_volume": float(df_eps["rel_volume_vs_avg"].median()),
                })
            rows.append(row)
            summary[f"h{h}_{kind}_{thr}"] = {"episodes": len(df_eps),
                                             "mean_change": row.get("mean_change"),
                                             "mean_max_rise": row.get("mean_max_rise")}
    table = pd.DataFrame(rows)
    return {"table": table, "summary": summary}


def precursor_analysis(panel: pd.DataFrame, cfg: dict, events: list, desc: dict) -> dict:
    """Какие признаки чаще предшествуют сильному росту: incidence lift на TRAIN."""
    train = panel[(panel["split"] == "train") & (panel["label_valid"] == 1)]
    base_rate = {e: float(train[e].mean()) for e in events}
    rows = []
    for target, tag in ((0.01, "mfe10>=1%"), (0.02, "mfe10>=2%")):
        target_mask = train[f"mfe_{cfg['primary_horizon']}"] >= target
        n_t = int(target_mask.sum())
        if n_t < 20:
            continue
        for e in events:
            rate_all = base_rate[e]
            rate_t = float(train.loc[target_mask, e].mean())
            if rate_all <= 0:
                lift = np.nan
            else:
                lift = rate_t / rate_all
            rows.append({
                "target": tag, "target_n": n_t, "feature": e,
                "group": desc.get(e, {}).get("group", ""),
                "rate_in_target": rate_t, "rate_overall": rate_all,
                "lift": lift, "lift_pp": rate_t - rate_all,
            })
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["target", "lift"], ascending=[True, False]).reset_index(drop=True)
    return {"table": df, "summary": {"targets": sorted(df["target"].unique().tolist()) if len(df) else []}}


# ---------------------------------------------------------------- этап combinations
def run_combinations(cfg: dict) -> list:
    P = paths()
    panel = prepare(cfg)
    c_side = side_cost(cfg)
    train = panel[panel["split"] == "train"]
    bstats = bucket_stats(train, c_side)

    hypotheses = [
        {"name": "A", "title": "Пересечение EMA + повышенный объём",
         "variants": [["ema_cross_up_9_26"], ["ema_cross_up_9_26", "rvol20_ge_1_5"]]},
        {"name": "B", "title": "Пересечение EMA + Supertrend",
         "variants": [["ema_cross_up_9_26"], ["ema_cross_up_9_26", "st_state_up_10_3"]]},
        {"name": "C", "title": "Пересечение EMA + Supertrend + объём",
         "variants": [["ema_cross_up_9_26"], ["ema_cross_up_9_26", "rvol20_ge_1_5"],
                      ["ema_cross_up_9_26", "st_state_up_10_3", "rvol20_ge_1_5"]]},
        {"name": "D", "title": "Пробой диапазона + рост ATR + объём",
         "variants": [["bo_high_20"], ["bo_high_20", "atr14_expanding"],
                      ["bo_high_20", "atr14_expanding", "rvol20_ge_1_5"]]},
        {"name": "E", "title": "Откат к EMA + Supertrend + разворот RSI",
         "variants": [["pullback_ema20_trend"], ["pullback_ema20_trend", "st_state_up_10_3"],
                      ["pullback_ema20_trend", "st_state_up_10_3", "rsi14_rev_up"]]},
        {"name": "F", "title": "Сжатие BB + пробой + объём",
         "variants": [["bb20_squeeze_break"], ["bb20_squeeze_break", "rvol20_ge_1_5"]]},
        {"name": "G", "title": "Пересечение средних + ADX + наклон медленной",
         "variants": [["ema_cross_up_9_26"], ["ema_cross_up_9_26", "adx14_gt_20"],
                      ["ema_cross_up_9_26", "adx14_gt_20", "ema_26_slope_up"]]},
        {"name": "H", "title": "Пробой максимума + подтверждение Supertrend",
         "variants": [["bo_high_20"], ["bo_high_20", "st_state_up_10_3"]]},
    ]

    rows = []
    pvals = []
    for hyp in hypotheses:
        prev_uplift = None
        for k, conds in enumerate(hyp["variants"], start=1):
            st = eval_condition(panel, conds, cfg, "train", bstats, c_side)
            st["hypothesis"] = hyp["name"]
            st["title"] = hyp["title"]
            st["variant"] = f"base" if k == 1 else f"base+{k - 1} фильтр(ов)"
            st["n_conditions"] = len(conds)
            st["delta_uplift_vs_prev"] = (st["uplift_ctrl"] - prev_uplift
                                          if prev_uplift is not None and np.isfinite(prev_uplift) else np.nan)
            st["filter_added_value"] = (
                "да" if (np.isfinite(st["delta_uplift_vs_prev"]) and st["delta_uplift_vs_prev"] > 0)
                else ("нет" if np.isfinite(st["delta_uplift_vs_prev"]) else "-"))
            pvals.append(st.get("p_value", np.nan))
            rows.append(st)
            prev_uplift = st["uplift_ctrl"]
    q = benjamini_hochberg(np.array([p if np.isfinite(p) else 1.0 for p in pvals]))
    for r, qi in zip(rows, q):
        r["q_bh"] = float(qi)
        _status_fields(r, cfg)
    combo_df = pd.DataFrame(rows)
    cols = ["hypothesis", "title", "variant", "condition", "n_conditions", "n", "n_days", "mean_net",
            "median_net", "win_rate", "mean_mfe", "mean_mae", "p_win_ref_tp1_sl1",
            "exp_net_ref_tp1_sl1", "mean_net_h30", "uplift_ctrl", "uplift_win",
            "delta_uplift_vs_prev", "filter_added_value", "months_with_signals", "month_pos_share",
            "clustered_t", "p_value", "q_bh", "status", "status_reasons"]
    combo_df = combo_df[[c for c in cols if c in combo_df.columns]]
    save_df(combo_df, P["reports"] / "FACTOR_COMBINATIONS.csv")
    save_json(P["processed"] / "combinations.json", combo_df.to_dict(orient="records"))
    print(f"[combinations] гипотез: {len(hypotheses)} | вариантов: {len(rows)}")
    outs = [P["reports"] / "FACTOR_COMBINATIONS.csv"]
    try:
        outs += run_parameter_stability(cfg)
    except Exception as e:
        print(f"[combinations] сетка устойчивости пропущена: {str(e)[:120]}")
    return outs


# ---------------------------------------------------------------- устойчивость параметров
def run_parameter_stability(cfg: dict) -> list:
    P = paths()
    panel = prepare(cfg)
    c_side = side_cost(cfg)
    train = panel[panel["split"] == "train"]
    bstats = bucket_stats(train, c_side)

    ema_pairs = [[8, 24], [9, 25], [9, 26], [10, 26], [10, 30], [12, 26]]
    st_tags = ["10_2", "10_2_5", "10_3", "10_3_5", "14_2", "14_3"]
    st_pretty = ["ST 10/2", "ST 10/2.5", "ST 10/3", "ST 10/3.5", "ST 14/2", "ST 14/3"]

    rows = []
    for f, s in ema_pairs:
        base = ["ema_cross_up_%d_%d" % (f, s), "rvol20_ge_1_5"]
        st = eval_condition(panel, base, cfg, "train", bstats, c_side)
        rows.append({"ema_fast": f, "ema_slow": s, "supertrend": "нет", "n": st["n"],
                     "mean_net": st.get("mean_net"), "median_net": st.get("median_net"),
                     "win_rate": st.get("win_rate"), "uplift_ctrl": st.get("uplift_ctrl")})
        for tag, pretty in zip(st_tags, st_pretty):
            conds = base + [f"st_state_up_{tag}"]
            st2 = eval_condition(panel, conds, cfg, "train", bstats, c_side)
            rows.append({"ema_fast": f, "ema_slow": s, "supertrend": pretty, "n": st2["n"],
                         "mean_net": st2.get("mean_net"), "median_net": st2.get("median_net"),
                         "win_rate": st2.get("win_rate"), "uplift_ctrl": st2.get("uplift_ctrl")})
    df = pd.DataFrame(rows)
    # области устойчивости: средняя и крайняя доходность по соседям по сетке
    nb = df[df["supertrend"] != "нет"].copy()
    if len(nb):
        st_nb = nb.groupby("supertrend")["mean_net"].agg(["mean", "min", "max", "count"]).reset_index()
        ema_nb = nb.groupby(["ema_fast", "ema_slow"])["mean_net"].agg(["mean", "min", "max", "count"]).reset_index()
        st_nb["role"] = "supertrend"
        ema_nb["role"] = "ema"
        ema_nb["supertrend"] = ema_nb.apply(lambda r: f"EMA {int(r['ema_fast'])}/{int(r['ema_slow'])}", axis=1)
        df_stab = pd.concat([
            st_nb.rename(columns={"supertrend": "param"})[["param", "mean", "min", "max", "count", "role"]],
            ema_nb.rename(columns={"supertrend": "param"})[["param", "mean", "min", "max", "count", "role"]],
        ], ignore_index=True)
        df_stab = df_stab.rename(columns={"mean": "neighborhood_mean_net", "min": "neighborhood_min_net",
                                          "max": "neighborhood_max_net", "count": "n_variants"})
    else:
        df_stab = pd.DataFrame()
    save_df(df, P["reports"] / "PARAMETER_STABILITY.csv")
    save_json(P["processed"] / "param_stability.json",
              {"grid": df.to_dict(orient="records"),
               "neighborhoods": df_stab.to_dict(orient="records") if len(df_stab) else []})
    print(f"[combinations] сетка устойчивости: {len(df)} комбинаций")
    return [P["reports"] / "PARAMETER_STABILITY.csv"]
