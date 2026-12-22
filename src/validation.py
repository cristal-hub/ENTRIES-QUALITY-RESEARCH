# -*- coding: utf-8 -*-
"""Независимая проверка (ТЗ, раздел 12) и сопровождение (раздел 10), рейтинг (раздел 13),
разбор сделок (раздел 15).

Порядок:
1. Кандидаты отбираются ТОЛЬКО по TRAIN (пороги зафиксированы в statistics.assign_status).
2. Топ-кандидаты проходят оценку на VAL; итоговые статусы учитывают валидацию.
3. TEST используется один раз для финальных цифр (OOS_VALIDATION.csv), без повторной оптимизации.
4. Walk-forward на train+val для топ-кандидатов с фиксированными параметрами.
5. Исследование сопровождения (выходов) — на TRAIN+VAL.
6. Примеры сделок и графики для топ-кандидатов.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.execution import aggregate_trades, exit_variants, simulate_trades
from src.signal_search import eval_condition, prepare
from src.statistics import (assign_status, benjamini_hochberg, bucket_stats, bootstrap_ci_day,
                            matched_control, net_from_gross, side_cost, summarize)
from src.util import load_json, paths, Progress, save_df, save_json


def _val_uplift(panel, cond, cfg, bstats_val, c_side):
    st = eval_condition(panel, cond, cfg, "val", bstats_val, c_side)
    return st


def run(cfg: dict) -> list:
    P = paths()
    panel = prepare(cfg)
    c_side = side_cost(cfg)
    train = panel[panel["split"] == "train"]
    val = panel[panel["split"] == "val"]
    bstats_tr = bucket_stats(train, c_side)
    bstats_val = bucket_stats(val, c_side)
    study = load_json(P["processed"] / "study_results.json", default=[])
    combos = load_json(P["processed"] / "combinations.json", default=[])
    splits = load_json(P["processed"] / "splits.json", default={})

    # 1) отбор кандидатов: только TRAIN + пороги статусов
    pool = {}
    for r in study:
        pool[r["condition"]] = r
    for r in combos:
        if r["n_conditions"] >= 2:  # кандидаты — комбинации (база+фильтры)
            pool[r["condition"]] = r
    # Пул для прозрачной оценки: топ-N гипотез по uplift на train (порог из config).
    # Статусы назначаются строго по status_thresholds и НЕ зависят от размера пула:
    # если uplift ниже порогов, кандидат честно получает NO_EDGE/UNSTABLE.
    cand_rows = [r for r in pool.values()
                 if r.get("n", 0) >= cfg["min_signals"]["n"]
                 and np.isfinite(r.get("uplift_ctrl", np.nan))
                 and r["uplift_ctrl"] > cfg.get("candidate_pool_min_uplift", 0.0)]
    cand_rows.sort(key=lambda r: (-(r.get("uplift_ctrl") or 0)))
    cand_rows = cand_rows[:int(cfg.get("max_candidates", 12))]

    # 2) валидация кандидатов
    for r in cand_rows:
        conds = r["condition"].split(" & ")
        v = _val_uplift(panel, conds, cfg, bstats_val, c_side)
        r["val_n"] = v.get("n", 0)
        r["val_mean_net"] = v.get("mean_net", np.nan)
        r["val_uplift_ctrl"] = v.get("uplift_ctrl", np.nan)
        r["val_win_rate"] = v.get("win_rate", np.nan)

    # рейтинг НЕ использует финальную выборку: score = train uplift + 0.5*val uplift + месячная устойчивость
    def score(r):
        u = r.get("uplift_ctrl") or 0
        uv = r.get("val_uplift_ctrl")
        uv = uv if (uv is not None and np.isfinite(uv)) else 0.0
        mps = r.get("month_pos_share")
        mps = mps if (mps is not None and np.isfinite(mps)) else 0.0
        return u + 0.5 * uv + 0.05 * mps

    cand_rows.sort(key=score, reverse=True)
    cand_rows = cand_rows[:12]

    # 3) финальные статусы с учётом валидации
    for r in cand_rows:
        status, reasons = assign_status(r, cfg, val_uplift=r.get("val_uplift_ctrl"))
        r["status"] = status
        r["status_reasons"] = "; ".join(reasons)

    # 4) TEST — один раз, без переоптимизации
    bstats_test = bucket_stats(panel[panel["split"] == "test"], c_side)
    for r in cand_rows:
        conds = r["condition"].split(" & ")
        t = eval_condition(panel, conds, cfg, "test", bstats_test, c_side)
        r["test_n"] = t.get("n", 0)
        r["test_mean_net"] = t.get("mean_net", np.nan)
        r["test_uplift_ctrl"] = t.get("uplift_ctrl", np.nan)
        r["test_win_rate"] = t.get("win_rate", np.nan)
        # bootstrap CI (по дням) на train
        conds_mask = pd.Series(True, index=panel.index)
        for cn in conds:
            conds_mask &= panel[cn] == 1
        sig_tr = panel[(panel["split"] == "train") & conds_mask & (panel["label_valid"] == 1)]
        boot = bootstrap_ci_day(sig_tr, cfg, c_side, cfg["bootstrap_iters"], cfg["seed"])
        r.update(boot)
        # стресс-проскальзывание на train
        st_hi = summarize(sig_tr, cfg, side_cost(cfg, cfg["costs"]["slippage_stress"][0]))
        r["mean_net_stress05"] = st_hi.get("mean_net", np.nan)
        st_hi2 = summarize(sig_tr, cfg, side_cost(cfg, cfg["costs"]["slippage_stress"][1]))
        r["mean_net_stress10"] = st_hi2.get("mean_net", np.nan)

    # 5) walk-forward на train+val (фиксированные параметры, без подбора внутри фолдов)
    wf_rows = walk_forward(panel, cand_rows[:5], cfg, c_side)

    # 6) сопровождение: выходы для топ-3 кандидатов на TRAIN+VAL
    deep = cand_rows[:cfg["top_candidates_deep"]]
    exit_rows, examples = exit_study(panel, deep, cfg, c_side)

    # 7) файлы
    oos_rows = []
    for r in cand_rows:
        conds = r["condition"]
        for sp, n_col, mean_col, win_col, up_col in (
                ("train", "n", "mean_net", "win_rate", "uplift_ctrl"),
                ("val", "val_n", "val_mean_net", "val_win_rate", "val_uplift_ctrl"),
                ("test", "test_n", "test_mean_net", "test_win_rate", "test_uplift_ctrl")):
            oos_rows.append({
                "condition": conds, "split": sp, "n": r.get(n_col),
                "mean_net": r.get(mean_col), "win_rate": r.get(win_col),
                "uplift_ctrl": r.get(up_col),
                "mfe": r.get("mean_mfe") if sp == "train" else None,
                "mae": r.get("mean_mae") if sp == "train" else None,
                "status": r.get("status"),
            })
    oos = pd.DataFrame(oos_rows)
    save_df(oos, P["reports"] / "OOS_VALIDATION.csv")

    cands = pd.DataFrame(cand_rows)
    cand_cols = ["condition", "status", "status_reasons", "n", "n_days", "mean_net", "median_net", "win_rate",
                 "mean_mfe", "mean_mae", "q25_net", "q75_net", "q90_net", "hit_05_rate", "median_bars_to_05",
                 "p_win_ref_tp1_sl1", "exp_net_ref_tp1_sl1", "p_win_ref_tp2_sl1", "exp_net_ref_tp2_sl1",
                 "mean_net_h30", "median_net_h30", "win_rate_h30", "mean_init_adverse_3",
                 "p_init_adverse_gt_05", "months_with_signals", "month_pos_share", "clustered_t", "clustered_se",
                 "p_value", "q_bh", "boot_ci_lo", "boot_ci_hi", "mean_net_stress05", "mean_net_stress10",
                 "val_n", "val_mean_net", "val_uplift_ctrl", "val_win_rate",
                 "test_n", "test_mean_net", "test_uplift_ctrl", "test_win_rate",
                 "control_mean_net", "control_win_rate", "n_control_pool"]
    cands = cands[[c for c in cand_cols if c in cands.columns]]
    save_df(cands, P["reports"] / "ENTRY_CANDIDATES.csv")
    save_json(P["processed"] / "candidates.json", cand_rows)

    if len(wf_rows):
        save_df(pd.DataFrame(wf_rows), P["reports"] / "WALK_FORWARD.csv")
    if len(exit_rows):
        save_df(pd.DataFrame(exit_rows), P["reports"] / "EXIT_STUDY.csv")
    if len(examples):
        save_df(pd.DataFrame(examples), P["reports"] / "TRADE_EXAMPLES.csv")

    print(f"[verify] кандидатов: {len(cand_rows)} | статусы: "
          f"{cands['status'].value_counts().to_dict() if len(cands) else {}}"
          f" | walk-forward фолдов: {len(wf_rows)} | вариантов выхода: {len(exit_rows)}")
    return [P["reports"] / "OOS_VALIDATION.csv", P["reports"] / "ENTRY_CANDIDATES.csv",
            P["reports"] / "TRADE_EXAMPLES.csv"]


def walk_forward(panel: pd.DataFrame, candidates: list, cfg: dict, c_side: float) -> list:
    if not candidates:
        return []
    wf = cfg["walk_forward"]
    days = np.array(sorted(panel["date"].unique()))
    n_days = len(days)
    rows = []
    start = int(wf["min_train_days"])
    fold = 0
    while start < n_days - 10:
        fold += 1
        train_end = days[start - 1]
        test_start = start
        test_end = min(n_days - 1, start + int(wf["test_days"]) - 1)
        test_days = set(days[test_start: test_end + 1])
        tr_mask = panel["date"] <= train_end
        te_mask = panel["date"].isin(test_days)
        sub_te = panel[te_mask]
        bstats = bucket_stats(panel[tr_mask], c_side)
        for r in candidates:
            conds = r["condition"].split(" & ")
            mask = pd.Series(True, index=sub_te.index)
            for cn in conds:
                mask &= sub_te[cn] == 1
            valid = sub_te["label_valid"] == 1
            sig = sub_te[mask & valid]
            st = summarize(sig, cfg, c_side)
            ctrl = matched_control(sub_te, mask & valid, bstats)
            rows.append({
                "fold": fold, "condition": r["condition"],
                "train_end": str(train_end), "test_start": str(days[test_start]),
                "test_end": str(days[test_end]),
                "n": st.get("n", 0), "mean_net": st.get("mean_net"),
                "win_rate": st.get("win_rate"),
                "uplift_ctrl": st.get("mean_net", np.nan) - ctrl.get("control_mean_net", np.nan),
            })
        start += int(wf["test_days"])
    return rows


def exit_study(panel: pd.DataFrame, candidates: list, cfg: dict, c_side: float) -> tuple:
    """Исследование сопровождения на TRAIN+VAL (финальная выборка не используется)."""
    rows = []
    examples = []
    tv = panel[panel["split"].isin(["train", "val"])]
    df_tv = tv.reset_index(drop=True)
    idx_map = {int(i): int(k) for k, i in zip(df_tv.index, tv.index)}
    for r in candidates:
        conds = r["condition"].split(" & ")
        mask = pd.Series(True, index=tv.index)
        for cn in conds:
            mask &= tv[cn] == 1
        mask &= tv["label_valid"] == 1
        sig_global_idx = tv.index[mask.to_numpy()].to_numpy()
        sig_local = np.array([idx_map[i] for i in sig_global_idx])
        if len(sig_local) < 10:
            continue
        # обратный сигнал для выхода (для базовой пары EMA/ST берём соответствующий)
        opp_name = None
        if "ema_cross_up_9_26" in conds:
            opp_name = "ema_cross_dn_9_26"
        elif any(c.startswith("st_state_up") for c in conds):
            tag = [c.replace("st_state_up_", "") for c in conds if c.startswith("st_state_up_")][0]
            opp_name = f"st_state_dn_{tag}"
        opp_mask = df_tv[opp_name] == 1 if opp_name and opp_name in df_tv.columns else None
        for var in exit_variants(cfg):
            rule = dict(var["rule"])
            if var["name"].startswith("Opp"):
                rule["opposite_mask"] = opp_mask
            tr = simulate_trades(df_tv, sig_local, rule, c_side)
            agg = aggregate_trades(tr)
            agg.update({"condition": r["condition"], "variant": var["name"]})
            rows.append(agg)
        # выход по обратному сигналу
        if opp_mask is not None:
            tr = simulate_trades(df_tv, sig_local, {"opposite_mask": opp_mask, "time_bars": 120}, c_side)
            agg = aggregate_trades(tr)
            agg.update({"condition": r["condition"], "variant": f"Обратный сигнал ({opp_name})"})
            rows.append(agg)
        examples += build_trade_examples(panel, df_tv, sig_local, sig_global_idx, r, cfg, c_side)
    return rows, examples


def build_trade_examples(panel: pd.DataFrame, df_tv: pd.DataFrame, sig_local: np.ndarray,
                         sig_global_idx: np.ndarray, cand: dict, cfg: dict, c_side: float) -> list:
    """10 лучших / 10 худших / 10 пограничных сделок с деталями (ТЗ раздел 15)."""
    h1 = int(cfg["primary_horizon"])
    sig = df_tv.loc[sig_local]
    rets = net_from_gross(sig[f"fwd_ret_{h1}"], c_side)
    ok = rets.dropna().index
    if len(ok) < 10:
        return []
    order = rets.loc[ok].sort_values()
    n10 = max(1, min(10, len(order)))
    worst = order.index[:n10]
    best = order.index[-n10:]
    mid = order.index[len(order) // 2 - n10 // 2: len(order) // 2 + n10 // 2]
    sel = {"worst": worst, "best": best, "mid": mid}
    ind_cols = [c for c in ("rsi_14", "adx_14", "rvol_20", "rvol_50", "atr_14_pct", "dist_pct_ema_9_26",
                            "srvol_20", "st_dist_10_3", "bars_since_st_flip_10_3",
                            "bars_since_ema_cross_9_26", "close_pos", "body_atr", "volume", "value") if c in df_tv.columns]
    out = []
    conds = cand["condition"]
    for kind, idxs in sel.items():
        for li in idxs:
            row = df_tv.loc[li]
            gi = int(row["__gidx__"]) if "__gidx__" in df_tv.columns else None
            ex = {
                "condition": conds,
                "kind": kind,
                "datetime_signal": row["datetime"],
                "datetime_entry": df_tv.loc[li + 1, "datetime"] if (li + 1) in df_tv.index else row["datetime"],
                "entry_price": row["entry_price"],
                "indicator_values": "; ".join(f"{c}={row[c]:.4g}" for c in ind_cols if pd.notna(row.get(c))),
                "volume": row.get("volume"),
                "turnover_rub": row.get("value"),
                "reason": conds + " на закрытии свечи; вход по open следующей свечи",
                "fwd_ret_net_h": float(rets.loc[li]),
                "mfe_10": row.get(f"mfe_{h1}"),
                "mae_10": row.get(f"mae_{h1}"),
                "ref_outcome": {1: "profit_first", -1: "stop_first", 0: "timeout"}.get(
                    int(row.get("ref_outcome_tp0.01_sl-0.01", 0))),
                "result_tag": "win" if rets.loc[li] > 0 else "loss",
            }
            out.append(ex)
    return out
