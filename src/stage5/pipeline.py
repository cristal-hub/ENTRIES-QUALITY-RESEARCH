# -*- coding: utf-8 -*-
"""Оркестратор Stage 5: полный прогон всех расчётов.

Возвращает namespace со всеми артефактами для отчётов и графиков.
"""
import os
import time
import numpy as np
import pandas as pd

from .common import load_candles, build_calendar, build_segments, load_config, session_labels
from .agg import build_all_timeframes
from .quality import run_quality_checks
from .movements import (threshold_scan_days, daily_fresh_counts, tf_candle_stats,
                        mfe_mae_after_bar, build_days)
from .research import (prepare_pools, detect_all, add_outcomes, assign_splits,
                       run_family_stats, apply_verdicts, h7_analysis)
from .hypotheses import Market5m
from .candidates import build_signals, candidate_meta, CANDIDATE_SPECS, EXIT_VARIANTS, select_variant
from .walkforward import (run_all_candidates, variant_summary, walk_forward,
                          cost_sensitivity, entry_quality, grade_candidates, label_split)
from .metrics import metrics_from_trades, monthly_table, period_breakdown


class Stage5Results:
    pass


def run_pipeline(cfg, prev_samples=None, log=print):
    t_start = time.time()
    R = Stage5Results()
    R.cfg = cfg

    # 1. Данные и качество
    df = load_candles(cfg["data"]["path"])
    q, real_dates = run_quality_checks(df, cfg, prev_samples=prev_samples)
    R.quality = q
    df_real = df[df["date"].isin(set(real_dates))].reset_index(drop=True)
    R.df_real = df_real
    R.real_dates = real_dates
    log(f"[1/8] данные: {len(df)} строк, реальных дней: {len(real_dates)}")

    # 2. Агрегация ТФ
    seg_df, seg = build_segments(df_real)
    tfs_bars = build_all_timeframes(df_real, seg_df)
    R.bars = tfs_bars
    R.seg_df = seg_df.assign(label=session_labels(seg_df))
    log(f"[2/8] ТФ построены: " + ", ".join(f"{tf}:{len(b)}" for tf, b in tfs_bars.items()))

    # 3. Масштаб движений
    days = build_days(df_real)
    R.threshold_scan = threshold_scan_days(days)
    R.fresh_per_session = daily_fresh_counts(days)
    R.tf_stats = {}
    R.tf_runs = {}
    for tf, b in tfs_bars.items():
        st, runs, bb = tf_candle_stats(b, tf)
        R.tf_stats[tf] = st
        R.tf_runs[tf] = runs
        R.tf_bars_clean = bb
    R.mfe_mae = {tf: mfe_mae_after_bar(b, df_real, tf=tf) for tf, b in tfs_bars.items()}
    log("[3/8] масштаб движений готов")

    # 4. Гипотезы и исходы
    pools = prepare_pools(tfs_bars)
    R.pools = pools
    events = detect_all(pools, df_real)
    mk = Market5m(df_real)
    events = add_outcomes(events, mk)
    events, split_info = assign_splits(events, real_dates,
                                       cfg["splits"]["is_frac"], cfg["splits"]["val_frac"])
    R.events = events
    R.split_info = split_info
    R.market5m = mk
    log(f"[4/8] события: {len(events)}")

    # 5. Статистика семей
    res, pairs = run_family_stats(events, pools, mk, cfg)
    res = apply_verdicts(res, cfg)
    R.hyp_res = res
    R.hyp_pairs = pairs
    R.h7 = h7_analysis(events)
    log("[5/8] статистика гипотез готова")

    # 6. Кандидаты и прогон движка
    signals = build_signals(events)
    R.signals = signals
    R.cand_meta = pd.DataFrame(candidate_meta())
    cap_cfg = cfg["capital"]
    results, statuses = run_all_candidates(df_real, signals,
                                           dict(fee=cfg["costs"]["fee"], slip=cfg["costs"]["slip"]),
                                           cap_cfg)
    R.results = results
    R.statuses = statuses
    log(f"[6/8] прогон движка: {len(results)} конфигураций")

    # границы сплитов для разметки сделок
    dates = sorted(real_dates)
    n = len(dates)
    i_is = int(n * cfg["splits"]["is_frac"])
    i_val = int(n * (cfg["splits"]["is_frac"] + cfg["splits"]["val_frac"]))
    R.split_bounds = {
        "IS": (dates[0], dates[i_is - 1]),
        "VAL": (dates[i_is], dates[i_val - 1]),
        "OOS": (dates[i_val], dates[-1]),
    }
    var_sum = variant_summary(results, R.split_bounds, cap_cfg["initial"])
    R.variant_summary = var_sum

    # выбор варианта сопровождения: только IS+VAL
    sel_rows = []
    for cid in sorted(set(k[0] for k in results.keys())):
        rows_v = []
        for vname in EXIT_VARIANTS:
            tr = results[(cid, vname)].copy()
            if len(tr):
                tr["data_split"] = tr["entry_time"].map(lambda t: label_split(t, R.split_bounds))
                tr = tr[tr["data_split"].isin(["IS", "VAL"])]
            m = metrics_from_trades(tr, initial_capital=cap_cfg["initial"])
            rows_v.append({"candidate_id": cid, "variant": vname,
                           "n_trades": m.get("n_trades", 0),
                           "avg_net_ret_per_trade": m.get("avg_net_ret_per_trade", np.nan),
                           "net_pnl": m.get("net_pnl_total", 0.0)})
        vsel = pd.DataFrame(rows_v)
        chosen = select_variant(vsel, min_trades=cfg["walkforward"]["min_trades_select"])
        sel_rows.append({"candidate_id": cid, "selected_variant": chosen})
    R.selection = pd.DataFrame(sel_rows)
    R.selected_variant = dict(zip(R.selection["candidate_id"], R.selection["selected_variant"]))
    log("[7/8] выбор вариантов сопровождения: " +
        ", ".join(f"{k}:{v}" for k, v in R.selected_variant.items()))

    # 7. Walk-forward, издержки, качество входа
    wf, sel_log, wf_stab, wf_edges = walk_forward(
        results, real_dates,
        n_windows=cfg["walkforward"]["n_windows"],
        min_trades_select=cfg["walkforward"]["min_trades_select"],
        initial_capital=cap_cfg["initial"])
    R.wf = wf
    R.wf_selection_log = sel_log
    R.wf_stability = wf_stab
    R.wf_edges = wf_edges
    R.cost_sens = cost_sensitivity(df_real, signals, R.selected_variant, cap_cfg)
    base_trades = {cid: results[(cid, "BASE")] for cid in sorted(set(k[0] for k in results.keys()))}
    R.entry_quality = entry_quality(df_real, base_trades)
    R.grades = grade_candidates(var_sum, R.cost_sens, R.wf_stability, res,
                                min_trades=cfg["walkforward"]["min_trades_select"])
    log("[7/8] walk-forward / издержки / качество входа готовы")

    # 8. Журнал сделок (полный)
    journals = []
    for (cid, vname), tr in results.items():
        t = tr.copy()
        if len(t):
            t["data_split"] = t["entry_time"].map(lambda x: label_split(x, R.split_bounds))
            t["walk_forward_window"] = t["entry_time"].map(lambda x: _wf_window(x, wf_edges))
        journals.append(t)
    R.journal = pd.concat(journals, ignore_index=True) if journals else pd.DataFrame()

    # не исполненные сигналы
    unexec = []
    for (cid, vname), st in statuses.items():
        if vname != "BASE":
            continue
        s = st.copy()
        s["candidate_id"] = cid
        unexec.append(s[s["status"] != "filled"])
    R.unexecuted = pd.concat(unexec, ignore_index=True) if unexec else pd.DataFrame()

    log(f"[8/8] пайплайн завершён за {round(time.time()-t_start,1)} c")
    return R


def _wf_window(ts, edges):
    d = pd.Timestamp(ts).date()
    for w in range(len(edges) - 1):
        if edges[w] <= d <= edges[w + 1]:
            return w
    return len(edges) - 2
