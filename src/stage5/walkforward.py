# -*- coding: utf-8 -*-
"""Прогон кандидатов, walk-forward (ТЗ п.14), чувствительность к издержкам (п.17),
качество точки входа (п.18) и категории кандидатов (п.20)."""
import numpy as np
import pandas as pd

from .engine import Engine
from .candidates import EXIT_VARIANTS, select_variant
from .metrics import metrics_from_trades


def label_split(ts, split_bounds):
    d = pd.Timestamp(ts).date()
    for lab, (d0, d1) in split_bounds.items():
        if d0 <= d <= d1:
            return lab
    return "OOS"


def run_all_candidates(df_real, signals_by_cand, cost, cap_cfg):
    eng = Engine(df_real, cost, cap_cfg)
    results = {}
    statuses = {}
    for cid, sigs in signals_by_cand.items():
        for vname, ecfg in EXIT_VARIANTS.items():
            trades, status = eng.run(sigs, ecfg, cand_id=cid, strat_name=f"{cid}_{vname}")
            trades["variant"] = vname
            results[(cid, vname)] = trades
            statuses[(cid, vname)] = status
    return results, statuses


def variant_summary(results, split_bounds, initial_capital):
    rows = []
    for (cid, vname), tr in results.items():
        tr = tr.copy()
        if len(tr):
            tr["data_split"] = tr["entry_time"].map(lambda t: label_split(t, split_bounds))
        for split in ["ALL", "IS", "VAL", "OOS"]:
            t = tr if split == "ALL" else (tr[tr["data_split"] == split] if len(tr) else tr)
            m = metrics_from_trades(t, initial_capital=initial_capital)
            rows.append({"candidate_id": cid, "variant": vname, "split": split,
                         "n_trades": m.get("n_trades", 0),
                         "net_pnl": m.get("net_pnl_total", 0.0),
                         "gross_pnl": m.get("gross_pnl_total", 0.0),
                         "win_rate": m.get("win_rate", np.nan),
                         "profit_factor": m.get("profit_factor", np.nan),
                         "avg_net_ret_per_trade": m.get("avg_net_ret_per_trade", np.nan),
                         "median_net_ret_per_trade": m.get("median_net_ret_per_trade", np.nan),
                         "max_drawdown_pct": m.get("max_drawdown_pct", np.nan),
                         "avg_holding_minutes": m.get("avg_holding_minutes", np.nan)})
    return pd.DataFrame(rows)


def walk_forward(results, real_dates, n_windows=6, min_trades_select=30,
                 initial_capital=1_000_000.0):
    """WF: окно = сегмент торговых дней. Выбор варианта для окна - по всем сделкам
    ДО начала окна (каузально). Окно 1 - BASE (нет прошлых данных).
    Приближение: сделки одного полного прогона, срез по дате входа.
    Позиции, открытые на границе окна, относятся к окну входа."""
    dates = sorted(real_dates)
    edges = [dates[int(len(dates) * i / n_windows)] for i in range(n_windows)] + [dates[-1]]
    rows = []
    selected_log = []
    for w in range(n_windows):
        w0, w1 = edges[w], edges[w + 1] if w + 1 < n_windows + 1 else dates[-1]
        w1 = edges[w + 1]
        past_end = w0  # сделки до начала окна
        for cid in sorted(set(k[0] for k in results.keys())):
            # выбор варианта на прошлых данных
            stats_rows = []
            for vname in EXIT_VARIANTS:
                tr = results.get((cid, vname))
                if tr is None or len(tr) == 0:
                    stats_rows.append({"variant": vname, "n_trades": 0,
                                       "avg_net_ret_per_trade": np.nan})
                    continue
                past = tr[pd.to_datetime(tr["entry_time"]).dt.date < past_end]
                m = metrics_from_trades(past, initial_capital=initial_capital)
                stats_rows.append({"variant": vname, "n_trades": m.get("n_trades", 0),
                                   "avg_net_ret_per_trade": m.get("avg_net_ret_per_trade", np.nan)})
            vs = pd.DataFrame(stats_rows)
            sel = select_variant(vs, min_trades=min_trades_select) if w > 0 else "BASE"
            selected_log.append({"window": w, "candidate_id": cid, "selected_variant": sel})
            tr = results.get((cid, sel))
            if tr is None or len(tr) == 0:
                rows.append({"window": w, "candidate_id": cid, "variant": sel,
                             "n_trades": 0, "net_pnl": 0.0, "profit_factor": np.nan,
                             "max_drawdown_pct": np.nan, "avg_net_ret_per_trade": np.nan,
                             "win_rate": np.nan})
                continue
            inw = tr[(pd.to_datetime(tr["entry_time"]).dt.date >= w0) &
                     (pd.to_datetime(tr["entry_time"]).dt.date <= w1)]
            m = metrics_from_trades(inw, initial_capital=initial_capital)
            rows.append({"window": w, "candidate_id": cid, "variant": sel,
                         "n_trades": m.get("n_trades", 0),
                         "net_pnl": m.get("net_pnl_total", 0.0),
                         "profit_factor": m.get("profit_factor", np.nan),
                         "max_drawdown_pct": m.get("max_drawdown_pct", np.nan),
                         "avg_net_ret_per_trade": m.get("avg_net_ret_per_trade", np.nan),
                         "win_rate": m.get("win_rate", np.nan)})
    wf = pd.DataFrame(rows)
    sel_df = pd.DataFrame(selected_log)
    stab = wf.groupby("candidate_id").agg(
        n_windows=("window", "nunique"),
        profitable_windows=("net_pnl", lambda s: int((s > 0).sum())),
        total_windows=("net_pnl", "size"),
        wf_net_pnl=("net_pnl", "sum"),
        wf_avg_ret_per_trade=("avg_net_ret_per_trade", "mean"),
    ).reset_index()
    return wf, sel_df, stab, edges


def cost_sensitivity(df_real, signals_by_cand, selected_variant, cap_cfg):
    """4 сценария издержек для BASE и выбранного варианта каждого кандидата."""
    rows = []
    for scen, cost in [("no_costs", dict(fee=0.0, slip=0.0)),
                       ("base", dict(fee=0.0005, slip=0.0002)),
                       ("high_slip", dict(fee=0.0005, slip=0.0004)),
                       ("stress", dict(fee=0.0005, slip=0.0006))]:
        eng = Engine(df_real, cost, cap_cfg)
        for cid, sigs in signals_by_cand.items():
            for vname in ["BASE", selected_variant.get(cid, "BASE")]:
                trades, _ = eng.run(sigs, EXIT_VARIANTS[vname], cand_id=cid, strat_name=f"{cid}_{vname}")
                m = metrics_from_trades(trades, initial_capital=cap_cfg["initial"])
                rows.append({"scenario": scen, "candidate_id": cid, "variant": vname,
                             "n_trades": m.get("n_trades", 0),
                             "gross_pnl": m.get("gross_pnl_total", 0.0),
                             "net_pnl": m.get("net_pnl_total", 0.0),
                             "net_return_pct": m.get("net_return_pct_total", 0.0),
                             "avg_net_ret_per_trade": m.get("avg_net_ret_per_trade", np.nan),
                             "profit_factor": m.get("profit_factor", np.nan)})
    return pd.DataFrame(rows)


def entry_quality(df_real, trades_by_cand):
    """Что происходило после входа (ТЗ п.18) - по сделкам BASE."""
    ts5 = df_real["ts"].values.astype("datetime64[m]")
    h5 = df_real["h"].values.astype(float)
    l5 = df_real["l"].values.astype(float)
    c5 = df_real["c"].values.astype(float)
    d5 = df_real["date"].values
    last_idx = {}
    for j, d in enumerate(d5):
        last_idx[d] = j
    rows = []
    horizons = [5, 15, 30, 60, 120]
    for cid, tr in trades_by_cand.items():
        if tr is None or len(tr) == 0:
            continue
        agg = {f"mfe_{H}": [] for H in horizons}
        agg.update({f"mae_{H}": [] for H in horizons})
        t_first_pos, t_first_neg = [], []
        hit = {x: [] for x in [0.5, 1.0, 1.5, 2.0]}
        imm_adverse, be_reached = [], []
        for _, t in tr.iterrows():
            i0 = np.searchsorted(ts5, np.datetime64(pd.Timestamp(t["entry_time"]), "m"), side="left")
            dl = last_idx.get(pd.Timestamp(t["exit_time"]).date())
            if dl is None or i0 >= len(ts5):
                continue
            i1 = min(dl + 1, i0 + 48)  # до 240 минут
            if i1 <= i0:
                continue
            ee = float(t["entry_price_exec"]) if "entry_price_exec" in tr.columns else float(t["entry_price"])
            hh, ll = h5[i0:i1], l5[i0:i1]
            for H in horizons:
                k = min(int(H // 5), len(hh))
                if k == 0:
                    continue
                agg[f"mfe_{H}"].append((hh[:k].max() - ee) / ee)
                agg[f"mae_{H}"].append((ll[:k].min() - ee) / ee)
            # первый тик против/за
            fp = np.nonzero(hh > ee)[0]
            fn = np.nonzero(ll < ee)[0]
            t_first_pos.append(int(fp[0]) * 5 if len(fp) else np.nan)
            t_first_neg.append(int(fn[0]) * 5 if len(fn) else np.nan)
            imm_adverse.append(1.0 if len(fn) and fn[0] == 0 else 0.0)
            mfe_all = (hh.max() - ee) / ee
            mae_all = (ll.min() - ee) / ee
            be_reached.append(1.0 if (hh.max() >= ee) and (ll.min() <= ee) else
                              1.0 if mfe_all >= 0 else 0.0)
            for x in hit:
                hit[x].append(1.0 if mfe_all >= x / 100 else 0.0)
        rows.append({"candidate_id": cid, "n": len(t_first_pos),
                     "median_mfe_5": np.median(agg["mfe_5"]) if agg["mfe_5"] else np.nan,
                     "median_mfe_15": np.median(agg["mfe_15"]) if agg["mfe_15"] else np.nan,
                     "median_mfe_30": np.median(agg["mfe_30"]) if agg["mfe_30"] else np.nan,
                     "median_mfe_60": np.median(agg["mfe_60"]) if agg["mfe_60"] else np.nan,
                     "median_mfe_120": np.median(agg["mfe_120"]) if agg["mfe_120"] else np.nan,
                     "median_mae_5": np.median(agg["mae_5"]) if agg["mae_5"] else np.nan,
                     "median_mae_15": np.median(agg["mae_15"]) if agg["mae_15"] else np.nan,
                     "median_mae_30": np.median(agg["mae_30"]) if agg["mae_30"] else np.nan,
                     "median_mae_60": np.median(agg["mae_60"]) if agg["mae_60"] else np.nan,
                     "median_mae_120": np.median(agg["mae_120"]) if agg["mae_120"] else np.nan,
                     "median_time_to_first_pos_min": np.nanmedian(t_first_pos),
                     "median_time_to_first_neg_min": np.nanmedian(t_first_neg),
                     "share_immediate_adverse": np.mean(imm_adverse),
                     "share_hit_0_5": np.mean(hit[0.5]), "share_hit_1_0": np.mean(hit[1.0]),
                     "share_hit_1_5": np.mean(hit[1.5]), "share_hit_2_0": np.mean(hit[2.0])})
    return pd.DataFrame(rows)


def grade_candidates(var_sum, cost_sens, wf_stab, research_res, min_trades=30):
    """Категории A-E (ТЗ п.20). Возвращает DataFrame с категорией и обоснованием."""
    rows = []
    cs = cost_sens[cost_sens["scenario"] == "base"]
    stress = cost_sens[cost_sens["scenario"] == "stress"]
    nc = cost_sens[cost_sens["scenario"] == "no_costs"]
    for cid in sorted(var_sum["candidate_id"].unique()):
        vs = var_sum[(var_sum["candidate_id"] == cid) & (var_sum["split"] == "ALL")]
        if len(vs) == 0:
            continue
        vs = vs.iloc[0]
        n = int(vs["n_trades"])
        net = float(vs["net_pnl"])
        gross = float(vs["gross_pnl"])
        pf = vs["profit_factor"]
        reasons = []
        if n < min_trades:
            cat = "E"
            reasons.append(f"сделок {n} < {min_trades} - оценка ненадёжна")
        elif net > 0:
            w = wf_stab[wf_stab["candidate_id"] == cid]
            prof_share = float(w["profitable_windows"].sum() / max(w["total_windows"].sum(), 1)) if len(w) else 0.0
            st = stress[(stress["candidate_id"] == cid) & (stress["variant"] == vs["variant"])]
            st_net = float(st["net_pnl"].iloc[0]) if len(st) else np.nan
            # доля крупнейшей сделки в чистой прибыли
            if prof_share >= 0.5 and st_net > 0:
                cat = "A"
                reasons.append("чистый плюс, устойчивость по окнам WF, стресс-издержки выдержаны")
                reasons.append("ВАЖНО: независимой проверки нет (история ранее просматривалась) - статус исторический")
            else:
                cat = "B"
                reasons.append(f"чистый плюс, но устойчивость ограничена: прибыльных окон {prof_share:.0%}, стресс-чистый {st_net:.0f}")
        elif gross > 0:
            cat = "C"
            reasons.append("валовое преимущество есть, но после издержек результат отрицательный")
        else:
            # сравнение с контролем из исследовательской части
            rr = research_res[(research_res["family"].str.startswith(tuple(
                ["H1", "H2", "H3", "H4", "H5", "H6", "H8"])))] if research_res is not None else pd.DataFrame()
            cat = "D"
            reasons.append("результат не лучше нуля до издержек; статистического преимущества нет")
        rows.append({"candidate_id": cid, "category": cat, "n_trades": n,
                     "variant": vs["variant"], "net_pnl": net, "gross_pnl": gross,
                     "profit_factor": pf, "reasons": "; ".join(reasons)})
    return pd.DataFrame(rows)
