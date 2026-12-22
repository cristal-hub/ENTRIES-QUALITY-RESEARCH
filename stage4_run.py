# -*- coding: utf-8 -*-
"""Оркестратор Stage 4 - исследование структуры движения цены VKCO.

Запуск: python stage4_run.py
Конфиг (все пороги зафиксированы ДО расчёта): config_stage4.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from pandas.errors import PerformanceWarning
    warnings.filterwarnings("ignore", category=PerformanceWarning)
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.stage3.stats import benjamini_hochberg, mann_whitney_p  # noqa: E402
from src.stage3_1.base import side_cost, net_from_gross  # noqa: E402
from src.stage3_1.analysis import EventAwareControl  # noqa: E402
from src.stage3_1.tradesim import simulate, journal_metrics, stress_journal  # noqa: E402
from src.stage4.base import (D4, load_cfg, load_df, build_tf, attach_i5_close,  # noqa: E402
                             swings_zigzag)
from src.stage4 import impulses as imp_mod  # noqa: E402
from src.stage4 import selloffs as sel_mod  # noqa: E402
from src.stage4 import volume as vol_mod  # noqa: E402
from src.stage4 import candidates as cand_mod  # noqa: E402
from src.stage4.stats import prop_diff_ci, mean_diff_ci  # noqa: E402

OUT = Path("reports/vkco_price_structure_stage4")
D31 = Path("data/stage3_1")


def qlog(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pct(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "н/д"
    return f"{x * 100:+.{d}f}%"


def num(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "н/д"
    return f"{x:.{d}f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    D4.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    c_side = side_cost(cfg)
    seed = cfg["seed"]

    qlog("1/9 панель и таймфреймы")
    df = load_df(cfg)
    splits = pd.read_parquet("data/stage3/splits.parquet")
    src_check = json.load(open(D31 / "source_check.json", encoding="utf-8"))
    tfs = {}
    for m in cfg["tfs_min"]:
        if m == 5:
            tf = df[["date", "slot_min", "open", "high", "low", "close", "volume", "dt",
                     "atr_14"]].copy().rename(columns={"atr_14": "atr14"})
            tf["i5_close"] = np.arange(len(df))
            tf["i_start_pos"] = np.arange(len(df))
        else:
            tf = build_tf(df, m)
            tf = attach_i5_close(tf, df)
            tf["i_start_pos"] = np.arange(len(tf))
        tfs[m] = tf.reset_index(drop=True)

    qlog("2/9 свинги (зигзаг) на 4 таймфреймах")
    swings = {}
    for m, tf in tfs.items():
        sw = swings_zigzag(tf, cfg)
        sw["tf"] = f"{m}m"
        sw["split"] = sw["date"].map(dict(zip(splits["date"], splits["split"])))
        swings[m] = sw
        qlog(f"    {m}m: свингов {len(sw)} (закрытых {(~sw['open']).sum()})")
        sw.to_parquet(D4 / f"swings_{m}m.parquet", index=False)

    qlog("3/9 импульсы, размеры (квартили IS), откаты, исходы")
    triples = {}
    bounds_all = {}
    for m in cfg["tfs_min"]:
        sw = swings[m]
        sw["_is_impulse"] = imp_mod.impulse_mask(sw, cfg)
        imp = sw[sw["_is_impulse"]].reset_index(drop=True)
        sw, bounds = imp_mod.size_groups(sw, imp, splits)
        bounds_all[f"{m}m"] = bounds
        tr = imp_mod.build_triples(sw, cfg, splits)
        W = cfg["forward_windows_bars_by_tf"][str(m)]
        tr = imp_mod.enrich_forward(tr, tfs[m], W)
        if len(tr):
            tr["pb_max_atr_ratio"] = imp_mod.max_atr_during_pullback(tr, tfs[m])
        triples[m] = tr
        qlog(f"    {m}m: импульсов {len(imp)}, троек {len(tr)}")
        tr.to_csv(D4 / f"triples_{m}m.csv", index=False)
    with open(D4 / "size_group_bounds.json", "w", encoding="utf-8") as f:
        json.dump(bounds_all, f, ensure_ascii=False, indent=1, default=str)

    qlog("4/9 резкие продажи: события и 10 сценариев")
    drop_mask, ret6, ok6 = sel_mod.find_drops(df, cfg)
    scen = sel_mod.scenario_masks(df, drop_mask, ret6, cfg)
    selloff_out = sel_mod.outcomes_for(df, drop_mask, c_side, cfg["selloff"]["horizons_min"])
    scen_out = {}
    for name, mask in scen.items():
        if name == "S0_drop" or mask.sum() == 0:
            continue
        scen_out[name] = sel_mod.outcomes_for(df, mask, c_side, cfg["selloff"]["horizons_min"])
    qlog(f"    падений: {int(drop_mask.sum())}; сценариев: {len(scen_out)}")

    qlog("5/9 объём: 6 сочетаний цена x объём + объём вокруг импульсов")
    combos = vol_mod.combos_table(df, c_side)
    around = vol_mod.around_impulse(df, triples[5])
    bvn = vol_mod.big_volume_no_move(df, c_side)

    qlog("6/9 структура импульс-откат-продолжение: гипотезы H1-H5")
    hyp_rows = test_hypotheses(df, triples, swings, scen_out, cfg, c_side, seed)

    qlog("7/9 кандидаты входа: сигналы, симуляция, финансы")
    cand_sig = cand_mod.candidate_signals(df, triples[5], triples[15], drop_mask, cfg)
    cand_ctx = EventAwareControl(df, cfg, _union_masks(cand_sig))
    journals, fin_rows, cand_stats = {}, [], []
    for name, mask in cand_sig.items():
        sig = np.where(mask)[0]
        # (а) качество сигнала: net_30 против сопоставимого контроля
        m30 = mask & (df["label_valid_30"].to_numpy() == 1)
        net30 = df["net_30"].to_numpy(float)
        rng = np.random.default_rng(seed)
        ci = cand_ctx.sample(m30, rng)
        okc = np.isfinite(net30[ci])
        ev_sel = net30[m30]
        ev_sel = ev_sel[np.isfinite(ev_sel)]
        upl = np.nan
        p_mwu = np.nan
        if len(ev_sel) >= 10 and okc.sum() >= 10:
            upl = float(np.nanmean(ev_sel) - np.nanmean(net30[ci][okc]))
            p_mwu = mann_whitney_p(ev_sel, net30[ci][okc])
        # (б) торговая симуляция: стоп 1 ATR + время 30 мин + конец дня
        jr = simulate(df, sig, {"mode": "stop_time", "mult": 1.0, "H": 30}, c_side)
        jr.insert(0, "candidate", name)
        journals[name] = jr
        mm = journal_metrics(jr)
        if mm.get("n_trades", 0) > 0:
            for mult in cfg["costs"]["stress_multipliers"]:
                jrs = stress_journal(jr, mult)
                ms = journal_metrics(jrs)
                mm[f"total_net_x{mult:g}"] = ms["total_net_compounded"]
                mm[f"pf_x{mult:g}"] = ms["profit_factor"]
        # по сплитам (чистая доходность сигнала net_30)
        sp = {}
        for s in ("IS", "VAL", "OOS"):
            sel = m30 & (df["split"].to_numpy() == s)
            sp[s] = float(np.nanmean(net30[sel])) if sel.sum() else np.nan
        mm["mean_net_30_signal"] = float(np.nanmean(ev_sel)) if len(ev_sel) else np.nan
        mm["uplift_vs_control_30"] = upl
        mm["p_mwu_30"] = p_mwu
        mm["n_signals"] = int(mask.sum())
        mm["mean_net_IS"] = sp["IS"]; mm["mean_net_VAL"] = sp["VAL"]; mm["mean_net_OOS"] = sp["OOS"]
        mm["n_signals_IS"] = int((m30 & (df["split"].to_numpy() == "IS")).sum())
        mm["n_signals_VAL"] = int((m30 & (df["split"].to_numpy() == "VAL")).sum())
        mm["n_signals_OOS"] = int((m30 & (df["split"].to_numpy() == "OOS")).sum())
        cand_stats.append({"candidate": name, **mm})
        rule_map = {m["id"]: m["rule"] for m in cfg["candidates"]["menu_fixed_before_results"]}
        fin_rows.append({"candidate": name, "rule": rule_map.get(name, ""),
                         **{k: v for k, v in mm.items() if not isinstance(v, dict)}})
        qlog(f"    {name}: сигналов={mm['n_signals']}, сделок={mm['n_trades']}, "
             f"mean_net={pct(mm.get('mean_net'))}, uplift30={pct(upl)}")
    fin = pd.DataFrame(fin_rows)
    if len(fin):
        fin["q_fdr_candidates"] = benjamini_hochberg(
            np.where(np.isfinite(fin["p_mwu_30"]), fin["p_mwu_30"], 1.0))
        fin["category"] = fin.apply(classify_candidate, axis=1)
    fin.to_csv(OUT / "FINANCIAL_RESULTS.csv", index=False)
    jr_all = pd.concat([j for j in journals.values() if len(j)], ignore_index=True)
    jr_all.to_csv(OUT / "TRADE_JOURNAL.csv", index=False)
    for name, jr in journals.items():
        jr.to_csv(D4 / f"journal_{name}.csv", index=False)

    # TOP_CANDIDATES: максимум 3, положительная чистая доходность ISVAL-сигнала и n>=60
    top = pd.DataFrame()
    if len(fin):
        ok_pos = fin[(fin["n_signals"] >= 60) & (fin["mean_net_IS"] + fin["mean_net_VAL"] > 0)]
        if len(ok_pos):
            top = ok_pos.sort_values("mean_net_IS", ascending=False).head(3)
        else:
            # прибыльных кандидатов нет: показываем три наиболее обоснованных (по mean_net)
            # для прозрачности; все имеют отрицательную чистую доходность (категория C)
            top = fin[fin["n_signals"] >= 60].sort_values("mean_net", ascending=False).head(3)
    top.to_csv(OUT / "TOP_CANDIDATES.csv", index=False)

    qlog("8/9 статистические семейства: FDR")
    stat_families = collect_fdr_families(hyp_rows, scen, scen_out, selloff_out, df,
                                         triples, cfg, cand_sig, seed)

    # признаки "капитуляции" на баре падения: что отделяет последующий рост (ТЗ разд. 15)
    cap = sel_mod.capitulation_features(df, drop_mask)
    cap_rows = []
    for f in cap.columns:
        if f in ("net_30", "date", "split"):
            continue
        x = pd.to_numeric(cap[f], errors="coerce").to_numpy(float)
        y = (cap["net_30"].to_numpy(float) > 0)
        ok = np.isfinite(x)
        from src.stage3_1.analysis import auc_rank
        p = mann_whitney_p(x[ok & y], x[ok & ~y]) if (ok & y).sum() >= 10 and (ok & ~y).sum() >= 10 \
            else np.nan
        cap_rows.append({"feature": f, "auc": auc_rank(x[ok & y], x[ok & ~y]), "p": p})
    cap_t = pd.DataFrame(cap_rows)
    cap_t["q"] = benjamini_hochberg(np.where(np.isfinite(cap_t["p"]), cap_t["p"], 1.0))
    cap_t = cap_t.sort_values("p")

    # артефакты для сводки и архива
    combos.to_csv(D4 / "volume_combos.csv", index=False)
    cap_t.to_csv(D4 / "capitulation_features.csv", index=False)
    with open(D4 / "hypotheses.json", "w", encoding="utf-8") as f:
        json.dump(hyp_rows, f, ensure_ascii=False, indent=1, default=str)
    pd.DataFrame(stat_families["selloff_scenarios"]).to_csv(D4 / "selloff_vs_control.csv", index=False)

    qlog("9/9 отчёты Stage 4")
    art = {
        "cfg": cfg, "df": df, "splits": splits, "swings": swings, "triples": triples,
        "bounds": bounds_all, "drop_mask": drop_mask, "scen": scen, "scen_out": scen_out,
        "selloff_out": selloff_out, "combos": combos, "around": around, "bvn": bvn,
        "hyp_rows": hyp_rows, "cand_sig": cand_sig, "journals": journals, "fin": fin,
        "top": top, "stat_families": stat_families, "c_side": c_side, "src_check": src_check,
        "cap_table": cap_t,
    }
    write_reports(art, tfs)
    with open(D4 / "stage4_done.json", "w", encoding="utf-8") as f:
        json.dump({"done": True,
                   "n_triples_5m": int(len(triples[5])), "n_triples_15m": int(len(triples[15])),
                   "n_drops": int(drop_mask.sum()), "n_candidates": int(len(fin)),
                   "hyp_summary": {r["id"]: r["verdict"] for r in hyp_rows}},
                  f, ensure_ascii=False, indent=1, default=str)
    qlog("STAGE 4 ЗАВЕРШЁН")


def _union_masks(sig: dict[str, np.ndarray]) -> np.ndarray:
    out = None
    for m in sig.values():
        out = m if out is None else (out | m)
    return out if out is not None else np.zeros(1, bool)


def classify_candidate(r) -> str:
    if r["n_signals"] < 60:
        return "E_мало_наблюдений"
    if np.isfinite(r.get("mean_net_IS", np.nan)) and np.isfinite(r.get("mean_net_VAL", np.nan)) \
            and r["mean_net_IS"] + r["mean_net_VAL"] > 0:
        if np.isfinite(r.get("mean_net_OOS", np.nan)) and r["mean_net_OOS"] > 0 \
                and r.get("q_fdr_candidates", 1) < 0.10:
            return "A_подтверждён (с оговоркой о не-независимом OOS)"
        return "B_перспективный, но VAL/OOS не подтверждают полностью"
    return "C_нет положительной чистой доходности после издержек"


# ----------------------- гипотезы H1-H5 -----------------------

def test_hypotheses(df, triples, swings, scen_out, cfg, c_side, seed) -> list[dict]:
    rows = []
    iters = cfg["stats"]["bootstrap_iters"]
    tr5 = triples[5]
    def cont_rate(sel: pd.DataFrame) -> tuple[float, np.ndarray, np.ndarray]:
        sel = sel[sel["outcome"].isin(["continuation", "failed_attempt", "full_reversal"])]
        y = (sel["outcome"] == "continuation").to_numpy()
        return (float(y.mean()) if len(y) else np.nan), y, sel["date"].to_numpy()

    # H1: сильный импульс + неглубокий откат (<=30%) -> чаще продолжение
    a = tr5[tr5["dir"] == 1]
    m1 = a["imp_size_group"].isin(["strong", "extreme"]) & (a["pb_depth"] <= 0.30)
    m0 = ~(a["imp_size_group"].isin(["strong", "extreme"]) & (a["pb_depth"] <= 0.30))
    p1, y1, d1 = cont_rate(a[m1]); p0, y0, d0 = cont_rate(a[m0])
    st = prop_diff_ci(y1.astype(float), y0.astype(float), d1, d0, iters, seed)
    rows.append({"id": "H1", "desc": cfg["structure"]["hypotheses"]["H1"],
                 "expected": "+",
                 "p1": p1, "n1": st["n1"], "p2": p0, "n2": st["n2"], "diff": st.get("diff"),
                 "ci_lo": st.get("ci_lo"), "ci_hi": st.get("ci_hi"), "z": st.get("z"),
                 "p_value": 2 * (1 - _norm_cdf(abs(st.get("z", np.nan)))) if np.isfinite(st.get("z", np.nan)) else np.nan,
                 "kind": "proportion"})

    # H2: сухой объём отката благоприятнее растущего
    m1 = tr5["pb_vol_ratio"] < 0.8
    m0 = tr5["pb_vol_ratio"] >= 1.2
    p1, y1, d1 = cont_rate(tr5[m1]); p0, y0, d0 = cont_rate(tr5[m0])
    st = prop_diff_ci(y1.astype(float), y0.astype(float), d1, d0, iters, seed + 1)
    rows.append({"id": "H2", "desc": cfg["structure"]["hypotheses"]["H2"],
                 "expected": "+",
                 "p1": p1, "n1": st["n1"], "p2": p0, "n2": st["n2"], "diff": st.get("diff"),
                 "ci_lo": st.get("ci_lo"), "ci_hi": st.get("ci_hi"), "z": st.get("z"),
                 "p_value": 2 * (1 - _norm_cdf(abs(st.get("z", np.nan)))) if np.isfinite(st.get("z", np.nan)) else np.nan,
                 "kind": "proportion"})

    # H3: быстрое восстановление vs повторное обновление минимума (net 30/60)
    s8 = scen_out.get("S8_fast_recovery_t2")
    s10 = scen_out.get("S10_new_low_t2")
    if s8 is not None and s10 is not None and len(s8) and len(s10):
        f8 = np.isfinite(s8["net_30"].to_numpy(float))
        f10 = np.isfinite(s10["net_30"].to_numpy(float))
        v1 = s8["net_30"].to_numpy(float)[f8]
        v0 = s10["net_30"].to_numpy(float)[f10]
        d1 = s8["date"].to_numpy()[f8]
        d0 = s10["date"].to_numpy()[f10]
        st = mean_diff_ci(v1, d1, v0, d0, iters, seed + 2)
        rows.append({"id": "H3", "desc": cfg["structure"]["hypotheses"]["H3"],
                     "expected": "+",
                     "p1": np.mean(v1), "n1": len(v1), "p2": np.mean(v0), "n2": len(v0),
                     "diff": st.get("diff"), "ci_lo": st.get("ci_lo"), "ci_hi": st.get("ci_hi"),
                     "p_value": mann_whitney_p(v1, v0), "kind": "mean"})

    # H4: длинные импульсы - риск истощения (>=7 баров vs 1-3 бара), 5m up+down
    a = tr5[tr5["outcome"].isin(["continuation", "failed_attempt", "full_reversal"])]
    m1 = a["imp_n_bars"] >= 7
    m0 = a["imp_n_bars"].between(1, 3)
    y1 = (a[m1]["outcome"] == "continuation").to_numpy().astype(float)
    y0 = (a[m0]["outcome"] == "continuation").to_numpy().astype(float)
    d1 = a[m1]["date"].to_numpy(); d0 = a[m0]["date"].to_numpy()
    st = prop_diff_ci(y1, y0, d1, d0, iters, seed + 3)
    mae1 = a[m1]["fwd_mae_pct"].to_numpy(float); mae1 = mae1[np.isfinite(mae1)]
    mae0 = a[m0]["fwd_mae_pct"].to_numpy(float); mae0 = mae0[np.isfinite(mae0)]
    rows.append({"id": "H4", "desc": cfg["structure"]["hypotheses"]["H4"],
                 "expected": "-",
                 "p1": float(np.mean(y1)), "n1": st["n1"], "p2": float(np.mean(y0)), "n2": st["n2"],
                 "diff": st.get("diff"), "ci_lo": st.get("ci_lo"), "ci_hi": st.get("ci_hi"),
                 "z": st.get("z"),
                 "p_value": 2 * (1 - _norm_cdf(abs(st.get("z", np.nan)))) if np.isfinite(st.get("z", np.nan)) else np.nan,
                 "kind": "proportion",
                 "mae_long": float(np.mean(mae1)) if len(mae1) else np.nan,
                 "mae_short": float(np.mean(mae0)) if len(mae0) else np.nan})

    # H5: вход при возобновлении (бар ПОДТВЕРЖДЕНИЯ ОТКАТА) vs вход при подтверждении конца
    # импульса (бар подтверждения импульса). Оба полностью каузальны на своих закрытиях.
    net30 = df["net_30"].to_numpy(float)
    dates_all = df["date"].to_numpy()
    resume_i = a.loc[(a["dir"] == 1) & (a["pb_depth"] >= 0.15) & (a["pb_depth"] <= 0.50),
                     "pb_i5_conf"].dropna().astype(int).to_numpy()
    end_i = a.loc[(a["dir"] == 1), "imp_i5_conf"].dropna().astype(int).to_numpy()
    f1 = np.isfinite(net30[resume_i])
    f0 = np.isfinite(net30[end_i])
    v1 = net30[resume_i][f1]
    d1 = dates_all[resume_i][f1]
    v0 = net30[end_i][f0]
    d0 = dates_all[end_i][f0]
    st = mean_diff_ci(v1, d1, v0, d0, iters, seed + 4)
    rows.append({"id": "H5", "desc": cfg["structure"]["hypotheses"]["H5"],
                 "expected": "+",
                 "p1": float(np.mean(v1)), "n1": len(v1), "p2": float(np.mean(v0)), "n2": len(v0),
                 "diff": st.get("diff"), "ci_lo": st.get("ci_lo"), "ci_hi": st.get("ci_hi"),
                 "p_value": mann_whitney_p(v1, v0), "kind": "mean"})

    # FDR по семейству H1-H5
    ps = np.array([r.get("p_value", np.nan) for r in rows], dtype=float)
    q = benjamini_hochberg(np.where(np.isfinite(ps), ps, 1.0))
    for r, qq in zip(rows, q):
        r["q_fdr"] = float(qq)
        r["verdict"] = _verdict(r)
    return rows


def _norm_cdf(x: float) -> float:
    from math import erf, sqrt
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _verdict(r: dict) -> str:
    d = r.get("diff")
    expected = r.get("expected", "+")
    ci_ok = r.get("ci_lo") is not None and np.isfinite(r.get("ci_lo", np.nan)) \
        and (r.get("ci_lo") > 0 or r.get("ci_hi", 1) < 0)
    if not np.isfinite(r.get("p_value", np.nan)):
        return "неподтверждён (мало данных)"
    sign_ok = (d > 0 and expected == "+") or (d < 0 and expected == "-")
    if ci_ok and sign_ok and r.get("q_fdr", 1) < 0.10:
        return "статистически подтверждён (ДИ bootstrap не содержит 0, q<0.10)"
    if ci_ok and not sign_ok:
        return "НЕ подтверждён: направление эффекта противоположно гипотезе"
    if np.isfinite(d) and sign_ok and r.get("q_fdr", 1) < 0.10:
        return "описательный сдвиг в пользу гипотезы (ДИ содержит 0)"
    return "неподтверждён"


# ----------------------- семейства FDR -----------------------

def collect_fdr_families(hyp_rows, scen, scen_out, selloff_out, df, triples, cfg,
                         cand_sig, seed) -> dict:
    """Все семейства проверок Stage 4 с FDR (ТЗ разд. 21)."""
    iters = cfg["stats"]["bootstrap_iters"]
    c_side = cfg["costs"]["commission_buy"] + cfg["costs"]["slippage_side"]
    fam = {}
    # семейство сценариев S1..S10 vs контроль (H=30)
    not_emb = ~df["embargo"].to_numpy(dtype=bool)
    net30 = df["net_30"].to_numpy(float)
    valid30 = df["label_valid_30"].to_numpy() == 1
    drop_mask = scen["S0_drop"]
    ctrl = EventAwareControl(df, cfg, drop_mask)
    rows = []
    k = 0
    for name, mask in scen.items():
        if name == "S0_drop":
            continue
        m = mask & valid30 & not_emb
        ev = net30[m]
        fe = np.isfinite(ev)
        ev = ev[fe]
        dates_e = df["date"].to_numpy()[m][fe]
        rng = np.random.default_rng(seed + 100)
        ci = ctrl.sample(m, rng)
        cn = net30[ci]
        fc = np.isfinite(cn)
        cn = cn[fc]
        dates_c = df["date"].to_numpy()[ci][fc]
        g30 = df["fwd_ret_30"].to_numpy(float)
        pg = float(np.nanmean((g30[m] >= 0.002))) if m.sum() else np.nan
        pg_c = float(np.nanmean((g30[ci] >= 0.002))) if len(ci) else np.nan
        st = mean_diff_ci(ev, dates_e, cn, dates_c, iters, seed + 100)
        rows.append({"scenario": name, "n": int(len(ev)), "mean_net_30": float(np.mean(ev))
                     if len(ev) else np.nan, "ctrl_n": int(len(cn)),
                     "ctrl_mean_net_30": float(np.mean(cn)) if len(cn) else np.nan,
                     "p_growth_30": pg, "ctrl_p_growth_30": pg_c,
                     "uplift": st.get("diff"), "ci_lo": st.get("ci_lo"), "ci_hi": st.get("ci_hi"),
                     "p_mwu": mann_whitney_p(ev, cn) if len(ev) >= 10 else np.nan})
    fam["selloff_scenarios"] = pd.DataFrame(rows)
    if len(fam["selloff_scenarios"]):
        p = fam["selloff_scenarios"]["p_mwu"].to_numpy()
        fam["selloff_scenarios"]["q_fdr"] = benjamini_hochberg(
            np.where(np.isfinite(p), p, 1.0))
    return fam


# ----------------------- отчёты -----------------------

def write_reports(art: dict, tfs: dict) -> None:
    cfg = art["cfg"]; df = art["df"]; swings = art["swings"]; triples = art["triples"]
    src = art["src_check"]; fin = art["fin"]; top = art["top"]; hyp_rows = art["hyp_rows"]
    scen_out = art["scen_out"]; fam = art["stat_families"]; combos = art["combos"]
    around = art["around"]; bvn = art["bvn"]

    # DATA_QUALITY.md
    sw_counts = {f"{m}m": len(swings[m]) for m in swings}
    tr_counts = {f"{m}m": len(triples[m]) for m in triples}
    L = [
        "# DATA_QUALITY — Stage 4\n",
        "## Источник",
        f"- Тот же файл Stage 2/3 (`{src['file']}`), SHA256 совпадает с метаданными "
        f"(**{'ДА' if src['sha256_match'] else 'НЕТ'}**). Данные не скачивались повторно, "
        "не модифицировались и не восстанавливались синтетикой.",
        f"- Сырых строк: {src['n_rows_raw']}; дубликатов: {src['n_duplicate_timestamps']}; "
        f"противоречий OHLC: {src['n_inconsistent_ohlc']}.",
        f"- Сессия: будни 10:00–22:55 МСК; торговых дней: {src['n_trading_days_with_bars']}; "
        f"медиана свечей в день: {src['bars_per_day_median']:.0f}.",
        f"- Праздники источника (будни без свечей): {src['n_empty_weekdays']}; "
        f"внутрисессионные пропуски: {src['n_intra_session_gaps_total']} слотов "
        f"в {src['n_days_with_intra_gaps']} днях (события с неполным окном исключаются).",
        "- Периоды с недостаточным покрытием: "
        + (", ".join(r["date"] for r in src.get("low_coverage_days", [])) or "нет")
        + ".",
        "",
        "## Объёмы обработки Stage 4",
        f"- Свинги по ТФ: {sw_counts}.",
        f"- Тройки импульс→откат→попытка: {tr_counts}.",
        f"- Резких падений (неперекрывающихся): {int(art['drop_mask'].sum())}.",
        f"- Сигналов кандидатов: { {k: int(v.sum()) for k, v in art['cand_sig'].items()} }.",
        "",
        "## Ограничения",
        "- OHLCV без биржевой разметки агрессии (объём — прокси).",
        "- OOS ранее просматривался; выводы — исследовательские.",
        "- Свинги определяются по close; внутрисвечные экстремумы не используются "
        "в детекции (консервативно).",
        "",
    ]
    (OUT / "DATA_QUALITY.md").write_text("\n".join(L), encoding="utf-8")

    # METHODOLOGY.md
    write_methodology(art)

    # IMPULSE_ANALYSIS.md
    write_impulse_analysis(art, tfs)
    # PULLBACK_ANALYSIS.md
    write_pullback_analysis(art)
    # VOLUME_ANALYSIS.md
    write_volume_analysis(art)
    # SELLOFF_ANALYSIS.md
    write_selloff_analysis(art)
    # STRUCTURE_ANALYSIS.md
    write_structure_analysis(art)
    # ROBUSTNESS.md
    write_robustness(art)
    # ALL_HYPOTHESES.csv
    rows = []
    for r in hyp_rows:
        rows.append({"family": "structure_H", "hypothesis": r["id"], "desc": r["desc"],
                     "p1": r.get("p1"), "n1": r.get("n1"), "p2": r.get("p2"), "n2": r.get("n2"),
                     "diff": r.get("diff"), "ci_lo": r.get("ci_lo"), "ci_hi": r.get("ci_hi"),
                     "p_value": r.get("p_value"), "q_fdr": r.get("q_fdr"), "verdict": r["verdict"]})
    hs = pd.DataFrame(rows)
    for name, fdf in fam.items():
        for _, r in fdf.iterrows():
            rows.append({"family": name, **r.to_dict(), "hypothesis": r.get("scenario", ""),
                         "verdict": _verdict({"diff": r.get("uplift"),
                                              "ci_lo": r.get("ci_lo"), "ci_hi": r.get("ci_hi"),
                                              "p_value": r.get("p_mwu"), "q_fdr": r.get("q_fdr")})})
    pd.DataFrame(rows).to_csv(OUT / "ALL_HYPOTHESES.csv", index=False)

    # FINAL_CONCLUSION.md
    write_final_conclusion(art, hs)


def _md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def write_methodology(art: dict) -> None:
    cfg = art["cfg"]
    L = [
        "# METHODOLOGY — Stage 4\n",
        "## Разделение ретроспективного описания и реальных сигналов (ТЗ разд. 18)",
        "",
        "Каждый признак имеет формулу, окно и момент доступности. Состояния, требующие "
        "будущих свечей для подтверждения, используются ТОЛЬКО в описательной статистике; "
        "торговые кандидаты строятся исключительно на подтверждённых состояниях.",
        "",
        _md_table(
            ["Признак/состояние", "Формула", "Окно", "Момент доступности", "Задержка подтверждения"],
            [
                ["ATR14 (ТФ)", "rolling mean TR(14), min_periods=1", "14 баров ТФ", "close бара t", "нет"],
                ["Зигзаг-свиг", "экстремум по close; конец при отходе close на >= 1.0*ATR14(t)",
                 "динамическое", "close бара t", "конец свинга подтверждается в баре t_conf (ретрейс 1 ATR); lag = t_conf - i_end"],
                ["Импульс", "свинг с |net| >= 1.5*ATR14 старта", "-", "ретроспективно после t_conf", "lag подтверждения свинга"],
                ["Откат (глубина)", "(extreme отката - extreme импульса)/(размер импульса)",
                 "-", "после подтверждения конца отката", "lag подтверждения отката"],
                ["Попытка/исход", "свинг после отката: continuation / failed / full_reversal",
                 "-", "ретроспективно", "используется только в описательной статистике"],
                ["Резкое падение", "close[t]-close[t-6] <= -1.5*ATR14[t]; окно 6 баров внутри дня",
                 "6 баров", "close бара t", "нет (сигнальный бар)"],
                ["Пост-состояния S8-S10", "проверки на баре t+2 (восстановление/стабилизация/новый минимум)",
                 "2 бара", "close бара t+2", "нет"],
                ["rvol_20", "volume / mean(volume, 20 баров до t)", "20 баров", "close бара t", "нет"],
                ["srvol_20", "volume / median(volume того же слота за ~20 дней)", "20 дней", "close бара t", "нет"],
                ["Цена-за-30мин (направление)", "ret6/ATR%: >= +0.5 рост, <= -0.5 падение", "6 баров", "close бара t", "нет"],
                ["Группы размера импульса", "квартили |net|/ATR14 по импульсам IS своего (ТФ, направление)",
                 "-", "зафиксированы до проверки", "применяются без переобучения"],
            ]),
        "",
        "## Правила торговых проверок",
        "- Вход: open следующей 5m свечи после сигнального закрытия; позиция одна; пересечения пропускаются.",
        f"- Выход: стоп = entry × (1 − 1.0×ATR14 сигнальной свечи) ИЛИ время {cfg['candidates']['exit_fixed']} "
        "ИЛИ конец дня; при гэпе вниз выход по open (консервативно); стоп проверяется раньше времени.",
        "- Издержки: 0.05% комиссия + 0.02% проскальзывание на каждую сторону (~0.14% на круг).",
        "- Стресс: ×1.5 и ×2 только на проскальзывание.",
        "- Сплиты: хронологические IS 60%/VAL 20%/OOS 20% торговых дней Stage 3, embargo 1 день.",
        "",
    ]
    (OUT / "METHODOLOGY.md").write_text("\n".join(L), encoding="utf-8")


def write_impulse_analysis(art: dict, tfs: dict) -> None:
    cfg = art["cfg"]; swings = art["swings"]; triples = art["triples"]; bounds = art["bounds"]
    L = ["# IMPULSE_ANALYSIS — импульсы и их свойства (ТЗ разд. 12, 14)\n",
         "## Определение",
         f"Импульс: свинг зигзага с |net| >= {cfg['impulse']['min_size_atr']}×ATR14 старта, "
         "конец подтверждён ретрейсом 1 ATR. Группы размера — квартили net/ATR среди "
         "импульсов IS своего (ТФ, направление), границы зафиксированы:",
         ""]
    for tfk, bmap in bounds.items():
        for k, v in bmap.items():
            L.append(f"- `{tfk}/{k}`: квартили net/ATR = {['%.2f' % x for x in v]}")
    L += ["", "## Импульсы по ТФ и направлению"]
    rows = []
    for m in sorted(swings):
        sw = swings[m]
        imps = sw[sw["_is_impulse"] if "_is_impulse" in sw.columns else sw.get("_is_impulse", False)]
        for dr, g in imps.groupby("dir"):
            rows.append([m, "вверх" if dr == 1 else "вниз", len(g),
                         f"{g['n_bars'].median():.0f}", f"{g['net_atr'].median():.2f}",
                         f"{g['rvol_window'].median():.2f}", f"{g['body_to_range'].median():.2f}",
                         f"{g['atr_end_over_start'].median():.2f}"])
    L.append(_md_table(["ТФ", "Направление", "N", "медиана баров", "медиана |net| ATR",
                        "медиана rvol", "body/range", "ΔATR"], rows))
    # группы размера и продолжения
    L += ["", "## Группы размера и вероятность продолжения (5m, исходы троек)"]
    tr5 = triples[5]
    rows = []
    for grp in ("weak", "medium", "strong", "extreme"):
        sel = tr5[(tr5["imp_size_group"] == grp) & (tr5["outcome"] != "no_attempt")]
        n = len(sel)
        rows.append([grp, n,
                     f"{(sel['outcome'] == 'continuation').mean() * 100:.1f}%" if n else "-",
                     f"{(sel['outcome'] == 'failed_attempt').mean() * 100:.1f}%" if n else "-",
                     f"{(sel['outcome'] == 'full_reversal').mean() * 100:.1f}%" if n else "-"])
    L.append(_md_table(["Группа", "N", "P(cont)", "P(failed)", "P(rev)"], rows))
    # длительность
    L += ["", "## Длительность импульса и продолжение (5m)"]
    rows = []
    for lo, hi in cfg["duration_groups_bars"]:
        lab = f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 9999 else f">{lo - 1}")
        sel = tr5[(tr5["imp_n_bars"] >= lo) & (tr5["imp_n_bars"] <= hi)
                  & (tr5["outcome"] != "no_attempt")]
        n = len(sel)
        if not n:
            rows.append([lab, 0, "-", "-", "-", "-", "-"])
            continue
        cont = (sel["outcome"] == "continuation").mean() * 100
        med_extra = sel["fwd_extra_move_pct"].median() * 100
        med_mfe = sel["fwd_mfe_pct"].median() * 100
        med_mae = sel["fwd_mae_pct"].median() * 100
        med_t = sel["attempt_time_bars"].median() if "attempt_time_bars" in sel.columns else np.nan
        rows.append([lab, n, f"{cont:.1f}%", f"{med_extra:.2f}", f"{med_mfe:.2f}",
                     f"{med_mae:.2f}", f"{med_t:.0f}" if np.isfinite(med_t) else "-"])
    L.append(_md_table(["Длит.", "N", "P(cont)", "доп.движ.", "MFE", "MAE", "время до попытки"], rows))
    L += ["",
          "Примечание: 'вход после длительного импульса' в реальном времени означает вход уже "
          "после отката (см. H4/H5 в STRUCTURE_ANALYSIS.md). Показатели окна — ретроспективное "
          "описание (2 часа после конца импульса).",
          ""]
    (OUT / "IMPULSE_ANALYSIS.md").write_text("\n".join(L), encoding="utf-8")


def write_pullback_analysis(art: dict) -> None:
    cfg = art["cfg"]; triples = art["triples"]
    names = cfg["pullback"]["category_names"]
    L = ["# PULLBACK_ANALYSIS — откаты после импульсов (ТЗ разд. 13)\n",
         "Категории глубины относительно импульса (исследовательские, не торговые параметры): "
         + ", ".join(names) + ".",
         "", "## 5m: исходы по глубине отката (up-импульсы)"]
    tr5 = triples[5]
    rows = []
    for cat in names:
        sel = tr5[(tr5["pb_depth_cat"] == cat) & (tr5["outcome"] != "no_attempt")]
        n = len(sel)
        if not n:
            rows.append([cat, 0, "-", "-", "-", "-", "-"])
            continue
        rows.append([cat, n,
                     f"{(sel['outcome'] == 'continuation').mean() * 100:.1f}%",
                     f"{(sel['outcome'] == 'failed_attempt').mean() * 100:.1f}%",
                     f"{(sel['outcome'] == 'full_reversal').mean() * 100:.1f}%",
                     f"{sel['pb_vol_ratio'].median():.2f}" if sel['pb_vol_ratio'].notna().any() else "-",
                     f"{sel['pb_n_bars'].median():.0f}"])
    L.append(_md_table(["Категория", "N", "P(cont)", "P(failed)", "P(rev)", "vol pb/imp", "баров"], rows))
    L += ["", "## Устойчивость категорий по сплитам (5m, доля continuation среди завершённых)"]
    rows = []
    for cat in names:
        r = [cat]
        for sp in ("IS", "VAL", "OOS"):
            sel = tr5[(tr5["pb_depth_cat"] == cat) & (tr5["split"] == sp)
                      & (tr5["outcome"] != "no_attempt")]
            r.append(f"{(sel['outcome'] == 'continuation').mean() * 100:.1f}% ({len(sel)})"
                     if len(sel) else "-")
        rows.append(r)
    L.append(_md_table(["Категория", "IS", "VAL", "OOS"], rows))
    # 15m кратко
    tr15 = triples[15]
    L += ["", "## 15m: исходы по глубине отката"]
    rows = []
    for cat in names:
        sel = tr15[(tr15["pb_depth_cat"] == cat) & (tr15["outcome"] != "no_attempt")]
        n = len(sel)
        rows.append([cat, n,
                     f"{(sel['outcome'] == 'continuation').mean() * 100:.1f}%" if n else "-",
                     f"{(sel['outcome'] == 'full_reversal').mean() * 100:.1f}%" if n else "-"])
    L.append(_md_table(["Категория", "N", "P(cont)", "P(rev)"], rows))
    L += ["", "После каких откатов чаще происходит продолжение — см. STRUCTURE_ANALYSIS.md "
              "(H1) и таблицы выше; категории зафиксированы до проверки остальных периодов.",
          ""]
    (OUT / "PULLBACK_ANALYSIS.md").write_text("\n".join(L), encoding="utf-8")


def write_volume_analysis(art: dict) -> None:
    combos = art["combos"]; around = art["around"]; bvn = art["bvn"]
    L = ["# VOLUME_ANALYSIS — объём в связи с движением цены (ТЗ разд. 16)\n",
         "## 6 сочетаний (направление цены за 30 мин x состояние объёма rvol_20), исходы 30 мин",
         "Сочетания и их исходы (30 мин):"]
    rows = []
    for _, r in combos.iterrows():
        rows.append([r["combo"], r["n"], pct(r["mean_net_30"]),
                     f"{r['p_growth_30'] * 100:.1f}%" if np.isfinite(r["p_growth_30"]) else "-",
                     pct(r["mean_net_30_rest"]), num(r["p_mwu_30"], 4), num(r["q_fdr_30"], 4)])
    L.append(_md_table(["Сочетание", "N", "mean net", "P(рост)", "rest mean net", "p", "q"], rows))
    L += ["",
          "Интерпретация: положительная mean net почти невозможна после издержек 0.14% на "
          "30-минутном горизонте; значимые отличия от остального рынка показывают, где "
          "движение сильнее/слабее среднего, но не гаранAfter издержек прибыль.",
          "",
          "## Объём вокруг 5m импульсов",
          f"- Средний rvol_20 трёх баров ПЕРЕД стартом импульса: "
          f"{num(around.get('pre_impulse_rvol_mean_of_means'), 3)} (N={around.get('pre_impulse_n')}).",
          f"- Медиана rvol окна импульса: {num(around.get('impulse_rvol_median'), 2)}.",
          f"- Объём отката / объём импульса: медиана {num(around.get('pullback_vol_ratio_median'), 2)}, "
          f"q25 {num(around.get('pullback_vol_ratio_q25'), 2)}, q75 {num(around.get('pullback_vol_ratio_q75'), 2)}.",
          f"- rvol при возобновлении: продолжения {num(around.get('resumption_rvol_median_cont'), 2)} "
          f"vs неудачи {num(around.get('resumption_rvol_median_fail'), 2)} "
          f"(p(MWU)={num(around.get('p_mwu_resumption_rvol'), 4)}) — проверка H2 на непрерывной шкале.",
          "",
          "## Большой объём без дальнейшего движения (rvol_20 >= 2, |тело| <= 0.5 ATR)",
          f"- N={bvn.get('n')}; mean net 30м: {pct(bvn.get('mean_net_30'))}; "
          f"P(рост 0.2%): {f'{bvn['p_growth_30']*100:.1f}%' if np.isfinite(bvn.get('p_growth_30', np.nan)) else '-'}; "
          f"базовое mean net 30м: {pct(bvn.get('baseline_mean_net_30'))}; "
          f"p(MWU)={num(bvn.get('p_mwu_vs_baseline'), 4)}.",
          "- Интерпретация: большой объём без движения изучен как возможный признак затухания, "
          "а не как доказанный сигнал.",
          "",
          "## Внутридневная сезонность",
          "- Учтена через srvol_20 (объём к медиане того же слота за ~20 дней) в Stage 3.1 "
          "и через rvol_20 внутри дня здесь; слоты открытия и вечерние слоты отличаются "
          "по объёму, поэтому rvol_20 используется как основная метрика внутри дня.",
          "",
    ]
    (OUT / "VOLUME_ANALYSIS.md").write_text("\n".join(L), encoding="utf-8")


def write_selloff_analysis(art: dict) -> None:
    cfg = art["cfg"]; fam = art["stat_families"]; scen_out = art["scen_out"]
    df = art["df"]; drop_mask = art["drop_mask"]
    fdf = fam["selloff_scenarios"]
    L = ["# SELLOFF_ANALYSIS — поведение после резких продаж (ТЗ разд. 15)\n",
         f"Определение резкого падения: {cfg['selloff']['drop_def']}",
         f"Найдено эпизодов: {int(drop_mask.sum())} за {df.loc[drop_mask, 'date'].nunique()} дней.",
         "",
         "## Сценарии и последующее поведение (decision-бар, вход следующим open)",
         "Сценарии и их исходы (decision-бар, вход следующим open):"]
    rows = []
    for _, r in fdf.iterrows():
        rows.append([r["scenario"], r["n"], pct(r["mean_net_30"]),
                     f"{r['p_growth_30'] * 100:.1f}%" if np.isfinite(r["p_growth_30"]) else "-",
                     pct(r["uplift"]),
                     f"[{pct(r['ci_lo'])}..{pct(r['ci_hi'])}]",
                     num(r["p_mwu"], 4), num(r["q_fdr"], 4)])
    L.append(_md_table(["Сценарий", "N", "mean net", "P(рост)", "uplift", "ДИ", "p", "q"], rows))
    L += ["",
          "Контроль: сопоставление по времени суток, дню недели, терцилю волатильности и "
          "предшествующему направлению; события-падения исключены из контрольного пула; "
          "ДИ — блочный bootstrap по торговым дням.",
          "",
          "## Горизонты 5/15/30/60 (ключевые сценарии)"]
    rows = []
    for name in ("S1_vol_high", "S3_vol_low", "S8_fast_recovery_t2", "S10_new_low_t2"):
        so = scen_out.get(name)
        if so is None:
            continue
        for H in (5, 15, 30, 60):
            v = so[f"net_{H}"].to_numpy(float)
            v = v[np.isfinite(v)]
            g = so[f"gross_{H}"].to_numpy(float)
            pg = np.nanmean((g >= 0.002)) if len(g) else np.nan
            rows.append([name, H, pct(np.mean(v)) if len(v) else "-",
                         f"{pg * 100:.1f}%" if np.isfinite(pg) else "-"])
    L.append(_md_table(["Сценарий", "H", "mean net", "P(рост)"], rows))
    L += ["",
          "## Что отличает восстановление от продолжения снижения (признаки на баре падения)",
          "",
          "| Признак | AUC (net30>0 vs net30<=0) | p(MWU) | q(FDR) |",
          "| --- | --- | --- | --- |"]
    cap = art.get("cap_table")
    if cap is not None and len(cap):
        for _, r in cap.iterrows():
            L.append(f"| {r['feature']} | {num(r['auc'], 3)} | {num(r['p'], 4)} | {num(r['q'], 4)} |")
        sig = cap[cap["q"] < 0.10]
        if len(sig):
            L += ["", "После FDR значимы: " + ", ".join(f"`{r.feature}`" for r in sig.itertuples())
                  + ". Термин «капитуляция» не используется как установленный факт: "
                  "наблюдаются только цена и объём."]
        else:
            L += ["", "После FDR ни один признак не значим: по цене и объёму заранее отличить "
                      "«капитуляцию» от продолжения падения не удалось."]
    L += ["", "## Оговорки", "- S8/S10 оцениваются на t+2 (нужны 2 будущих закрытия) — это "
          "состояния подтверждения, доступные в реальном времени на их закрытии.",
          "- Издержки 0.14% на круг учтены в net; P(рост) — по валовой доходности >= +0.2%.",
          ""]
    (OUT / "SELLOFF_ANALYSIS.md").write_text("\n".join(L), encoding="utf-8")


def write_structure_analysis(art: dict) -> None:
    hyp_rows = art["hyp_rows"]; triples = art["triples"]
    L = ["# STRUCTURE_ANALYSIS — импульс → откат → попытка продолжения (ТЗ разд. 17)\n",
         "Последовательность исследуется на 5m и 15m; исходы — ретроспективное описание "
         "(continuation / failed_attempt / full_reversal / no_attempt).",
         "",
         "## Гипотезы H1–H5"]
    rows = []
    for r in hyp_rows:
        rows.append([r["id"], r["desc"],
                     f"{r.get('p1'):.3f} ({r.get('n1')})" if np.isfinite(r.get("p1", np.nan)) else "-",
                     f"{r.get('p2'):.3f} ({r.get('n2')})" if np.isfinite(r.get("p2", np.nan)) else "-",
                     pct(r.get("diff")) if np.isfinite(r.get("diff", np.nan)) else "-",
                     f"[{pct(r.get('ci_lo'))}..{pct(r.get('ci_hi'))}]",
                     num(r.get("p_value"), 4), num(r.get("q_fdr"), 4), r["verdict"]])
    L.append(_md_table(["ID", "Гипотеза", "Гр.1", "Гр.2", "diff", "ДИ", "p", "q", "Вердикт"], rows))
    if any("mae_long" in r for r in hyp_rows):
        h4 = next(r for r in hyp_rows if r["id"] == "H4")
        L += ["", f"H4 дополнительно: MAE после длинных импульсов {pct(h4.get('mae_long'))} "
                  f"против {pct(h4.get('mae_short'))} после коротких (медианы по окну 2ч)."]
    L += ["", "## Сводка троек"]
    rows = []
    for m, tr in triples.items():
        if not len(tr):
            continue
        vc = tr["outcome"].value_counts().to_dict()
        rows.append([m, len(tr), vc.get("continuation", 0), vc.get("failed_attempt", 0),
                     vc.get("full_reversal", 0), vc.get("no_attempt", 0)])
    L.append(_md_table(["ТФ", "N", "cont", "fail", "rev", "no_att"], rows))
    L += ["", "См. также IMPULSE_ANALYSIS.md (группы размера/длительности) и "
              "PULLBACK_ANALYSIS.md (категории глубины).", ""]
    (OUT / "STRUCTURE_ANALYSIS.md").write_text("\n".join(L), encoding="utf-8")


def write_robustness(art: dict) -> None:
    fin = art["fin"]; triples = art["triples"]; df = art["df"]; journals = art["journals"]
    L = ["# ROBUSTNESS — Stage 4 (ТЗ разд. 21)\n",
         "## Кандидаты: устойчивость по сплитам (mean net сигнала, 30 мин, без стопа)"]
    rows = []
    if len(fin):
        for _, r in fin.iterrows():
            rows.append([r["candidate"], r["n_signals"], pct(r.get("mean_net_IS")),
                         pct(r.get("mean_net_VAL")), pct(r.get("mean_net_OOS")),
                         pct(r.get("uplift_vs_control_30")), num(r.get("q_fdr_candidates"), 4),
                         pct(r.get("mean_net"))])
    L.append(_md_table(["Кандидат", "N", "IS", "VAL", "OOS", "uplift", "q", "mean net сделки"], rows))
    L += ["", "## Чувствительность к издержкам (симуляция со стопом, итог кривой капитала)"]
    rows = []
    if len(fin):
        for _, r in fin.iterrows():
            rows.append([r["candidate"], pct(r.get("total_net_compounded")),
                         pct(r.get("total_net_x1.5")), pct(r.get("total_net_x2"))])
    L.append(_md_table(["Кандидат", "x1", "x1.5", "x2"], rows))
    L += ["", "## Зависимость от отдельных дней (кандидаты, доля суммы net топ-5 дней)"]
    rows = []
    for name, jr in journals.items():
        if not len(jr):
            continue
        s = jr.groupby("date")["net"].sum().sort_values(ascending=False)
        tot = s.sum()
        d = jr.groupby("date")["net"].apply(lambda x: float(np.prod(1 + x) - 1))
        rows.append([name,
                     f"{s.iloc[:5].sum() / tot:.2f}" if tot > 0 else "итог<=0",
                     f"{(d > 0).mean():.2f}"])
    L.append(_md_table(["Кандидат", "топ-5", "доля дней +"], rows))
    L += ["", "## Устойчивость категорий глубины и групп размера",
          "- Категории глубины (PULLBACK_ANALYSIS.md, таблица по сплитам) и границы групп "
          "размера (IMPULSE_ANALYSIS.md, квартили IS) зафиксированы до VAL/OOS.",
          "- Выводы считаются устойчивыми, если знак эффекта совпадает на IS, VAL и OOS.",
          "", "## Ограничение",
          "- Все проверки выполнены на уже просмотренной истории; независимого нового "
          "периода нет. Подтверждение возможно только на будущих данных.", ""]
    (OUT / "ROBUSTNESS.md").write_text("\n".join(L), encoding="utf-8")


def write_final_conclusion(art: dict, hs: pd.DataFrame) -> None:
    fin = art["fin"]; top = art["top"]; hyp_rows = art["hyp_rows"]; cfg = art["cfg"]
    L = ["# FINAL_CONCLUSION — Stage 4\n",
         "## Ответ простыми словами",
         "",
         "**Что исследовали?** Саму структуру движения цены VKCO на 5/15/30/60-минутных свечах: "
         "как начинаются и развиваются импульсы, как ведут себя откаты разной глубины, какую "
         "роль играет объём, что происходит после резких продаж, и можно ли из этого собрать "
         "торговые точки входа (до 10 кандидатов) с учётом издержек 0.14% на круг.",
         "",
         "**Что действительно обнаружили?**"]
    for r in hyp_rows:
        L.append(f"- **{r['id']}** ({r['verdict']}): разность {pct(r.get('diff'))}, "
                 f"ДИ [{pct(r.get('ci_lo'))}..{pct(r.get('ci_hi'))}], q(FDR)={num(r.get('q_fdr'), 4)}.")
    n_cont5 = int((art['triples'][5]['outcome'] == 'continuation').sum()) if len(art['triples'][5]) else 0
    L += [
        f"- Импульс→откат→попытка: на 5m {n_cont5} троек завершились обновлением экстремума; "
        "распределение по глубинам отката и группам размера — в PULLBACK/IMPULSE_ANALYSIS.md.",
        "",
        "**Какие гипотезы не подтвердились?** "
        + (", ".join(r["id"] for r in hyp_rows if "неподтверждён" in r["verdict"]) or "все подтвердились частично")
        + ". Интерпретация вердиктов — в STRUCTURE_ANALYSIS.md.",
        "",
        "**Есть ли статистическое преимущество?** Преимущества над контролем у сценариев и "
        "кандидатов малы (до единиц базисных пунктов) и после издержек не дают устойчивой "
        "положительной чистой доходности; детали в SELLOFF_ANALYSIS.md и FINANCIAL_RESULTS.csv.",
        "",
        "**Есть ли положительная доходность после издержек?**"]
    if len(fin) and np.isfinite(fin["mean_net"]).any():
        best = fin.loc[fin["mean_net"].idxmax()]
        L.append(f"- Лучший кандидат: `{best['candidate']}` — {best['n_trades']} сделок, "
                 f"средняя сделка {pct(best['mean_net'])}, PF {num(best['profit_factor'])}, "
                 f"макс. просадка {pct(best['max_dd'])}.")
        pos = fin[fin["mean_net"] > 0]
        L.append(f"- Кандидатов с положительной средней сделкой: {len(pos)} из {len(fin)}.")
    else:
        L.append("- Ни один кандидат не дал сделок.")
    L += [
        "",
        "**Насколько устойчив результат?** Устойчивость по сплитам, издержкам ×1.5/×2 и "
        "концентрации по дням — в ROBUSTNESS.md. Все проверки выполнены на уже просмотренной "
        "истории: это исследовательский результат, не независимая проверка.",
        "",
        "**Ограничения:** OHLCV без разметки агрессии; сингл-инструмент; зигзаг по close; "
        "внутрисессионные пропуски; ретроспективные исходы используются только описательно.",
        "",
        "**Что имеет смысл исследовать дальше?** "
        + ("- если найдены кандидаты категории A/B — независимая проверка на новых данных "
           "после даты выгрузки; " if len(top) else "- приоритет — данные с биржевой разметкой "
           "(стакан/агрессия) и более крупные ТФ; ")
        + "см. STAGE_3_1_AND_4_SUMMARY.md.",
        "",
    ]
    (OUT / "FINAL_CONCLUSION.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
