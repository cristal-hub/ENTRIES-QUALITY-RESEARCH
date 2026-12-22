# -*- coding: utf-8 -*-
"""Исследовательский конвейер Stage 2 (повтор методологии на 5-минутных свечах).

Переиспользует без изменений код предыдущей поставки:
  src/indicators.py, src/entry_labels.py, src/features.py, src/signal_search.py,
  src/statistics.py, src/validation.py, src/execution.py.
Старые файлы и результаты не изменяются: артефакты Stage 2 пишутся в
  data/processed/stage2/ и reports/vkco_5m_stage2/.

Интрадей-специфика (дополнения, не меняющие методологию):
- сигнал по закрытию 5m-свечи t, вход по open t+1 (в т.ч. вход на открытии следующего
  торгового дня, если сигнал в конце дня — реалистично и отмечается флагом);
- контрольная выборка матчится по часу дня + терцилю волатильности (как раньше);
- дополнительно считаются внутридневные признаки (bars_to_session_end, entry_next_day)
  и устойчивость кандидатов исключением ночных входов;
- закрытие частичного последнего дня исключается из исследовательской выборки.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import src.util as _util
from src.util import load_json, save_json

ROOT = Path(__file__).resolve().parents[2]
S2_PROCESSED = ROOT / "data" / "processed" / "stage2"
S2_REPORTS = ROOT / "reports" / "vkco_5m_stage2"
RAW = ROOT / "data" / "raw"


def stage2_paths() -> dict:
    return {
        "root": ROOT,
        "data": ROOT / "data",
        "raw": RAW,
        "processed": S2_PROCESSED,
        "reports": S2_REPORTS,
        "charts": S2_REPORTS / "charts",
    }


# ВАЖНО: подмена путей ДО импорта исследовательских модулей
_util.paths = stage2_paths

from src.entry_labels import build_labels  # noqa: E402,F401  (методология единая)
from src.signal_search import load_panel, prepare  # noqa: E402,F401
from src.statistics import (benjamini_hochberg, bucket_stats, matched_control,  # noqa: E402,F401
                            net_from_gross, side_cost, summarize)  # noqa: E402,F401
from src.validation import run as run_validation  # noqa: E402
from src.signal_search import run_study as run_study_signals  # noqa: E402
from src.signal_search import run_combinations as run_combinations_signals  # noqa: E402
from src.stage2.quality import run_quality  # noqa: E402,F401  (реэкспорт для CLI)


# ---------------------------------------------------------------- подготовка свечей
def build_candles(cfg: dict) -> dict:
    """data/raw/VKCO_5m.csv -> data/processed/stage2/candles.csv (только полные дни)."""
    S2_PROCESSED.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW / "VKCO_5m.csv", encoding="utf-8")
    df["ts"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S%z", utc=True)
    df["date"] = df["ts"].dt.tz_convert("Europe/Moscow").dt.strftime("%Y-%m-%d")
    # исключаем незавершённые свечи и весь частичный день (если последний день неполный)
    if "is_complete" in df.columns:
        bad_days = set(df.loc[~df["is_complete"].astype(bool), "date"])
        if bad_days:
            last_day = df["date"].iloc[-1]
            if last_day in bad_days:
                df = df[df["date"] != last_day]
        df = df[df["is_complete"].astype(bool)]
    df["datetime"] = df["ts"].dt.tz_convert("Europe/Moscow").apply(
        lambda t: t.strftime("%Y-%m-%d %H:%M:%S") + t.strftime("%z")[:3] + ":" + t.strftime("%z")[3:])
    out = df[["datetime", "open", "high", "low", "close", "volume",
              "volume_buy", "volume_sell"]].reset_index(drop=True)
    out.to_csv(S2_PROCESSED / "candles.csv", index=False, encoding="utf-8")
    info = {
        "rows": int(len(out)),
        "first": str(out["datetime"].iloc[0]),
        "last": str(out["datetime"].iloc[-1]),
        "trading_days": int(out["datetime"].str.slice(0, 10).nunique()),
    }
    save_json(S2_PROCESSED / "candles_info.json", info)
    print(f"[candles] {info['rows']} свечей 5m, {info['trading_days']} торговых дней, "
          f"{info['first']} .. {info['last']}")
    return info


# ---------------------------------------------------------------- признаки + разметка
def run_features(cfg: dict) -> list:
    """Каталог признаков и панель — тем же кодом, что и в дневном исследовании (src/features.py)."""
    from src.features import run as features_run
    outs = features_run(cfg)
    # пост-обработка панели: внутридневные служебные поля
    panel = pd.read_csv(S2_PROCESSED / "panel.csv.gz", encoding="utf-8", compression="gzip")
    dts = pd.to_datetime(panel["datetime"], utc=True)
    msk = dts.dt.tz_convert("Europe/Moscow")
    dates = msk.dt.strftime("%Y-%m-%d").to_numpy()
    minutes_of_day = (msk.dt.hour * 60 + msk.dt.minute).to_numpy()
    # бары до конца торгового дня (по фактическому последнему бару дня)
    last_bar_of_day = pd.Series(minutes_of_day).groupby(dates).transform("max").to_numpy()
    panel["bars_to_session_end"] = ((last_bar_of_day - minutes_of_day) // 5).astype(int)
    next_day = np.append(dates[1:], dates[-1:])
    panel["entry_next_day"] = (next_day != dates).astype("int8")
    panel["session_segment"] = np.where(minutes_of_day < 10 * 60, "opening",
                               np.where(minutes_of_day >= 19 * 60, "evening", "main"))
    panel.to_csv(S2_PROCESSED / "panel.csv.gz", index=False, encoding="utf-8", compression="gzip")
    print(f"[features+5m] панель дополнена внутридневными полями: {len(panel)} строк")
    return outs


# ---------------------------------------------------------------- исследование
def run_research(cfg: dict) -> list:
    outs = []
    if not (S2_PROCESSED / "candles.csv").exists():
        outs += build_candles(cfg)
    if not (S2_PROCESSED / "panel.csv.gz").exists():
        outs += run_features(cfg)
    outs += run_study_signals(cfg)          # одиночные факторы + движение цены + предвестники
    outs += run_combinations_signals(cfg)   # гипотезы A-H + сетка устойчивости параметров
    return outs


# ---------------------------------------------------------------- устойчивость (дополнительно)
def _candidate_masks(panel: pd.DataFrame, conds: list) -> pd.Series:
    mask = pd.Series(True, index=panel.index)
    for cn in conds:
        mask &= panel[cn] == 1
    mask &= panel["label_valid"] == 1
    return mask


def robustness_analysis(cfg: dict) -> pd.DataFrame:
    """Устойчивость топ-кандидатов: месяцы/кварталы, режимы, крупные сделки, ночные входы,
    стресс-издержки (ТЗ Stage 2, раздел 10)."""
    panel = prepare(cfg)
    cands = load_json(S2_PROCESSED / "candidates.json", default=[])
    c_side = side_cost(cfg)
    c_hi = side_cost(cfg, cfg["costs"]["slippage_stress"][0])
    c_hi2 = side_cost(cfg, cfg["costs"]["slippage_stress"][1])
    h1 = int(cfg["primary_horizon"])
    rows = []
    for r in cands:
        conds = r["condition"].split(" & ")
        mask = _candidate_masks(panel, conds)
        sig = panel[mask]
        if len(sig) < 10:
            continue
        ret_net = net_from_gross(sig[f"fwd_ret_{h1}"], c_side)
        ret_net = ret_net.dropna()
        row = {"condition": r["condition"], "status": r.get("status"), "n": int(len(ret_net))}

        # зависимость от отдельных крупных движений
        sorted_r = ret_net.sort_values()
        row["mean_net_all"] = float(ret_net.mean())
        row["mean_net_without_top5"] = float(sorted_r.iloc[:-5].mean()) if len(sorted_r) > 5 else np.nan
        row["mean_net_without_top1pct"] = float(sorted_r.iloc[: int(len(sorted_r) * 0.99)].mean())
        best_day = pd.DataFrame({"d": sig.loc[ret_net.index, "date"], "r": ret_net.values}) \
            .groupby("d")["r"].mean()
        row["best_day_share_of_sum"] = float(best_day.max() / ret_net.sum()) if ret_net.sum() != 0 else np.nan
        row["mean_net_without_best_day"] = float(best_day[best_day.index != best_day.idxmax()].mean())

        # месяцы и кварталы
        m = pd.DataFrame({"m": sig.loc[ret_net.index, "month"], "r": ret_net.values}).groupby("m")["r"]
        mm = net_from_gross(m.mean(), c_side)
        row["months_pos_share"] = float((mm > 0).mean()) if len(mm) else np.nan
        row["months_mean_spread"] = float(mm.max() - mm.min()) if len(mm) else np.nan
        qq = pd.DataFrame({"m": sig.loc[ret_net.index, "month"], "r": ret_net.values})
        qq["q"] = qq["m"].str.slice(0, 4) + "Q" + ((qq["m"].str.slice(5, 7).astype(int) - 1) // 3 + 1).astype(str)
        qm = net_from_gross(qq.groupby("q")["r"].mean(), c_side)
        row["quarters_pos_share"] = float((qm > 0).mean()) if len(qm) else np.nan
        row["quarters_mean_spread"] = float(qm.max() - qm.min()) if len(qm) else np.nan

        # рыночные режимы
        for vb in ("v1", "v2", "v3"):
            s2 = sig[sig["vol_bucket"] == vb]
            if len(s2) > 9:
                row[f"mean_net_{vb}"] = float(net_from_gross(s2[f"fwd_ret_{h1}"], c_side).mean())
        tr = panel[panel["split"] == "train"]
        if "ema_20" in panel.columns and "ema_50" in panel.columns:
            trend_up = (panel["ema_20"] > panel["ema_50"]).reindex(sig.index).fillna(False)
            for name, m2 in (("trend_up", trend_up), ("trend_dn", ~trend_up)):
                s2 = sig[m2]
                if len(s2) > 9:
                    row[f"mean_net_{name}"] = float(net_from_gross(s2[f"fwd_ret_{h1}"], c_side).mean())

        # внутридневная структура
        if "entry_next_day" in sig.columns:
            day_in = sig[sig["entry_next_day"] == 0]
            row["share_entries_next_day"] = float(sig["entry_next_day"].mean())
            if len(day_in) > 9:
                row["mean_net_excl_overnight"] = float(net_from_gross(day_in[f"fwd_ret_{h1}"], c_side).mean())
            seg = sig[sig["session_segment"] == "main"]
            if len(seg) > 9:
                row["mean_net_main_session"] = float(net_from_gross(seg[f"fwd_ret_{h1}"], c_side).mean())

        # стресс-издержки
        row["mean_net_slip05"] = float(net_from_gross(sig[f"fwd_ret_{h1}"].dropna(), c_hi).mean())
        row["mean_net_slip10"] = float(net_from_gross(sig[f"fwd_ret_{h1}"].dropna(), c_hi2).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def run_validate(cfg: dict) -> list:
    outs = run_validation(cfg)
    cands = load_json(S2_PROCESSED / "candidates.json", default=[])
    if not cands:
        # Ни один фактор не прошёл пороги отбора — честный отрицательный результат.
        # Для прозрачности: разбор ближайших к порогу условий (отбор по train uplift,
        # OOS используется один раз только для отчёта, без оптимизации).
        outs += near_threshold_validation(cfg)
    rb = robustness_analysis(cfg)
    if len(rb):
        from src.util import save_df
        save_df(rb, S2_REPORTS / "ROBUSTNESS_DETAIL.csv")
        save_json(S2_PROCESSED / "robustness.json", rb.to_dict(orient="records"))
        print(f"[robustness] кандидатов проанализировано: {len(rb)}")
    return outs


# ---------------------------------------------------------------- near-threshold разбор
def near_threshold_validation(cfg: dict) -> list:
    """Когда кандидатов нет: оцениваем топ-10 условий по train uplift на val/test,
    чтобы показать их реальный уровень на независимых данных. Статусы остаются
    честными (NO_EDGE и т.п.), признак selected_as=near_threshold_review."""
    from src.statistics import assign_status, bootstrap_ci_day
    from src.signal_search import eval_condition, prepare
    from src.validation import walk_forward, exit_study, build_trade_examples
    from src.execution import exit_variants, simulate_trades, aggregate_trades
    from src.util import save_df

    panel = prepare(cfg)
    c_side = side_cost(cfg)
    study = load_json(S2_PROCESSED / "study_results.json", default=[])
    combos = load_json(S2_PROCESSED / "combinations.json", default=[])
    pool = []
    seen = set()
    for r in study:
        if r["condition"] not in seen:
            seen.add(r["condition"])
            pool.append(r)
    for r in combos:
        if r["condition"] not in seen:
            seen.add(r["condition"])
            pool.append(r)
    ms = cfg["min_signals"]
    pool = [r for r in pool if (r.get("n") or 0) >= ms["n"] and (r.get("n_days") or 0) >= ms["days"]
            and (r.get("months_with_signals") or 0) >= ms["months"]
            and np.isfinite(r.get("uplift_ctrl", np.nan))]
    pool.sort(key=lambda r: -(r.get("uplift_ctrl") or 0))
    rows = pool[:10]
    if rows:
        print(f"[near-threshold] условий к разбору: {len(rows)} "
              f"(лучший uplift {rows[0]['uplift_ctrl']:.4%})")
    else:
        print("[near-threshold] подходящих условий нет")

    bstats_val = bucket_stats(panel[panel["split"] == "val"], c_side)
    bstats_test = bucket_stats(panel[panel["split"] == "test"], c_side)
    for r in rows:
        conds = r["condition"].split(" & ")
        v = eval_condition(panel, conds, cfg, "val", bstats_val, c_side)
        t = eval_condition(panel, conds, cfg, "test", bstats_test, c_side)
        r["selected_as"] = "near_threshold_review"
        r["val_n"] = v.get("n", 0)
        r["val_mean_net"] = v.get("mean_net", np.nan)
        r["val_uplift_ctrl"] = v.get("uplift_ctrl", np.nan)
        r["val_win_rate"] = v.get("win_rate", np.nan)
        r["test_n"] = t.get("n", 0)
        r["test_mean_net"] = t.get("mean_net", np.nan)
        r["test_uplift_ctrl"] = t.get("uplift_ctrl", np.nan)
        r["test_win_rate"] = t.get("win_rate", np.nan)
        mask = pd.Series(True, index=panel.index)
        for cn in conds:
            mask &= panel[cn] == 1
        sig_tr = panel[(panel["split"] == "train") & mask & (panel["label_valid"] == 1)]
        r.update(bootstrap_ci_day(sig_tr, cfg, c_side, cfg["bootstrap_iters"], cfg["seed"]))
        r["mean_net_stress05"] = summarize(sig_tr, cfg, side_cost(cfg, cfg["costs"]["slippage_stress"][0])).get("mean_net", np.nan)
        r["mean_net_stress10"] = summarize(sig_tr, cfg, side_cost(cfg, cfg["costs"]["slippage_stress"][1])).get("mean_net", np.nan)
        status, reasons = assign_status(r, cfg, val_uplift=r.get("val_uplift_ctrl"))
        r["status"] = status
        r["status_reasons"] = "; ".join(reasons)

    save_json(S2_PROCESSED / "candidates.json", rows)

    # ENTRY_CANDIDATES.csv / OOS_VALIDATION.csv (те же форматы, что у валидации)
    cand_cols = ["condition", "selected_as", "status", "status_reasons", "n", "n_days",
                 "mean_net", "median_net", "win_rate", "mean_mfe", "mean_mae",
                 "p_win_ref_tp1_sl1", "exp_net_ref_tp1_sl1", "mean_net_h30",
                 "mean_init_adverse_3", "months_with_signals", "month_pos_share",
                 "clustered_t", "p_value", "q_bh", "boot_ci_lo", "boot_ci_hi",
                 "mean_net_stress05", "mean_net_stress10",
                 "val_n", "val_mean_net", "val_uplift_ctrl", "val_win_rate",
                 "test_n", "test_mean_net", "test_uplift_ctrl", "test_win_rate",
                 "control_mean_net", "control_win_rate"]
    cands = pd.DataFrame(rows)
    save_df(cands[[c for c in cand_cols if c in cands.columns]], S2_REPORTS / "ENTRY_CANDIDATES.csv")
    oos_rows = []
    for r in rows:
        for sp, n_col, mean_col, win_col, up_col in (
                ("train", "n", "mean_net", "win_rate", "uplift_ctrl"),
                ("val", "val_n", "val_mean_net", "val_win_rate", "val_uplift_ctrl"),
                ("test", "test_n", "test_mean_net", "test_win_rate", "test_uplift_ctrl")):
            oos_rows.append({
                "condition": r["condition"], "selected_as": r.get("selected_as"),
                "split": sp, "n": r.get(n_col), "mean_net": r.get(mean_col),
                "win_rate": r.get(win_col), "uplift_ctrl": r.get(up_col),
                "mfe": r.get("mean_mfe") if sp == "train" else None,
                "mae": r.get("mean_mae") if sp == "train" else None,
                "status": r.get("status"),
            })
    save_df(pd.DataFrame(oos_rows), S2_REPORTS / "OOS_VALIDATION.csv")

    # walk-forward (train+val, фиксированные параметры) для топ-5
    wf_rows = walk_forward(panel, rows[:5], cfg, c_side)
    if wf_rows:
        save_df(pd.DataFrame(wf_rows), S2_REPORTS / "WALK_FORWARD.csv")

    # справочная проверка выходов для топ-3 (у условий НЕТ входного преимущества —
    # исследование выходов показывает только картину сопровождения)
    exit_rows, examples = _exit_spot_check(panel, rows[:3], cfg, c_side)
    if exit_rows:
        save_df(pd.DataFrame(exit_rows), S2_REPORTS / "EXIT_STUDY.csv")
    if examples:
        save_df(pd.DataFrame(examples), S2_REPORTS / "TRADE_EXAMPLES.csv")
    return [S2_REPORTS / "ENTRY_CANDIDATES.csv", S2_REPORTS / "OOS_VALIDATION.csv"]


def _exit_spot_check(panel: pd.DataFrame, rows: list, cfg: dict, c_side: float,
                     max_signals: int = 600) -> tuple:
    """Справочная проверка выходов (ТЗ Stage 1 раздел 10) на train+val.
    Детерминированная подвыборка не более max_signals на условие; код исполнения общий
    (src/execution.py), результат — информативный: у условий нет входного преимущества."""
    from src.execution import exit_variants, simulate_trades, aggregate_trades
    from src.validation import build_trade_examples
    tv = panel[panel["split"].isin(["train", "val"])].reset_index(drop=True)
    idx_map = {int(i): int(k) for k, i in zip(tv.index, panel[panel["split"].isin(["train", "val"])].index)}
    exit_rows, examples = [], []
    for r in rows:
        conds = r["condition"].split(" & ")
        mask = pd.Series(True, index=tv.index)
        for cn in conds:
            if cn in tv.columns:
                mask &= tv[cn] == 1
        mask &= tv["label_valid"] == 1
        sig_local = np.array(tv.index[mask.to_numpy()])
        if len(sig_local) > max_signals:
            sig_local = np.linspace(0, len(sig_local) - 1, max_signals).astype(int)
        opp_name = None
        if "ema_cross_up_9_26" in conds:
            opp_name = "ema_cross_dn_9_26"
        elif any(c.startswith("st_state_up_") for c in conds):
            tag = [c.replace("st_state_up_", "") for c in conds if c.startswith("st_state_up_")][0]
            opp_name = f"st_state_dn_{tag}"
        opp_mask = tv[opp_name] == 1 if opp_name and opp_name in tv.columns else None
        for var in exit_variants(cfg):
            rule = dict(var["rule"])
            if var["name"].startswith("Opp"):
                rule["opposite_mask"] = opp_mask
            tr = simulate_trades(tv, sig_local, rule, c_side)
            agg = aggregate_trades(tr)
            agg.update({"condition": r["condition"], "variant": var["name"]})
            exit_rows.append(agg)
        sig_global = np.array([idx_map[i] for i in sig_local if i in idx_map])
        examples += build_trade_examples(panel, tv, sig_local, sig_global, r, cfg, c_side)
    return exit_rows, examples


# ---------------------------------------------------------------- отчёты
def run_report(cfg: dict) -> list:
    from src.stage2 import reports as s2rep
    return s2rep.run(cfg)
