# -*- coding: utf-8 -*-
"""Stage 6 — оркестратор исследования TREND MOMENTUM 15M на реальных данных.

Единый запуск:   py -3.11 run_stage6.py --download --test --research
Только загрузка: py -3.11 download_candles.py
Только тесты:    py -3.11 run_tests.py
Только исследование: py -3.11 run_stage6.py

Пайплайн research: контроль данных -> индикаторы -> 24 комбинации (E0..E5 x
A..D) -> IS/Val/OOS -> walk-forward -> bootstrap -> качество входа -> отчёты.
Все параметры зафиксированы в config.json ДО просмотра результатов.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from indicators import compute_indicators, warmup_gate          # noqa: E402
from signals import compute_signals                              # noqa: E402
from execution import run_backtest                               # noqa: E402
from metrics import compute_metrics, equity_curve                # noqa: E402
from validation import (load_candles, quality_checks,            # noqa: E402
                        crosscheck_timeframes, split_days,
                        walk_forward_windows)
from robustness import (bootstrap_ci, bh_fdr, monthly_table,     # noqa: E402
                        quarter_table, session_time_table,
                        top_trade_exclusion)
from entry_quality import entry_quality                          # noqa: E402
import reporting                                                 # noqa: E402


class Log:
    def __init__(self, path: Path):
        self.lines = []
        self.path = path

    def __call__(self, msg: str = ""):
        print(msg, flush=True)
        self.lines.append(str(msg))

    def save(self):
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def tz_iso(col: pd.Series) -> pd.Series:
    return pd.to_datetime(col).dt.tz_localize("Europe/Moscow").map(
        lambda t: t.isoformat(timespec="seconds"))


def main():
    ap = argparse.ArgumentParser(description="Stage 6 research runner")
    ap.add_argument("--download", action="store_true",
                    help="скачать/проверить данные (download_candles.py)")
    ap.add_argument("--test", action="store_true",
                    help="запустить автотесты (run_tests.py) и остановиться при ошибке")
    ap.add_argument("--research", action="store_true",
                    help="выполнить исследование и сформировать отчёты")
    args = ap.parse_args()
    # по умолчанию (без флагов) выполняем исследование
    do_research = args.research or not (args.download or args.test)

    log = Log(ROOT / "logs" / "run.log")
    log("== STAGE 6 TREND MOMENTUM 15M ==")

    if args.download:
        log("[1/4] Загрузка/проверка данных...")
        r = subprocess.run([sys.executable, str(ROOT / "download_candles.py")])
        if r.returncode != 0:
            log("Загрузка данных завершилась с ошибкой — остановка.")
            log.save()
            sys.exit(r.returncode)

    if args.test:
        log("[2/4] Автотесты...")
        r = subprocess.run([sys.executable, str(ROOT / "run_tests.py")])
        if r.returncode != 0:
            log("КРИТИЧЕСКАЯ ОШИБКА: автотесты не пройдены — исследование остановлено.")
            log.save()
            sys.exit(r.returncode)
        log("Автотесты пройдены полностью.")

    if do_research:
        t0 = time.time()
        run_research(log)
        log(f"Исследование завершено за {time.time() - t0:.1f} с.")
    log.save()


def run_research(log: Log):
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    log("[3/4] Загрузка и контроль данных...")
    c5 = load_candles(ROOT / "data" / "raw" / "VKCO_5m.csv", 5)
    c15 = load_candles(ROOT / "data" / "raw" / "VKCO_15m.csv", 15)
    bad5 = int((c5["is_complete"] == 0).sum())
    bad15 = int((c15["is_complete"] == 0).sum())
    if bad5 or bad15:
        log(f"Незавершённые свечи исключены: 5m={bad5}, 15m={bad15}")
        c5 = c5[c5["is_complete"] == 1].reset_index(drop=True)
        c15 = c15[c15["is_complete"] == 1].reset_index(drop=True)
    qc5 = quality_checks(c5, 5, "5m")
    qc15 = quality_checks(c15, 15, "15m")
    log(f"  5m: {qc5['rows']} свечей, {qc5['n_days']} дней, "
        f"{qc5['first']} .. {qc5['last']}")
    log(f"  15m: {qc15['rows']} свечей, {qc15['n_days']} дней, "
        f"{qc15['first']} .. {qc15['last']}")
    cross = crosscheck_timeframes(c5, c15)
    log(f"  Сверка 5m->15m: сравнено {cross['n_compared']} из "
        f"{cross['n_native_15m']} нативных баров; статус {cross['status']}")

    log("[3/4] Индикаторы и сигналы (Wilder)...")
    sig15 = compute_indicators(c15, cfg)
    warmup = warmup_gate(sig15)
    masks = compute_signals(sig15, cfg)
    log(f"  Прогрев индикаторов: {warmup} 15m баров "
        f"(дата: {sig15['dt'].iloc[warmup]:%Y-%m-%d %H:%M} MSK); "
        f"сигнальных баров: " +
        ", ".join(f"{k}={int(v.sum())}" for k, v in masks.items()))

    trading_days = sorted(pd.to_datetime(sorted(sig15["dt"].dt.normalize().unique())))
    if qc5["n_days"] != len(trading_days):
        log(f"  ВНИМАНИЕ: дней в 5m ({qc5['n_days']}) != дней в 15m ({len(trading_days)})")
    splits = split_days(trading_days, cfg)
    for name, (d1, d2, days) in splits.items():
        log(f"  Разбиение {name}: {d1:%Y-%m-%d} .. {d2:%Y-%m-%d} ({len(days)} дней)")
    wf = walk_forward_windows(trading_days, cfg["walk_forward_windows"])
    day_to_split = {}
    for name, (d1, d2, days) in splits.items():
        for d in days:
            day_to_split[d] = name

    log("[3/4] Прогон 24 комбинаций (E0..E5 x A..D)...")
    combos = [(ec, v) for ec in cfg["entry_configs"] for v in cfg["exit_variants"]]
    runs = {}
    for ec, v in combos:
        trades, equity, diag = run_backtest(
            c5, sig15, masks[ec], ec, v, cfg,
            collect_stop_history=(ec == "E5" and v == "A"))
        tdf = pd.DataFrame(trades)
        if len(tdf):
            tdf["split"] = pd.to_datetime(tdf["entry_time"]).dt.normalize().map(day_to_split)
        else:
            tdf["split"] = pd.Series(dtype=object)
        runs[(ec, v)] = {"trades": tdf, "equity": equity, "diag": diag}
        m = compute_metrics(tdf, cfg["capital"])
        log(f"  {ec}+{v}: сделок {m['n_trades']}, net {m['net_profit']:+.0f} руб "
            f"({m['net_return_pct']:+.2f}%), PF {m['profit_factor']:.2f}, "
            f"win {m['win_rate_pct']:.1f}%")

    log("[3/4] Качество входа (горизонты 15/30/60/120/240 мин)...")
    eq_df = entry_quality(sig15, c5, masks, warmup, cfg)

    log("[3/4] Bootstrap и робастность...")
    boot = {}
    for (ec, v), run in runs.items():
        boot[(ec, v, "full")] = bootstrap_ci(run["trades"], cfg)
        oos = run["trades"][run["trades"]["split"] == "OOS"] if len(run["trades"]) \
            else run["trades"]
        boot[(ec, v, "OOS")] = bootstrap_ci(oos, cfg)
    pvals = [boot[(ec, v, "full")]["p_value"] if not np.isnan(boot[(ec, v, "full")]["p_value"])
             else 1.0 for (ec, v) in [(e, x) for e in cfg["entry_configs"]
                                      for x in cfg["exit_variants"]]]
    qs = bh_fdr(pvals)
    for (key, q) in zip([(e, x) for e in cfg["entry_configs"]
                         for x in cfg["exit_variants"]], qs):
        boot[(key[0], key[1], "full")]["q_value"] = q

    # ---------------------------------------------------------------- CSV
    res = ROOT / "results"
    log("[4/4] Сохранение результатов и отчётов...")

    summary_rows = []
    for ec, v in combos:
        run = runs[(ec, v)]
        m = compute_metrics(run["trades"], cfg["capital"])
        oos = run["trades"][run["trades"]["split"] == "OOS"] if len(run["trades"]) else run["trades"]
        mo = compute_metrics(oos, cfg["capital"])
        bf = boot[(ec, v, "full")]
        bo = boot[(ec, v, "OOS")]
        summary_rows.append({
            "combo": f"{ec}+{v}", "entry_config": ec, "exit_variant": v,
            "n_trades": m["n_trades"], "net_pnl": m["net_profit"],
            "net_return_pct": m["net_return_pct"], "profit_factor": m["profit_factor"],
            "pf_status": m["pf_status"], "win_rate_pct": m["win_rate_pct"],
            "expectancy": m["expectancy"], "avg_return_pct": m["avg_return_pct"],
            "median_return_pct": m["median_return_pct"], "payoff_ratio": m["payoff_ratio"],
            "max_drawdown_rub": m["max_drawdown_rub"], "max_drawdown_pct": m["max_drawdown_pct"],
            "max_loss_streak": m["max_loss_streak"],
            "avg_holding_minutes": m["avg_holding_minutes"],
            "total_commission": m["total_commission"],
            "total_slippage": m["total_slippage"],
            "cost_share_of_result_pct": m["cost_share_of_result_pct"],
            "exits_SL": m["exits_SL"], "exits_TP": m["exits_TP"], "exits_BE": m["exits_BE"],
            "exits_TRAILING": m["exits_TRAILING"],
            "exits_SESSION_CLOSE": m["exits_SESSION_CLOSE"],
            "oos_n_trades": mo["n_trades"], "oos_net_pnl": mo["net_profit"],
            "oos_net_return_pct": mo["net_return_pct"],
            "oos_profit_factor": mo["profit_factor"],
            "oos_win_rate_pct": mo["win_rate_pct"],
            "oos_expectancy": mo["expectancy"],
            "boot_full_mean_ret_ci": f"[{bf['mean_ret_ci'][0]:.4f}; {bf['mean_ret_ci'][1]:.4f}]",
            "boot_full_p": bf["p_value"], "boot_full_q_fdr": bf.get("q_value", np.nan),
            "boot_oos_mean_ret_ci": f"[{bo['mean_ret_ci'][0]:.4f}; {bo['mean_ret_ci'][1]:.4f}]",
            "boot_oos_p": bo["p_value"],
        })
    pd.DataFrame(summary_rows).to_csv(res / "summary_all.csv", index=False)

    split_rows = []
    for ec, v in combos:
        tdf = runs[(ec, v)]["trades"]
        for sp in ("IS", "VAL", "OOS"):
            part = tdf[tdf["split"] == sp] if len(tdf) else tdf
            m = compute_metrics(part, cfg["capital"])
            d1, d2, _ = splits[sp]
            split_rows.append({"combo": f"{ec}+{v}", "split": sp,
                               "start": d1.strftime("%Y-%m-%d"),
                               "end": d2.strftime("%Y-%m-%d"),
                               **{k: m[k] for k in (
                                   "n_trades", "net_profit", "net_return_pct",
                                   "profit_factor", "pf_status", "win_rate_pct",
                                   "expectancy", "max_drawdown_rub", "max_drawdown_pct",
                                   "avg_return_pct", "exits_SL", "exits_TP", "exits_BE",
                                   "exits_TRAILING", "exits_SESSION_CLOSE")}})
    pd.DataFrame(split_rows).to_csv(res / "summary_by_split.csv", index=False)

    monthly_rows = []
    for ec, v in combos:
        mt = monthly_table(runs[(ec, v)]["trades"])
        mt.insert(0, "combo", f"{ec}+{v}")
        monthly_rows.append(mt)
    pd.concat(monthly_rows, ignore_index=True).to_csv(res / "monthly_results.csv",
                                                      index=False)

    all_trades = []
    for ec, v in combos:
        tdf = runs[(ec, v)]["trades"]
        if len(tdf):
            t = tdf.copy()
            t.insert(0, "combo", f"{ec}+{v}")
            all_trades.append(t)
    if all_trades:
        tr = pd.concat(all_trades, ignore_index=True)
        for col in ("signal_time", "entry_time", "exit_time"):
            tr[col] = tz_iso(tr[col])
        if "stop_history" in tr.columns:
            tr = tr.drop(columns=["stop_history"])
        tr.to_csv(res / "trades.csv", index=False)
        eq_rows = []
        for ec, v in combos:
            eq = equity_curve(runs[(ec, v)]["trades"], cfg["capital"])
            if len(eq):
                eq.insert(0, "combo", f"{ec}+{v}")
                eq["exit_time"] = tz_iso(eq["exit_time"])
                eq_rows.append(eq)
        if eq_rows:
            pd.concat(eq_rows, ignore_index=True).to_csv(res / "equity_curve.csv",
                                                         index=False)

    eq_df.to_csv(res / "signal_quality.csv", index=False)

    # сравнение фильтров: каждая конфигурация против базовой E0, по каждому
    # варианту сопровождения
    frows = []
    for v in cfg["exit_variants"]:
        base_key = ("E0", v)
        base_m = compute_metrics(runs[base_key]["trades"], cfg["capital"])
        for ec in ("E1", "E2", "E3", "E4", "E5"):
            m = compute_metrics(runs[(ec, v)]["trades"], cfg["capital"])
            frows.append({"exit_variant": v, "base_config": "E0", "config": ec,
                          "base_trades": base_m["n_trades"], "trades": m["n_trades"],
                          "base_expectancy": base_m["expectancy"],
                          "expectancy": m["expectancy"],
                          "delta_expectancy": (m["expectancy"] - base_m["expectancy"])
                          if np.isfinite(m["expectancy"]) and np.isfinite(base_m["expectancy"])
                          else np.nan,
                          "base_pf": base_m["profit_factor"], "pf": m["profit_factor"],
                          "base_net_pnl": base_m["net_profit"],
                          "net_pnl": m["net_profit"],
                          "delta_net_pnl": m["net_profit"] - base_m["net_profit"],
                          "base_win_rate_pct": base_m["win_rate_pct"],
                          "win_rate_pct": m["win_rate_pct"]})
    pd.DataFrame(frows).to_csv(res / "filter_comparison.csv", index=False)

    wf_rows = []
    for ec, v in combos:
        tdf = runs[(ec, v)]["trades"]
        days_idx = pd.to_datetime(tdf["entry_time"]).dt.normalize() if len(tdf) else None
        for w in wf:
            part = tdf[days_idx.isin(w["days"])] if len(tdf) else tdf
            m = compute_metrics(part, cfg["capital"])
            wf_rows.append({"combo": f"{ec}+{v}", "window": w["window"],
                            "start": w["start"].strftime("%Y-%m-%d"),
                            "end": w["end"].strftime("%Y-%m-%d"),
                            "n_trades": m["n_trades"], "net_pnl": m["net_profit"],
                            "profit_factor": m["profit_factor"],
                            "win_rate_pct": m["win_rate_pct"],
                            "avg_return_pct": m["avg_return_pct"]})
    pd.DataFrame(wf_rows).to_csv(res / "walk_forward.csv", index=False)

    boot_rows = []
    for (ec, v) in combos:
        for scope in ("full", "OOS"):
            b = boot[(ec, v, scope)]
            boot_rows.append({
                "combo": f"{ec}+{v}", "scope": scope,
                "n_trades": b["n_trades"], "n_days": b["n_days"],
                "n_blocks": b["n_blocks"],
                "mean_ret_ci_low": b["mean_ret_ci"][0],
                "mean_ret_ci_high": b["mean_ret_ci"][1],
                "expectancy_ci_low": b["expectancy_ci"][0],
                "expectancy_ci_high": b["expectancy_ci"][1],
                "total_pnl_ci_low": b["total_pnl_ci"][0],
                "total_pnl_ci_high": b["total_pnl_ci"][1],
                "p_value": b["p_value"],
                "q_value_fdr": b.get("q_value", np.nan) if scope == "full" else np.nan,
                "note": b["note"]})
    pd.DataFrame(boot_rows).to_csv(res / "bootstrap_results.csv", index=False)

    # история стопов главной комбинации (диагностика)
    sh = runs[("E5", "A")]["trades"]
    if len(sh) and "stop_history" in sh.columns:
        rows = []
        for _, t in sh.iterrows():
            if isinstance(t.get("stop_history"), list):
                for st, sp_, kind in t["stop_history"]:
                    rows.append({"trade_id": t["trade_id"],
                                 "time": pd.Timestamp(st).tz_localize("Europe/Moscow")
                                 .isoformat(timespec="seconds"),
                                 "stop": sp_, "kind": kind})
        if rows:
            pd.DataFrame(rows).to_csv(res / "stop_history_E5_A.csv", index=False)

    # ---------------------------------------------------------------- отчёты
    ctx = {
        "cfg": cfg, "qc5": qc5, "qc15": qc15, "cross": cross, "warmup": warmup,
        "splits": splits, "wf": wf, "runs": runs, "boot": boot, "eq_df": eq_df,
        "trading_days": trading_days, "log": log,
        "instrument": json.loads((ROOT / "data" / "raw" / "instrument_meta.json")
                                 .read_text(encoding="utf-8")),
        "download_summary": json.loads((ROOT / "data" / "raw" / "download_summary.json")
                                       .read_text(encoding="utf-8")),
    }
    reporting.generate_all(ctx, ROOT)
    log("[4/4] Готово.")


if __name__ == "__main__":
    main()
