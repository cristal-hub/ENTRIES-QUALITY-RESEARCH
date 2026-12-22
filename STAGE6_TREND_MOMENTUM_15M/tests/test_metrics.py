# -*- coding: utf-8 -*-
"""Тесты финансовых показателей Stage 6 (ТЗ п.13: T23 PF по суммам, T24 DD)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from helpers import CFG
from metrics import compute_metrics, equity_curve, profit_factor


def _trades(nets):
    times = pd.date_range("2026-01-05 11:00", periods=len(nets), freq="30min")
    rows = []
    cash = CFG["capital"]
    for n, t in zip(nets, times):
        cash += n
        rows.append({
            "net_pnl": n, "cash_after": cash, "exit_time": t,
            "entry_commission": 5.0, "exit_commission": 5.0,
            "entry_slippage": 2.0, "exit_slippage": -2.0,
            "holding_minutes": 30.0, "result_r": n / 200.0,
            "return_pct": n / CFG["capital"] * 100.0,
            "exit_reason": "SL",
            "gross_pnl": n + 14.0,       # грубый = чистый + издержки (14 руб)
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------- T23 PF по суммам
def test_t23_profit_factor_by_sums():
    df = _trades([100.0, 50.0, -30.0, -20.0])
    pf, status = profit_factor(df["net_pnl"].values)
    assert np.isclose(pf, 150.0 / 50.0)          # суммы, НЕ отношение средних
    m = compute_metrics(df, CFG["capital"])
    assert np.isclose(m["profit_factor"], 3.0)
    # ошибочный вариант (средние: 75/25 = 3.0 здесь совпал бы; возьмём асимметрию)
    df2 = _trades([100.0, 1.0, -50.0])
    pf2, _ = profit_factor(df2["net_pnl"].values)
    avg_ratio = 50.5 / 50.0                       # отношение средних = 1.01
    assert np.isclose(pf2, 101.0 / 50.0)          # 2.02 по суммам
    assert not np.isclose(pf2, avg_ratio)
    # без убытков: специальный статус, а не произвольное число
    df3 = _trades([10.0, 20.0])
    pf3, st3 = profit_factor(df3["net_pnl"].values)
    assert st3 == "NO_LOSSES" and np.isinf(pf3)
    m3 = compute_metrics(df3, CFG["capital"])
    assert m3["pf_status"] == "NO_LOSSES"


# ------------------------------------------------------- T24 просадка по equity
def test_t24_drawdown_from_equity():
    nets = [1000.0, -3000.0, 1500.0, 500.0]
    df = _trades(nets)
    eq = equity_curve(df, CFG["capital"])
    # капитал: 101000, 98000, 99500, 100000; пик 101000 -> макс DD = 3000 руб
    assert np.isclose(eq["equity"].iloc[0], CFG["capital"] + 1000.0)
    assert np.isclose(eq["peak"].iloc[-1], CFG["capital"] + 1000.0)
    assert np.isclose(eq["drawdown_rub"].max(), 3000.0)
    assert np.isclose(eq["drawdown_pct"].max(), 3000.0 / 101000.0 * 100.0)
    m = compute_metrics(df, CFG["capital"])
    assert np.isclose(m["max_drawdown_rub"], 3000.0)
    # капитал НЕ сбрасывается после сделки: equity монотонно копит net_pnl
    manual = CFG["capital"] + np.cumsum(nets)
    assert np.allclose(eq["equity"].values, manual)


# ------------------------------------------------------- прочие метрики
def test_metrics_misc():
    df = _trades([100.0, 50.0, -30.0, -20.0])
    m = compute_metrics(df, CFG["capital"])
    assert m["n_trades"] == 4 and m["wins"] == 2 and m["losses"] == 2
    assert np.isclose(m["win_rate_pct"], 50.0)
    assert np.isclose(m["expectancy"], 25.0)
    assert np.isclose(m["avg_win"], 75.0) and np.isclose(m["avg_loss"], -25.0)
    assert np.isclose(m["payoff_ratio"], 3.0)
    assert m["max_loss_streak"] == 2          # -30, -20 подряд
    assert np.isclose(m["total_commission"], 40.0)
    assert np.isclose(m["total_slippage"], 16.0)   # 4*(2.0+2.0): оба направления
    empty = compute_metrics(_trades([]), CFG["capital"])
    assert empty["n_trades"] == 0 and empty["pf_status"] == "NO_TRADES"
