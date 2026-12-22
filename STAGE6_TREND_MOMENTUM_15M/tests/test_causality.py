# -*- coding: utf-8 -*-
"""Тест причинности Stage 6 (ТЗ п.13 п.25 + дополнительный тест причинности).

1) Индикаторы: изменение/удаление БУДУЩИХ свечей не меняет значения
   индикаторов на прошлых барах.
2) Исполнение: изменение будущих 5m свечей не меняет уже сформированные
   сигналы и исполненные сделки прошлого.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from helpers import CFG, day_candles, mk_exec5, mk_sig15
from indicators import compute_indicators
from execution import run_backtest


def _sig_frame(n, start="2026-01-05 10:00"):
    rng = np.random.default_rng(42)
    close = 100 + np.cumsum(rng.normal(0, 0.4, n))
    dt = pd.date_range(start, periods=n, freq="15min")
    df = pd.DataFrame({
        "dt": dt, "open": close, "high": close + 0.4, "low": close - 0.4,
        "close": close, "volume": rng.integers(500, 3000, n).astype(float)})
    return df


def test_indicator_causality():
    df = _sig_frame(160)
    full = compute_indicators(df, CFG)
    truncated = compute_indicators(df.iloc[:120].copy(), CFG)
    cols = ["sma9", "sma21", "sma100", "rsi14", "atr14", "adx14", "vol_ma20"]
    np.testing.assert_allclose(full[cols].iloc[:120].values,
                               truncated[cols].values, atol=1e-9)
    # изменение будущих значений не влияет на прошлое
    df2 = df.copy()
    df2.loc[120:, ["open", "high", "low", "close", "volume"]] *= 2.0
    changed = compute_indicators(df2, CFG)
    np.testing.assert_allclose(full[cols].iloc[:120].values,
                               changed[cols].iloc[:120].values, atol=1e-9)


def test_engine_causality():
    # сценарий: 2 торговых дня, сигналы на первом дне, сделки в обе стороны
    sig = mk_sig15([
        {"dt": "2026-01-05 10:00", "close": 100, "high": 100.5, "atr": 1.0,
         "close_time": "2026-01-05 10:15"},
        {"dt": "2026-01-05 11:00", "close": 101, "high": 101.5, "atr": 1.0,
         "close_time": "2026-01-05 11:15"},
        {"dt": "2026-01-05 12:00", "close": 102, "high": 102.5, "atr": 1.0,
         "close_time": "2026-01-05 12:15"},
    ])
    e = pd.concat([day_candles("2026-01-05", start_hhmm="10:15", end_hhmm="13:00",
                               price=100.0, seed=31),
                   day_candles("2026-01-06", start_hhmm="10:00", end_hhmm="12:00",
                               price=100.0, seed=32)], ignore_index=True)
    mask = np.ones(len(sig), dtype=bool)
    trades, _, _ = run_backtest(e, sig, mask, "E5", "A", CFG)
    cutoff = pd.Timestamp("2026-01-05 23:59")
    past = [t for t in trades if t["exit_time"] <= cutoff]
    assert len(past) >= 1

    # портис ФУТУРНЫЕ свечи (весь второй торговый день): сделки первого дня
    # обязаны остаться идентичными
    e2 = e.copy()
    future_mask = e2["dt"] >= pd.Timestamp("2026-01-06 00:00")
    e2.loc[future_mask, ["open", "high", "low", "close"]] *= 1.7
    e2.loc[future_mask, "volume"] *= 5
    trades2, _, _ = run_backtest(e2, sig, mask, "E5", "A", CFG)
    past2 = [t for t in trades2 if t["exit_time"] <= cutoff]
    assert len(past2) == len(past)
    for a, b in zip(past, past2):
        for k in ("signal_time", "entry_time", "exit_time", "entry_price_raw",
                  "entry_price", "exit_price_raw", "exit_price", "quantity",
                  "net_pnl", "exit_reason"):
            av, bv = a[k], b[k]
            if isinstance(av, float):
                assert np.isclose(av, bv), (k, av, bv)
            else:
                assert av == bv, (k, av, bv)
