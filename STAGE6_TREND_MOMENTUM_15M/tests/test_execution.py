# -*- coding: utf-8 -*-
"""Тесты движка исполнения Stage 6 (Т13 п.13: T06-T15, T17, T19-T22, T28-T30)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from helpers import CFG, cfg_mod, day_candles, mk_exec5, mk_sig15
from execution import run_backtest
from risk_management import breakeven_price


def _mask(sig, idx):
    m = np.zeros(len(sig), dtype=bool)
    m[idx] = True
    return m


def _cfg():
    return cfg_mod()


# ------------------------------------------------------- T06/T07 вход и время
def test_t06_t07_entry_after_close_at_next_open():
    sig = mk_sig15([{"dt": "2026-01-05 10:00", "close": 100, "high": 100.5,
                     "atr": 1.0, "close_time": "2026-01-05 10:15"}])
    e = mk_exec5([
        ("2026-01-05 10:05", 99.0, 100.0, 98.5, 99.5, 1000),   # до сигнала — вход запрещён
        ("2026-01-05 10:15", 100.0, 100.4, 99.8, 100.2, 1000),
        ("2026-01-05 10:20", 100.3, 100.5, 100.0, 100.4, 1000),
    ])
    trades, equity, diag = run_backtest(e, sig, _mask(sig, 0), "E5", "A", _cfg())
    assert diag["entries_taken"] == 1
    t = trades[0]
    assert t["entry_time"] == pd.Timestamp("2026-01-05 10:15")     # следующее открытие
    assert t["entry_time"] >= pd.Timestamp("2026-01-05 10:15")     # не раньше закрытия бара
    assert t["entry_price_raw"] == 100.0
    assert np.isclose(t["entry_price"], 100.0 * 1.0002)            # T10: проскальзывание покупки
    # сигнальная свеча закрылась в 10:15, вход по её close (100.2) был бы ошибкой


# ------------------------------------------------------- T08/T10 комиссии входа
def test_t08_t10_entry_costs():
    sig = mk_sig15([{"dt": "2026-01-05 10:00", "close": 100, "high": 100.5,
                     "atr": 1.0, "close_time": "2026-01-05 10:15"}])
    e = day_candles("2026-01-05", price=100.0, seed=5)
    trades, _, diag = run_backtest(e, sig, _mask(sig, 0), "E5", "B", _cfg())
    t = trades[0]
    expected_comm = t["quantity"] * t["entry_price"] * CFG["commission_buy"]
    assert np.isclose(t["entry_commission"], expected_comm)
    assert np.isclose(t["entry_slippage"],
                      (t["entry_price"] - t["entry_price_raw"]) * t["quantity"])
    assert t["quantity"] == int(CFG["capital"] //
                                (1 * t["entry_price"] * (1 + CFG["commission_buy"])))


# ------------------------------------------------------- T09/T11 комиссии выхода
def test_t09_t11_exit_costs():
    sig = mk_sig15([{"dt": "2026-01-05 10:00", "close": 100, "high": 100.5,
                     "atr": 10.0, "close_time": "2026-01-05 10:15"}])   # ATR=10 -> стоп далеко
    e = mk_exec5([
        ("2026-01-05 10:15", 100.0, 101.0, 99.5, 100.5, 1000),
        ("2026-01-05 23:45", 101.0, 101.2, 100.8, 101.0, 1000),        # принудительное закрытие
    ])
    trades, _, diag = run_backtest(e, sig, _mask(sig, 0), "E5", "A", _cfg())
    assert diag["session_closes"] >= 1
    t = trades[0]
    assert t["exit_reason"] == "SESSION_CLOSE"
    expected_comm = t["quantity"] * t["exit_price"] * CFG["commission_sell"]
    assert np.isclose(t["exit_commission"], expected_comm)
    assert np.isclose(t["exit_slippage"],
                      (t["exit_price"] - t["exit_price_raw"]) * t["quantity"])
    assert np.isclose(t["exit_price"], t["exit_price_raw"] * (1 - CFG["slippage_sell"]))


# ------------------------------------------------------- T12 стоп по минимуму свечи
def test_t12_sl_by_candle_low():
    sig = mk_sig15([{"dt": "2026-01-05 10:00", "close": 100, "high": 100.5,
                     "atr": 1.0, "close_time": "2026-01-05 10:15"}])
    e = mk_exec5([
        ("2026-01-05 10:15", 100.0, 100.2, 99.9, 100.1, 1000),   # вход 100.02, стоп 98.02
        ("2026-01-05 10:20", 100.0, 100.1, 98.0, 98.5, 1000),    # low 98.0 <= 98.02
        ("2026-01-05 10:25", 98.5, 98.7, 98.2, 98.4, 1000),
    ])
    trades, _, diag = run_backtest(e, sig, _mask(sig, 0), "E5", "A", _cfg())
    t = trades[0]
    stop = t["entry_price"] - 2.0 * 1.0
    assert t["exit_reason"] == "SL"
    assert np.isclose(t["exit_price_raw"], stop)          # исполнение по стоп-цене
    assert np.isclose(t["exit_price"], stop * (1 - CFG["slippage_sell"]))
    assert t["exit_time"] == pd.Timestamp("2026-01-05 10:20")


# ------------------------------------------------------- T13 гэп через стоп
def test_t13_gap_through_sl_at_open():
    sig = mk_sig15([{"dt": "2026-01-05 10:00", "close": 100, "high": 100.5,
                     "atr": 1.0, "close_time": "2026-01-05 10:15"}])
    e = mk_exec5([
        ("2026-01-05 10:15", 100.0, 100.2, 99.9, 100.1, 1000),
        ("2026-01-05 10:20", 95.0, 96.0, 94.5, 95.5, 1000),   # открытие ниже стопа
    ])
    trades, _, diag = run_backtest(e, sig, _mask(sig, 0), "E5", "A", _cfg())
    t = trades[0]
    assert t["exit_reason"] == "SL"
    assert t["exit_price_raw"] == 95.0                        # по доступной цене открытия
    assert diag["gap_sl_exits"] == 1


# ------------------------------------------------------- T14 TP
def test_t14_tp_works():
    sig = mk_sig15([{"dt": "2026-01-05 10:00", "close": 100, "high": 100.5,
                     "atr": 1.0, "close_time": "2026-01-05 10:15"}])
    e = mk_exec5([
        ("2026-01-05 10:15", 100.0, 100.2, 99.9, 100.1, 1000),
        ("2026-01-05 10:20", 100.0, 103.5, 99.5, 103.0, 1000),   # high >= tp=103.02
    ])
    trades, _, diag = run_backtest(e, sig, _mask(sig, 0), "E5", "B", _cfg())
    t = trades[0]
    tp = t["entry_price"] + 3.0 * 1.0
    assert np.isclose(t["take_profit"], tp)
    assert t["exit_reason"] == "TP"
    assert np.isclose(t["exit_price_raw"], tp)
    # гэп вверх через TP -> исполнение по open (без гарантии TP-цены)
    e2 = mk_exec5([
        ("2026-01-05 10:15", 100.0, 100.2, 99.9, 100.1, 1000),
        ("2026-01-05 10:20", 105.0, 105.5, 104.5, 105.0, 1000),
    ])
    trades2, _, _ = run_backtest(e2, sig, _mask(sig, 0), "E5", "B", _cfg())
    assert trades2[0]["exit_reason"] == "TP" and trades2[0]["exit_price_raw"] == 105.0


# ------------------------------------------------------- T15 одновременные SL и TP
def test_t15_sltp_simultaneous_conservative_sl():
    sig = mk_sig15([{"dt": "2026-01-05 10:00", "close": 100, "high": 100.5,
                     "atr": 1.0, "close_time": "2026-01-05 10:15"}])
    e = mk_exec5([
        ("2026-01-05 10:15", 100.0, 100.2, 99.9, 100.1, 1000),
        ("2026-01-05 10:20", 100.0, 104.0, 97.0, 100.0, 1000),   # и стоп, и TP внутри
    ])
    trades, _, diag = run_backtest(e, sig, _mask(sig, 0), "E5", "B", _cfg())
    t = trades[0]
    assert t["exit_reason"] == "SL"                              # консервативно: сначала SL
    assert np.isclose(t["exit_price_raw"], t["entry_price"] - 2.0)
    assert diag["ambiguous_sltp"] == 1                           # случай учтён отдельно


# ------------------------------------------------------- T19 отрицательный остаток
def test_t19_no_negative_cash():
    sig = mk_sig15([{"dt": "2026-01-05 10:00", "close": 900, "high": 900.5,
                     "atr": 2.0, "close_time": "2026-01-05 10:15"}])
    e = day_candles("2026-01-05", price=900.0, seed=3)
    trades, _, _ = run_backtest(e, sig, _mask(sig, 0), "E5", "B", _cfg())
    t = trades[0]
    assert t["quantity"] == 111                                  # floor(100000/900.63)
    assert t["quantity"] * t["entry_price"] * (1 + CFG["commission_buy"]) <= CFG["capital"] + 1e-6
    assert t["cash_after"] >= 0


# ------------------------------------------------------- T20 кратность лота
def test_t20_quantity_lot_multiple():
    c = cfg_mod(lot=10)
    sig = mk_sig15([{"dt": "2026-01-05 10:00", "close": 100, "high": 100.5,
                     "atr": 2.0, "close_time": "2026-01-05 10:15"}])
    e = day_candles("2026-01-05", price=100.0, seed=4)
    trades, _, _ = run_backtest(e, sig, _mask(sig, 0), "E5", "B", c)
    t = trades[0]
    assert t["quantity"] % 10 == 0
    assert t["lots"] == t["quantity"] // 10


# ------------------------------------------------------- T21 одна позиция
def test_t21_no_two_simultaneous_positions():
    sig = mk_sig15([
        {"dt": "2026-01-05 10:00", "close": 100, "high": 100.5, "atr": 3.0,
         "close_time": "2026-01-05 10:15"},
        {"dt": "2026-01-05 10:15", "close": 101, "high": 101.5, "atr": 3.0,
         "close_time": "2026-01-05 10:30"},
        {"dt": "2026-01-05 10:30", "close": 102, "high": 102.5, "atr": 3.0,
         "close_time": "2026-01-05 10:45"},
        {"dt": "2026-01-05 10:45", "close": 103, "high": 103.5, "atr": 3.0,
         "close_time": "2026-01-05 11:00"},
    ])
    e = day_candles("2026-01-05", start_hhmm="10:15", end_hhmm="11:05",
                    price=100.0, seed=8)
    trades, _, diag = run_backtest(e, sig, np.ones(len(sig), dtype=bool),
                                   "E5", "B", _cfg())
    assert len(trades) >= 1
    t0 = trades[0]
    for t in trades[1:]:
        assert t["entry_time"] >= t0["exit_time"], "пересечение позиций"
        t0 = t
    assert diag["repeat_signals"] >= 1      # сигналы во время позиции учтены как повторные


# ------------------------------------------------------- T22 без переноса через ночь
def test_t22_no_overnight():
    sig = mk_sig15([{"dt": "2026-01-05 10:00", "close": 100, "high": 100.5,
                     "atr": 30.0, "close_time": "2026-01-05 10:15"}])  # стоп далеко
    e = pd.concat([day_candles("2026-01-05", price=100.0, seed=1),
                   day_candles("2026-01-06", price=100.0, seed=2)],
                  ignore_index=True)
    trades, _, diag = run_backtest(e, sig, _mask(sig, 0), "E5", "A", _cfg())
    assert len(trades) == 1
    t = trades[0]
    assert t["entry_time"].date() == t["exit_time"].date()       # позиция не через ночь
    assert t["exit_reason"] == "SESSION_CLOSE"
    assert t["exit_time"] >= pd.Timestamp("2026-01-05 23:45")


# ------------------------------------------------------- T17 стоп со следующей свечи
def test_t17_updated_stop_active_from_next_candle():
    sig = mk_sig15([
        {"dt": "2026-01-05 10:00", "close": 100, "high": 100.5, "atr": 1.0,
         "close_time": "2026-01-05 10:15"},                      # сигнальный бар
        {"dt": "2026-01-05 10:15", "close": 100.5, "high": 100.8, "atr": 0.5,
         "close_time": "2026-01-05 10:30"},                      # закроется в 10:30:
    ])                                                            # ATR-трейлинг 100.5-0.75=99.75
    e = mk_exec5([
        ("2026-01-05 10:15", 100.0, 100.1, 99.9, 100.0, 1000),   # вход
        ("2026-01-05 10:20", 100.0, 100.1, 99.0, 100.0, 1000),   # low 99.0 > старого стопа
        ("2026-01-05 10:25", 100.0, 100.1, 99.0, 100.0, 1000),   # new stop ещё НЕ активен
        ("2026-01-05 10:30", 100.0, 100.1, 99.0, 100.0, 1000),   # бар закрылся в 10:30 ->
    ])                                                            # стоп 99.75 действует с этой свечи
    trades, _, _ = run_backtest(e, sig, _mask(sig, 0), "E5", "A", _cfg())
    t = trades[0]
    assert t["exit_reason"] == "TRAILING"
    assert t["exit_time"] == pd.Timestamp("2026-01-05 10:30")
    assert np.isclose(t["exit_price_raw"], 99.75)
    assert np.isclose(t["final_stop"], 99.75)
    assert t["initial_stop"] < 99.0                              # свечи 10:20/10:25 не выбили


# ------------------------------------------------------- T28 повторяемость
def test_t28_rerun_identical():
    sig = mk_sig15([
        {"dt": "2026-01-05 10:00", "close": 100, "high": 100.5, "atr": 1.5,
         "close_time": "2026-01-05 10:15"},
        {"dt": "2026-01-05 10:15", "close": 101, "high": 101.5, "atr": 1.2,
         "close_time": "2026-01-05 10:30"},
        {"dt": "2026-01-05 10:30", "close": 102, "high": 102.5, "atr": 1.0,
         "close_time": "2026-01-05 10:45"},
        {"dt": "2026-01-05 10:45", "close": 101, "high": 101.5, "atr": 0.9,
         "close_time": "2026-01-05 11:00"},
    ])
    e = day_candles("2026-01-05", start_hhmm="10:15", end_hhmm="11:00",
                    price=100.0, seed=17)
    res = []
    for _ in range(2):
        trades, equity, diag = run_backtest(e.copy(), sig.copy(),
                                            np.ones(len(sig), dtype=bool),
                                            "E5", "A", _cfg(), True)
        df = pd.DataFrame(trades)
        if "stop_history" in df.columns:
            df = df.drop(columns=["stop_history"])
        res.append((df, diag["entries_taken"]))
    pd.testing.assert_frame_equal(res[0][0], res[1][0])
    assert res[0][1] == res[1][1]


# ------------------------------------------------------- T29/T30 согласованность журнала
def test_t29_t30_journal_cash_consistency():
    sig = mk_sig15([
        {"dt": "2026-01-05 10:00", "close": 100, "high": 100.5, "atr": 1.0,
         "close_time": "2026-01-05 10:15"},
        {"dt": "2026-01-05 11:00", "close": 101, "high": 101.5, "atr": 1.0,
         "close_time": "2026-01-05 11:15"},
        {"dt": "2026-01-05 12:00", "close": 102, "high": 102.5, "atr": 1.0,
         "close_time": "2026-01-05 12:15"},
    ])
    e = day_candles("2026-01-05", start_hhmm="10:15", end_hhmm="13:00",
                    price=100.0, seed=23)
    trades, _, _ = run_backtest(e, sig, np.ones(len(sig), dtype=bool),
                                "E5", "B", _cfg())
    df = pd.DataFrame(trades)
    assert len(df) >= 1
    # T29: сумма net_pnl == финальный капитал - стартовый
    total = df["net_pnl"].sum()
    assert np.isclose(df.iloc[-1]["cash_after"] - CFG["capital"], total)
    # T30: PnL каждой сделки сходится с движением денежного баланса
    for _, t in df.iterrows():
        out = t["quantity"] * t["exit_price"] * (1 - CFG["commission_sell"])
        inn = t["quantity"] * t["entry_price"] * (1 + CFG["commission_buy"])
        assert np.isclose(t["net_pnl"], out - inn)
        gross = (t["exit_price_raw"] - t["entry_price_raw"]) * t["quantity"]
        assert np.isclose(t["gross_pnl"], gross)


# ------------------------------------------------------- отмена входа у конца сессии
def test_entry_cancelled_near_session_end():
    sig = mk_sig15([{"dt": "2026-01-05 23:30", "close": 100, "high": 100.5,
                     "atr": 1.0, "close_time": "2026-01-05 23:45"}])  # сигнал в 23:45
    e = mk_exec5([("2026-01-05 23:45", 100.0, 100.2, 99.9, 100.1, 1000)])
    trades, _, diag = run_backtest(e, sig, _mask(sig, 0), "E5", "A", _cfg())
    assert diag["entries_taken"] == 0 and diag["cancelled_session_end"] == 1
    assert len(trades) == 0


# ------------------------------------------------------- безубыток покрывает издержки (T18-подготовка)
def test_breakeven_price_covers_costs():
    be = breakeven_price(100.02, CFG)
    assert np.isclose(be, 100.15, atol=1e-9)   # 100.02*1.0005/0.9993 = 100.1401 -> 100.15
    qty = 999
    out = qty * be * (1 - CFG["slippage_sell"]) * (1 - CFG["commission_sell"])
    inn = qty * 100.02 * (1 + CFG["commission_buy"])
    assert out >= inn                          # T18: выход по BE >= безубыток с издержками
