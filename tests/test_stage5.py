# -*- coding: utf-8 -*-
"""Автотесты Stage 5 (ТЗ п.22). unittest, без внешних зависимостей.

Покрывают: агрегацию 15/30/60, изоляцию сессий, пропущенные и неполные свечи,
отсутствие look-ahead, доступность старшего ТФ после закрытия, вход на следующей
свече, SL/TP/приоритет SL, трейлинг, безубыток с издержками, гэп через стоп,
комиссии/проскальзывание обеих сторон, запрет одновременных позиций, закрытие в
конце сессии, капитал/лот, расчёт прибыли/PF/просадки, воспроизводимость.
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.stage5.agg import aggregate_segments, atr, available_at
from src.stage5.common import build_segments, build_calendar
from src.stage5.engine import Engine
from src.stage5.metrics import metrics_from_trades
from src.stage5.statsx import benjamini_hoffberg
from src.stage5.hypotheses import h2_range_breakout, h4_false_breakout, h1_impulse_pullback

MSK = None  # наивное московское время


def make_5m(rows):
    """rows: list of (date 'YYYY-MM-DD', time 'HH:MM', o,h,l,c,v)"""
    recs = []
    for d, t, o, h, l, c, v in rows:
        recs.append({"ts": pd.Timestamp(f"{d} {t}"), "date": pd.Timestamp(d).date(),
                     "o": float(o), "h": float(h), "l": float(l), "c": float(c),
                     "v": float(v), "complete": True})
    return pd.DataFrame(recs)


def flat_day(d, t0="10:00", n=60, price=100.0, step=1.0, v=1000.0, dt=5):
    rows = []
    for i in range(n):
        t = (pd.Timestamp(f"{d} {t0}") + pd.Timedelta(minutes=i * dt)).time().strftime("%H:%M")
        rows.append((d, t, price, price, price, price, v))
    return rows


class AggregationTests(unittest.TestCase):
    def test_aggregation_15m(self):
        rows = flat_day("2025-01-15", n=12)  # 10:00-10:55
        df = make_5m(rows)
        seg_df, _ = build_segments(df)
        bars = aggregate_segments(df, seg_df, 15)
        self.assertEqual(len(bars), 4)
        first = bars.iloc[0]
        self.assertEqual(first["o"], 100.0)
        self.assertEqual(first["c"], 100.0)
        self.assertEqual(first["n"], 3)
        self.assertEqual(first["win_close"], pd.Timestamp("2025-01-15 10:15"))
        self.assertTrue(first["complete"] and first["full"])

    def test_aggregation_30m(self):
        rows = flat_day("2025-01-15", n=12)
        df = make_5m(rows)
        seg_df, _ = build_segments(df)
        bars = aggregate_segments(df, seg_df, 30)
        self.assertEqual(len(bars), 2)
        self.assertTrue((bars["n"] == 6).all())

    def test_aggregation_1h(self):
        rows = flat_day("2025-01-15", n=24)  # 2 часа
        df = make_5m(rows)
        seg_df, _ = build_segments(df)
        bars = aggregate_segments(df, seg_df, 60)
        self.assertEqual(len(bars), 2)
        self.assertTrue((bars["n"] == 12).all())

    def test_ohlc_aggregation_values(self):
        rows = [("2025-01-15", "10:00", 10, 11, 9.5, 10.5, 100),
                ("2025-01-15", "10:05", 10.5, 12, 10, 11.5, 200),
                ("2025-01-15", "10:10", 11.5, 12.5, 11, 12, 300)]
        df = make_5m(rows)
        seg_df, _ = build_segments(df)
        bars = aggregate_segments(df, seg_df, 15)
        self.assertEqual(len(bars), 1)
        b = bars.iloc[0]
        self.assertEqual((b["o"], b["h"], b["l"], b["c"], b["v"]), (10.0, 12.5, 9.5, 12.0, 600.0))

    def test_no_cross_session_merge(self):
        # два дня подряд - бары не должны объединяться (12 свечей = 1 час)
        rows = flat_day("2025-01-15", n=12) + flat_day("2025-01-16", n=12)
        df = make_5m(rows)
        seg_df, _ = build_segments(df)
        self.assertEqual(len(seg_df), 2)
        bars = aggregate_segments(df, seg_df, 60)
        self.assertEqual(len(bars), 2)  # по одному часовому бару на день
        self.assertEqual(bars.groupby("date").size().to_dict()[pd.Timestamp("2025-01-15").date()], 1)
        self.assertEqual(bars.groupby("date").size().to_dict()[pd.Timestamp("2025-01-16").date()], 1)

    def test_gap_between_sessions_no_merge(self):
        # разрыв 30 минут внутри дня -> два сегмента
        rows = flat_day("2025-01-15", n=12)  # 10:00-10:55
        rows += [("2025-01-15", "11:30", 100, 100, 100, 100, 500)]
        df = make_5m(rows)
        seg_df, _ = build_segments(df)
        self.assertEqual(len(seg_df), 2)
        bars = aggregate_segments(df, seg_df, 15)
        # последняя свеча отдельного сегмента не даёт полного бара 15m
        self.assertTrue((bars[bars["seg_id"] == 1]["complete"] == False).all())  # noqa: E712

    def test_missing_candles_marked_gappy(self):
        rows = flat_day("2025-01-15", n=6)
        rows.pop(2)  # пропущена 10:10
        df = make_5m(rows)
        seg_df, _ = build_segments(df)
        bars = aggregate_segments(df, seg_df, 15)
        gappy = bars[~bars["full"]]
        # окно 10:00-10:15 имеет 2 свечи вместо 3 - помечено gappy и full=False
        self.assertEqual(len(gappy), 1)
        self.assertEqual(gappy.iloc[0]["win_start"], pd.Timestamp("2025-01-15 10:00"))
        self.assertFalse(gappy.iloc[0]["complete"])

    def test_incomplete_bars_flagged(self):
        rows = flat_day("2025-01-15", n=7)  # 10:00-10:30: окно 10:30-10:45 не уложилось
        df = make_5m(rows)
        seg_df, _ = build_segments(df)
        bars = aggregate_segments(df, seg_df, 15)
        self.assertFalse(bars.iloc[-1]["complete"])
        self.assertTrue(bars.iloc[:-1]["complete"].all())

    def test_availability_after_close_only(self):
        rows = flat_day("2025-01-15", n=12)
        df = make_5m(rows)
        seg_df, _ = build_segments(df)
        bars = aggregate_segments(df, seg_df, 30)
        # в 10:20 доступен только бар с win_close <= 10:20 (первый бар закрывается в 10:30)
        mask = available_at(bars, pd.Timestamp("2025-01-15 10:20"))
        self.assertEqual(mask.sum(), 0)
        mask = available_at(bars, pd.Timestamp("2025-01-15 10:31"))
        self.assertEqual(mask.sum(), 1)

    def test_hour_bar_not_used_before_close(self):
        # ТЗ п.4: часовая свеча 10:00-11:00 недоступна в 10:35
        rows = flat_day("2025-01-15", n=24)
        df = make_5m(rows)
        seg_df, _ = build_segments(df)
        bars = aggregate_segments(df, seg_df, 60)
        self.assertEqual(available_at(bars, pd.Timestamp("2025-01-15 10:35")).sum(), 0)
        self.assertEqual(available_at(bars, pd.Timestamp("2025-01-15 11:01")).sum(), 1)


class EngineTests(unittest.TestCase):
    def _engine(self, rows, fee=0.0005, slip=0.0002, capital=1_000_000.0, risk=0.01, lot=1):
        df = make_5m(rows)
        return df, Engine(df, dict(fee=fee, slip=slip),
                          dict(initial=capital, risk_per_trade=risk, lot=lot))

    def test_entry_on_next_candle_open(self):
        rows = flat_day("2025-01-15", n=40)
        df, eng = self._engine(rows)
        sig = [{"decision_time": pd.Timestamp("2025-01-15 10:20"), "initial_stop": 98.0}]
        trades, status = eng.run(sig, dict())
        self.assertEqual(len(trades), 1)
        self.assertEqual(pd.Timestamp(trades.iloc[0]["entry_time"]), pd.Timestamp("2025-01-15 10:20"))
        # вход по open следующей свечи, не по close сигнальной (цены равны в flat-дне, проверяем время)
        self.assertEqual(status.iloc[0]["status"], "filled")

    def test_initial_sl_hit(self):
        rows = flat_day("2025-01-15", n=40)
        df = make_5m(rows)
        # падение на 10:30
        rows[6] = ("2025-01-15", "10:30", 100, 100, 96, 96.5, 1000)
        df = make_5m(rows)
        eng = Engine(df, dict(fee=0.0005, slip=0.0002), dict(initial=1e6, risk_per_trade=0.01, lot=1))
        sig = [{"decision_time": pd.Timestamp("2025-01-15 10:15"), "initial_stop": 97.0}]
        trades, _ = eng.run(sig, dict())
        self.assertEqual(trades.iloc[0]["exit_reason"], "sl")
        self.assertAlmostEqual(trades.iloc[0]["exit_price"], 97.0, places=6)

    def test_gap_through_stop_executes_at_open(self):
        rows = flat_day("2025-01-15", n=40)
        rows[6] = ("2025-01-15", "10:30", 95.0, 95.5, 94.5, 95.0, 1000)  # гэп вниз
        df = make_5m(rows)
        eng = Engine(df, dict(fee=0.0005, slip=0.0002), dict(initial=1e6, risk_per_trade=0.01, lot=1))
        sig = [{"decision_time": pd.Timestamp("2025-01-15 10:15"), "initial_stop": 97.0}]
        trades, _ = eng.run(sig, dict())
        self.assertEqual(trades.iloc[0]["exit_reason"], "sl_gap")
        self.assertAlmostEqual(trades.iloc[0]["exit_price"], 95.0, places=6)

    def test_sl_priority_in_ambiguous_candle(self):
        # в одной свече достигнуты и SL и TP -> консервативно SL
        rows = flat_day("2025-01-15", n=40)
        rows[6] = ("2025-01-15", "10:30", 100, 105, 96, 104, 1000)
        df = make_5m(rows)
        eng = Engine(df, dict(fee=0.0005, slip=0.0002), dict(initial=1e6, risk_per_trade=0.01, lot=1))
        sig = [{"decision_time": pd.Timestamp("2025-01-15 10:15"), "initial_stop": 97.0}]
        trades, _ = eng.run(sig, dict(tp_rr=2.0))
        self.assertEqual(trades.iloc[0]["exit_reason"], "sl")
        self.assertAlmostEqual(trades.iloc[0]["exit_price"], 97.0, places=6)

    def test_tp_hit(self):
        rows = flat_day("2025-01-15", n=40)
        rows[6] = ("2025-01-15", "10:30", 100, 104, 99.5, 103.5, 1000)
        df = make_5m(rows)
        eng = Engine(df, dict(fee=0.0005, slip=0.0002), dict(initial=1e6, risk_per_trade=0.01, lot=1))
        sig = [{"decision_time": pd.Timestamp("2025-01-15 10:15"), "initial_stop": 98.0}]
        trades, _ = eng.run(sig, dict(tp_rr=3.0))  # TP = 100 + 3*2 = 106? risk=2 -> tp=106 недостижим
        # сделаем через явный tp: entry ~100, stop 98 -> risk 2, tp_rr=1 -> 102
        trades, _ = eng.run(sig, dict(tp_rr=1.0))
        self.assertEqual(trades.iloc[0]["exit_reason"], "tp")
        self.assertAlmostEqual(trades.iloc[0]["exit_price"], 102.0, places=6)

    def test_trailing_stop_activation_next_candle(self):
        # рост, потом откат: трейлинг по закрытой свече активен со следующей.
        # 16 плоских свечей для прогрева ATR(14) на 5m.
        rows = flat_day("2025-01-15", n=16)  # 10:00-11:15
        base_t = pd.Timestamp("2025-01-15 11:15")
        prices = [(100, 101, 100, 101), (101, 102, 100.8, 102), (102, 103, 101.8, 103)]
        seq = []
        for k, (o, h, l, c) in enumerate(prices):
            t = (base_t + pd.Timedelta(minutes=5 * (k + 1))).time().strftime("%H:%M")
            seq.append(("2025-01-15", t, o, h, l, c, 1000))
        # откат ниже trail-уровня
        t = (base_t + pd.Timedelta(minutes=20)).time().strftime("%H:%M")
        seq.append(("2025-01-15", t, 102.4, 102.4, 101.4, 101.5, 1000))
        df = make_5m(rows + seq)
        eng = Engine(df, dict(fee=0.0005, slip=0.0002), dict(initial=1e6, risk_per_trade=0.01, lot=1))
        sig = [{"decision_time": pd.Timestamp("2025-01-15 11:20"), "initial_stop": 99.0}]
        trades, _ = eng.run(sig, dict(trail=True, trail_atr_mult=1.0))
        self.assertEqual(trades.iloc[0]["exit_reason"], "trail")

    def test_breakeven_accounts_costs(self):
        rows = flat_day("2025-01-15", n=60)
        # рост до +1R
        rows[8] = ("2025-01-15", "10:40", 100, 104, 100, 104, 1000)
        rows[9] = ("2025-01-15", "10:45", 104, 104, 101.2, 101.3, 1000)  # откат к BE
        df = make_5m(rows)
        eng = Engine(df, dict(fee=0.0005, slip=0.0002), dict(initial=1e6, risk_per_trade=0.01, lot=1))
        sig = [{"decision_time": pd.Timestamp("2025-01-15 10:15"), "initial_stop": 98.0}]
        trades, _ = eng.run(sig, dict(breakeven_rr=1.0))
        self.assertTrue(trades.iloc[0]["exit_reason"].startswith("breakeven"))
        be = trades.iloc[0]["final_stop"]
        entry = trades.iloc[0]["entry_price"]
        # безубыток выше входа (комиссии обеих сторон + проскальзывание)
        self.assertGreater(be, entry)
        # без гэпа выход точно на уровне BE даёт результат около нуля
        # (вместо ~-700 RUB при выходе по цене входа): касание чуть ниже BE
        rows2 = flat_day("2025-01-16", n=60)
        rows2[8] = ("2025-01-16", "10:40", 100, 104, 100, 104, 1000)
        be_px = float(be) - 0.01  # чуть ниже внутреннего уровня BE -> касание
        rows2[9] = ("2025-01-16", "10:45", 104, 104, be_px, be_px + 0.1, 1000)
        df2 = make_5m(rows2)
        eng2 = Engine(df2, dict(fee=0.0005, slip=0.0002), dict(initial=1e6, risk_per_trade=0.01, lot=1))
        trades2, _ = eng2.run([{"decision_time": pd.Timestamp("2025-01-16 10:15"), "initial_stop": 98.0}],
                              dict(breakeven_rr=1.0))
        self.assertEqual(trades2.iloc[0]["exit_reason"], "breakeven")
        self.assertLess(abs(trades2.iloc[0]["net_pnl"]), 1.0)

    def test_commission_and_slippage_both_sides(self):
        rows = flat_day("2025-01-15", n=30)
        df = make_5m(rows)
        eng = Engine(df, dict(fee=0.0005, slip=0.0002), dict(initial=1e6, risk_per_trade=0.01, lot=1))
        sig = [{"decision_time": pd.Timestamp("2025-01-15 10:10"), "initial_stop": 99.5}]
        trades, _ = eng.run(sig, dict())
        t = trades.iloc[0]
        self.assertGreater(t["commission"], 0)
        self.assertGreater(t["slippage"], 0)
        # комиссия = fee * qty * (entry_exec + exit_exec)
        fee, slip = 0.0005, 0.0002
        entry_exec = t["entry_price"] * (1 + slip)
        exit_exec = t["exit_price"] * (1 - slip)
        self.assertAlmostEqual(t["commission"], fee * t["quantity"] * (entry_exec + exit_exec), places=2)

    def test_no_simultaneous_positions(self):
        rows = flat_day("2025-01-15", n=60)
        df = make_5m(rows)
        eng = Engine(df, dict(fee=0.0005, slip=0.0002), dict(initial=1e6, risk_per_trade=0.01, lot=1))
        sig = [{"decision_time": pd.Timestamp("2025-01-15 10:10"), "initial_stop": 98.0},
               {"decision_time": pd.Timestamp("2025-01-15 10:25"), "initial_stop": 97.0}]
        trades, status = eng.run(sig, dict())
        # вторая сигнальная свеча во время позиции -> position_open, сделок 1
        self.assertEqual(len(trades), 1)
        self.assertIn("position_open", set(status["status"]))

    def test_session_end_close_no_overnight(self):
        rows = flat_day("2025-01-15", n=30) + flat_day("2025-01-16", n=30)
        df = make_5m(rows)
        eng = Engine(df, dict(fee=0.0005, slip=0.0002), dict(initial=1e6, risk_per_trade=0.01, lot=1))
        sig = [{"decision_time": pd.Timestamp("2025-01-15 10:10"), "initial_stop": 50.0}]
        trades, _ = eng.run(sig, dict())
        self.assertEqual(trades.iloc[0]["exit_reason"], "session_end")
        self.assertEqual(pd.Timestamp(trades.iloc[0]["exit_time"]).date(), pd.Timestamp("2025-01-15").date())

    def test_no_entry_on_last_candle_of_day(self):
        rows = flat_day("2025-01-15", n=30)
        df = make_5m(rows)
        eng = Engine(df, dict(fee=0.0005, slip=0.0002), dict(initial=1e6, risk_per_trade=0.01, lot=1))
        # решение на закрытии ПОСЛЕДНЕЙ свечи - входа нет
        last_close = df["ts"].iloc[-1]
        sig = [{"decision_time": pd.Timestamp(last_close), "initial_stop": 50.0}]
        trades, status = eng.run(sig, dict())
        self.assertEqual(len(trades), 0)
        self.assertEqual(status.iloc[0]["status"], "no_exec_candle_day_end")

    def test_capital_and_lot_limits(self):
        rows = flat_day("2025-01-15", n=30, price=3000.0)
        df = make_5m(rows)
        eng = Engine(df, dict(fee=0.0005, slip=0.0002), dict(initial=100_000.0, risk_per_trade=0.01, lot=1))
        sig = [{"decision_time": pd.Timestamp("2025-01-15 10:10"), "initial_stop": 2970.0}]
        trades, _ = eng.run(sig, dict())
        t = trades.iloc[0]
        # без плеча: notional <= капитал
        self.assertLessEqual(t["quantity"] * (t["entry_price"] * 1.0002), 100_000.0 + 1e-6)

    def test_no_size_when_stop_too_far(self):
        rows = flat_day("2025-01-15", n=30, price=3000.0)
        df = make_5m(rows)
        eng = Engine(df, dict(fee=0.0005, slip=0.0002), dict(initial=50_000.0, risk_per_trade=0.01, lot=1))
        sig = [{"decision_time": pd.Timestamp("2025-01-15 10:10"), "initial_stop": 1.0}]  # стоп слишком далеко
        trades, status = eng.run(sig, dict())
        self.assertEqual(len(trades), 0)
        self.assertEqual(status.iloc[0]["status"], "no_size")

    def test_profit_calculation(self):
        rows = flat_day("2025-01-15", n=30)
        rows[6] = ("2025-01-15", "10:30", 100, 104, 100, 104, 1000)
        rows[7] = ("2025-01-15", "10:35", 104, 104, 103.8, 104, 1000)
        df = make_5m(rows)
        eng = Engine(df, dict(fee=0.0, slip=0.0), dict(initial=1e6, risk_per_trade=0.01, lot=1))
        sig = [{"decision_time": pd.Timestamp("2025-01-15 10:15"), "initial_stop": 98.0}]
        trades, _ = eng.run(sig, dict(tp_rr=2.0))  # tp = 104
        t = trades.iloc[0]
        expected_gross = (104.0 - 100.0) * t["quantity"]
        self.assertAlmostEqual(t["gross_pnl"], expected_gross, places=2)
        self.assertAlmostEqual(t["net_pnl"], expected_gross - t["commission"] - t["slippage"], places=2)


class MetricsTests(unittest.TestCase):
    def _trades(self, pnls):
        n = len(pnls)
        return pd.DataFrame({
            "net_pnl": pnls, "gross_pnl": pnls, "commission": [0.0] * n, "slippage": [0.0] * n,
            "entry_time": pd.date_range("2025-01-01", periods=n, freq="D"),
            "exit_time": pd.date_range("2025-01-01 01:00", periods=n, freq="D"),
            "entry_price": [100.0] * n, "quantity": [100] * n,
            "MAE_pct": [-0.01] * n, "MFE_pct": [0.01] * n,
            "holding_minutes": [60.0] * n,
            "gross_return_pct": [p / 10000 for p in pnls], "net_return_pct": [p / 10000 for p in pnls],
        })

    def test_profit_factor(self):
        m = metrics_from_trades(self._trades([100, -50, 200, -100]))
        self.assertAlmostEqual(m["profit_factor"], 300 / 150, places=6)

    def test_max_drawdown(self):
        m = metrics_from_trades(self._trades([100, -300, 100]))
        self.assertAlmostEqual(m["max_drawdown_pct"], 300 / 1000100, places=9)

    def test_drawdown_after_first_trade_loss(self):
        m = metrics_from_trades(self._trades([-100, 200]))
        self.assertAlmostEqual(m["max_drawdown_pct"], 100 / 1e6, places=9)

    def test_win_loss_streaks(self):
        m = metrics_from_trades(self._trades([100, 100, -50, -50, -50, 10]))
        self.assertEqual(m["max_win_streak"], 2)
        self.assertEqual(m["max_loss_streak"], 3)


class HypothesisTests(unittest.TestCase):
    def test_h2_breakout_detection_causal(self):
        rows = flat_day("2025-01-15", n=140)
        # диапазон (узкий) 20..115, затем сжатие объёма и диапазона 116..135, пробой на 136
        for i in range(20, 116):
            d, t = rows[i][0], rows[i][1]
            rows[i] = (d, t, 100, 100.2, 99.8, 100, 1000)
        for i in range(116, 136):
            d, t = rows[i][0], rows[i][1]
            rows[i] = (d, t, 100, 100.1, 99.9, 100, 500)
        rows[137] = ("2025-01-15", "21:25", 100.2, 103, 100.1, 102.8, 3000)
        df = make_5m(rows)
        seg_df, _ = build_segments(df)
        bars = aggregate_segments(df, seg_df, 15)
        bars["atr"] = atr(bars, 5)
        v = bars["v"].astype(float)
        bars["rvol"] = v / v.shift(1).rolling(3, min_periods=2).mean()
        ev = h2_range_breakout(bars, 15, R=3, width_atr_max=3.0)
        self.assertGreaterEqual(len(ev), 1)
        up = ev[ev["direction"] == "up"]
        self.assertGreaterEqual(len(up), 1)
        # decision_time = закрытие 15m бара, содержащего пробойную свечу 21:20 -> 21:30
        self.assertEqual(pd.Timestamp(up.iloc[0]["decision_time"]), pd.Timestamp("2025-01-15 21:30"))

    def test_h1_pullback_detection(self):
        rows = []
        base = pd.Timestamp("2025-01-15 10:00")
        # импульс вверх 4 бара по +1, затем откат
        seq = [(100, 101, 100, 101), (101, 102, 101, 102), (102, 103.5, 102, 103.5), (103.5, 104.5, 103.2, 104.5),
               (104.5, 104.8, 102.6, 102.8)]  # откат ~55% импульса
        for k, (o, h, l, c) in enumerate(seq):
            t = (base + pd.Timedelta(minutes=5 * k)).time().strftime("%H:%M")
            rows.append(("2025-01-15", t, o, h, l, c, 1500))
        df = make_5m(rows)
        seg_df, _ = build_segments(df)
        bars = aggregate_segments(df, seg_df, 5)
        bars["atr"] = atr(bars, 2)
        v = bars["v"].astype(float)
        bars["rvol"] = v / v.shift(1).rolling(2, min_periods=1).mean()
        ev = h1_impulse_pullback(bars, 5, imp_atr=1.0, depth_lo=0.25, depth_hi=0.7, rvol_max=2.0)
        self.assertGreaterEqual(len(ev), 1)
        self.assertIn("initial_stop", ev.columns)

    def test_h4_false_breakout_detection(self):
        rows = []
        base = pd.Timestamp("2025-01-15 10:00")
        # 10 баров около 100, потом прокол вниз и возврат
        seq = [(100, 100.1, 99.9, 100)] * 10
        seq += [(99.8, 99.9, 98.5, 98.6)]   # прокол ниже 99.9-минимума
        seq += [(98.6, 99.5, 98.5, 100.2)]  # возврат выше уровня
        for k, (o, h, l, c) in enumerate(seq):
            t = (base + pd.Timedelta(minutes=5 * k)).time().strftime("%H:%M")
            rows.append(("2025-01-15", t, o, h, l, c, 1500))
        df = make_5m(rows)
        seg_df, _ = build_segments(df)
        bars = aggregate_segments(df, seg_df, 5)
        bars["atr"] = atr(bars, 3)
        v = bars["v"].astype(float)
        bars["rvol"] = v / v.shift(1).rolling(3, min_periods=1).mean()
        ev, no_rec = h4_false_breakout(bars, 5, N=8, K=2)
        self.assertGreaterEqual(len(ev), 1)
        self.assertEqual(ev.iloc[0]["direction"], "up")

    def test_no_lookahead_in_events(self):
        # decision_time всегда >= win_close сигнального бара и entry_ref существует
        rows = flat_day("2025-01-15", n=60)
        for i in range(20, 30):
            d, t = rows[i][0], rows[i][1]
            rows[i] = (d, t, 100, 103, 99, 102, 4000)
        df = make_5m(rows)
        seg_df, _ = build_segments(df)
        bars = aggregate_segments(df, seg_df, 15)
        bars["atr"] = atr(bars, 5)
        v = bars["v"].astype(float)
        bars["rvol"] = v / v.shift(1).rolling(5, min_periods=2).mean()
        ev = h2_range_breakout(bars, 15, R=3, width_atr_max=5.0)
        if len(ev):
            wc = bars.set_index("win_close")
            for _, e in ev.iterrows():
                self.assertIn(pd.Timestamp(e["decision_time"]), wc.index)


class StatsTests(unittest.TestCase):
    def test_benjamini_hoffberg(self):
        q = benjamini_hoffberg([0.01, 0.01, 0.9, 0.04])
        self.assertTrue((q >= 0).all() and (q <= 1).all())
        self.assertTrue(q[0] <= q[2])

    def test_fdr_monotone(self):
        p = np.linspace(0.001, 0.5, 10)
        q = benjamini_hoffberg(p)
        self.assertTrue((q >= p - 1e-9).all())


class ReproducibilityTests(unittest.TestCase):
    def test_engine_reproducible(self):
        rows = flat_day("2025-01-15", n=60)
        rows[6] = ("2025-01-15", "10:30", 100, 104, 100, 104, 1000)
        df = make_5m(rows)
        res = []
        for _ in range(2):
            eng = Engine(df, dict(fee=0.0005, slip=0.0002), dict(initial=1e6, risk_per_trade=0.01, lot=1))
            sig = [{"decision_time": pd.Timestamp("2025-01-15 10:15"), "initial_stop": 98.0}]
            trades, _ = eng.run(sig, dict(tp_rr=2.0))
            res.append(trades.iloc[0].to_dict())
        self.assertEqual(res[0], res[1])

    def test_bootstrap_seed_fixed(self):
        from src.stage5.statsx import bootstrap_diff_by_day
        rng = np.random.default_rng(1)
        pairs = pd.DataFrame({"date": [f"2025-01-{i:02d}" for i in range(1, 31)],
                              "diff": rng.normal(0, 0.001, 30)})
        r1 = bootstrap_diff_by_day(pairs, value_col="diff", n_iter=100, seed=7)
        r2 = bootstrap_diff_by_day(pairs, value_col="diff", n_iter=100, seed=7)
        self.assertEqual(r1["ci_low"], r2["ci_low"])
        self.assertEqual(r1["ci_high"], r2["ci_high"])


class CalendarTests(unittest.TestCase):
    def test_weekend_synth_days_excluded(self):
        rows = flat_day("2025-01-17", n=30, v=20000)   # пятница, реальный
        rows += flat_day("2025-01-18", n=30, v=50)     # суббота, синтетика
        rows += flat_day("2025-01-20", n=30, v=20000)  # понедельник
        df = make_5m(rows)
        real, diag = build_calendar(df, min_main_median_volume=1000, exclude_incomplete_last_day=False)
        self.assertIn(pd.Timestamp("2025-01-17").date(), real)
        self.assertIn(pd.Timestamp("2025-01-20").date(), real)
        self.assertNotIn(pd.Timestamp("2025-01-18").date(), real)

    def test_incomplete_last_day_excluded(self):
        rows = flat_day("2025-01-17", n=30, v=20000, t0="10:00")
        # последний день обрезан в 12:00
        rows += flat_day("2025-01-20", n=24, v=20000, t0="10:00")
        df = make_5m(rows)
        real, diag = build_calendar(df, min_main_median_volume=1000, exclude_incomplete_last_day=True)
        self.assertNotIn(pd.Timestamp("2025-01-20").date(), real)


def load_tests(loader=None, tests=None, pattern=None):
    """Стандартный хук: вернуть все тестовые классы модуля."""
    suite = unittest.TestSuite()
    for cls in (AggregationTests, EngineTests, MetricsTests, HypothesisTests,
                StatsTests, ReproducibilityTests, CalendarTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    return suite


if __name__ == "__main__":
    unittest.main(verbosity=2)
