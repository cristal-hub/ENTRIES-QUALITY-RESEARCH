# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.execution import simulate_trades  # noqa: E402
from src.statistics import net_from_gross  # noqa: E402

C_SIDE = 0.0007


def _df(rows):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["volume"] = 1000.0
    df["datetime"] = pd.date_range("2025-01-01", periods=len(df), freq="D").strftime("%Y-%m-%d")
    df["atr_14"] = 1.0
    return df


class TestExecution(unittest.TestCase):
    def test_costs(self):
        # вход и выход по одной цене: чистая отрицательна и равна (1-c)/(1+c)-1
        rows = [(100, 100.5, 99.5, 100.0), (100, 100.5, 99.5, 100.0)]
        tr = simulate_trades(_df(rows), np.array([0]), {"time_bars": 1}, C_SIDE)
        self.assertAlmostEqual(tr["net_ret"].iloc[0], (1 - C_SIDE) / (1 + C_SIDE) - 1, places=10)

    def test_stop_loss_hit(self):
        # вход 100 (open[1]), стоп -1% => 99; свеча 2: low 98 -> выход по 99
        rows = [(100, 100.5, 99.5, 100.0), (100.0, 100.6, 99.8, 100.2),
                (99.9, 100.0, 98.0, 98.5), (98.4, 99.0, 97.5, 98.0)]
        tr = simulate_trades(_df(rows), np.array([0]), {"sl": -0.01}, C_SIDE)
        self.assertEqual(tr["reason"].iloc[0], "sl")
        self.assertAlmostEqual(tr["exit"].iloc[0], 99.0, places=10)

    def test_gap_through_stop(self):
        # открытие ниже стопа -> исполнение по открытию
        rows = [(100, 100.5, 99.5, 100.0), (100.1, 100.6, 99.8, 100.2),
                (95.0, 95.5, 94.0, 94.5), (94.4, 95.0, 93.5, 94.0)]
        tr = simulate_trades(_df(rows), np.array([0]), {"sl": -0.01}, C_SIDE)
        self.assertAlmostEqual(tr["exit"].iloc[0], 95.0, places=10)

    def test_conservative_both_levels_same_candle(self):
        # свеча 2 содержит и стоп, и цель -> консервативно стоп
        rows = [(100, 100.5, 99.5, 100.0), (100.1, 100.6, 99.8, 100.2),
                (100.2, 102.0, 97.0, 101.5), (101.4, 102.0, 100.8, 101.8)]
        tr = simulate_trades(_df(rows), np.array([0]), {"tp": 0.01, "sl": -0.01}, C_SIDE)
        self.assertEqual(tr["reason"].iloc[0], "sl")

    def test_take_profit(self):
        rows = [(100, 100.5, 99.5, 100.0), (100.0, 101.2, 99.8, 100.2),
                (100.2, 101.2, 100.0, 101.1), (101.1, 101.5, 100.9, 101.3)]
        tr = simulate_trades(_df(rows), np.array([0]), {"tp": 0.01}, C_SIDE)
        self.assertEqual(tr["reason"].iloc[0], "tp")
        self.assertAlmostEqual(tr["exit"].iloc[0], 101.0, places=10)

    def test_trailing_atr(self):
        # рост, затем откат ниже hh - 1 ATR (atr=1.0): hh=102 -> стоп 101
        rows = [(100, 100.5, 99.5, 100.0), (100.0, 101.0, 99.9, 100.8),
                (100.8, 102.0, 100.5, 101.9), (101.9, 102.0, 100.6, 100.8),
                (100.8, 101.0, 100.0, 100.5)]
        tr = simulate_trades(_df(rows), np.array([0]), {"trail_atr": 1.0}, C_SIDE)
        self.assertEqual(tr["reason"].iloc[0], "sl_trail_be")
        self.assertAlmostEqual(tr["exit"].iloc[0], 101.0, places=10)

    def test_time_exit(self):
        rows = [(100, 100.5, 99.5, 100.0 + i * 0.1) for i in range(10)]
        tr = simulate_trades(_df(rows), np.array([0]), {"time_bars": 5}, C_SIDE)
        self.assertEqual(tr["reason"].iloc[0], "time")
        self.assertEqual(tr["bars_held"].iloc[0], 5)

    def test_entry_next_open_only(self):
        # вход строго по open следующей свечи
        rows = [(100, 100.5, 99.5, 100.0), (101, 101.5, 100.5, 101.2), (101.2, 101.6, 100.8, 101.4)]
        tr = simulate_trades(_df(rows), np.array([0]), {"time_bars": 1}, C_SIDE)
        self.assertAlmostEqual(tr["entry"].iloc[0], 101.0, places=10)
        self.assertEqual(tr["bars_held"].iloc[0], 1)


if __name__ == "__main__":
    unittest.main()
