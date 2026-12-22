# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.entry_labels import build_labels  # noqa: E402

CFG = {
    "horizons": [3, 5, 10, 20, 30, 60],
    "profit_levels": [0.005, 0.01, 0.02, 0.03, 0.05],
    "loss_levels": [-0.005, -0.01, -0.015, -0.02],
    "reference_pairs": [[0.01, -0.01], [0.02, -0.01]],
    "label_window": 20,
}


def _mk_df(rows):
    """rows: список (open, high, low, close)."""
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["volume"] = 1000.0
    df["value"] = 100000.0
    df["datetime"] = pd.date_range("2025-01-01", periods=len(df), freq="D").strftime("%Y-%m-%d")
    return df


class TestLabels(unittest.TestCase):
    def test_forward_return_and_mfe(self):
        rows = [(100, 101, 99, 100.5), (101, 102, 100, 101.5), (102, 104, 101.5, 103.5),
                (103, 105, 102, 104.5), (104, 106, 103, 105.5), (105, 107, 104, 106.5),
                (106, 108, 105, 107.5)] + [(110, 111, 109, 110.0)] * 10
        L = build_labels(_mk_df(rows), CFG)
        # вход при t=0 -> open[1]=101; close[3]=104.5 -> fwd_ret_3
        self.assertAlmostEqual(L["fwd_ret_3"].iloc[0], 104.5 / 101.0 - 1, places=10)
        self.assertAlmostEqual(L["mfe_3"].iloc[0], 105.0 / 101.0 - 1, places=10)
        self.assertAlmostEqual(L["mae_3"].iloc[0], 100.0 / 101.0 - 1, places=10)

    def test_time_to_profit(self):
        rows = [(100, 101, 99, 100.5), (101, 102, 100, 101.5), (102, 104, 101.5, 103.5),
                (103, 106, 102, 105.0)] + [(110, 111, 109, 110.0)] * 12
        L = build_labels(_mk_df(rows), CFG)
        # вход 101, +2% порог = 103.02; достигается high=104 на 2-й свече после входа
        self.assertEqual(L["ttp_0.02"].iloc[0], 2)
        self.assertEqual(L["tp_hit_0.02"].iloc[0], 1)

    def test_conservative_same_candle(self):
        # свеча на j=3 одновременно содержит и +1% (102.01), и -1% (99.99)
        rows = [(100, 101, 99, 100.5), (101, 102, 100, 101.5), (102, 102.0, 101, 102.0),
                (103, 106, 95, 105.0)] + [(110, 111, 109, 110.0)] * 12
        L = build_labels(_mk_df(rows), CFG)
        self.assertEqual(L["ref_outcome_tp0.01_sl-0.01"].iloc[0], -1)

    def test_stop_before_target(self):
        # свеча №2 падает ниже стопа, до цели не доходит
        rows = [(100, 101, 99, 100.5), (101, 102, 100, 101.5), (101.5, 102, 95, 96.0)] \
            + [(110, 111, 109, 110.0)] * 12
        L = build_labels(_mk_df(rows), CFG)
        self.assertEqual(L["ref_outcome_tp0.01_sl-0.01"].iloc[0], -1)
        self.assertEqual(L["ttl_-0.01"].iloc[0], 2)

    def test_label_valid_tail(self):
        rows = [(100, 101, 99, 100.5)] * 90
        L = build_labels(_mk_df(rows), CFG)
        self.assertEqual(int(L["label_valid"].iloc[-10:].sum()), 0)  # последние 60 свечей невалидны при h=60
        self.assertEqual(int(L["label_valid"].iloc[:20].sum()), 20)

    def test_initial_movement(self):
        rows = [(100, 101, 99, 100.5), (101, 102, 98, 101.0), (101, 103, 100, 102.0),
                (102, 104, 101, 103.0)] + [(110, 111, 109, 110.0)] * 12
        L = build_labels(_mk_df(rows), CFG)
        # entry=101; первые 3 свечи: low 98,100,101 -> adverse 98/101-1
        self.assertAlmostEqual(L["init_adverse_3"].iloc[0], 98.0 / 101.0 - 1, places=10)
        self.assertAlmostEqual(L["init_favor_3"].iloc[0], 104.0 / 101.0 - 1, places=10)


if __name__ == "__main__":
    unittest.main()
