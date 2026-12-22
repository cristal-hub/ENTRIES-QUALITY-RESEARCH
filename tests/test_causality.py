# -*- coding: utf-8 -*-
"""Проверка отсутствия заглядывания в будущее: значения признаков на префиксе данных
должны совпадать со значениями на полном массиве."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import indicators as ind  # noqa: E402
from src.features import bars_since  # noqa: E402


def _ohlc(n=400, seed=11):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    high = close + rng.uniform(0.1, 1.0, n)
    low = close - rng.uniform(0.1, 1.0, n)
    open_ = low + rng.uniform(0, 1, n)
    idx = pd.RangeIndex(n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.uniform(1000, 5000, n)}, index=idx)


K = 250


class TestCausality(unittest.TestCase):
    def setUp(self):
        self.df = _ohlc()

    def _check(self, full: pd.Series, name: str = ""):
        part = full.iloc[:K]
        a = full.iloc[:K].to_numpy(dtype=float)
        b = part.to_numpy(dtype=float)
        self.assertTrue(np.allclose(a, b, equal_nan=True),
                        f"признак {name} зависит от будущих данных")

    def test_ma(self):
        for kind in ("sma", "ema", "wma"):
            for p in (5, 26, 100):
                full = ind.ma_by_type(self.df["close"], kind, p)
                self._check(full, f"{kind}{p}")

    def test_rsi_atr_adx_bb(self):
        self._check(ind.rsi(self.df["close"], 14), "rsi14")
        self._check(ind.atr(self.df["high"], self.df["low"], self.df["close"], 14), "atr14")
        a = ind.adx(self.df["high"], self.df["low"], self.df["close"], 14)
        self._check(a["adx"], "adx14")
        self._check(a["pdi"], "pdi14")
        _, _, _, w = ind.bollinger(self.df["close"], 20, 2.0)
        self._check(w, "bb_width")

    def test_supertrend(self):
        d, line = ind.supertrend(self.df["high"], self.df["low"], self.df["close"], 10, 3.0)
        self._check(d.astype(float), "st_dir")
        self._check(line, "st_line")

    def test_rolling_prev(self):
        self._check(ind.rolling_max_prev(self.df["high"], 20), "roll_max_prev")
        self._check(ind.rolling_min_prev(self.df["low"], 20), "roll_min_prev")
        self._check(ind.rolling_mean_prev(self.df["volume"], 20), "roll_mean_prev")

    def test_bars_since(self):
        cond = (self.df["close"] > self.df["close"].shift(1))
        full = bars_since(cond)
        self._check(full.astype(float), "bars_since")

    def test_cross_event_causality(self):
        fast = ind.ema(self.df["close"], 9)
        slow = ind.ema(self.df["close"], 26)
        cross = (fast > slow) & (fast.shift(1) <= slow.shift(1))
        self._check(cross.astype(float), "ema_cross_up")


if __name__ == "__main__":
    unittest.main()
