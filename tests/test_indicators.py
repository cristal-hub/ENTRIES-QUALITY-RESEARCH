# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import indicators as ind  # noqa: E402


def _ohlc(n=200, seed=7):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    high = close + rng.uniform(0.1, 1.0, n)
    low = close - rng.uniform(0.1, 1.0, n)
    open_ = low + rng.uniform(0, 1, n)
    idx = pd.RangeIndex(n)
    return (pd.Series(open_, idx), pd.Series(high, idx), pd.Series(low, idx), pd.Series(close, idx))


class TestIndicators(unittest.TestCase):
    def test_sma(self):
        s = pd.Series([1, 2, 3, 4, 5], dtype=float)
        self.assertEqual(ind.sma(s, 3).tolist()[2], 2.0)
        self.assertTrue(np.isnan(ind.sma(s, 3).iloc[1]))

    def test_wma_hand_value(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0])
        # WMA(3) для окна [2,3,4]: (2*1+3*2+4*3)/6 = 20/6
        self.assertAlmostEqual(ind.wma(s, 3).iloc[3], 20.0 / 6.0, places=10)

    def test_ema_causal(self):
        _, _, _, c = _ohlc()
        e = ind.ema(c, 10)
        e2 = ind.ema(c.iloc[:120], 10)
        self.assertTrue(np.allclose(e.iloc[:120].to_numpy(), e2.to_numpy(), equal_nan=True))

    def test_wilder_smooth(self):
        x = np.arange(1, 21, dtype=float)
        out = ind.wilder_smooth(x, 5)
        self.assertAlmostEqual(out[4], 3.0, places=10)
        # рекурсия: out[5] = (3*4 + 6)/5
        self.assertAlmostEqual(out[5], (3.0 * 4 + 6.0) / 5.0, places=10)

    def test_atr_positive(self):
        _, h, l, c = _ohlc()
        a = ind.atr(h, l, c, 14)
        self.assertTrue((a.dropna() > 0).all())

    def test_rsi_bounds(self):
        _, _, _, c = _ohlc()
        r = ind.rsi(c, 14).dropna()
        self.assertTrue(((r >= 0) & (r <= 100)).all())
        up = pd.Series(np.linspace(1, 2, 50))
        self.assertGreater(ind.rsi(up, 14).iloc[-1], 70)

    def test_adx_columns(self):
        _, h, l, c = _ohlc()
        a = ind.adx(h, l, c, 14)
        self.assertTrue(((a["pdi"].dropna() >= 0) & (a["ndi"].dropna() >= 0)).all())
        self.assertTrue(a["adx"].dropna().between(0, 100).all())

    def test_supertrend_direction_and_causality(self):
        _, h, l, c = _ohlc()
        d, line = ind.supertrend(h, l, c, 10, 3.0)
        self.assertTrue(set(d.dropna().unique()).issubset({1, -1}))
        d2, line2 = ind.supertrend(h.iloc[:150], l.iloc[:150], c.iloc[:150], 10, 3.0)
        self.assertTrue(np.allclose(d.iloc[:150].to_numpy(), d2.to_numpy(), equal_nan=True))
        self.assertTrue(np.allclose(line.iloc[:150].to_numpy(), line2.to_numpy(), equal_nan=True))

    def test_bollinger_width(self):
        _, _, _, c = _ohlc()
        _, up, lo, width = ind.bollinger(c, 20, 2.0)
        self.assertTrue((width.dropna() > 0).all())

    def test_rolling_max_prev_excludes_current(self):
        s = pd.Series([1.0, 5.0, 3.0, 8.0, 2.0])
        r = ind.rolling_max_prev(s, 2)
        self.assertTrue(np.isnan(r.iloc[0]))
        self.assertAlmostEqual(r.iloc[2], 5.0)  # max(1,5), текущее 3 не участвует
        self.assertAlmostEqual(r.iloc[3], 5.0)  # max(5,3), текущее 8 не участвует


if __name__ == "__main__":
    unittest.main()
