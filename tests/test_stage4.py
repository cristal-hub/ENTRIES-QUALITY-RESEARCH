# -*- coding: utf-8 -*-
"""Тесты Stage 4 (ТЗ раздел 26): импульсы, откаты, rvol, bootstrap, каузальность свингов."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stage4.base import swings_zigzag, build_tf, attach_i5_close  # noqa: E402
from src.stage4.impulses import impulse_mask, depth_cat, build_triples  # noqa: E402
from src.stage4.stats import prop_diff_ci, mean_diff_ci  # noqa: E402


CFG4 = {
    "swing_zigzag": {"reversal_atr": 1.0},
    "impulse": {"min_size_atr": 1.5},
    "pullback": {"depth_categories_pct": [15, 30, 50, 70, 100],
                 "category_names": ["very_shallow_0_15", "shallow_15_30", "moderate_30_50",
                                    "deep_50_70", "very_deep_70_100", "full_reversal_100plus"]},
}


def _tf_df(closes, volumes=None, date="2025-03-03"):
    n = len(closes)
    closes = np.asarray(closes, float)
    o = np.concatenate([[closes[0]], closes[:-1]])
    h = np.maximum(o, closes) + 0.05
    l = np.minimum(o, closes) - 0.05
    v = np.ones(n) * 100.0 if volumes is None else np.asarray(volumes, float)
    return pd.DataFrame({
        "date": date, "open_time_min": np.arange(0, n * 15, 15), "dt": pd.date_range(
            "2025-03-03 10:00", periods=n, freq="15min"), "close_time_min": np.arange(14, n * 15 + 14, 15),
        "open": o, "high": h, "low": l, "close": closes, "volume": v,
        "n_bars": 3, "green": (closes > o).astype(int),
    })


class TestZigzag(unittest.TestCase):
    def test_up_swing_detected(self):
        # рост 10 * 0.5 = 5, затем спад 3 (3*1.0): свинг вверх должен завершиться на максимуме
        closes = np.concatenate([100 + np.arange(10) * 0.5, [104.5, 104.0, 103.5, 103.0]])
        tf = _tf_df(closes)
        tf["atr14"] = 1.0  # фиксированный ATR
        sw = swings_zigzag(tf, CFG4)
        closed = sw[~sw["open"]]
        self.assertGreaterEqual(len(closed), 1)
        first = closed.iloc[0]
        self.assertEqual(first["dir"], 1)
        self.assertEqual(first["i_end"], 9)   # максимум close=104.5 на баре 9
        self.assertAlmostEqual(first["p_end"], 104.5, places=9)
        self.assertEqual(first["conf_i"], 12)  # подтверждение при close=103.5 <= 104.5-1.0

    def test_down_swing_detected(self):
        closes = np.concatenate([110 - np.arange(10) * 0.5, [105.5, 106.0, 106.5, 107.0]])
        tf = _tf_df(closes)
        tf["atr14"] = 1.0
        sw = swings_zigzag(tf, CFG4)
        closed = sw[~sw["open"]]
        self.assertGreaterEqual(len(closed), 1)
        first = closed.iloc[0]
        self.assertEqual(first["dir"], -1)
        self.assertEqual(first["i_end"], 9)
        self.assertAlmostEqual(first["p_end"], 105.5, places=9)

    def test_no_future_lookahead(self):
        """Свинг, подтверждённый до K, остаётся тем же на полном массиве."""
        closes = np.concatenate([100 + np.arange(10) * 0.5, [104.5, 104.0, 103.5, 103.0],
                                 103 + np.arange(6) * 0.4])
        tf = _tf_df(closes)
        tf["atr14"] = 1.0
        full = swings_zigzag(tf, CFG4)
        part = swings_zigzag(tf.iloc[:13].reset_index(drop=True), CFG4)  # бар подтверждения 12 включён
        fc = full[~full["open"]].iloc[0]
        pc = part[~part["open"]].iloc[0]
        self.assertEqual(fc["i_start"], pc["i_start"])
        self.assertEqual(fc["i_end"], pc["i_end"])
        self.assertAlmostEqual(fc["p_end"], pc["p_end"], places=12)


class TestImpulseAndPullback(unittest.TestCase):
    def _make_triples(self):
        # импульс вверх 10 баров по 0.5 (4.5), откат вниз до 103.0, попытка вверх до 105.5,
        # затем откат на 1.0 для подтверждения попытки
        up = 100 + np.arange(10) * 0.5
        dn = [104.5, 104.0, 103.5, 103.0]           # спад 1.5 -> свинг вверх закрыт
        up2 = [103.5, 104.0, 104.5, 105.0, 105.5]   # попытка вверх
        conf = [105.0, 104.5]                        # подтверждение конца попытки
        closes = np.concatenate([up, dn, up2, conf])
        tf = _tf_df(closes)
        tf["atr14"] = 1.0
        sw = swings_zigzag(tf, CFG4)
        sw["tf"] = "15m"
        sw["_is_impulse"] = impulse_mask(sw, CFG4)
        sw["size_group"] = "medium"
        splits = pd.DataFrame({"date": ["2025-03-03"], "split": ["IS"]})
        tr = build_triples(sw, CFG4, splits)
        return sw, tr

    def test_impulse_filter(self):
        sw, _ = self._make_triples()
        self.assertTrue(bool(sw["_is_impulse"].iloc[0]))  # |net| = 4.5 >= 1.5 ATR

    def test_triple_fields(self):
        sw, tr = self._make_triples()
        self.assertGreaterEqual(len(tr), 1)
        r = tr.iloc[0]
        self.assertEqual(r["dir"], 1)
        # глубина отката: импульс 100 -> 104.5, откат до 103.0 -> 1.5/4.5 = 0.333
        self.assertAlmostEqual(r["pb_depth"], (104.5 - 103.0) / (104.5 - 100.0), places=9)
        self.assertEqual(r["pb_depth_cat"], "moderate_30_50")
        self.assertEqual(r["outcome"], "continuation")  # попытка дошла до 105.5 > 104.5

    def test_depth_categories(self):
        self.assertEqual(depth_cat(0.10, CFG4), "very_shallow_0_15")
        self.assertEqual(depth_cat(0.20, CFG4), "shallow_15_30")
        self.assertEqual(depth_cat(0.45, CFG4), "moderate_30_50")
        self.assertEqual(depth_cat(0.60, CFG4), "deep_50_70")
        self.assertEqual(depth_cat(0.90, CFG4), "very_deep_70_100")
        self.assertEqual(depth_cat(1.20, CFG4), "full_reversal_100plus")
        self.assertEqual(depth_cat(np.nan, CFG4), "n/a")


class TestRvolWindow(unittest.TestCase):
    def test_rvol_formula(self):
        # объём свинга 3 бара по 300; среднее предыдущих 20 баров = 100
        closes = 100 + np.arange(30) * 0.1
        vols = np.full(30, 100.0)
        vols[20:23] = 300.0
        tf = _tf_df(closes, vols)
        tf["atr14"] = 1.0
        sw = swings_zigzag(tf, CFG4)
        sw_closed = sw[~sw["open"]]
        # найдём свинг с барами 20..22
        hit = sw_closed[(sw_closed["i_start"] >= 19) & (sw_closed["i_end"] <= 24)]
        if len(hit):
            r = hit.iloc[0]
            expected = r["sum_volume"] / (100.0 * (r["n_bars"] + 1))
            self.assertAlmostEqual(r["rvol_window"], expected, places=9)


class TestBootstrapStats(unittest.TestCase):
    def test_prop_diff_ci_excludes_zero(self):
        rng = np.random.default_rng(1)
        n = 200
        s1 = (rng.uniform(size=n) < 0.8).astype(float)   # 80%
        s2 = (rng.uniform(size=n) < 0.3).astype(float)   # 30%
        d1 = rng.choice([f"d{i}" for i in range(40)], n)
        d2 = rng.choice([f"d{i}" for i in range(40)], n)
        st = prop_diff_ci(s1, s2, d1, d2, 300, 42)
        self.assertGreater(st["diff"], 0.4)
        self.assertTrue(st["ci_lo"] > 0, "ДИ не исключает 0 при явной разнице")

    def test_prop_diff_ci_contains_zero(self):
        rng = np.random.default_rng(2)
        n = 200
        s1 = (rng.uniform(size=n) < 0.5).astype(float)
        s2 = (rng.uniform(size=n) < 0.5).astype(float)
        d1 = rng.choice([f"d{i}" for i in range(40)], n)
        d2 = rng.choice([f"d{i}" for i in range(40)], n)
        st = prop_diff_ci(s1, s2, d1, d2, 300, 42)
        self.assertLessEqual(st["ci_lo"], 0)
        self.assertGreaterEqual(st["ci_hi"], 0)

    def test_mean_diff_ci_deterministic(self):
        rng = np.random.default_rng(3)
        v1 = rng.normal(0.01, 0.002, 300)
        v0 = rng.normal(0.0, 0.002, 300)
        d1 = rng.choice([f"d{i}" for i in range(30)], 300)
        d0 = rng.choice([f"d{i}" for i in range(30)], 300)
        a = mean_diff_ci(v1, d1, v0, d0, 200, 7)
        b = mean_diff_ci(v1, d1, v0, d0, 200, 7)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
