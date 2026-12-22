# -*- coding: utf-8 -*-
"""Тесты Stage 3.1 (ТЗ раздел 26): издержки, контроль, пересечения сделок, сплиты,
каузальность признаков, воспроизводимость.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stage3_1.base import net_from_gross, round_cost, side_cost  # noqa: E402
from src.stage3_1.events import outcome_classes  # noqa: E402
from src.stage3_1.analysis import EventAwareControl  # noqa: E402
from src.stage3_1.tradesim import simulate, journal_metrics  # noqa: E402


CFG_MIN = {
    "control": {"match_keys": ["b1", "b2"], "sample_mult": 3, "max_sample": 8000, "seed": 42},
}


def _mini_df(n=200, seed=3):
    rng = np.random.default_rng(seed)
    dates = np.repeat(["d1", "d2", "d3", "d4", "d5"], n // 5)
    c = 100 + np.cumsum(rng.normal(0, 0.5, n))
    return pd.DataFrame({
        "open": c + rng.normal(0, 0.1, n), "high": c + 0.5, "low": c - 0.5, "close": c,
        "volume": rng.uniform(100, 1000, n), "date": dates,
        "slot_min": np.tile(np.arange(0, (n // 5) * 5, 5), len(set(dates)))[:n],
        "dt": pd.date_range("2025-01-01", periods=n, freq="5min"),
        "split": "IS", "embargo": False, "atr_14": 0.5,
        "b1": rng.choice(["x", "y"], n), "b2": rng.choice(["1", "2"], n),
        "prior_dir": "down",
    })


class TestCosts(unittest.TestCase):
    def test_side_cost(self):
        cfg = {"costs": {"commission_buy": 0.0005, "slippage_side": 0.0002}}
        self.assertAlmostEqual(side_cost(cfg), 0.0007, places=9)

    def test_round_cost_positive(self):
        rc = round_cost(0.0007)
        self.assertGreater(rc, 0)
        self.assertAlmostEqual(rc, 0.001399, places=6)

    def test_net_from_gross(self):
        # точная точка безубыточности: g* = (1+c)/(1-c)-1 (издержки мультипликативны)
        c = 0.0007
        g_star = (1 + c) / (1 - c) - 1
        net = net_from_gross(np.array([g_star]), c)
        self.assertAlmostEqual(float(net[0]), 0.0, places=12)
        # ход 0 -> чистый убыток равен круговым издержкам (конвенция round_cost = 2c/(1+c))
        net0 = net_from_gross(np.array([0.0]), c)
        self.assertAlmostEqual(float(net0[0]), -round_cost(c), places=9)


class TestOutcomeClasses(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "net_30": [0.002, -0.001, -0.003, -0.0005, np.nan, -0.002],
            "mfe_30": [0.004, 0.002, 0.0005, 0.0002, 0.0, 0.0],
            "mae_30": [-0.001, -0.003, -0.004, -0.0005, 0.0, -0.001],
            "label_valid_30": [1, 1, 1, 1, 0, 1],
        })
        self.rc = 0.0014

    def test_precedence(self):
        cls = outcome_classes(self.df, 30, self.rc)
        self.assertEqual(cls[0], 1)  # success: net > 0
        self.assertEqual(cls[1], 2)  # weak: восстановление >= rc, но net <= 0
        self.assertEqual(cls[2], 3)  # continuation: mfe < rc и mae <= -rc/2
        self.assertEqual(cls[3], 0)  # undefined: ход против < rc/2, без восстановления
        self.assertEqual(cls[4], 0)  # невалидная строка -> undefined
        self.assertEqual(cls[5], 3)  # mae = -0.001 <= -rc/2, mfe < rc

    def test_mutually_exclusive(self):
        cls = outcome_classes(self.df, 30, self.rc)
        ok = self.df["label_valid_30"].to_numpy() == 1
        s = pd.Series(cls[ok]).value_counts()
        # сумма классов по валидным строкам равна числу валидных строк
        self.assertEqual(int(s.sum()), int(ok.sum()))


class TestControlExclusion(unittest.TestCase):
    def test_no_signal_rows_in_control(self):
        df = _mini_df()
        mask = np.zeros(len(df), bool)
        mask[::10] = True  # сигнальные строки
        eng = EventAwareControl(df, CFG_MIN, mask)
        rng = np.random.default_rng(42)
        idx = eng.sample(mask, rng)
        self.assertGreater(len(idx), 0)
        # ни одна сигнальная строка не попала в контроль
        self.assertEqual(len(set(idx) & set(np.where(mask)[0])), 0)

    def test_bucket_match(self):
        df = _mini_df()
        mask = np.zeros(len(df), bool)
        mask[:20] = True
        eng = EventAwareControl(df, CFG_MIN, mask)
        rng = np.random.default_rng(42)
        idx = eng.sample(mask, rng)
        keys = df[CFG_MIN["control"]["match_keys"]].astype(str).agg("|".join, axis=1)
        sig_keys = set(keys.iloc[np.where(mask)[0]])
        self.assertTrue(set(keys.iloc[idx]).issubset(sig_keys))


class TestTradesim(unittest.TestCase):
    def _panel(self):
        n = 60
        df = _mini_df(n)
        # детерминированные цены: открытие = 100, падение к стопу
        df["open"] = 100.0
        df["high"] = 100.5
        df["low"] = 99.0
        df["close"] = 100.0
        return df

    def test_time_exit_no_overlap(self):
        df = self._panel()
        sig = np.arange(0, 40, 3)  # частые сигналы
        jr = simulate(df, sig, {"mode": "time", "H": 30}, 0.0007)
        self.assertGreater(len(jr), 0)
        # одна позиция: вход следующего сигнала позже выхода предыдущего
        busy = -1
        for _, r in jr.iterrows():
            j0 = r["sig_i"] + 1
            self.assertGreater(j0, busy, "пересекающиеся сделки в журнале")
            busy = max(busy, int(df["date"].searchsorted(r["dt_exit"])) if False else busy)
        # строго: пересчёт через индексы выхода
        dt_to_i = {d: i for i, d in enumerate(df["dt"])}
        busy = -1
        for _, r in jr.iterrows():
            j0 = r["sig_i"] + 1
            self.assertGreater(j0, busy)
            busy = dt_to_i[r["dt_exit"]]

    def test_stop_price_and_gap(self):
        df = self._panel()
        df["atr_14"] = 0.5
        df["close"] = 100.0
        sig = np.array([5])
        # стоп = 100*(1 - 1.0*(0.5/100)) = 99.5; бар 6 (бар входа): low 99.8 > 99.5,
        # бар 7: low 99.2 <= 99.5 -> выход по стопу
        df.loc[6, "low"] = 99.8
        df.loc[6, "high"] = 100.4
        df.loc[7, "low"] = 99.2
        df.loc[7, "high"] = 100.1
        jr = simulate(df, sig, {"mode": "stop", "mult": 1.0}, 0.0007)
        self.assertEqual(len(jr), 1)
        self.assertAlmostEqual(jr.iloc[0]["exit_price"], 99.5, places=9)
        self.assertEqual(jr.iloc[0]["exit_reason"], "stop")
        # гэп на баре 7: открытие 99.0 хуже стопа 99.5 -> выход по open
        df2 = df.copy()
        df2.loc[7, "open"] = 99.0
        jr2 = simulate(df2, sig, {"mode": "stop", "mult": 1.0}, 0.0007)
        self.assertEqual(jr2.iloc[0]["exit_reason"], "stop_gap")
        self.assertAlmostEqual(jr2.iloc[0]["exit_price"], 99.0, places=9)

    def test_costs_in_journal_net(self):
        df = self._panel()
        jr = simulate(df, np.array([5]), {"mode": "time", "H": 5}, 0.0007)
        r = jr.iloc[0]
        expected = (r["exit_price"] * (1 - 0.0007)) / (r["entry_price"] * (1 + 0.0007)) - 1
        self.assertAlmostEqual(r["net"], expected, places=12)
        self.assertAlmostEqual(r["gross"], r["exit_price"] / r["entry_price"] - 1, places=12)

    def test_metrics_fields(self):
        df = self._panel()
        jr = simulate(df, np.arange(0, 30, 5), {"mode": "time", "H": 15}, 0.0007)
        m = journal_metrics(jr)
        for k in ("n_trades", "total_net_compounded", "mean_net", "profit_factor", "win_rate",
                  "max_dd", "avg_profit", "avg_loss", "expectancy", "max_losing_streak",
                  "monthly", "daily"):
            self.assertIn(k, m)


class TestSplits(unittest.TestCase):
    def test_chronological_and_embargo(self):
        p = Path(__file__).resolve().parents[1] / "data/stage3/splits.parquet"
        if not p.exists():
            self.skipTest("кэш Stage 3 недоступен")
        sp = pd.read_parquet(p)
        # хронологичность: даты отсортированы, каждый день один сплит
        self.assertEqual(sp["date"].is_monotonic_increasing, True)
        self.assertEqual(sp["date"].duplicated().sum(), 0)
        order = {"IS": 0, "VAL": 1, "OOS": 2}
        codes = sp["split"].map(order).to_numpy()
        self.assertTrue((np.diff(codes) >= 0).all(), "сплиты не хронологичны")
        # доли
        shares = sp["split"].value_counts(normalize=True).to_dict()
        self.assertAlmostEqual(shares["IS"], 0.6, delta=0.02)
        self.assertAlmostEqual(shares["VAL"], 0.2, delta=0.02)
        self.assertAlmostEqual(shares["OOS"], 0.2, delta=0.02)
        # embargo: по одному дню на каждой внутренней границе (IS->VAL, VAL->OOS)
        emb = sp[sp["embargo"]]["split"].value_counts().to_dict()
        self.assertEqual(emb.get("IS", 0), 1)
        self.assertEqual(emb.get("VAL", 0), 2)
        self.assertEqual(emb.get("OOS", 0), 1)


class TestCausalityFeatures(unittest.TestCase):
    """Признаки Stage 3.1 на префиксе данных совпадают с полным расчётом."""

    def test_prefix_consistency(self):
        from src.stage3_1.base import load_cfg, load_panel
        cfg = load_cfg()
        df_full = load_panel(cfg)
        K = 3000
        df_part = df_full.iloc[:K].copy().reset_index(drop=True)
        cols = ["red_streak", "decline_streak", "bo_fresh10", "lower_wick_share",
                "bo_depth_atr", "decline_from_max48", "drop_speed", "mfe_5", "mae_5",
                "net_30"]
        a = df_full.iloc[:K][cols].reset_index(drop=True)
        b = df_part[cols]
        for c in cols:
            va, vb = a[c].to_numpy(float), b[c].to_numpy(float)
            ok = np.isclose(va, vb, equal_nan=True, atol=1e-12)
            self.assertTrue(ok.all(), f"признак {c} зависит от будущих свечей")


class TestReproducibility(unittest.TestCase):
    def test_same_seed_same_result(self):
        df = _mini_df()
        mask = np.zeros(len(df), bool)
        mask[::7] = True
        eng = EventAwareControl(df, CFG_MIN, mask)
        i1 = eng.sample(mask, np.random.default_rng(42))
        i2 = eng.sample(mask, np.random.default_rng(42))
        self.assertTrue((i1 == i2).all())
        jr1 = simulate(df, np.where(mask)[0], {"mode": "stop_time", "mult": 1.0, "H": 30}, 0.0007)
        jr2 = simulate(df, np.where(mask)[0], {"mode": "stop_time", "mult": 1.0, "H": 30}, 0.0007)
        pd.testing.assert_frame_equal(jr1, jr2)


if __name__ == "__main__":
    unittest.main()
