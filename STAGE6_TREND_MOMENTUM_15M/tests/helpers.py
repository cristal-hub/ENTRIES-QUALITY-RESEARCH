# -*- coding: utf-8 -*-
"""Общие фикстуры для тестов Stage 6: синтетические свечи и конфиг.

Искусственные короткие последовательности свечей используются ТОЛЬКО для
проверки механики движка; как данные исследования они не применяются.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

with open(ROOT / "config.json", encoding="utf-8") as f:
    CFG = json.load(f)


def cfg_mod(**kw):
    """Копия конфига с переопределением параметров."""
    c = dict(CFG)
    c.update(kw)
    return c


def mk_exec5(rows):
    """rows: list of (dt_str, open, high, low, close, volume)."""
    df = pd.DataFrame(rows, columns=["dt", "open", "high", "low", "close", "volume"])
    df["dt"] = pd.to_datetime(df["dt"])
    return df


def mk_sig15(bars):
    """bars: list of dict(dt, close, high, atr, close_time, adx=30, rsi=55,
    sma9=, sma21=, sma100=, volume=, vol_ma=)."""
    recs = []
    for b in bars:
        recs.append({
            "dt": pd.Timestamp(b["dt"]),
            "close": float(b["close"]),
            "high": float(b.get("high", b["close"])),
            "low": float(b.get("low", b["close"])),
            "volume": float(b.get("volume", 1000)),
            "atr14": float(b["atr"]),
            "adx14": float(b.get("adx", 30.0)),
            "rsi14": float(b.get("rsi", 55.0)),
            "sma9": float(b.get("sma9", b["close"])),
            "sma21": float(b.get("sma21", b["close"] - 1.0)),
            "sma100": float(b.get("sma100", b["close"] - 5.0)),
            "vol_ma20": float(b.get("vol_ma", 800.0)),
            "bar_close_time": pd.Timestamp(b["close_time"]),
        })
    return pd.DataFrame(recs)


def day_candles(day: str, start_hhmm: str = "10:00", end_hhmm: str = "23:45",
                price: float = 100.0, step_min: int = 5, seed: int = 7):
    """Ряд 5m свечей одного торгового дня (случайный дрейф цены)."""
    rng = np.random.default_rng(seed)
    t = pd.Timestamp(f"{day} {start_hhmm}:00")
    end = pd.Timestamp(f"{day} {end_hhmm}:00")
    rows = []
    p = price
    while t <= end:
        drift = rng.normal(0, 0.15)
        o = p
        c = max(1.0, p + drift)
        h = max(o, c) + abs(rng.normal(0, 0.08))
        l = min(o, c) - abs(rng.normal(0, 0.08))
        rows.append((t.strftime("%Y-%m-%d %H:%M:%S"), round(o, 2), round(h, 2),
                     round(l, 2), round(c, 2), int(rng.integers(500, 5000))))
        p = c
        t += pd.Timedelta(minutes=step_min)
    return mk_exec5(rows)
