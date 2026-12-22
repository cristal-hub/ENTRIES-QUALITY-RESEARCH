# -*- coding: utf-8 -*-
"""Тесты индикаторов Stage 6 (Т13 п.13: T01-T05, T26, прогрев)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from helpers import CFG
from indicators import (adx_wilder, atr_wilder, avg_volume_prev, rsi_wilder,
                        sma, wilder_smooth)


# ------------------------------------------------------------------ T01 SMA
def test_t01_sma_correct():
    v = pd.Series([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    got = sma(v, 3).values
    for i in range(2, 10):
        assert np.isclose(got[i], np.mean([v[i - 2], v[i - 1], v[i]])), i
    assert np.isnan(got[0]) and np.isnan(got[1])
    # centered-окно запрещено: значение бара i не зависит от будущих баров
    v2 = v.copy()
    v2.iloc[-1] = 999.0
    got2 = sma(v2, 3).values
    assert np.isclose(got2[4], got[4])


# ------------------------------------------------------------------ T02 RSI
def _rsi_ref(closes, period):
    """Независимая реализация RSI Уайлдера (для перекрёстной проверки)."""
    out = [np.nan] * len(closes)
    gains, losses = [], []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
        if i == period:
            ag = sum(gains[:period]) / period
            al = sum(losses[:period]) / period
            out[i] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
        elif i > period:
            ag = (ag * (period - 1) + gains[-1]) / period
            al = (al * (period - 1) + losses[-1]) / period
            out[i] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    return out


def test_t02_rsi_wilder_correct():
    rng = np.random.default_rng(123)
    closes = 100 + np.cumsum(rng.normal(0, 0.7, 400))
    got = rsi_wilder(pd.Series(closes), 14).values
    ref = _rsi_ref(list(closes), 14)
    for i in range(14, len(closes)):
        assert np.isclose(got[i], ref[i], atol=1e-9), i
    assert all(np.isnan(got[:14]))
    # классический случай: только рост -> RSI 100; только падение -> 0
    up = rsi_wilder(pd.Series(np.arange(1.0, 60.0)), 14).values
    down = rsi_wilder(pd.Series(np.arange(60.0, 1.0, -1.0)), 14).values
    assert up[14] == 100.0
    assert np.isclose(down[14], 0.0)


# ------------------------------------------------------------------ T03 ATR
def _atr_ref(high, low, close, period):
    out = [np.nan] * len(close)
    trs = [high[0] - low[0]]
    for i in range(1, len(close)):
        trs.append(max(high[i] - low[i], abs(high[i] - close[i - 1]),
                       abs(low[i] - close[i - 1])))
    if len(close) > period:
        a = sum(trs[1:period + 1]) / period
        out[period] = a
        for i in range(period + 1, len(close)):
            a = a + (trs[i] - a) / period
            out[i] = a
    return out


def test_t03_atr_wilder_correct():
    rng = np.random.default_rng(321)
    n = 300
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    high = close + np.abs(rng.normal(0, 0.3, n))
    low = close - np.abs(rng.normal(0, 0.3, n))
    got = atr_wilder(pd.Series(high), pd.Series(low), pd.Series(close), 14).values
    ref = _atr_ref(list(high), list(low), list(close), 14)
    for i in range(14, n):
        assert np.isclose(got[i], ref[i], atol=1e-9), i


# ------------------------------------------------------------------ T04 ADX
def _adx_ref(high, low, close, period):
    """Независимая реализация ADX Уайлдера (для перекрёстной проверки)."""
    n = len(close)
    out = [np.nan] * n
    trs, pdms, mdms = [], [], []
    for i in range(1, n):
        trs.append(max(high[i] - low[i], abs(high[i] - close[i - 1]),
                       abs(low[i] - close[i - 1])))
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        pdms.append(up if (up > dn and up > 0) else 0.0)
        mdms.append(dn if (dn > up and dn > 0) else 0.0)
    if n < 2 * period + 1:
        return out
    s_tr = sum(trs[:period])
    s_p = sum(pdms[:period])
    s_m = sum(mdms[:period])
    dxs = {}
    for j in range(period, n):
        pdi = 100.0 * s_p / s_tr if s_tr > 0 else np.nan
        mdi = 100.0 * s_m / s_tr if s_tr > 0 else np.nan
        denom = pdi + mdi
        dx = 100.0 * abs(pdi - mdi) / denom if denom and denom > 0 else 0.0
        dxs[j] = dx          # s покрывает бары 1..j -> DI бара j
        if j < n - 1:        # обновление по бару j+1
            s_tr = s_tr - s_tr / period + trs[j]
            s_p = s_p - s_p / period + pdms[j]
            s_m = s_m - s_m / period + mdms[j]
    vals = [dxs[j] for j in range(period, n)]
    if len(vals) < period:
        return out
    a = sum(vals[:period]) / period
    out[2 * period - 1] = a
    for k in range(period, len(vals)):
        a = a + (vals[k] - a) / period
        out[period + k] = a          # vals[k] = DX бара period+k
    return out


def test_t04_adx_wilder_correct():
    rng = np.random.default_rng(555)
    n = 400
    close = 100 + np.cumsum(rng.normal(0, 0.6, n))
    high = close + np.abs(rng.normal(0, 0.4, n))
    low = close - np.abs(rng.normal(0, 0.4, n))
    got = adx_wilder(pd.Series(high), pd.Series(low), pd.Series(close), 14).values
    ref = _adx_ref(list(high), list(low), list(close), 14)
    for i in range(2 * 14 - 1, n):
        assert np.isclose(got[i], ref[i], atol=1e-9), i
    assert all(np.isnan(got[:27]))
    # трендовый ряд -> высокий ADX; пилобразный -> низкий
    up_close = pd.Series(np.linspace(100, 160, 120))
    adx_trend = adx_wilder(up_close + 1.0, up_close - 1.0, up_close, 14).values[-1]
    rng2 = np.random.default_rng(9)
    saw = 100 + np.tile(np.concatenate([np.linspace(0, 2, 6), np.linspace(2, 0, 6)]), 12)
    adx_saw = adx_wilder(saw + 1.0, saw - 1.0, pd.Series(saw), 14).values[-1]
    assert adx_trend > 40 > adx_saw


# ------------------------------------------------------------------ T05 средний объём
def test_t05_avg_volume_excludes_current():
    v = pd.Series(np.arange(1.0, 41.0))
    ma = avg_volume_prev(v, 20).values
    assert all(np.isnan(ma[:20]))
    for i in range(20, 40):
        expected = np.mean(v[i - 20:i])          # 20 ПРЕДЫДУЩИХ, без текущего
        assert np.isclose(ma[i], expected), i
    assert not np.isclose(ma[25], np.mean(v[6:27]))  # с текущим было бы иначе


# ------------------------------------------------------------------ T26 неполные свечи
def test_t26_incomplete_candles_excluded():
    df = pd.DataFrame({
        "time": ["2026-01-05T10:00:00+03:00", "2026-01-05T10:05:00+03:00",
                 "2026-01-05T10:10:00+03:00"],
        "open": [10.0, 10.1, 10.2], "high": [10.2, 10.3, 10.4],
        "low": [9.9, 10.0, 10.1], "close": [10.1, 10.2, 10.3],
        "volume": [100, 200, 300], "is_complete": [1, 1, 0]})
    kept = df[df["is_complete"] == 1].reset_index(drop=True)
    assert len(kept) == 2 and (kept["is_complete"] == 1).all()
    # контроль качества считает незавершённые
    from validation import quality_checks
    d = kept.copy()
    d["dt"] = pd.to_datetime(d["time"]).dt.tz_localize(None)
    qc = quality_checks(d, 5, "5m")
    assert qc["incomplete_in_file"] == 0
    d2 = df.copy()
    d2["dt"] = pd.to_datetime(d2["time"]).dt.tz_localize(None)
    qc2 = quality_checks(d2, 5, "5m")
    assert qc2["incomplete_in_file"] == 1


# ------------------------------------------------------------------ прогрев
def test_warmup_gate():
    from indicators import compute_indicators
    n = 160
    rng = np.random.default_rng(11)
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    df = pd.DataFrame({
        "dt": pd.date_range("2025-01-10 10:00", periods=n, freq="15min"),
        "open": close, "high": close + 0.5, "low": close - 0.5, "close": close,
        "volume": rng.integers(500, 2000, n).astype(float)})
    ind = compute_indicators(df, CFG)
    cols = ["sma9", "sma21", "sma100", "rsi14", "atr14", "adx14", "vol_ma20"]
    valid = ind[cols].notna().all(axis=1).values
    from indicators import warmup_gate
    g = warmup_gate(ind)
    assert g >= 99                    # SMA100 требует 100 баров
    assert valid[g] and not valid[:g].any()
