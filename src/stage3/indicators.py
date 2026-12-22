# -*- coding: utf-8 -*-
"""Каузальные индикаторы Stage 3.

Ядро перенесено из Stage 2 (src/indicators.py, покрыто тестами test_causality.py):
только прошлые и текущие значения, никаких центрированных окон и shift(-N).
Добавлены семейства ТЗ раздела 7: HMA, Stochastic, CCI, Williams %R, ROC,
Momentum, MFI, Keltner, Aroon, Donchian, Parabolic SAR, OBV, VWAP (внутридневной).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(int(n), min_periods=int(n)).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    e = s.ewm(span=int(n), adjust=False).mean()
    e.iloc[: int(n) - 1] = np.nan
    return e


def wma(s: pd.Series, n: int) -> pd.Series:
    n = int(n)
    x = s.to_numpy(dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return pd.Series(out, index=s.index)
    w = np.arange(1, n + 1, dtype=float)
    vals = np.nan_to_num(x, nan=0.0)
    out[n - 1:] = np.convolve(vals, w[::-1], mode="valid") / w.sum()
    return pd.Series(out, index=s.index)


def hma(s: pd.Series, n: int) -> pd.Series:
    """Hull Moving Average: WMA(2*WMA(n/2) - WMA(n), sqrt(n))."""
    n = int(n)
    if n < 2:
        return sma(s, max(n, 1))
    half = max(1, n // 2)
    raw = 2.0 * wma(s, half) - wma(s, n)
    sq = max(1, int(round(np.sqrt(n))))
    return wma(raw, sq)


def ma_by_type(s: pd.Series, kind: str, n: int) -> pd.Series:
    if kind == "sma":
        return sma(s, n)
    if kind == "ema":
        return ema(s, n)
    if kind == "wma":
        return wma(s, n)
    if kind == "hma":
        return hma(s, n)
    raise ValueError(kind)


def wilder_smooth(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    valid = ~np.isnan(x)
    start = None
    for i in range(n - 1, len(x)):
        if valid[i - n + 1: i + 1].all():
            start = i
            break
    if start is None:
        return out
    out[start] = float(np.nanmean(x[start - n + 1: start + 1]))
    for i in range(start + 1, len(x)):
        v = x[i] if not np.isnan(x[i]) else out[i - 1]
        out[i] = (out[i - 1] * (n - 1) + v) / n
    return out


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    pc = close.shift(1)
    a = high - low
    b = (high - pc).abs()
    c = (low - pc).abs()
    tr = pd.concat([a, b, c], axis=1).max(axis=1)
    tr.iloc[0] = a.iloc[0]
    return tr


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int, method: str = "wilder") -> pd.Series:
    tr = true_range(high, low, close)
    if method == "wilder":
        arr = wilder_smooth(tr.to_numpy(), int(n))
        return pd.Series(arr, index=high.index)
    return tr.rolling(int(n)).mean()


def rsi(close: pd.Series, n: int) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta.clip(upper=0.0))
    up_arr = wilder_smooth(up.to_numpy(), int(n))
    dn_arr = wilder_smooth(dn.to_numpy(), int(n))
    rs = np.divide(up_arr, dn_arr, out=np.full_like(up_arr, np.nan), where=(dn_arr != 0))
    r = 100.0 - 100.0 / (1.0 + rs)
    r = np.where((dn_arr == 0) & (up_arr > 0), 100.0, r)
    r = np.where((dn_arr == 0) & (up_arr == 0), 50.0, r)
    out = pd.Series(r, index=close.index)
    out.iloc[: int(n)] = np.nan
    return out


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k: int = 14, d: int = 3,
               smooth: int = 3) -> tuple[pd.Series, pd.Series]:
    hh = high.rolling(int(k)).max()
    ll = low.rolling(int(k)).min()
    raw_k = 100.0 * (close - ll) / (hh - ll).replace(0, np.nan)
    k_line = raw_k.rolling(int(smooth)).mean()
    d_line = k_line.rolling(int(d)).mean()
    return k_line, d_line


def cci(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 20) -> pd.Series:
    tp = (high + low + close) / 3.0
    sma_tp = tp.rolling(int(n)).mean()
    md = (tp - sma_tp).abs().rolling(int(n)).mean()
    return (tp - sma_tp) / (0.015 * md.replace(0, np.nan))


def williams_r(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    hh = high.rolling(int(n)).max()
    ll = low.rolling(int(n)).min()
    return -100.0 * (hh - close) / (hh - ll).replace(0, np.nan)


def roc(close: pd.Series, n: int = 10) -> pd.Series:
    return 100.0 * (close - close.shift(int(n))) / close.shift(int(n))


def momentum(close: pd.Series, n: int = 10) -> pd.Series:
    return 100.0 * close / close.shift(int(n))


def mfi(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, n: int = 14) -> pd.Series:
    tp = (high + low + close) / 3.0
    flow = tp * volume
    delta = tp.diff()
    pos = flow.where(delta > 0, 0.0).rolling(int(n)).sum()
    neg = flow.where(delta < 0, 0.0).rolling(int(n)).sum()
    return 100.0 - 100.0 / (1.0 + pos / neg.replace(0, np.nan))


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=int(signal), adjust=False).mean()
    sig.iloc[: int(slow) + int(signal) - 2] = np.nan
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int) -> pd.DataFrame:
    n = int(n)
    h = high.to_numpy(dtype=float)
    l = low.to_numpy(dtype=float)
    up_move = np.diff(h, prepend=h[0])
    dn_move = np.diff(-l, prepend=-l[0])
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    plus_dm[0] = 0.0
    minus_dm[0] = 0.0
    tr = true_range(high, low, close).to_numpy(dtype=float)
    atr_s = wilder_smooth(tr, n)
    s_pdm = wilder_smooth(plus_dm, n)
    s_ndm = wilder_smooth(minus_dm, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = 100.0 * s_pdm / atr_s
        ndi = 100.0 * s_ndm / atr_s
        dx = 100.0 * np.abs(pdi - ndi) / (pdi + ndi)
    dx = np.where(np.isfinite(dx), dx, np.nan)
    adx_arr = wilder_smooth(dx, n)
    return pd.DataFrame({"adx": adx_arr, "pdi": pdi, "ndi": ndi}, index=high.index)


def supertrend(high: pd.Series, low: pd.Series, close: pd.Series, atr_n: int, mult: float):
    atr_s = atr(high, low, close, int(atr_n), method="wilder")
    hl2 = (high + low) / 2.0
    ub = (hl2 + mult * atr_s).to_numpy()
    lb = (hl2 - mult * atr_s).to_numpy()
    cv = close.to_numpy()
    av = atr_s.to_numpy()
    n = len(cv)
    fub = np.full(n, np.nan)
    flb = np.full(n, np.nan)
    d = np.full(n, np.nan)
    st_line = np.full(n, np.nan)
    started = False
    prev_dir = 1
    for i in range(n):
        if not np.isfinite(av[i]):
            continue
        if not started:
            fub[i] = ub[i]
            flb[i] = lb[i]
            d[i] = 1 if cv[i] >= flb[i] else -1
            started = True
        else:
            fub[i] = ub[i] if (ub[i] < fub[i - 1] or cv[i - 1] > fub[i - 1]) else fub[i - 1]
            flb[i] = lb[i] if (lb[i] > flb[i - 1] or cv[i - 1] < flb[i - 1]) else flb[i - 1]
            if prev_dir == 1:
                d[i] = -1 if cv[i] < flb[i - 1] else 1
            else:
                d[i] = 1 if cv[i] > fub[i - 1] else -1
        prev_dir = d[i]
        st_line[i] = flb[i] if d[i] == 1 else fub[i]
    return pd.Series(d, index=high.index), pd.Series(st_line, index=high.index)


def bollinger(close: pd.Series, n: int, k: float):
    mid = sma(close, n)
    sd = close.rolling(int(n)).std(ddof=0)
    up = mid + k * sd
    lo = mid - k * sd
    width = (up - lo) / mid
    return mid, up, lo, width


def keltner(high: pd.Series, low: pd.Series, close: pd.Series, ema_n: int = 20, atr_n: int = 14,
            mult: float = 2.0):
    mid = ema(close, ema_n)
    a = atr(high, low, close, atr_n)
    return mid, mid + mult * a, mid - mult * a


def aroon(high: pd.Series, low: pd.Series, n: int = 25) -> pd.DataFrame:
    n = int(n)
    hh_idx = high.rolling(n + 1).apply(np.argmax, raw=True)
    ll_idx = low.rolling(n + 1).apply(np.argmin, raw=True)
    up = 100.0 * (n - (n - hh_idx)) / n
    dn = 100.0 * (n - (n - ll_idx)) / n
    return pd.DataFrame({"aroon_up": up, "aroon_dn": dn}, index=high.index)


def donchian(high: pd.Series, low: pd.Series, n: int):
    return high.rolling(int(n)).max().shift(1), low.rolling(int(n)).min().shift(1)


def parabolic_sar(high: pd.Series, low: pd.Series, close: pd.Series, af_step: float = 0.02,
                  af_max: float = 0.2):
    h = high.to_numpy(dtype=float)
    l = low.to_numpy(dtype=float)
    c = close.to_numpy(dtype=float)
    n = len(c)
    sar = np.full(n, np.nan)
    trend = np.zeros(n, dtype=int)  # +1 вверх, -1 вниз
    af = np.full(n, np.nan)
    ep = np.full(n, np.nan)
    for i in range(1, n):
        if not np.isfinite(sar[i - 1]):
            trend[i] = 1 if c[i] >= c[i - 1] else -1
            sar[i] = l[i - 1] if trend[i] == 1 else h[i - 1]
            ep[i] = h[i] if trend[i] == 1 else l[i]
            af[i] = af_step
            continue
        prev_trend = trend[i - 1]
        cur_sar = sar[i - 1] + af[i - 1] * (ep[i - 1] - sar[i - 1])
        if prev_trend == 1:
            cur_sar = min(cur_sar, l[i - 1], l[i - 2] if i >= 2 else l[i - 1])
            if l[i] < cur_sar:  # разворот вниз
                trend[i] = -1
                sar[i] = ep[i - 1]
                ep[i] = l[i]
                af[i] = af_step
            else:
                trend[i] = 1
                sar[i] = cur_sar
                if h[i] > ep[i - 1]:
                    ep[i] = h[i]
                    af[i] = min(af_max, af[i - 1] + af_step)
                else:
                    ep[i] = ep[i - 1]
                    af[i] = af[i - 1]
        else:
            cur_sar = max(cur_sar, h[i - 1], h[i - 2] if i >= 2 else h[i - 1])
            if h[i] > cur_sar:  # разворот вверх
                trend[i] = 1
                sar[i] = ep[i - 1]
                ep[i] = h[i]
                af[i] = af_step
            else:
                trend[i] = -1
                sar[i] = cur_sar
                if l[i] < ep[i - 1]:
                    ep[i] = l[i]
                    af[i] = min(af_max, af[i - 1] + af_step)
                else:
                    ep[i] = ep[i - 1]
                    af[i] = af[i - 1]
    return pd.Series(trend, index=high.index), pd.Series(sar, index=high.index)


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    sign = np.sign(close.diff().fillna(0.0))
    return (sign * volume).cumsum()


def vwap_intraday(df: pd.DataFrame) -> pd.Series:
    """Session VWAP: накопительно внутри торгового дня (типичная цена x объём)."""
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = tp * df["volume"]
    cum_pv = pv.groupby(df["date"]).cumsum()
    cum_v = df["volume"].groupby(df["date"]).cumsum()
    return cum_pv / cum_v.replace(0, np.nan)


def realized_vol(close: pd.Series, n: int) -> pd.Series:
    r = np.log(close).diff()
    return r.rolling(int(n)).std(ddof=0) * np.sqrt(1.0)


def rolling_max_prev(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(int(n)).max().shift(1)


def rolling_min_prev(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(int(n)).min().shift(1)


def rolling_mean_prev(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(int(n)).mean().shift(1)


def rolling_quantile_prev(s: pd.Series, n: int, q: float) -> pd.Series:
    return s.rolling(int(n)).quantile(q).shift(1)
