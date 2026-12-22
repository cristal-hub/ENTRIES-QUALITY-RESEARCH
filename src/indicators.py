# -*- coding: utf-8 -*-
"""Чистые каузальные индикаторы.

Все функции используют только прошлые и текущие значения ряда (скользящие окна,
экспоненциальное сглаживание по прошлым значениям). Никаких shift(-N) и
центрированных окон — это проверяется модульными тестами (tests/test_causality.py).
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
    w = np.arange(1, n + 1, dtype=float)  # больший вес — более свежим значениям
    vals = np.nan_to_num(x, nan=0.0)
    # convolve обращает порядок ядра, поэтому передаём перевёрнутые веса
    out[n - 1:] = np.convolve(vals, w[::-1], mode="valid") / w.sum()
    return pd.Series(out, index=s.index)


def ma_by_type(s: pd.Series, kind: str, n: int) -> pd.Series:
    if kind == "sma":
        return sma(s, n)
    if kind == "ema":
        return ema(s, n)
    if kind == "wma":
        return wma(s, n)
    raise ValueError(kind)


def wilder_smooth(x: np.ndarray, n: int) -> np.ndarray:
    """Сглаживание Уайлдера: seed = среднее первых валидных n значений, далее рекурсия."""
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
    """Возвращает (direction: +1/-1, line). ATR — по Уайлдеру."""
    atr_s = atr(high, low, close, int(atr_n), method="wilder")
    hl2 = (high + low) / 2.0
    ub = (hl2 + mult * atr_s).to_numpy()
    lb = (hl2 - mult * atr_s).to_numpy()
    cv = close.to_numpy()
    av = atr_s.to_numpy()
    n = len(cv)
    fub = np.full(n, np.nan)
    flb = np.full(n, np.nan)
    d = np.full(n, np.nan)  # NaN до завершения прогрева ATR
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


def rolling_max_prev(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(int(n)).max().shift(1)


def rolling_min_prev(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(int(n)).min().shift(1)


def rolling_mean_prev(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(int(n)).mean().shift(1)
