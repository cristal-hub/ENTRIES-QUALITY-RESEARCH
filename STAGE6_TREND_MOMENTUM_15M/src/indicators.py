# -*- coding: utf-8 -*-
"""Индикаторы Stage 6: SMA, RSI/ATR/ADX со сглаживанием Уайлдера, средний объём.

Все расчёты КАУЗАЛЬНЫЕ: значение индикатора на баре i использует только бары
0..i. Никаких centered-окон, отрицательных shift и backward-fill.

Формулы и инициализация (Wilder):
- TR_i = max(H-L, |H-C_{i-1}|, |L-C_{i-1}|), TR_0 = H_0-L_0.
- ATR: первое значение = среднее TR за первые `period` баров (индекс period),
  далее ATR_i = ATR_{i-1} + (TR_i - ATR_{i-1}) / period.
- RSI: gain/loss от diff(close); первое среднее = SMA первых `period` значений
  (индекс period), далее рекурсия Уайлдера; RSI = 100 - 100/(1+RS);
  если средний убыток = 0 -> RSI = 100.
- ADX: +DM_i = H_i - H_{i-1}, если H_i-H_{i-1} > L_{i-1}-L_i и > 0, иначе 0;
  -DM_i = L_{i-1}-L_i, если L_{i-1}-L_i > H_i-H_{i-1} и > 0, иначе 0.
  Сглаживание Уайлдера (суммарная форма Уайлдера: S_i = S_{i-1} - S_{i-1}/n + x_i,
  первое S = сумма первых n значений). +DI = 100*S(+DM)/S(TR);
  DX = 100*|+DI-(-DI)|/(+DI+(-DI)) (при нулевом знаменателе DX=0);
  ADX = сглаживание Уайлдера DX: первое значение = среднее DX за `period`
  значений (индекс 2*period-1), далее рекурсия.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(values: pd.Series, period: int) -> pd.Series:
    """Простое скользящее среднее по завершённым барам (окно в прошлое)."""
    return values.rolling(window=period, min_periods=period).mean()


def wilder_smooth(x: np.ndarray, period: int, first_idx: int) -> np.ndarray:
    """Рекурсия Уайлдера y_i = y_{i-1} + (x_i - y_{i-1})/period.

    first_idx: индекс первого валидного значения x (инициализация средним
    x[first_idx-period+1 .. first_idx]).
    """
    out = np.full(len(x), np.nan)
    if first_idx >= len(x) or first_idx - period + 1 < 0:
        return out
    y = float(np.mean(x[first_idx - period + 1: first_idx + 1]))
    out[first_idx] = y
    for i in range(first_idx + 1, len(x)):
        y = y + (x[i] - y) / period
        out[i] = y
    return out


def rsi_wilder(close: pd.Series, period: int) -> pd.Series:
    c = np.asarray(close, dtype=float)
    n = len(c)
    out = np.full(n, np.nan)
    if n < period + 1:
        return pd.Series(out, index=close.index)
    delta = np.diff(c)                      # delta[i] относится к бару i+1
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    ag = float(np.mean(gains[:period]))
    al = float(np.mean(losses[:period]))
    out[period] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    for i in range(period, n - 1):
        ag = (ag * (period - 1) + gains[i]) / period
        al = (al * (period - 1) + losses[i]) / period
        out[i + 1] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    return pd.Series(out, index=close.index)


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> np.ndarray:
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(c)
    tr = np.empty(n)
    tr[0] = h[0] - l[0]
    if n > 1:
        tr[1:] = np.maximum(h[1:] - l[1:],
                            np.maximum(np.abs(h[1:] - c[:-1]),
                                       np.abs(l[1:] - c[:-1])))
    return tr


def atr_wilder(high: pd.Series, low: pd.Series, close: pd.Series,
               period: int) -> pd.Series:
    tr = true_range(high, low, close)
    out = wilder_smooth(tr, period, first_idx=period)  # TR валиден с бара 1, окно period -> first_idx=period
    return pd.Series(out, index=close.index)


def _wilder_sum_smooth(x: np.ndarray, period: int, first_idx: int) -> np.ndarray:
    """Суммарная форма Уайлдера: S = сумма первых period значений,
    далее S_i = S_{i-1} - S_{i-1}/period + x_i."""
    out = np.full(len(x), np.nan)
    if first_idx >= len(x) or first_idx - period + 1 < 0:
        return out
    s = float(np.sum(x[first_idx - period + 1: first_idx + 1]))
    out[first_idx] = s
    for i in range(first_idx + 1, len(x)):
        s = s - s / period + x[i]
        out[i] = s
    return out


def adx_wilder(high: pd.Series, low: pd.Series, close: pd.Series,
               period: int) -> pd.Series:
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    n = len(close)
    out = np.full(n, np.nan)
    if n < 2 * period + 1:
        return pd.Series(out, index=close.index)
    up = np.diff(h)                       # к барам 1..n-1
    dn = -np.diff(l)
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = true_range(high, low, close)[1:]  # к барам 1..n-1
    # сглаживание Уайлдером; x валидны с бара 1, окно period -> first_idx = period-1
    s_tr = _wilder_sum_smooth(tr, period, period - 1)
    s_pdm = _wilder_sum_smooth(plus_dm, period, period - 1)
    s_mdm = _wilder_sum_smooth(minus_dm, period, period - 1)
    # выравнивание на полный ряд (позиция j массива соответствует бару j+1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi_f = np.full(n, np.nan)
        mdi_f = np.full(n, np.nan)
        pdi_f[1:] = np.where(s_tr > 0, 100.0 * s_pdm / s_tr, np.nan)
        mdi_f[1:] = np.where(s_tr > 0, 100.0 * s_mdm / s_tr, np.nan)
        denom = pdi_f + mdi_f
        dx = np.where(denom > 0, 100.0 * np.abs(pdi_f - mdi_f) / np.where(denom > 0, denom, 1.0), 0.0)
        dx[:period] = np.nan              # DX валиден с бара period
    # ADX = сглаживание Уайлдера DX; окно = бары period..2*period-1
    adx = wilder_smooth(dx, period, first_idx=2 * period - 1)
    return pd.Series(adx, index=close.index)


def avg_volume_prev(volume: pd.Series, period: int) -> pd.Series:
    """Средний объём по ПРЕДЫДУЩИМ `period` завершённым барам (текущий бар
    не включается): shift(1).rolling(period).mean()."""
    return volume.shift(1).rolling(window=period, min_periods=period).mean()


def compute_indicators(c15: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Добавляет к 15-минутным свечам все индикаторы стратегии."""
    ind = cfg["ind"]
    df = c15.copy()
    df["sma9"] = sma(df["close"], ind["sma_fast"])
    df["sma21"] = sma(df["close"], ind["sma_slow"])
    df["sma100"] = sma(df["close"], ind["sma_trend"])
    df["rsi14"] = rsi_wilder(df["close"], ind["rsi_period"])
    df["atr14"] = atr_wilder(df["high"], df["low"], df["close"], ind["atr_period"])
    df["adx14"] = adx_wilder(df["high"], df["low"], df["close"], ind["adx_period"])
    df["vol_ma20"] = avg_volume_prev(df["volume"], ind["vol_ma_period"])
    # бар закрытия 15-минутной свечи = открытие следующего бара (реальное
    # расписание сессий), для последнего бара — открытие + 15 минут
    df["bar_close_time"] = df["dt"].shift(-1).fillna(df["dt"] + pd.Timedelta(minutes=cfg["signal_tf_min"]))
    return df


def warmup_gate(df: pd.DataFrame) -> int:
    """Первый индекс 15m-бара, на котором все индикаторы уже валидны.
    Сигналы до этого индекса запрещены (прогрев не входит в статистику)."""
    cols = ["sma9", "sma21", "sma100", "rsi14", "atr14", "adx14", "vol_ma20"]
    valid = df[cols].notna().all(axis=1).values
    idx = np.argmax(valid)
    return int(idx) if valid.any() else len(df)
