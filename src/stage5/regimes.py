# -*- coding: utf-8 -*-
"""Причинная классификация рыночных режимов (ТЗ п.7) на закрытых барах ТФ.

Режимы пересекаются: тренд (вверх/вниз/боковик) x волатильность (высокая/нормальная/низкая).
Все параметры только на доступной к моменту сигнала истории.
"""
import numpy as np
import pandas as pd


def add_regimes(bars):
    """Добавляет колонки trend_dir, vol_state, regime, atr_rel к барам ТФ (все - причинно)."""
    b = bars.copy()
    # тренд: наклон SMA20 за 5 баров, нормированный на ATR
    sma = b["c"].rolling(20, min_periods=20).mean()
    slope = (sma - sma.shift(5)) / b["atr"]
    trend = np.where(slope.isna(), "unknown",
                     np.where(slope >= 0.3, "trend_up",
                              np.where(slope <= -0.3, "trend_down", "range")))
    # волатильность: ATR / скользящее среднее ATR(100) (только прошлые бары)
    atr_rel = b["atr"] / b["atr"].rolling(100, min_periods=50).mean()
    vol_state = np.where(atr_rel.isna(), "unknown",
                         np.where(atr_rel >= 1.3, "high_vol",
                                  np.where(atr_rel <= 0.75, "low_vol", "normal_vol")))
    b["trend_dir"] = trend
    b["vol_state"] = vol_state
    b["atr_rel"] = atr_rel
    b["regime"] = b["trend_dir"] + "+" + b["vol_state"]
    return b


def hour_bucket(ts):
    """Ковш времени суток (каузально известен всегда)."""
    h = pd.Timestamp(ts).hour
    if h < 10:
        return "h_morning"
    if h < 14:
        return "h_10_13"
    if h < 17:
        return "h_14_16"
    return "h_17_23"
