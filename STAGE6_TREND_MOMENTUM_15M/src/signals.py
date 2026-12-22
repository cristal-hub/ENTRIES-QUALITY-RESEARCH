# -*- coding: utf-8 -*-
"""Сигналы входа E0..E5 (состояние условий на закрытой 15-минутной свече).

Семантика — СОСТОЯНИЕ, а не пересечение: сигнал на баре i есть, если все
условия конфигурации выполнены на закрытии бара i. Все значения берутся из
завершённых 15-минутных свечей; индикаторные столбцы подготовлены
src/indicators.py (каузально).

E0 — базовый тренд: SMA9 > SMA21 и Close > SMA100.
E1 — E0 и ADX(14) > 25.
E2 — E0 и Volume > 1.5 × средний объём предыдущих 20 свечей.
E3 — E0 и RSI(14) < 70.
E4 — E0 и ADX > 25 и повышенный объём.
E5 — полная идея друга: E0 и ADX > 25 и объём и RSI < 70.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_signals(sig15: pd.DataFrame, cfg: dict) -> dict[str, np.ndarray]:
    ind = cfg["ind"]
    trend = (sig15["sma9"] > sig15["sma21"]) & (sig15["close"] > sig15["sma100"])
    adx_ok = sig15["adx14"] > ind["adx_min"]
    vol_ok = sig15["volume"] > ind["vol_ratio"] * sig15["vol_ma20"]
    rsi_ok = sig15["rsi14"] < ind["rsi_max"]

    conds = {
        "E0": trend,
        "E1": trend & adx_ok,
        "E2": trend & vol_ok,
        "E3": trend & rsi_ok,
        "E4": trend & adx_ok & vol_ok,
        "E5": trend & adx_ok & vol_ok & rsi_ok,
    }
    return {name: cond.fillna(False).values for name, cond in conds.items()}
