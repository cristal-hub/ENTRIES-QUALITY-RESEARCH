# -*- coding: utf-8 -*-
"""Разметка качества потенциального входа (ТЗ, этап 5).

Для каждой свечи t (сигнал по закрытию t, вход по open свечи t+1):
- forward return на горизонты 3/5/10/20/30/60 свечей;
- MFE / MAE на тех же горизонтах;
- время до первого достижения уровней прибыли и убытка;
- порядок достижения целевой прибыли и защитного стопа
  (если оба уровня внутри одной свечи — консервативно: сначала стоп);
- начальное движение первых 1–3 свечей.

Свечи без полного будущего окна помечены label_valid=0 и исключаются из статистики.
Заглядывания в будущее нет: разметка используется только как целевая переменная.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _first_hit_matrix(base: np.ndarray, cond_ge: bool, entry: np.ndarray, level: float, window: int) -> np.ndarray:
    """Номер свечи (1..window) первого выполнения условия относительно entry*(1+level).
    inf — не выполнилось ни разу в окне."""
    n = len(base)
    thr = entry * (1.0 + level)
    out = np.full(n, np.inf)
    if n == 0:
        return out
    hit_any = np.zeros(n, dtype=bool)
    hit_idx = np.zeros(n, dtype=np.int64)
    for j in range(1, window + 1):
        col = np.full(n, np.nan)
        if n - j > 0:
            col[: n - j] = base[j:]
        hit = (col >= thr) if cond_ge else (col <= thr)
        # NaN >= x -> False, NaN <= x -> False (сравнение с NaN не срабатывает)
        new = hit & ~hit_any
        hit_idx[new] = j
        hit_any = hit_any | hit
    out[hit_any] = hit_idx[hit_any]
    return out


def build_labels(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    entry = df["open"].shift(-1).to_numpy(dtype=float)  # вход по открытию следующей свечи
    n = len(df)
    window = int(cfg["label_window"])
    horizons = list(cfg["horizons"])

    L = pd.DataFrame(index=df.index)
    L["entry_price"] = entry

    # валидность: есть вход (t+1) и полный максимальный горизонт
    max_h = max(horizons)
    valid = np.ones(n, dtype=bool)
    valid[~np.isfinite(entry)] = False  # нет входа (последняя свеча)
    if n - max_h > 0:
        valid[n - max_h:] = False
    else:
        valid[:] = False
    L["label_valid"] = valid.astype(int)

    for h in horizons:
        L[f"fwd_ret_{h}"] = (pd.Series(close).shift(-h) / pd.Series(entry) - 1.0).values
        fut_max = pd.Series(high).rolling(h).max().shift(-h).values  # max(high[t+1..t+h])
        fut_min = pd.Series(low).rolling(h).min().shift(-h).values
        L[f"mfe_{h}"] = fut_max / entry - 1.0
        L[f"mae_{h}"] = fut_min / entry - 1.0

    # время до уровней
    for lvl in cfg["profit_levels"]:
        j = _first_hit_matrix(high, True, entry, float(lvl), window)
        L[f"ttp_{lvl}"] = np.where(np.isinf(j), np.nan, j)
        L[f"tp_hit_{lvl}"] = np.isfinite(j).astype(int)
    for lvl in cfg["loss_levels"]:
        j = _first_hit_matrix(low, False, entry, float(lvl), window)
        L[f"ttl_{lvl}"] = np.where(np.isinf(j), np.nan, j)
        L[f"tl_hit_{lvl}"] = np.isfinite(j).astype(int)

    # порядок достижения референсных пар (консервативное правило)
    for tp, sl in cfg["reference_pairs"]:
        jt = _first_hit_matrix(high, True, entry, float(tp), window)
        js = _first_hit_matrix(low, False, entry, float(sl), window)
        outcome = np.zeros(n, dtype=int)  # 0 = ни один не достигнут в окне
        outcome[(jt < js)] = 1
        outcome[(js < jt)] = -1
        outcome[(js == jt) & np.isfinite(js)] = -1  # одна свеча — консервативно убыток
        L[f"ref_outcome_tp{tp}_sl{sl}"] = outcome
        L[f"ref_tp_first_{tp}"] = (outcome == 1).astype(int)

    # начальное движение (первые 1-3 свечи)
    L["init_ret_1"] = pd.Series(close).shift(-1).values / entry - 1.0
    fut_min3 = pd.Series(low).rolling(3).min().shift(-3).values
    fut_max3 = pd.Series(high).rolling(3).max().shift(-3).values
    L["init_adverse_3"] = fut_min3 / entry - 1.0
    L["init_favor_3"] = fut_max3 / entry - 1.0
    # глубина отката перед первым достижением +1% (если достигнуто)
    jt1 = _first_hit_matrix(high, True, entry, 0.01, window)
    pullback = np.full(n, np.nan)
    for i in np.where(np.isfinite(jt1) & (np.arange(n) < n))[0]:
        j = int(jt1[i])
        if j >= 1 and (i + j) < n:
            pre_min = low[i + 1: i + j + 1].min() if j >= 1 else np.nan
            pullback[i] = pre_min / entry[i] - 1.0
    L["pullback_before_tp1"] = pullback

    return L
