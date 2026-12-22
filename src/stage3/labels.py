# -*- coding: utf-8 -*-
"""Разметка исходов для Stage 3 (ТЗ разделы 13-14).

Правила:
- сигнал формируется по закрытию 5-минутной свечи t;
- вход по open следующей доступной свечи (t+1) того же торгового дня;
- горизонт H минут: выход по close свечи, чей слот = слот входа + H/5;
  окно считается валидным только если все промежуточные слоты присутствуют
  (контроль: slot[i+k] == slot[i] + 5k внутри одного дня);
- выходы не переходят через ночь (внутридневная оценка, ТЗ раздел 13);
- события с недостаточным оставшимся временем сессии исключаются (label_valid=0);
- если стоп и цель достижимы в одной свече — консервативно сначала стоп;
- гэп: исполнение по open, если открытие хуже уровня.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _first_hit(base: np.ndarray, thr: np.ndarray, valid: np.ndarray, ge: bool,
               window: int) -> tuple[np.ndarray, np.ndarray]:
    """Первое j=1..window, где base[i+j] >=/< thr[i] при валидном (i, i+j).

    Возвращает (j_first [nan если нет], hit flag). valid — булева матрица (n, window).
    """
    n = len(base)
    j_first = np.full(n, np.nan)
    hit_any = np.zeros(n, dtype=bool)
    for j in range(1, window + 1):
        col = np.full(n, np.nan)
        if n - j > 0:
            col[: n - j] = base[j:]
        ok = valid[:, j - 1]
        if ge:
            hit = ok & (col >= thr) & ~hit_any
        else:
            hit = ok & (col <= thr) & ~hit_any
        j_first[hit] = j
        hit_any |= hit
    return j_first, hit_any


def build_labels(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """df: панель 5m с колонками open/high/low/close/slot_min/date, отсортированная."""
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    slot = df["slot_min"].to_numpy(np.int64)
    day = df["date"].to_numpy()
    n = len(df)

    max_h_bars = max(cfg["horizons_min"]) // 5
    win60 = cfg["tpsl_window_min"] // 5

    # валидность смещения на k баров: тот же день и слот сдвинулся ровно на 5k
    valid = np.zeros((n, max_h_bars), dtype=bool)
    for k in range(1, max_h_bars + 1):
        if n - k > 0:
            same_day = day[k:] == day[:-k]
            slot_ok = slot[k:] == slot[:-k] + 5 * k
            valid[:-k, k - 1] = same_day & slot_ok
    valid60 = valid[:, :win60]

    entry = np.full(n, np.nan)
    entry_ok = valid[:, 0]
    entry[:-1] = np.where(entry_ok[:-1], o[1:], np.nan)

    L = pd.DataFrame(index=df.index)
    L["entry_price"] = entry

    # доходность и MFE/MAE на всех горизонтах (в минутах из конфига)
    for H in cfg["horizons_min"]:
        kb = H // 5
        okk = valid[:, kb - 1]
        exit_close = np.full(n, np.nan)
        exit_close[:-kb] = np.where(okk[:-kb], c[kb:], np.nan)
        L[f"fwd_ret_{H}"] = exit_close / entry - 1.0
        L[f"label_valid_{H}"] = (okk & np.isfinite(entry)).astype(np.int8)
        if H in (30, 60, 120):
            # max/min high/low по окну вход..выход включительно:
            # rolling(kb).max() в позиции i+kb покрывает свечи [i+1 .. i+kb]
            grp = df.groupby("date", sort=False)
            fmax = grp["high"].transform(lambda s: s.rolling(kb).max()).to_numpy()
            fmin = grp["low"].transform(lambda s: s.rolling(kb).min()).to_numpy()
            mfe = np.full(n, np.nan)
            mae = np.full(n, np.nan)
            mfe[:-kb] = fmax[kb:]
            mae[:-kb] = fmin[kb:]
            mfe = np.where(okk & np.isfinite(entry), mfe / entry - 1.0, np.nan)
            mae = np.where(okk & np.isfinite(entry), mae / entry - 1.0, np.nan)
            L[f"mfe_{H}"] = mfe
            L[f"mae_{H}"] = mae

    # --- TP/SL в окне 60 минут: сетка 3x3 + ATR-пара ---
    atr14 = df["atr_14"].to_numpy(float) if "atr_14" in df.columns else np.full(n, np.nan)
    atr_pct = atr14 / c
    thr_cache = {}

    def thr_for(level_arr):
        key = id(level_arr) if isinstance(level_arr, np.ndarray) else level_arr
        if isinstance(level_arr, float):
            if level_arr not in thr_cache:
                thr_cache[level_arr] = entry * (1.0 + level_arr)
            return thr_cache[level_arr]
        return entry * (1.0 + level_arr)

    for tp in cfg["tp_levels"]:
        thr_tp = thr_for(float(tp))
        jt, ht = _first_hit(h, thr_tp, valid60, ge=True, window=win60)
        L[f"tp_hit_{tp}"] = ht.astype(np.int8)
        L[f"ttp_{tp}"] = jt
    for sl in cfg["sl_levels"]:
        thr_sl = thr_for(float(-sl))
        js, hs = _first_hit(l, thr_sl, valid60, ge=False, window=win60)
        L[f"sl_hit_{sl}"] = hs.astype(np.int8)
        L[f"tsl_{sl}"] = js

    for tp in cfg["tp_levels"]:
        jt = L[f"ttp_{tp}"].to_numpy()
        for sl in cfg["sl_levels"]:
            js = L[f"tsl_{sl}"].to_numpy()
            outcome = np.zeros(n, dtype=np.int8)  # 0 = таймаут
            outcome[np.where(np.isfinite(jt) & (~np.isfinite(js) | (jt < js)))] = 1
            outcome[np.where(np.isfinite(js) & (~np.isfinite(jt) | (js < jt)))] = -1
            outcome[np.where(np.isfinite(jt) & np.isfinite(js) & (js == jt))] = -1  # консервативно
            L[f"ref_outcome_tp{tp}_sl{sl}"] = outcome

    # ATR-пара: TP = 1 ATR, SL = 1 ATR от входа
    mult = cfg["atr_pair"]["mult_tp"]
    atr_lvl = mult * atr_pct  # доля цены
    thr_tp_a = entry * (1.0 + atr_lvl)
    thr_sl_a = entry * (1.0 - cfg["atr_pair"]["mult_sl"] * atr_pct)
    thr_tp_a = np.where(np.isfinite(thr_tp_a), thr_tp_a, np.inf)
    thr_sl_a = np.where(np.isfinite(thr_sl_a), thr_sl_a, -np.inf)
    jt, _ = _first_hit(h, thr_tp_a, valid60, ge=True, window=win60)
    js, _ = _first_hit(l, thr_sl_a, valid60, ge=False, window=win60)
    outcome = np.zeros(n, dtype=np.int8)
    outcome[np.where(np.isfinite(jt) & (~np.isfinite(js) | (jt < js)))] = 1
    outcome[np.where(np.isfinite(js) & (~np.isfinite(jt) | (js < jt)))] = -1
    outcome[np.where(np.isfinite(jt) & np.isfinite(js) & (js == jt))] = -1
    L["ref_outcome_atr"] = outcome
    L["atr_tp_lvl"] = atr_lvl

    # начальное движение (первые 1..3 свечи)
    init_ret = np.full(n, np.nan)
    init_ret[:-1] = np.where(valid[:-1, 0], c[1:] / entry[:-1] - 1.0, np.nan)
    L["init_ret_1"] = init_ret
    grp = df.groupby("date", sort=False)
    fmin3 = grp["low"].transform(lambda s: s.rolling(3).min()).to_numpy()
    fmax3 = grp["high"].transform(lambda s: s.rolling(3).max()).to_numpy()
    init_adv = np.full(n, np.nan)
    init_fav = np.full(n, np.nan)
    init_adv[:-3] = fmin3[3:]
    init_fav[:-3] = fmax3[3:]
    ok3 = valid[:, 2]
    L["init_adverse_3"] = np.where(ok3 & np.isfinite(entry), init_adv / entry - 1.0, np.nan)
    L["init_favor_3"] = np.where(ok3 & np.isfinite(entry), init_fav / entry - 1.0, np.nan)
    return L
