# -*- coding: utf-8 -*-
"""Stage 4: резкие продажи как самостоятельные события (ТЗ разд. 15).

Определение (зафиксировано в config_stage4.json): close[t] - close[t-6] <= -1.5*ATR14[t],
close[t] < close[t-1], окно 6 свечей целиком внутри одного торгового дня (без пропусков
слотов). Эпизоды неперекрывающиеся: следующий поиск не раньше t+6.
S1..S7 оцениваются на баре t; S8..S10 - на баре t+2 (все по закрытым свечам).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def find_drops(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Маска баров резкого падения (сигнальные бары t)."""
    c = df["close"].to_numpy(float)
    l = df["low"].to_numpy(float)
    atr = df["atr_14"].to_numpy(float)
    date = df["date"].to_numpy()
    slot = df["slot_min"].to_numpy(np.int64)
    n = len(df)
    ok6 = np.zeros(n, dtype=bool)
    ret6 = np.full(n, np.nan)
    for t in range(6, n):
        if date[t] == date[t - 6] and slot[t] == slot[t - 6] + 30:
            ok6[t] = True
            ret6[t] = c[t] / c[t - 6] - 1.0
    drop = ok6 & np.isfinite(atr) & (ret6 <= -cfg["selloff"]["drop_thr_atr"] * atr / c) \
        & (c < np.concatenate([[np.nan], c[:-1]]))
    # неперекрывающиеся эпизоды
    mask = np.zeros(n, dtype=bool)
    t = 0
    while t < n:
        if drop[t]:
            mask[t] = True
            t += cfg["selloff"]["drop_bars"]
        else:
            t += 1
    return mask, ret6, ok6


def scenario_masks(df: pd.DataFrame, drop_mask: np.ndarray, ret6: np.ndarray,
                   cfg: dict) -> dict[str, np.ndarray]:
    """Маски сценариев S1..S10 (decision-бары: t для S1..S7, t+2 для S8..S10)."""
    o = df["open"].to_numpy(float); h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float); c = df["close"].to_numpy(float)
    date = df["date"].to_numpy(); slot = df["slot_min"].to_numpy(np.int64)
    rvol = df["rvol_20"].to_numpy(float)
    close_pos = df["close_pos"].to_numpy(float)
    dn_sh = df["dn_shadow_atr"].to_numpy(float)
    body_atr = df["body_atr"].to_numpy(float)
    red_streak = df["red_streak"].to_numpy(int)
    atr = df["atr_14"].to_numpy(float)
    n = len(df)
    m = {}
    idxs = np.where(drop_mask)[0]
    m["S0_drop"] = drop_mask.copy()
    m["S1_vol_high"] = np.zeros(n, bool); m["S2_vol_normal"] = np.zeros(n, bool)
    m["S3_vol_low"] = np.zeros(n, bool); m["S4_long_lower_shadow"] = np.zeros(n, bool)
    m["S5_close_at_low"] = np.zeros(n, bool); m["S6_red_series"] = np.zeros(n, bool)
    m["S7_single_big_red"] = np.zeros(n, bool)
    m["S8_fast_recovery_t2"] = np.zeros(n, bool); m["S9_stabilization_t2"] = np.zeros(n, bool)
    m["S10_new_low_t2"] = np.zeros(n, bool)
    for t in idxs:
        if not np.isfinite(rvol[t]):
            continue
        # объёмные классы (взаимоисключающие)
        if rvol[t] >= 1.5:
            m["S1_vol_high"][t] = True
        elif rvol[t] >= 0.7:
            m["S2_vol_normal"][t] = True
        else:
            m["S3_vol_low"][t] = True
        if np.isfinite(dn_sh[t]) and dn_sh[t] >= 0.5:
            m["S4_long_lower_shadow"][t] = True
        if np.isfinite(close_pos[t]) and close_pos[t] <= 0.2:
            m["S5_close_at_low"][t] = True
        if red_streak[t] >= 3:
            m["S6_red_series"][t] = True
        if np.isfinite(body_atr[t]) and body_atr[t] >= 1.2 and c[t] < o[t] and red_streak[t] < 3:
            m["S7_single_big_red"][t] = True
        # пост-состояния на t+2
        t1, t2 = t + 1, t + 2
        if t2 < n and date[t2] == date[t] and slot[t2] == slot[t] + 10:
            drop_abs = abs(ret6[t])
            green1, green2 = c[t1] > o[t1], c[t2] > o[t2]
            if (green1 and green2) or (np.isfinite(drop_abs) and c[t2] >= l[t] + 0.5 * drop_abs):
                m["S8_fast_recovery_t2"][t2] = True
            r1, r2 = h[t1] - l[t1], h[t2] - l[t2]
            lo_w = np.min(l[max(0, t - 2): t + 1]); hi_w = np.max(h[max(0, t - 2): t + 1])
            if (np.isfinite(atr[t]) and r1 <= 0.5 * atr[t] and r2 <= 0.5 * atr[t]
                    and lo_w <= c[t2] <= hi_w and t - 2 >= 0 and date[t - 2] == date[t]):
                m["S9_stabilization_t2"][t2] = True
            if l[t2] < l[t]:
                m["S10_new_low_t2"][t2] = True
    return m


def outcomes_for(df: pd.DataFrame, dec_mask: np.ndarray, c_side: float,
                 horizons=(5, 15, 30, 60)) -> pd.DataFrame:
    """Исходы для decision-баров: вход open следующей свечи, fwd на горизонтах."""
    from src.stage3_1.base import net_from_gross
    rows = []
    dec_idx = np.where(dec_mask)[0]
    not_emb = ~df["embargo"].to_numpy(dtype=bool)
    for i in dec_idx:
        r = {"i": int(i), "date": df["date"].iloc[i], "split": df["split"].iloc[i],
             "dt": df["dt"].iloc[i], "month": df["date"].iloc[i][:7]}
        for H in horizons:
            ok = df[f"label_valid_{H}"].iloc[i] == 1 and not_emb[i]
            g = df[f"fwd_ret_{H}"].iloc[i] if ok else np.nan
            r[f"gross_{H}"] = g
            r[f"net_{H}"] = float(net_from_gross(g, c_side)) if np.isfinite(g) else np.nan
        r["growth_30"] = (r["gross_30"] >= 0.002) if np.isfinite(r.get("gross_30", np.nan)) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def capitulation_features(df: pd.DataFrame, drop_mask: np.ndarray) -> pd.DataFrame:
    """Признаки на баре падения t, отделяющие последующее восстановление (net_30 > 0)."""
    feats = ["rvol_20", "srvol_20", "vol_z", "ret_12", "red_streak", "dn_shadow_atr",
             "close_pos", "atr14_pct", "atr_ratio_14", "decline_from_max48", "green_count_6",
             "body_atr", "lower_wick_share"]
    idx = np.where(drop_mask)[0]
    sub = df.iloc[idx][feats + ["net_30", "date", "split"]].copy()
    return sub
