# -*- coding: utf-8 -*-
"""Stage 4: потенциальные точки входа (ТЗ разд. 19-20).

Кандидаты формируются ТОЛЬКО по каузальным состояниям (подтверждённые свинги,
закрытые свечи). Все 10 правил из зафиксированного меню проверяются одинаково:
вход open следующей 5m свечи; выход = стоп 1*ATR14 сигнальной свечи ИЛИ время
30 минут ИЛИ конец дня (что раньше, консервативно); издержки на обе стороны.
Параметры не оптимизируются.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _bar_arrays(df: pd.DataFrame) -> dict:
    return {
        "o": df["open"].to_numpy(float), "h": df["high"].to_numpy(float),
        "l": df["low"].to_numpy(float), "c": df["close"].to_numpy(float),
        "date": df["date"].to_numpy(), "slot": df["slot_min"].to_numpy(np.int64),
        "atr": df["atr_14"].to_numpy(float),
    }


def c1_c2_c3_resume(triples: pd.DataFrame, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """C1/C2/C3: возобновление после отката (глубина 15-50% / 50-100% / 15-100% + сухой объём).

    Сигнальный бар = 5m-бар подтверждения конца отката (i5_conf, up-импульсы).
    Дополнительно: бар подтверждения зелёный (каузально известно на его закрытии).
    """
    out = {k: np.zeros(len(df), bool) for k in
           ("C1_shallow_pb_resume", "C2_deep_pb_resume", "C3_dry_volume_resume")}
    if not len(triples):
        return out
    o = df["open"].to_numpy(float); c = df["close"].to_numpy(float)
    n = len(df)
    t = triples[(triples["dir"] == 1) & triples["pb_depth"].notna()]
    for key, lo, hi, dry in (("C1_shallow_pb_resume", 0.15, 0.50, False),
                             ("C2_deep_pb_resume", 0.50, 1.00, False),
                             ("C3_dry_volume_resume", 0.15, 1.00, True)):
        sel = t[(t["pb_depth"] >= lo) & (t["pb_depth"] <= hi if hi == 1.0 else t["pb_depth"] < hi)]
        if dry:
            sel = sel[sel["pb_vol_ratio"] < 0.8]
        # сигнальный бар = бар подтверждения конца отката (resumption) - полностью каузально:
        # на его закрытии известны импульс, глубина и объём отката
        for i5 in sel["pb_i5_conf"].dropna().astype(int):
            if 0 <= i5 < n and c[i5] > o[i5]:
                out[key][i5] = True
    return out


def drop_post_masks(df: pd.DataFrame, drop_mask: np.ndarray) -> dict[str, np.ndarray]:
    """C4/C5/C8/C10: состояния после резкой продажи (все по закрытым свечам)."""
    b = _bar_arrays(df)
    o, h, l, c, date, slot, atr = b["o"], b["h"], b["l"], b["c"], b["date"], b["slot"], b["atr"]
    n = len(df)
    out = {k: np.zeros(n, bool) for k in
           ("C4_fast_recovery", "C5_stabilization_break", "C8_two_green_after_drop",
            "C10_vwap_reclaim_after_drop")}
    rvol = df["rvol_20"].to_numpy(float)
    vwap_reclaim = df["vwap_reclaim"].to_numpy(dtype=bool) if "vwap_reclaim" in df.columns \
        else np.zeros(n, bool)
    for t in np.where(drop_mask)[0]:
        t1, t2 = t + 1, t + 2
        if t1 < n and date[t1] == date[t] and slot[t1] == slot[t] + 5:
            if vwap_reclaim[t1]:
                out["C10_vwap_reclaim_after_drop"][t1] = True
        if t2 < n and date[t2] == date[t] and slot[t2] == slot[t] + 10:
            dp = (c[t - 6] - c[t]) if (t >= 6 and date[t - 6] == date[t]) else np.nan
            # C4: бар t+1 зелёный и восстановил >= 50% падения (по close)
            if np.isfinite(dp) and c[t1] > o[t1] and c[t1] >= l[t] + 0.5 * dp:
                out["C4_fast_recovery"][t1] = True
            # C5: 2 бара стабилизации (диапазон <= 0.5 ATR) и зелёное закрытие выше их max high
            if np.isfinite(atr[t]) and date[t - 1] == date[t]:
                r1 = h[t1] - l[t1]
                r0 = h[t] - l[t]
                if (r1 <= 0.5 * atr[t] and r0 <= 0.5 * atr[t] and c[t2] > o[t2]
                        and slot[t2] == slot[t] + 10 and c[t2] > max(h[t], h[t1])):
                    out["C5_stabilization_break"][t2] = True
            # C8: две зелёные подряд, вторая close > open первой
            if c[t1] > o[t1] and c[t2] > o[t2] and c[t2] > o[t1]:
                out["C8_two_green_after_drop"][t2] = True
    return out


def c6_retest_hold(df: pd.DataFrame, bo_mask: np.ndarray, window: int = 12) -> np.ndarray:
    """C6: после bo_low_20 - повторный тест минимума в пределах 0.3 ATR без пробоя на 0.3 ATR,
    затем зелёное закрытие выше максимума бара ретеста. Сигнальный бар = бар зелёного закрытия."""
    b = _bar_arrays(df)
    o, h, l, c, date, slot, atr = b["o"], b["h"], b["l"], b["c"], b["date"], b["slot"], b["atr"]
    n = len(df)
    out = np.zeros(n, bool)
    for t0 in np.where(bo_mask)[0]:
        a0 = atr[t0]
        if not np.isfinite(a0):
            continue
        t_end = min(t0 + window, n - 1)
        tested_j = None
        for j in range(t0 + 1, t_end + 1):
            if date[j] != date[t0]:
                break
            if l[j] <= l[t0] - 0.3 * a0:  # минимум пробит слишком глубоко - отмена
                break
            if l[j] <= l[t0] + 0.3 * a0:
                tested_j = j  # последний ретест в окне
        if tested_j is None:
            continue
        j = tested_j
        # зелёное закрытие выше high бара ретеста, не выходя за окно
        for g in range(j, min(j + 4, t_end + 1)):
            if date[g] != date[t0]:
                break
            if c[g] > o[g] and c[g] > h[j]:
                out[g] = True
                break
    return out


def c7_vol_reversal_bar(df: pd.DataFrame) -> np.ndarray:
    """C7: после снижения (ret_12 <= -1 ATR) красно->зелёный разворотный бар,
    rvol20 >= 2, close_pos >= 0.6."""
    ret12 = df["ret_12"].to_numpy(float)
    atrp = df["atr14_pct"].to_numpy(float)
    rvol = df["rvol_20"].to_numpy(float)
    close_pos = df["close_pos"].to_numpy(float)
    c_green = df["c_green"].to_numpy(dtype=bool)
    c_red = df["c_red"].to_numpy(dtype=bool)
    prev_red = np.concatenate([[False], c_red[:-1]])
    with np.errstate(all="ignore"):
        z = ret12 / (atrp / 100.0)  # atr14_pct хранится в процентах; приводим к долям
    return np.isfinite(z) & (z <= -1.0) & prev_red & c_green & (rvol >= 2.0) & (close_pos >= 0.6)


def c9_mtf_resume(triples15: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """C9: 15m-импульс вверх + откат 15-50% + 5m бар подтверждения зелёный.

    Сигнальный 5m-бар = последний 5m бар 15m-бара подтверждения конца отката.
    """
    n = len(df)
    out = np.zeros(n, bool)
    if not len(triples15):
        return out
    t = triples15[(triples15["dir"] == 1) & (triples15["pb_depth"] >= 0.15)
                  & (triples15["pb_depth"] < 0.50)]
    for i5 in t["pb_i5_conf"].dropna().astype(int):
        if 0 <= i5 < n:
            o = df["open"].to_numpy(float)
            c = df["close"].to_numpy(float)
            if c[i5] > o[i5]:
                out[i5] = True
    return out


def candidate_signals(df: pd.DataFrame, triples5: pd.DataFrame, triples15: pd.DataFrame,
                      drop_mask: np.ndarray, cfg: dict) -> dict[str, np.ndarray]:
    """Все кандидаты из меню; маски на 5m панели (сигнальные бары)."""
    bo = df["bo_low_20"].to_numpy(dtype=bool)
    out = {}
    out.update(c1_c2_c3_resume(triples5, df))
    out.update(drop_post_masks(df, drop_mask))
    out["C6_retest_hold"] = c6_retest_hold(df, bo)
    out["C7_vol_reversal_bar"] = c7_vol_reversal_bar(df)
    out["C9_mtf_resume"] = c9_mtf_resume(triples15, df)
    # очистка: сигнальный бар должен иметь валидный вход (следующая свеча того же дня)
    ok_next = np.isfinite(df["entry_price"].to_numpy(float))
    not_emb = ~df["embargo"].to_numpy(dtype=bool)
    for k in list(out):
        m = out[k]
        if not isinstance(m, np.ndarray) or m.dtype != bool:
            mm = np.zeros(len(df), bool)
            if isinstance(m, np.ndarray) and len(m):
                mm[m.astype(int)] = True
            out[k] = mm
        out[k] = out[k] & ok_next & not_emb
    return out
