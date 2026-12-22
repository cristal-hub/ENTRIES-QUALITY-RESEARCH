# -*- coding: utf-8 -*-
"""Структурные гипотезы H1-H8 (ТЗ п.6) с каузальными признаками и корректными исходами.

Общие принципы:
- Каждый признак использует только ЗАКРЫТЫЕ бары сигнального ТФ на момент решения.
- Решение = момент закрытия сигнального бара (win_close); вход = open следующей 5m свечи.
- Будущая доходность - только целевая переменная, не признак.
- Контрольная группа: бары того же ТФ без события, сопоставленные по времени суток,
  режиму и волатильности, исключая окрестности событий.
"""
import numpy as np
import pandas as pd

from .regimes import add_regimes, hour_bucket
from .statsx import matched_control_pool

HORIZONS_STD = (15, 30, 60, 120)


class Market5m:
    """Кеш 5m массивов для быстрых исходов."""

    def __init__(self, df_real):
        self.ts = df_real["ts"].values.astype("datetime64[m]")
        self.o = df_real["o"].values.astype(float)
        self.h = df_real["h"].values.astype(float)
        self.l = df_real["l"].values.astype(float)
        self.c = df_real["c"].values.astype(float)
        self.day_of = df_real["date"].values
        self.last_idx = {}
        for j, d in enumerate(self.day_of):
            self.last_idx[d] = j

    def entry_idx(self, decision_ts):
        i = np.searchsorted(self.ts, np.datetime64(pd.Timestamp(decision_ts), "m"), side="left")
        return int(i) if i < len(self.ts) else None

    def outcomes(self, decision_ts, horizons=HORIZONS_STD, success_up=0.008, success_dn=-0.004,
                 success_window=120):
        """Стандартные исходы от входа (open следующей 5m свечи)."""
        i0 = self.entry_idx(decision_ts)
        if i0 is None:
            return None
        # не выходим за пределы дня входа
        d = self.day_of[i0]
        i_day_end = self.last_idx[d]
        entry_ref = float(self.o[i0])
        out = {"decision_time": pd.Timestamp(decision_ts), "entry_ref": entry_ref}
        for H in horizons:
            W = int(H // 5)
            i1 = min(i0 + W, i_day_end + 1)
            # цена закрытия горизонта: последняя доступная свеча окна
            j = i1 - 1
            out[f"ret_{H}"] = (self.c[j] - entry_ref) / entry_ref if j >= i0 else np.nan
            hh = self.h[i0:i1].max() if i1 > i0 else np.nan
            ll = self.l[i0:i1].min() if i1 > i0 else np.nan
            out[f"mfe_{H}"] = (hh - entry_ref) / entry_ref if i1 > i0 else np.nan
            out[f"mae_{H}"] = (ll - entry_ref) / entry_ref if i1 > i0 else np.nan
        # success: +0.8% раньше -0.4% в окне 120 минут
        W = int(success_window // 5)
        i1 = min(i0 + W, i_day_end + 1)
        succ = 0
        timeout = True
        for j in range(i0, i1):
            if self.h[j] >= entry_ref * (1 + success_up):
                succ = 1
                timeout = False
                break
            if self.l[j] <= entry_ref * (1 + success_dn):
                succ = 0
                timeout = False
                break
        out["success_08_04"] = succ
        out["success_timeout"] = timeout
        return out


# ---------------- детекторы гипотез ----------------

def _arrays(b):
    return {k: b[k].values for k in ["o", "h", "l", "c", "v", "atr", "rvol", "win_close", "date"]}


def tr_series(b):
    h, l, c = b["h"].values, b["l"].values, b["c"].values
    pc = np.concatenate([[np.nan], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    tr[0] = h[0] - l[0]
    return pd.Series(tr, index=b.index)


def h1_impulse_pullback(b, tf, imp_atr=1.5, depth_lo=0.25, depth_hi=0.65, rvol_max=1.0):
    """H1: импульс -> неглубокий откат -> продолжение. Признаки каузальны."""
    o, h, l, c, atr, rvol = b["o"].values, b["h"].values, b["l"].values, b["c"].values, b["atr"].values, b["rvol"].values
    wc, dates = b["win_close"].values, b["date"].values
    events = []
    for i in range(4, len(b)):
        a = atr[i - 1]
        if np.isnan(a) or a <= 0 or np.isnan(rvol[i]):
            continue
        for direction, imp, base_c in (("up", c[i - 1] - c[i - 4], c[i - 4]),
                                       ("down", c[i - 4] - c[i - 1], c[i - 4])):
            if imp < imp_atr * a:
                continue
            if direction == "up":
                extreme = np.max(h[i - 3:i])
                ok_pull = c[i] < extreme and c[i] > base_c + 0.1 * (extreme - base_c)
            else:
                extreme = np.min(l[i - 3:i])
                ok_pull = c[i] > extreme and c[i] < base_c - 0.1 * (base_c - extreme)
            rng = abs(extreme - base_c)
            if not ok_pull or rng <= 0:
                continue
            depth = (extreme - c[i]) / rng if direction == "up" else (c[i] - extreme) / rng
            if not (depth_lo <= depth <= depth_hi):
                continue
            if rvol[i] >= rvol_max:
                continue  # откат должен быть сухим (сниженный объём)
            events.append({
                "family": "H1_impulse_pullback", "tf": tf, "direction": direction,
                "decision_time": pd.Timestamp(wc[i]), "day": dates[i],
                "impulse_atr": float(imp / a),
                "pullback_depth": float(depth),
                "pullback_rvol": float(rvol[i]),
                "atr_pct": float(a / c[i]),
                "initial_stop": float(np.min(l[i - 3:i + 1]) - 0.2 * a),
            })
    return pd.DataFrame(events)


def h2_range_breakout(b, tf, R=10, width_atr_max=2.0):
    """H2: накопление -> пробой диапазона. Границы только по закрытым барам.
    Ширина диапазона нормируется на ATR(20) ДО сжатия (иначе сжатие само себе мешает)."""
    o, h, l, c = b["o"].values, b["h"].values, b["l"].values, b["c"].values
    atr = b["atr"].values
    v = b["v"].values
    wc, dates = b["win_close"].values, b["date"].values
    tr = tr_series(b).values
    atr5 = pd.Series(tr, index=b.index).rolling(5, min_periods=5).mean().values
    atr20 = pd.Series(tr, index=b.index).rolling(20, min_periods=20).mean().values
    vol5 = b["v"].rolling(5, min_periods=5).mean().values
    vol20 = b["v"].rolling(20, min_periods=20).mean().values
    events = []
    for i in range(R + 1, len(b)):
        a20 = atr20[i - 1]
        if np.isnan(a20) or a20 <= 0 or np.isnan(atr[i - 1]):
            continue
        rng_hi = np.max(h[i - R:i])
        rng_lo = np.min(l[i - R:i])
        width = rng_hi - rng_lo
        if width <= 0:
            continue
        compression = atr5[i - 1] < atr20[i - 1]
        quiet_vol = vol5[i - 1] < vol20[i - 1]
        for direction in ("up", "down"):
            if direction == "up":
                brk = c[i] > rng_hi + 0.1 * a20 and c[i] > o[i]
                dist = (c[i] - rng_hi) / a20
            else:
                brk = c[i] < rng_lo - 0.1 * a20 and c[i] < o[i]
                dist = (rng_lo - c[i]) / a20
            if not brk:
                continue
            if not (compression or quiet_vol):
                continue
            if width > width_atr_max * a20:
                continue
            rvol_i = b["rvol"].values[i]
            if np.isnan(rvol_i):
                continue
            events.append({
                "family": "H2_range_breakout", "tf": tf, "direction": direction,
                "decision_time": pd.Timestamp(wc[i]), "day": dates[i],
                "range_width_atr": float(width / a20),
                "range_len_bars": R,
                "compression_ratio": float(atr5[i - 1] / atr20[i - 1]),
                "quiet_volume": bool(quiet_vol),
                "breakout_rvol": float(rvol_i),
                "breakout_dist_atr": float(dist),
                "range_top": float(rng_hi), "range_bottom": float(rng_lo),
                "atr_pct": float(a20 / c[i]),
                "initial_stop": float((rng_hi + rng_lo) / 2),
            })
    return pd.DataFrame(events)


def h3_retest(b, tf, h2_ev, retest_window=6, tol_atr=0.15, giveup_atr=0.3):
    """H3: пробой -> ретест -> продолжение. Группы: вход после пробоя / после ретеста / неудачный ретест."""
    h, l, c = b["h"].values, b["l"].values, b["l"].values
    l = b["l"].values
    c = b["c"].values
    atr = b["atr"].values
    wc, dates = b["win_close"].values, b["date"].values
    pos_by_ts = {pd.Timestamp(t): i for i, t in enumerate(wc)}
    events = []
    for _, ev in h2_ev.iterrows():
        i = pos_by_ts.get(ev["decision_time"])
        if i is None:
            continue
        top = ev["range_top"] if ev["direction"] == "up" else ev["range_bottom"]
        outcome = None
        for j in range(i + 1, min(i + 1 + retest_window, len(b))):
            a = atr[j - 1]
            if np.isnan(a):
                continue
            if ev["direction"] == "up":
                touch = l[j] <= top + tol_atr * a
                ok = touch and c[j] > top
            else:
                touch = h[j] >= top - tol_atr * a
                ok = touch and c[j] < top
            if ok:
                outcome = ("retest", j)
                break
            if ev["direction"] == "up" and c[j] < top - giveup_atr * a:
                outcome = ("failed", j)
                break
            if ev["direction"] == "down" and c[j] > top + giveup_atr * a:
                outcome = ("failed", j)
                break
        if outcome is None:
            continue
        kind, j = outcome
        a_j = atr[j - 1] if not np.isnan(atr[j - 1]) else np.nan
        # стоп: структурный уровень ретеста / границы диапазона
        if ev["direction"] == "up":
            stop = float(l[j] - 0.1 * a_j) if kind == "retest" else float(h[j] + 0.1 * a_j)
        else:
            stop = float(h[j] + 0.1 * a_j) if kind == "retest" else float(ev["range_bottom"] - 0.2 * a_j)
        events.append({
            "family": f"H3_retest_{kind}", "tf": tf, "direction": ev["direction"],
            "decision_time": pd.Timestamp(wc[j]), "day": dates[j],
            "retest_bars": j - i,
            "retest_depth_atr": float(abs(top - (l[j] if ev["direction"] == "up" else h[j])) / atr[j - 1]) if not np.isnan(atr[j - 1]) else np.nan,
            "breakout_rvol": ev["breakout_rvol"],
            "atr_pct": float(atr[j - 1] / c[j]) if not np.isnan(atr[j - 1]) else np.nan,
            "initial_stop": stop,
        })
    return pd.DataFrame(events)


def h4_false_breakout(b, tf, N=20, K=3):
    """H4: ложный пробой локального минимума/максимума -> возврат за уровень.

    Приор из Stage 3.1 (5m): uplift вероятности есть, торгового преимущества нет.
    """
    h, l, c = b["h"].values, b["l"].values, b["c"].values
    atr = b["atr"].values
    wc, dates = b["win_close"].values, b["date"].values
    events = []
    breakdowns_no_reclaim = []
    i = N
    while i < len(b):
        prior_low = np.min(l[i - N:i])
        prior_high = np.max(h[i - N:i])
        if l[i] < prior_low and not np.isnan(atr[i - 1]):
            reclaimed = None
            for j in range(i + 1, min(i + 1 + K, len(b))):
                if c[j] > prior_low:
                    reclaimed = j
                    break
            if reclaimed is not None:
                j = reclaimed
                depth_below = (prior_low - np.min(l[i:j + 1])) / atr[i - 1]
                events.append({
                    "family": "H4_false_breakout", "tf": tf, "direction": "up",
                    "decision_time": pd.Timestamp(wc[j]), "day": dates[j],
                    "depth_below_atr": float(depth_below),
                    "bars_below": int(j - i),
                    "prior_decline_atr": float((np.max(h[max(0, i - 12):i + 1]) - prior_low) / atr[i - 1]),
                    "reclaim_rvol": float(b["rvol"].values[j]) if not np.isnan(b["rvol"].values[j]) else np.nan,
                    "atr_pct": float(atr[i - 1] / c[j]),
                    "initial_stop": float(np.min(l[i:j + 1]) - 0.1 * atr[i - 1]),
                })
                i = j + 1
                continue
            else:
                breakdowns_no_reclaim.append({
                    "family": "H4_breakdown_no_reclaim", "tf": tf, "direction": "down",
                    "decision_time": pd.Timestamp(wc[i]), "day": dates[i],
                    "atr_pct": float(atr[i - 1] / c[i]),
                })
        if h[i] > prior_high and not np.isnan(atr[i - 1]):
            reclaimed = None
            for j in range(i + 1, min(i + 1 + K, len(b))):
                if c[j] < prior_high:
                    reclaimed = j
                    break
            if reclaimed is not None:
                j = reclaimed
                depth_above = (np.max(h[i:j + 1]) - prior_high) / atr[i - 1]
                events.append({
                    "family": "H4_false_breakout", "tf": tf, "direction": "down",
                    "decision_time": pd.Timestamp(wc[j]), "day": dates[j],
                    "depth_below_atr": float(depth_above),
                    "bars_below": int(j - i),
                    "prior_decline_atr": np.nan,
                    "reclaim_rvol": float(b["rvol"].values[j]) if not np.isnan(b["rvol"].values[j]) else np.nan,
                    "atr_pct": float(atr[i - 1] / c[j]),
                    "initial_stop": float(np.max(h[i:j + 1]) + 0.1 * atr[i - 1]),
                })
                i = j + 1
                continue
        i += 1
    return pd.DataFrame(events), pd.DataFrame(breakdowns_no_reclaim)


def h5_capitulation(b, tf, drop_atr=2.5, stab_bars=3):
    """H5: резкое падение -> стабилизация -> разворот. Сигнал после факта стабилизации.
    Дедуп: после события пропускаем окно, чтобы не плодить перекрывающиеся события."""
    h, l, c = b["h"].values, b["l"].values, b["c"].values
    atr = b["atr"].values
    rv = b["rvol"].values
    wc, dates = b["win_close"].values, b["date"].values
    events = []
    i = 12
    while i < len(b):
        a = atr[i - 1]
        if np.isnan(a) or a <= 0:
            i += 1
            continue
        d1 = i - stab_bars
        if d1 < 6:
            i += 1
            continue
        drop_low = np.min(l[d1 - 4:d1 + 1])
        high_before = np.max(h[max(0, d1 - 8):d1 - 3])
        drop_size = (high_before - drop_low) / a
        if drop_size < drop_atr:
            i += 1
            continue
        stab_low = np.min(l[d1 + 1:i + 1])
        if stab_low < drop_low - 0.1 * a:
            i += 1
            continue
        if c[i] <= drop_low:
            i += 1
            continue
        progress = (c[i] - drop_low) / max(high_before - drop_low, 1e-9)
        if progress > 0.5:
            i += 1
            continue  # покупаем только ДО завершения восстановления
        drop_rvol = np.nanmean(rv[d1 - 4:d1 + 1])
        events.append({
            "family": "H5_capitulation", "tf": tf, "direction": "up",
            "decision_time": pd.Timestamp(wc[i]), "day": dates[i],
            "drop_atr": float(drop_size),
            "stabilization_bars": stab_bars,
            "drop_rvol": float(drop_rvol) if not np.isnan(drop_rvol) else np.nan,
            "recovery_progress": float(progress),
            "atr_pct": float(a / c[i]),
            "initial_stop": float(drop_low - 0.2 * a),
        })
        i += stab_bars + 2  # дедуп перекрывающихся стабилизаций
    return pd.DataFrame(events)


def h8_vol_expansion(b, tf, range_atr=1.8, rvol_min=1.5):
    """H8: повышенная волатильность -> направленное движение."""
    h, l, c = b["h"].values, b["l"].values, b["c"].values
    atr = b["atr"].values
    rv = b["rvol"].values
    wc, dates = b["win_close"].values, b["date"].values
    events = []
    nodir = []
    for i in range(1, len(b)):
        a = atr[i - 1]
        if np.isnan(a) or a <= 0 or np.isnan(rv[i]):
            continue
        rng = h[i] - l[i]
        if rng <= 0:
            continue
        if rng >= range_atr * a and rv[i] >= rvol_min:
            pos_in_bar = (c[i] - l[i]) / rng
            if pos_in_bar >= 0.7:
                direction = "up"
            elif pos_in_bar <= 0.3:
                direction = "down"
            else:
                nodir.append({"decision_time": pd.Timestamp(wc[i]), "day": dates[i],
                              "pos_in_bar": float(pos_in_bar)})
                continue
            events.append({
                "family": "H8_vol_expansion", "tf": tf, "direction": direction,
                "decision_time": pd.Timestamp(wc[i]), "day": dates[i],
                "range_atr": float(rng / a),
                "rvol": float(rv[i]),
                "pos_in_bar": float(pos_in_bar),
                "atr_pct": float(a / c[i]),
                "initial_stop": float(l[i] + 0.5 * rng) if direction == "up" else float(h[i] - 0.5 * rng),
            })
    return pd.DataFrame(events), pd.DataFrame(nodir)


def h6_morning(df_real, mk, min_range=0.008, quiet_range=0.004, morning_min=30):
    """H6: утренний импульс -> продолжение днём. Первые 30 минут от открытия дня."""
    events = []
    quiet = []
    morning_vol_hist = {}
    days = sorted(df_real["date"].unique())
    # медианный объём первых 30 мин за предыдущие 20 дней (каузально)
    day_vol30 = {}
    day_stats = {}
    for d in days:
        g = df_real[df_real["date"] == d]
        ts0 = g["ts"].min()
        w = g[g["ts"] < ts0 + pd.Timedelta(minutes=morning_min)]
        if len(w) < 3:
            continue
        day_vol30[d] = float(w["v"].sum())
        mh, ml = float(w["h"].max()), float(w["l"].min())
        mo = float(w["o"].iloc[0])
        mc = float(w["c"].iloc[-1])
        rng = mh - ml
        day_stats[d] = dict(ts0=ts0, mh=mh, ml=ml, mo=mo, mc=mc, rng=rng,
                            rng_pct=rng / mo if mo > 0 else np.nan,
                            vwap_num=float((w["c"] * w["v"]).sum()), vwap_den=float(w["v"].sum()),
                            decision=ts0 + pd.Timedelta(minutes=morning_min))
    hist = []
    for d in days:
        st = day_stats.get(d)
        if st is None:
            continue
        mv_med = float(np.median(hist[-20:])) if len(hist) >= 5 else np.nan
        hist.append(day_vol30[d])
        pos_in_rng = (st["mc"] - st["ml"]) / st["rng"] if st["rng"] > 0 else 0.5
        vwap = st["vwap_num"] / st["vwap_den"] if st["vwap_den"] > 0 else np.nan
        base = {"day": d, "morning_range_pct": st["rng_pct"], "vwap": vwap,
                "morning_vol_rel": (day_vol30[d] / mv_med) if mv_med and not np.isnan(mv_med) and mv_med > 0 else np.nan,
                "pos_in_range": pos_in_rng}
        if st["rng_pct"] is None or np.isnan(st["rng_pct"]):
            continue
        if st["rng_pct"] >= min_range and pos_in_rng >= 0.75:
            events.append({**base, "family": "H6_morning_impulse", "tf": 5, "direction": "up",
                           "decision_time": st["decision"],
                           "initial_stop": st["ml"] - 0.1 * (st["mh"] - st["ml"])})
        elif st["rng_pct"] >= min_range and pos_in_rng <= 0.25:
            events.append({**base, "family": "H6_morning_impulse", "tf": 5, "direction": "down",
                           "decision_time": st["decision"],
                           "initial_stop": st["mh"] + 0.1 * (st["mh"] - st["ml"])})
        else:
            # остальные дни - контрольная группа для утренних импульсов
            quiet.append({**base, "family": "H6_other_day", "tf": 5, "direction": "none",
                          "decision_time": st["decision"]})
    return pd.DataFrame(events), pd.DataFrame(quiet)


def h7_hour_trend_filter(events, b60):
    """Группировка 15m событий по направлению часового тренда (только закрытые 1H бары)."""
    if len(events) == 0:
        return events.assign(h1h_trend="unknown")
    b = b60.sort_values("win_close").reset_index(drop=True)
    wc60 = b["win_close"].values
    c60 = b["c"].values
    atr60 = b["atr"].values
    trends = []
    for _, ev in events.iterrows():
        t = np.datetime64(pd.Timestamp(ev["decision_time"]), "m")
        k = np.searchsorted(wc60, t, side="right") - 1  # последний 1H бар, закрывшийся ДО решения
        if k < 6 or np.isnan(atr60[k]) or atr60[k] <= 0:
            trends.append("unknown")
            continue
        slope = (c60[k] - c60[k - 6]) / atr60[k]
        trends.append("up" if slope >= 0.5 else ("down" if slope <= -0.5 else "neutral"))
    ev = events.copy()
    ev["h1h_trend"] = trends
    return ev
