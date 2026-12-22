# -*- coding: utf-8 -*-
"""Агрегация 5m -> 15m/30m/1H по сегментам сессии + причинная доступность.

Правила (ТЗ п.4):
- Open/H igh/Low/Close/Volume агрегируются стандартно;
- интервалы привязаны к фактическому расписанию (якорь = первая свеча сегмента);
- свечи разных дней/через паузы не объединяются;
- незавершённые старшие свечи помечаются отдельно (complete=False);
- будущие данные не используются; бар доступен для решения только после
  фактического закрытия его окна (window_close <= t).
"""
import numpy as np
import pandas as pd


def aggregate_segments(df_real, seg_df, tf_min):
    """Строит бары tf_min из 5m свечей по сегментам.

    Возвращает DataFrame:
      seg_id, date, win_start, win_close, n, n_expected, full, complete,
      o, h, l, c, v, first_ts, last_ts, gappy
    win_close = ожидаемый момент закрытия окна (decision time).
    complete = окно полностью уложилось в наблюдаемое время сегмента.
    full     = количество составных свечей == tf_min/5 (без пропусков внутри).
    """
    step = tf_min
    n_exp = tf_min // 5
    rows = []
    arr = {
        "ts": df_real["ts"].values,
        "o": df_real["o"].values,
        "h": df_real["h"].values,
        "l": df_real["l"].values,
        "c": df_real["c"].values,
        "v": df_real["v"].values,
    }
    for _, s in seg_df.iterrows():
        i0, i1 = s["i0"], s["i1"]
        if i1 - i0 + 1 <= 0:
            continue
        anchor = pd.Timestamp(arr["ts"][i0])
        seg_end = pd.Timestamp(arr["ts"][i1])
        k = 0
        while True:
            w_start = anchor + pd.Timedelta(minutes=step * k)
            w_close = anchor + pd.Timedelta(minutes=step * (k + 1))
            if w_start > seg_end:
                break
            # свечи окна: ts in [w_start, w_close)
            lo = np.searchsorted(arr["ts"][i0:i1 + 1], w_start.value, side="left")
            hi = np.searchsorted(arr["ts"][i0:i1 + 1], w_close.value, side="left")
            lo += i0; hi += i0
            if hi > lo:
                o = arr["o"][lo]
                h = float(np.max(arr["h"][lo:hi]))
                l = float(np.min(arr["l"][lo:hi]))
                c = arr["c"][hi - 1]
                v = float(np.sum(arr["v"][lo:hi]))
                first_ts = pd.Timestamp(arr["ts"][lo])
                last_ts = pd.Timestamp(arr["ts"][hi - 1])
                n = hi - lo
                # окно уложилось: его закрытие не позже (конец сегмента + 5 минут)
                complete = w_close <= seg_end + pd.Timedelta(minutes=5)
                rows.append({
                    "seg_id": int(s["seg_id"]),
                    "date": s["date"],
                    "win_start": w_start,
                    "win_close": w_close,
                    "n": int(n),
                    "n_expected": n_exp,
                    "full": bool(n == n_exp),
                    "complete": bool(complete),
                    "gappy": bool(n < n_exp),
                    "o": float(o), "h": h, "l": float(l), "c": float(c), "v": v,
                    "first_ts": first_ts, "last_ts": last_ts,
                })
            k += 1
    bars = pd.DataFrame(rows)
    if len(bars):
        bars = bars.sort_values(["win_start"]).reset_index(drop=True)
    return bars


def atr(bars, period=14):
    """ATR по старшим барам (Wilder-подобное среднее за period баров, только прошлые)."""
    h, l, c = bars["h"].values, bars["l"].values, bars["c"].values
    prev_c = np.concatenate([[np.nan], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    tr[0] = h[0] - l[0]
    out = pd.Series(tr, index=bars.index).rolling(period, min_periods=period).mean()
    return out


def rvol(bars, period=20):
    """Относительный объём: v / средний объём предыдущих period баров (без текущего)."""
    v = bars["v"].astype(float)
    prev_mean = v.shift(1).rolling(period, min_periods=period).mean()
    return v / prev_mean


def available_at(bars_df, t):
    """Маска баров, доступных в момент t (окно закрылось не позже t)."""
    return bars_df["win_close"].values <= np.datetime64(pd.Timestamp(t))


def prev_value_at(bars_df, t, col):
    """Последнее ЗНАЧЕНИЕ col бара, закрывшегося строго раньше момента t.

    Возвращает NaN, если такого бара нет. Только закрытые бары - без заглядывания.
    """
    mask = bars_df["win_close"].values < np.datetime64(pd.Timestamp(t))
    if not mask.any():
        return np.nan
    idx = np.nonzero(mask)[0][-1]
    val = bars_df.iloc[idx][col]
    return float(val)


def build_all_timeframes(df_real, seg_df, tfs=(15, 30, 60)):
    out = {}
    for tf in tfs:
        b = aggregate_segments(df_real, seg_df, tf)
        b["atr"] = atr(b, 14).values
        b["rvol"] = rvol(b, 20).values
        b["sma20"] = b["c"].rolling(20, min_periods=20).mean().values
        out[tf] = b
    return out
