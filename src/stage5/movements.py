# -*- coding: utf-8 -*-
"""Исследование масштаба движений (ТЗ п.5): рынок до стратегии.

- Распределения доходностей/амплитуд/ATR по ТФ 15m/30m/1H;
- МФЕ/МАЕ после закрытия бара; время до максимума; возврат к исходной цене;
- Достижимость порогов 0.3-3.0% вверх/вниз с горизонтов 15/30/60/120/240мин/конец дня:
  сколько движений, как часто за сессию, время достижения, MAE до цели, доли недостижений.
Все расчёты - только по реальным торговым дням, без сквозного переноса через день.
"""
import numpy as np
import pandas as pd

THRESHOLDS_PCT = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]
HORIZONS_MIN = [15, 30, 60, 120, 240, 0]  # 0 = до конца дня


def _day_arrays(df_day):
    return dict(
        ts=df_day["ts"].values.astype("datetime64[m]"),
        o=df_day["o"].values.astype(float),
        h=df_day["h"].values.astype(float),
        l=df_day["l"].values.astype(float),
        c=df_day["c"].values.astype(float),
        v=df_day["v"].values.astype(float),
    )


def threshold_scan_days(days, thresholds=THRESHOLDS_PCT, horizons=HORIZONS_MIN, max_window=75):
    """Скан достижимости порогов. Возвращает DataFrame по (threshold, direction, horizon)."""
    rows = []
    # подготовка стека сдвигов на день
    for di, day in enumerate(days):
        h, l, c, ts = day["h"], day["l"], day["c"], day["ts"]
        n = len(c)
        if n < 10:
            continue
        W = min(max_window, n - 1)
        # стек будущих максимумов/минимумов: fut_high[k, w] = max(h[k+1..k+w])
        stack_h = np.full((n, W), np.nan)
        stack_l = np.full((n, W), np.nan)
        prev_h = np.concatenate([h[1:], [np.nan]])
        prev_l = np.concatenate([l[1:], [np.nan]])
        stack_h[:, 0] = prev_h
        stack_l[:, 0] = prev_l
        for w in range(1, W):
            nh = np.concatenate([h[1 + w:], [np.nan] * (w + 1)])
            nl = np.concatenate([l[1 + w:], [np.nan] * (w + 1)])
            stack_h[:, w] = np.fmax(stack_h[:, w - 1], nh)
            stack_l[:, w] = np.fmin(stack_l[:, w - 1], nl)
        fut_ts = [np.concatenate([ts[1 + w:], [np.datetime64("NaT")] * (w + 1)]) for w in range(max(W, 1))]
        for X in thresholds:
            for direction in ("up", "down"):
                tgt = c * (1 + X / 100.0) if direction == "up" else c * (1 - X / 100.0)
                arr = stack_h if direction == "up" else stack_l
                hit = arr >= tgt[:, None] if direction == "up" else arr <= tgt[:, None]
                hit &= ~np.isnan(arr)
                any_hit = hit.any(axis=1)
                first_w = np.where(any_hit, hit.argmax(axis=1), -1)
                # MAE до первого касания
                cum_l = np.minimum.accumulate(stack_l, axis=1)
                cum_h = np.maximum.accumulate(stack_h, axis=1)
                # по горизонтам
                for H in horizons:
                    W_H = W if H == 0 else min(int(H // 5), W)
                    hitH = hit[:, :W_H]
                    anyH = hitH.any(axis=1)
                    fw = np.where(anyH, hitH.argmax(axis=1), -1)
                    n_hit = int(anyH.sum())
                    rec = {"threshold_pct": X, "direction": direction, "horizon_min": H,
                           "n_bars": int(n), "n_hits": n_hit,
                           "hit_rate": n_hit / n if n else np.nan}
                    if n_hit:
                        idx = np.nonzero(anyH)[0]
                        fwv = fw[idx]
                        # время: ts[k + fw + 1] - ts[k]
                        t_hit = ts[np.clip(idx + fwv + 1, 0, n - 1)]
                        t0 = ts[idx]
                        dt = (t_hit - t0) / np.timedelta64(1, "m")
                        rec["median_time_to_target_min"] = float(np.median(dt))
                        rec["p90_time_to_target_min"] = float(np.percentile(dt, 90))
                        # MAE до цели: маска столбцов до первого касания (per-row)
                        cols = np.arange(cum_l.shape[1])[None, :]
                        m_up_to = cols <= np.maximum(fwv, 1)[:, None]
                        sub_l = cum_l[idx]
                        sub_h = cum_h[idx]
                        mask_l = m_up_to & ~np.isnan(sub_l)
                        mask_h = m_up_to & ~np.isnan(sub_h)
                        min_l = np.where(mask_l, sub_l, np.inf).min(axis=1)
                        max_h = np.where(mask_h, sub_h, -np.inf).max(axis=1)
                        if direction == "up":
                            mae_pre = (c[idx] - min_l) / c[idx]
                        else:
                            mae_pre = (max_h - c[idx]) / c[idx]
                        rec["median_mae_before_hit"] = float(np.nanmedian(mae_pre))
                        # "свежие" старты движения: касание, а до этого W_H свечей без касания
                        fresh = idx[np.concatenate([[True], np.diff(idx) > W_H])]
                        rec["n_fresh_moves"] = int(len(fresh))
                    else:
                        rec["median_time_to_target_min"] = np.nan
                        rec["p90_time_to_target_min"] = np.nan
                        rec["median_mae_before_hit"] = np.nan
                        rec["n_fresh_moves"] = 0
                    rec["n_fail"] = int(n - n_hit)
                    rows.append(rec)
    df = pd.DataFrame(rows)
    if len(df) == 0:
        return df
    g = df.groupby(["threshold_pct", "direction", "horizon_min"]).agg(
        n_hits=("n_hits", "sum"), n_fail=("n_fail", "sum"), n_bars=("n_bars", "sum"),
        n_fresh_moves=("n_fresh_moves", "sum"),
        median_time_to_target_min=("median_time_to_target_min", "median"),
        p90_time_to_target_min=("p90_time_to_target_min", "median"),
        median_mae_before_hit=("median_mae_before_hit", "median"),
    ).reset_index()
    g["hit_rate"] = g["n_hits"] / (g["n_hits"] + g["n_fail"])
    return g


def daily_fresh_counts(days, thresholds=THRESHOLDS_PCT, horizon_end=True):
    """Сколько свежих движений каждого масштаба в среднем за торговую сессию."""
    out = []
    for day in days:
        h, l, c, ts = day["h"], day["l"], day["c"], day["ts"]
        n = len(c)
        if n < 10:
            continue
        W = min(75, n - 1)
        prev_h = np.concatenate([h[1:], [np.nan]])
        prev_l = np.concatenate([l[1:], [np.nan]])
        stack_h = np.full((n, W), np.nan)
        stack_l = np.full((n, W), np.nan)
        stack_h[:, 0] = prev_h
        stack_l[:, 0] = prev_l
        for w in range(1, W):
            nh = np.concatenate([h[1 + w:], [np.nan] * (w + 1)])
            nl = np.concatenate([l[1 + w:], [np.nan] * (w + 1)])
            stack_h[:, w] = np.fmax(stack_h[:, w - 1], nh)
            stack_l[:, w] = np.fmin(stack_l[:, w - 1], nl)
        for X in thresholds:
            for direction in ("up", "down"):
                if direction == "up":
                    hit = (stack_h >= (c * (1 + X / 100.0))[:, None]) & ~np.isnan(stack_h)
                else:
                    hit = (stack_l <= (c * (1 - X / 100.0))[:, None]) & ~np.isnan(stack_l)
                anyH = hit.any(axis=1)
                idx = np.nonzero(anyH)[0]
                if len(idx) == 0:
                    fresh = idx
                else:
                    fresh = idx[np.concatenate([[True], np.diff(idx) > W])]
                out.append({"day": day.get("date"), "threshold_pct": X, "direction": direction,
                            "fresh_moves": int(len(fresh))})
    return pd.DataFrame(out)


def tf_candle_stats(bars, tf):
    """Статистика по барам ТФ: доходности, амплитуда, ATR, серии направления."""
    b = bars[bars["complete"] & bars["full"] & (bars["atr"].notna())].copy()
    b = b.sort_values("win_start").reset_index(drop=True)
    # доходности внутри дня (не через день)
    b["prev_c"] = b.groupby("date")["c"].shift(1)
    b = b[b["prev_c"].notna()]
    ret = (b["c"] - b["prev_c"]) / b["prev_c"]
    amp = (b["h"] - b["l"]) / b["c"]
    dirn = np.sign(b["c"] - b["prev_c"])
    # серии направленных баров (импульсы) внутри дня
    runs = []
    cur = 1
    prev_d = 0
    prev_date = None
    for d, dt in zip(dirn.values, b["date"].values):
        if dt != prev_date:
            cur = 1
            prev_date = dt
            prev_d = d
            continue
        if d != 0 and d == prev_d:
            cur += 1
        elif d != 0:
            if prev_d != 0:
                runs.append({"run_len": cur, "dir": prev_d})
            cur = 1
            prev_d = d
    runs_df = pd.DataFrame(runs)
    stats = {
        "tf": tf,
        "n_bars": int(len(b)),
        "ret_mean": float(ret.mean()), "ret_std": float(ret.std()),
        "ret_p05": float(ret.quantile(0.05)), "ret_p50": float(ret.median()),
        "ret_p95": float(ret.quantile(0.95)),
        "amp_mean": float(amp.mean()), "amp_median": float(amp.median()),
        "atr_mean_pct": float(b["atr"].mean() / b["c"].mean()),
        "share_up_bars": float((dirn > 0).mean()),
        "run_len_median": float(runs_df["run_len"].median()) if len(runs_df) else np.nan,
        "run_len_p90": float(runs_df["run_len"].quantile(0.9)) if len(runs_df) else np.nan,
        "n_runs": int(len(runs_df)),
    }
    return stats, runs_df, b


def mfe_mae_after_bar(bars, df_real, horizons=(15, 30, 60, 120), tf=15):
    """MFE/MAE после закрытия бара ТФ и время до максимума; возврат к исходной цене.

    Реализация через 5m данные: от цены закрытия бара ТФ сканируем 5m свечи
    до горизонта (в пределах того же дня)."""
    from .common import build_segments
    out = {"tf": tf, "horizon_min": [], "mfe_mean": [], "mfe_median": [], "mae_mean": [],
           "mae_median": [], "p_return_to_origin": [], "median_time_to_mfe": []}
    # индексы 5m по ts
    ts5 = df_real["ts"].values.astype("datetime64[m]")
    h5 = df_real["h"].values.astype(float)
    l5 = df_real["l"].values.astype(float)
    c5 = df_real["c"].values.astype(float)
    d5 = df_real["date"].values
    last_idx = {}
    for j, d in enumerate(d5):
        last_idx[d] = j
    bb = bars[bars["complete"] & bars["full"]].reset_index(drop=True)
    close_ts = bb["win_close"].values.astype("datetime64[m]")
    close_px = bb["c"].values.astype(float)
    bar_dates = bb["date"].values
    for H in horizons:
        W = int(H // 5)
        mfe_l, mae_l, t_mfe, ret_orig = [], [], [], []
        for k in range(len(bb)):
            i0 = np.searchsorted(ts5, close_ts[k], side="left")
            dl_idx = last_idx.get(bar_dates[k])
            if dl_idx is None or i0 >= len(ts5):
                continue
            i1 = min(i0 + W, dl_idx + 1)
            if i0 >= i1 or ts5[i0] > close_ts[k] + np.timedelta64(H, "m"):
                continue
            hh = h5[i0:i1]; ll = l5[i0:i1]; cc = c5[i0:i1]
            if len(hh) == 0:
                continue
            ref = close_px[k]
            mfe = (hh.max() - ref) / ref
            mae = (ll.min() - ref) / ref
            mfe_l.append(mfe); mae_l.append(mae)
            j = int(np.argmax(hh))
            t_mfe.append((ts5[i0 + j] - ts5[i0]) / np.timedelta64(1, "m"))
            ret_orig.append(1.0 if (ll <= ref + 1e-9).any() else 0.0)
        out["horizon_min"].append(H)
        out["mfe_mean"].append(float(np.mean(mfe_l)) if mfe_l else np.nan)
        out["mfe_median"].append(float(np.median(mfe_l)) if mfe_l else np.nan)
        out["mae_mean"].append(float(np.mean(mae_l)) if mae_l else np.nan)
        out["mae_median"].append(float(np.median(mae_l)) if mae_l else np.nan)
        out["p_return_to_origin"].append(float(np.mean(ret_orig)) if ret_orig else np.nan)
        out["median_time_to_mfe"].append(float(np.median(t_mfe)) if t_mfe else np.nan)
    return pd.DataFrame(out)


def build_days(df_real):
    days = []
    for d, g in df_real.groupby("date", sort=True):
        days.append({**_day_arrays(g), "date": d})
    return days
