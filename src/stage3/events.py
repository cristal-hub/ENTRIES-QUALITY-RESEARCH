# -*- coding: utf-8 -*-
"""Каталог восходящих движений (ТЗ раздел 5).

Определения типов движений зафиксированы в config_stage3.json ДО расчёта результатов
(events.movement_types_fixed_before_results). Эпизоды неперекрывающиеся.
Единицы согласованы: retrace_frac_net — доля итогового движения, отданная откатом;
end_giveback_frac — доля движения, отданная к концу эпизода.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _episode_metrics(close: np.ndarray, high: np.ndarray, low: np.ndarray, vol: np.ndarray,
                     base_i: int, s: int, e: int, vol_mean_prev: float | None) -> dict:
    """Метрики эпизода: бары [s..e], база — close[base_i] (свеча перед началом)."""
    seg_c = close[s: e + 1]
    seg_h = high[s: e + 1]
    seg_l = low[s: e + 1]
    seg_v = vol[s: e + 1]
    base = close[base_i]
    ret = seg_c[-1] / base - 1.0
    max_rise = float(np.max(seg_h)) / base - 1.0
    run_max = np.maximum.accumulate(seg_c)
    giveback = run_max - seg_c  # абс. откат от текущего максимума закрытий
    net_price = seg_c[-1] - base
    retrace_frac_net = float(np.max(giveback) / net_price) if net_price > 0 else np.nan
    end_giveback_frac = float(giveback[-1] / net_price) if net_price > 0 else np.nan
    diffs = np.abs(np.diff(np.concatenate([[base], seg_c])))
    gross_path = float(np.sum(diffs))
    directness = abs(net_price) / gross_path if gross_path > 0 else np.nan
    kb = e - s + 1
    half = max(1, kb // 2)
    ret_first = seg_c[half - 1] / base - 1.0
    ret_second = seg_c[-1] / seg_c[half - 1] - 1.0
    vol_mean = float(vol_mean_prev) if vol_mean_prev and np.isfinite(vol_mean_prev) else np.nan
    vol_rel = float(np.sum(seg_v)) / (vol_mean * kb) if np.isfinite(vol_mean) and vol_mean > 0 else np.nan
    return {
        "ret_pct": ret,
        "max_rise_pct": max_rise,
        "retrace_frac_net": retrace_frac_net,
        "end_giveback_frac": end_giveback_frac,
        "directness": directness,
        "speed_pct_per_bar": ret / kb,
        "accel": ret_second - ret_first,
        "volume_sum": float(np.sum(seg_v)),
        "volume_rel": vol_rel,
        "bars": kb,
    }


def _classify(m: dict, stats: dict, prev_red_n: int, first_bar_bo: bool, cfg_types: dict) -> str:
    """Классификация типа движения по правилам, зафиксированным в конфиге (до результатов)."""
    net = m["ret_pct"]
    direct = m["directness"] if np.isfinite(m["directness"]) else 0.0
    retr = m["retrace_frac_net"]
    speed = m["speed_pct_per_bar"]
    p75 = stats.get("speed_p75", np.nan)
    med = stats.get("speed_median", np.nan)
    flags = {
        "sharp_breakout": bool(first_bar_bo) and np.isfinite(p75) and speed >= p75,
        "gradual_reversal": prev_red_n >= 4 and direct >= 0.6,
        "spike_and_fall": np.isfinite(m.get("end_giveback_frac", np.nan))
        and m["end_giveback_frac"] >= 0.5,
        "impulse": np.isfinite(p75) and speed >= p75 and direct >= 0.6,
        "pullback_rise": np.isfinite(retr) and retr > 0.35,
        "smooth": np.isfinite(retr) and np.isfinite(med) and direct >= 0.7 and retr <= 0.3 and speed < med,
    }
    for name in cfg_types["order"]:
        if flags.get(name):
            return name
    return cfg_types.get("fallback", "other")


def green_series(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Серии зелёных свечей (Close > Open) на заданном ТФ, неперекрывающиеся, длиной >= 2."""
    o = df["open"].to_numpy(float)
    c = df["close"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    v = df["volume"].to_numpy(float)
    green = c > o
    rows = []
    vol_mean20 = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    i = 0
    n = len(df)
    dt = df["dt"].to_numpy()
    while i < n:
        if not green[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and green[j + 1]:
            j += 1
        run = j - i + 1
        if run >= 2:
            base_i = i - 1 if i > 0 else i
            m = _episode_metrics(c, h, l, v, base_i, i, j, vol_mean20[i - 1] if i > 0 else None)
            rows.append({
                "kind": "green_series", "subkind": f"{tf}_len{min(run, 5)}",
                "tf": tf, "horizon_min": "", "threshold": "",
                "start_dt": dt[i], "end_dt": dt[j], "start_idx": i, "end_idx": j,
                "green_n": int(run), "red_n": 0, **m,
                "movement_type": "green_series",
            })
        i = j + 1
    return pd.DataFrame(rows)


def growth_episodes(df: pd.DataFrame, horizon_min: int, threshold: float, thr_kind: str,
                    atr_pct: np.ndarray | None, types_cfg: dict,
                    donch20_break: np.ndarray | None, collect_rows: bool) -> tuple[pd.DataFrame, list]:
    """Восходящие движения: ret за horizon >= threshold (или mult * ATR). Неперекрывающиеся."""
    o = df["open"].to_numpy(float)
    c = df["close"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    v = df["volume"].to_numpy(float)
    dt = df["dt"].to_numpy()
    n = len(df)
    kb = horizon_min // 5
    ret_fwd = np.full(n, np.nan)
    ret_fwd[:-kb] = c[kb:] / c[:-kb] - 1.0
    if thr_kind == "atr":
        thr = threshold * (atr_pct / 100.0)
    else:
        thr = np.full(n, threshold)
    ok = np.isfinite(ret_fwd) & np.isfinite(thr)
    cand = np.where(ok & (ret_fwd >= thr))[0]
    vol_mean20 = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    sel = []
    i = 0
    while i < len(cand):
        start = cand[i]
        end = start + kb
        sel.append(start)
        while i < len(cand) and cand[i] <= end:
            i += 1
    metrics_list = [_episode_metrics(c, h, l, v, s, s + 1, s + kb,
                                     vol_mean20[s] if s > 0 else None) for s in sel]
    rows = []
    if sel:
        sp_arr = np.array([m["speed_pct_per_bar"] for m in metrics_list])
        stats = {"speed_median": float(np.nanmedian(sp_arr)),
                 "speed_p75": float(np.nanpercentile(sp_arr, 75))}
    else:
        stats = {"speed_median": np.nan, "speed_p75": np.nan}
    for s, m in zip(sel, metrics_list):
        e = s + kb
        if collect_rows:
            prev_red_n = int(np.sum(c[s - 6: s] < o[s - 6: s])) if s >= 6 else 0
            first_bo = bool(donch20_break[s + 1]) if donch20_break is not None and s + 1 < n else False
            mtype = _classify(m, stats, prev_red_n, first_bo, types_cfg)
            rows.append({
                "kind": "growth", "subkind": f"{thr_kind}_{threshold:g}_h{horizon_min}",
                "tf": "5m", "horizon_min": horizon_min,
                "threshold": f"{threshold:g}{'' if thr_kind == 'pct' else 'ATR'}",
                "start_dt": dt[s + 1], "end_dt": dt[e], "start_idx": s + 1, "end_idx": e,
                "green_n": int(np.sum(c[s + 1: e + 1] > o[s + 1: e + 1])),
                "red_n": int(np.sum(c[s + 1: e + 1] < o[s + 1: e + 1])),
                **m, "movement_type": mtype,
            })
    summary = {
        "kind": "growth", "tf": "5m", "horizon_min": horizon_min, "thr_kind": thr_kind,
        "threshold": threshold, "n_events": len(sel),
        "median_ret_pct": float(np.median([m["ret_pct"] for m in metrics_list])) if sel else np.nan,
        "mean_ret_pct": float(np.mean([m["ret_pct"] for m in metrics_list])) if sel else np.nan,
        "mean_bars": kb,
        "mean_directness": float(np.mean([m["directness"] for m in metrics_list])) if sel else np.nan,
        "mean_retrace_frac": float(np.nanmean([m["retrace_frac_net"] for m in metrics_list])) if sel else np.nan,
        "mean_volume_rel": float(np.nanmean([m["volume_rel"] for m in metrics_list])) if sel else np.nan,
    }
    return pd.DataFrame([summary]), rows


def run(cfg: dict) -> dict:
    panel = pd.read_parquet("data/stage3/panel_5m.parquet").reset_index(drop=True)
    h15 = pd.read_parquet("data/stage3/panel_15m.parquet").reset_index(drop=True)
    h30 = pd.read_parquet("data/stage3/panel_30m.parquet").reset_index(drop=True)

    ev = cfg["events"]
    green_frames = [green_series(frame, tf) for tf, frame in (("5m", panel), ("15m", h15), ("30m", h30))]
    green_df = pd.concat([x for x in green_frames if len(x)], ignore_index=True)

    # дополнительные типы серий на 5m (ТЗ 5.1) — булевы события на уровне бара
    o = panel["open"].to_numpy(float)
    c = panel["close"].to_numpy(float)
    v = panel["volume"].to_numpy(float)
    green = c > o
    vol_mean20 = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    rv_proxy = np.nan_to_num(v / np.where(vol_mean20 > 0, vol_mean20, np.nan), nan=0.0)
    ret5 = np.full(len(c), np.nan)
    ret5[5:] = c[5:] / c[:-5] - 1.0
    extras = {
        "series_close_above_prev": (c > np.concatenate([[np.nan], c[:-1]])).astype(np.int8),
        "series_ge2_of_3": np.concatenate([np.zeros(2), np.convolve(green.astype(int), np.ones(3, int), mode="valid") >= 2]).astype(np.int8),
        "series_ge3_of_4": np.concatenate([np.zeros(3), np.convolve(green.astype(int), np.ones(4, int), mode="valid") >= 3]).astype(np.int8),
        "series_net_positive_5": (ret5 > 0).astype(np.int8),
        "series_volume_elevated_3": np.concatenate([np.zeros(2), np.convolve(rv_proxy, np.ones(3), mode="valid") / 3.0 >= 1.2]).astype(np.int8),
    }
    extras_df = pd.DataFrame(extras)
    extras_df.to_parquet("data/stage3/series_events.parquet")

    atr14 = pd.read_parquet("data/stage3/features.parquet", columns=["atr_14"])["atr_14"].to_numpy(float)
    atr_pct = atr14 / c * 100.0
    hh = panel["high"].to_numpy(float)
    dc_h = pd.Series(hh).rolling(20).max().shift(1).to_numpy()
    donch_break = np.zeros(len(c), dtype=bool)
    okd = np.isfinite(dc_h)
    donch_break[okd] = hh[okd] > dc_h[okd]

    summaries, catalog_rows = [], []
    full_pct = set(ev["catalog_full_sets"]["growth_pct"])
    full_atr = set(ev["catalog_full_sets"]["growth_atr"])
    types_cfg = ev["movement_types_fixed_before_results"]
    for H in cfg["horizons_min"]:
        for thr in ev["growth_thresholds_pct"]:
            collect = thr in full_pct
            s_, rows_ = growth_episodes(panel, H, thr, "pct", None, types_cfg, donch_break, collect)
            summaries.append(s_)
            if collect:
                catalog_rows.append(rows_)
        for mult in ev["growth_atr_mults"]:
            collect = mult in full_atr
            s_, rows_ = growth_episodes(panel, H, mult, "atr", atr_pct, types_cfg, donch_break, collect)
            summaries.append(s_)
            if collect:
                catalog_rows.append(rows_)

    grid = pd.concat(summaries, ignore_index=True)
    catalog_parts = [green_df] + [pd.DataFrame(r) for r in catalog_rows if len(r)]
    catalog = pd.concat(catalog_parts, ignore_index=True)
    catalog = catalog.sort_values(["kind", "subkind", "start_dt"]).reset_index(drop=True)
    catalog.insert(0, "event_id", [f"E{i:06d}" for i in range(len(catalog))])

    catalog.to_csv("data/stage3/events_catalog.csv", index=False)
    grid.to_csv("data/stage3/events_grid_summary.csv", index=False)
    print(f"[events] зелёных серий: {len(green_df)}, движений в каталоге: {len(catalog) - len(green_df)}, "
          f"комбинаций порог x горизонт: {len(grid)}")
    return {"n_green_series": len(green_df), "n_growth_catalog": len(catalog) - len(green_df),
            "n_grid": len(grid)}
