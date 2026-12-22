# -*- coding: utf-8 -*-
"""Качество входа как такового (ТЗ п.11): движение цены после сигналов
E0..E5 независимо от способа сопровождения.

Начальная цена — исполнимая цена следующего открытия после закрытия
сигнального бара: open_5m * (1 + проскальзывание покупки). Горизонты —
1/2/4/8/16 закрытых 15m баров; горизонт, переходящий через конец торгового
дня, ИСКЛЮЧАЕТСЯ (количество исключений фиксируется; перенос через ночь
не маркируется, потому что не допускается). MFE/MAE — исключительно
диагностические показатели, в торговых решениях не используются.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _hhmm_to_min(s: str) -> int:
    hh, mm = s.split(":")
    return int(hh) * 60 + int(mm)


def entry_quality(sig15: pd.DataFrame, exec5: pd.DataFrame, sig_masks: dict,
                  warmup: int, cfg: dict) -> pd.DataFrame:
    slip_b, slip_s = cfg["slippage_buy"], cfg["slippage_sell"]
    comm_b, comm_s = cfg["commission_buy"], cfg["commission_sell"]
    cancel_min = _hhmm_to_min(cfg["entry_cancel_after_msk"])
    # необходимый рост цены для покрытия полного круга издержек
    be_ratio = (1.0 + comm_b) / ((1.0 - comm_s) * (1.0 - slip_s))
    roundtrip_costs_pct = (be_ratio - 1.0) * 100.0

    s_close = sig15["close"].values.astype(float)
    s_high = sig15["high"].values.astype(float)
    s_low = sig15["low"].values.astype(float)
    s_day = sig15["dt"].values.astype("datetime64[D]").astype(int)
    ct_dt = sig15["bar_close_time"].values
    s_ct_tod = ((ct_dt - ct_dt.astype("datetime64[D]")).astype("timedelta64[m]").astype(int))

    e_dt = exec5["dt"].values
    e_open = exec5["open"].values.astype(float)
    e_day = e_dt.astype("datetime64[D]").astype(int)

    # базовая цена входа: первое 5m открытие >= закрытия сигнального бара,
    # в тот же торговый день (иначе вход отменяется правилом сессии)
    entry_base = np.full(len(sig15), np.nan)
    j = 0
    n = len(e_dt)
    for i in range(len(sig15)):
        while j < n and e_dt[j] < ct_dt[i]:
            j += 1
        if j < n and e_day[j] == s_day[i]:
            entry_base[i] = e_open[j]

    rows = []
    for cfg_name, mask in sig_masks.items():
        idx = np.where(mask)[0]
        idx = idx[idx >= warmup]
        n_signals = int(len(idx))
        valid = idx[np.isfinite(entry_base[idx])]
        n_no_open = n_signals - len(valid)
        cancelled = int((s_ct_tod[valid] >= cancel_min).sum())
        valid = valid[s_ct_tod[valid] < cancel_min]
        base = entry_base[valid]
        entry_eff = base * (1.0 + slip_b)
        denom = entry_eff * (1.0 + comm_b)
        sig_day = s_day[valid]
        m = len(valid)

        for h in cfg["horizons_bars"]:
            tgt = valid + h
            in_range = tgt < len(sig15)
            same_day = np.zeros(m, dtype=bool)
            same_day[in_range] = s_day[tgt[in_range]] == sig_day[in_range]
            ok = in_range & same_day
            n_excl = int(m - ok.sum())
            if m == 0 or ok.sum() == 0:
                rows.append({"entry_config": cfg_name, "horizon_bars": h,
                             "horizon_minutes": h * cfg["signal_tf_min"],
                             "n_signals": n_signals,
                             "n_evaluated": int(ok.sum()),
                             "n_excluded_dayend": n_excl,
                             "n_excluded_no_next_open": int(n_no_open + cancelled),
                             "roundtrip_costs_pct": roundtrip_costs_pct})
                continue
            v = valid[ok]
            ed = entry_eff[ok]
            dnm = denom[ok]
            fwd_close = s_close[v + h]
            gross = (fwd_close / ed - 1.0) * 100.0
            net = (fwd_close * (1.0 - slip_s) * (1.0 - comm_s) / dnm - 1.0) * 100.0

            mfe = np.full(ok.sum(), -np.inf)
            mae = np.full(ok.sum(), np.inf)
            pullback = np.full(ok.sum(), np.inf)
            best_hi = np.full(ok.sum(), -np.inf)
            to_max = np.zeros(ok.sum(), dtype=int)
            t_cover = np.full(ok.sum(), np.nan)
            next_day = s_day[v + 1] == sig_day[ok] if m else np.array([])
            first_against_vals = (s_close[v + 1] < ed) & next_day
            for k in range(1, h + 1):
                kk = v + k
                k_ok = (kk < len(sig15)) & (s_day[kk] == sig_day[ok])
                hi = np.where(k_ok, s_high[np.minimum(kk, len(sig15) - 1)], -np.inf)
                lo = np.where(k_ok, s_low[np.minimum(kk, len(sig15) - 1)], np.inf)
                cl = np.where(k_ok, s_close[np.minimum(kk, len(sig15) - 1)], np.nan)
                mfe = np.maximum(mfe, hi)
                mae = np.minimum(mae, lo)
                if k <= 2:
                    pullback = np.minimum(pullback, lo)
                upd = hi > best_hi
                to_max[upd] = k
                best_hi = np.maximum(best_hi, hi)
                nk = (cl * (1.0 - slip_s) * (1.0 - comm_s) / dnm - 1.0) * 100.0
                need = np.isnan(t_cover) & (nk >= 0.0)
                t_cover[need] = k
            mfe_pct = np.where(np.isfinite(mfe), mfe / ed - 1.0, np.nan) * 100.0
            mae_pct = np.where(np.isfinite(mae), mae / ed - 1.0, np.nan) * 100.0
            pullback_pct = np.where(np.isfinite(pullback), pullback / ed - 1.0,
                                    np.nan) * 100.0
            rows.append({
                "entry_config": cfg_name, "horizon_bars": h,
                "horizon_minutes": h * cfg["signal_tf_min"],
                "n_signals": n_signals, "n_evaluated": int(ok.sum()),
                "n_excluded_dayend": n_excl,
                "n_excluded_no_next_open": int(n_no_open + cancelled),
                "mean_gross_pct": float(np.nanmean(gross)),
                "median_gross_pct": float(np.nanmedian(gross)),
                "win_rate_gross_pct": float((gross > 0).mean() * 100.0),
                "mean_net_after_costs_pct": float(np.nanmean(net)),
                "median_net_after_costs_pct": float(np.nanmedian(net)),
                "win_rate_net_pct": float((net > 0).mean() * 100.0),
                "mean_mfe_pct": float(np.nanmean(mfe_pct)),
                "mean_mae_pct": float(np.nanmean(mae_pct)),
                "first_move_against_pct": float(first_against_vals.mean() * 100.0),
                "median_candles_to_max": float(np.median(to_max)),
                "median_initial_pullback_pct": float(np.nanmedian(pullback_pct)),
                "median_bars_to_cover_costs": float(np.nanmedian(t_cover))
                if np.isfinite(t_cover).any() else np.nan,
                "share_never_cover_costs_pct": float(np.isnan(t_cover).mean() * 100.0),
                "roundtrip_costs_pct": roundtrip_costs_pct,
            })
    return pd.DataFrame(rows)
