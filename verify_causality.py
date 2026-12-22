# -*- coding: utf-8 -*-
"""Проверка отсутствия заглядывания в будущее (ТЗ раздел 27, п.18).

Для случайных точек решения пересчитываем признаки только на данных до момента
решения включительно и сравниваем с сохранёнными значениями матрицы признаков.
Проверка покрывает каждое семейство признаков, включая MTF-контекст.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.stage3 import indicators as ind  # noqa: E402
from src.stage3.features import _asof_map, _compute_htf  # noqa: E402


def recompute_subset(panel: pd.DataFrame, h15: pd.DataFrame, h30: pd.DataFrame,
                     up_to: int) -> dict:
    """Пересчёт признаков на префиксе данных [0..up_to]."""
    df = panel.iloc[: up_to + 1].reset_index(drop=True)
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    atr14 = ind.atr(h, l, c, 14)
    out = {}
    out["atr14_pct"] = float((atr14 / c * 100.0).iloc[-1])
    out["p_above_sma_20"] = float((c > ind.sma(c, 20)).iloc[-1])
    out["dist_atr_ema_20"] = float(((c - ind.ema(c, 20)) / atr14).iloc[-1])
    out["dist_atr_ema_50"] = float(((c - ind.ema(c, 50)) / atr14).iloc[-1])
    out["dist_atr_hma_14"] = float(((c - ind.hma(c, 14)) / atr14).iloc[-1])
    out["dist_atr_wma_10"] = float(((c - ind.wma(c, 10)) / atr14).iloc[-1])
    out["rsi_14"] = float(ind.rsi(c, 14).iloc[-1])
    out["rsi_7"] = float(ind.rsi(c, 7).iloc[-1])
    out["rvol_20"] = float((v / ind.rolling_mean_prev(v, 20)).iloc[-1])
    out["rvol_50"] = float((v / ind.rolling_mean_prev(v, 50)).iloc[-1])
    out["vwap_dist_atr"] = float((((c - ind.vwap_intraday(df)) / atr14)).iloc[-1])
    _, _, _, bb_w = ind.bollinger(c, 20, 2.0)
    bb_up = ind.sma(c, 20) + 2 * c.rolling(20).std(ddof=0)
    bb_lo = ind.sma(c, 20) - 2 * c.rolling(20).std(ddof=0)
    out["bb_posb"] = float(((c - bb_lo) / (bb_up - bb_lo)).iloc[-1])
    dc_h = ind.rolling_max_prev(h, 20)
    dc_l = ind.rolling_min_prev(l, 20)
    out["donch_pos_20"] = float(((c - dc_l) / (dc_h - dc_l)).iloc[-1])
    a14 = ind.adx(h, l, c, 14)
    out["adx_14"] = float(a14["adx"].iloc[-1])
    m = ind.macd(c, 12, 26, 9)
    out["macd_hist_atr"] = float((m["hist"] / atr14).iloc[-1])
    d, line = ind.supertrend(h, l, c, 14, 2.0)
    out["st_dist_14_2_0"] = float(((c - line) / atr14).iloc[-1])
    psar_dir, psar = ind.parabolic_sar(h, l, c, 0.02, 0.2)
    out["psar_state_up"] = float((psar_dir == 1).iloc[-1])
    ar = ind.aroon(h, l, 25)
    out["aroon_up"] = float(ar["aroon_up"].iloc[-1])
    out["mfi_14"] = float(ind.mfi(h, l, c, v, 14).iloc[-1])
    out["cci_20"] = float(ind.cci(h, l, c, 20).iloc[-1])
    k_line, _ = ind.stochastic(h, l, c, 14, 3, 3)
    out["stoch_k"] = float(k_line.iloc[-1])
    out["wpr_14"] = float(ind.williams_r(h, l, c, 14).iloc[-1])
    out["roc_10"] = float(ind.roc(c, 10).iloc[-1])
    out["rv12"] = float(ind.realized_vol(c, 12).iloc[-1])
    obv_s = ind.obv(c, v)
    out["obv_slope_up"] = float(((obv_s.diff(3) > 0) & (obv_s.diff(1) > 0)).iloc[-1])
    out["ret_6"] = float((c / c.shift(6) - 1.0).iloc[-1])
    out["body_atr"] = float(((c - o).abs() / atr14).iloc[-1])
    out["close_pos"] = float((((c - l) / (h - l).replace(0, np.nan))).iloc[-1])
    # сезонный объём (тот же алгоритм, что в features.py)
    slot = df["slot_min"].to_numpy()
    date = df["date"].to_numpy()
    piv = pd.DataFrame({"slot": slot, "date": date, "v": v.to_numpy()}) \
        .pivot_table(index="date", columns="slot", values="v", aggfunc="mean")
    prev_mean = piv.rolling(20, min_periods=5).mean().shift(1)
    udays = {d_: i for i, d_ in enumerate(piv.index)}
    slot_pos = {s: i for i, s in enumerate(piv.columns)}
    dp = udays.get(date[-1], -1)
    sp = slot_pos.get(slot[-1], -1)
    out["srvol_20"] = float(v.iloc[-1] / prev_mean.iloc[dp, sp]) if dp >= 0 and sp >= 0 \
        and np.isfinite(prev_mean.iloc[dp, sp]) else np.nan
    # MTF-контекст: только закрытые бары старших ТФ
    for tf, dhtf in (("15", _compute_htf(h15, "15m")), ("30", _compute_htf(h30, "30m"))):
        idx = _asof_map(df, dhtf.reset_index(), f"{tf}m")
        i_last = int(idx.iloc[-1])
        out[f"mtf{tf}_rsi"] = float(dhtf["rsi14"].iloc[i_last]) if i_last >= 0 else np.nan
        out[f"mtf{tf}_dist_atr"] = float((c.iloc[-1] - dhtf["ema20"].iloc[i_last])
                                         / dhtf["atr14"].iloc[i_last]) if i_last >= 0 else np.nan
    return out


def main() -> None:
    panel = pd.read_parquet("data/stage3/panel_5m.parquet").reset_index(drop=True)
    h15 = pd.read_parquet("data/stage3/panel_15m.parquet").reset_index(drop=True)
    h30 = pd.read_parquet("data/stage3/panel_30m.parquet").reset_index(drop=True)
    feats = pd.read_parquet("data/stage3/features.parquet")

    rng = np.random.default_rng(42)
    n = len(panel)
    # точки решения в разных частях истории, но после прогрева индикаторов
    test_idx = sorted(rng.choice(np.arange(300, n - 30), size=14, replace=False))

    worst = 0.0
    fails = []
    checked = 0
    for i in test_idx:
        rec = recompute_subset(panel, h15.iloc[: (h15["date"] <= panel["date"].iloc[i]).sum()].reset_index(drop=True),
                               h30.iloc[: (h30["date"] <= panel["date"].iloc[i]).sum()].reset_index(drop=True), i)
        for name, val in rec.items():
            if name not in feats.columns:
                continue
            stored = feats[name].iloc[i]
            checked += 1
            if pd.isna(stored) and np.isfinite(val):
                fails.append((i, name, "stored NaN vs recomputed finite", val))
                continue
            if pd.isna(stored) and not np.isfinite(val):
                continue
            denom = max(abs(stored), abs(val), 1e-12)
            rel = abs(stored - val) / denom
            worst = max(worst, rel)
            if rel > 1e-6:
                fails.append((i, name, f"rel_err={rel:.2e}", float(stored), float(val)))
    print(f"проверено значений: {checked}, максимальная относительная ошибка: {worst:.3e}")
    if fails:
        print("РАСХОЖДЕНИЯ:")
        for f_ in fails[:20]:
            print("   ", f_)
        sys.exit(1)
    print("CAUSALITY OK: значения на префиксе истории совпадают с сохранёнными — "
          "признаки не используют будущие данные")


if __name__ == "__main__":
    main()
