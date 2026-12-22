# -*- coding: utf-8 -*-
"""Матрица признаков Stage 3 (ТЗ разделы 6, 7, 8) без заглядывания в будущее.

Все признаки вычисляются на закрытии свечи t и используют данные до t включительно.
Метки исходов (labels.build_labels) используются только как целевые переменные.
MTF-признаки берутся только из полностью закрытых свечей старшего таймфрейма.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stage3 import indicators as ind


def bars_since(cond: pd.Series) -> pd.Series:
    idx = np.arange(len(cond))
    c = cond.to_numpy(dtype=bool)
    last = pd.Series(np.where(c, idx, np.nan), index=cond.index).ffill()
    return pd.Series(idx, index=cond.index) - last


def bool_series(cond) -> pd.Series:
    s = pd.Series(cond).fillna(False).astype(bool)
    return s


class FB:
    def __init__(self):
        self.catalog = []

    def ev(self, name, cond, group, desc, F):
        F[name] = bool_series(cond).astype("int8")
        self.catalog.append({"name": name, "group": group, "kind": "event", "description": desc})

    def num(self, name, series, group, desc, F):
        F[name] = pd.Series(series).astype("float32").values
        self.catalog.append({"name": name, "group": group, "kind": "numeric", "description": desc})


def _compute_htf(htf: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Индикаторный набор на старшем ТФ (все признаки — только по закрытым барам этого ТФ)."""
    d = htf.copy()
    o, h, l, c, v = d["open"], d["high"], d["low"], d["close"], d["volume"]
    d["ema20"] = ind.ema(c, 20)
    d["ema20_slope"] = d["ema20"].diff(1)
    d["rsi14"] = ind.rsi(c, 14)
    a = ind.adx(h, l, c, 14)
    d["adx"] = a["adx"]; d["pdi"] = a["pdi"]; d["ndi"] = a["ndi"]
    _, _, _, width = ind.bollinger(c, 20, 2.0)
    d["bb_width"] = width
    d["bb_w_q20"] = ind.rolling_quantile_prev(width, 100, 0.2)
    d["dc_hi"] = ind.rolling_max_prev(h, 20)
    d["dc_lo"] = ind.rolling_min_prev(l, 20)
    d["atr14"] = ind.atr(h, l, c, 14)
    d["ret4"] = c / c.shift(4) - 1.0
    d["green"] = (c > o).astype(np.int8)
    d["close_min"] = d["close_time_min"]
    return d


def _asof_map(df5: pd.DataFrame, htf: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Для каждой 5m-свечи — индекс последней ЗАКРЫТОЙ свечи старшего ТФ того же дня."""
    dec_min = df5["slot_min"].to_numpy(np.int64) + 5
    day5 = df5["date"].to_numpy()
    out_idx = np.full(len(df5), -1)
    htf_by_day = {}
    for day, grp in htf.groupby("date", sort=True):
        htf_by_day[day] = (grp["close_min"].to_numpy(np.int64), grp.index.to_numpy())
    # df5 отсортирован по (date, slot_min); обходим дни по границам
    order = np.argsort(pd.factorize(day5, sort=True)[0], kind="stable")
    dec_sorted = dec_min[order]
    day_sorted = day5[order]
    uniq, first_pos = np.unique(day_sorted, return_index=True)
    for k, day in enumerate(uniq):
        s = first_pos[k]
        e = first_pos[k + 1] if k + 1 < len(uniq) else len(day_sorted)
        if day not in htf_by_day:
            continue
        closes, idxs = htf_by_day[day]
        pos = np.searchsorted(closes, dec_sorted[s:e], side="right") - 1
        sel = pos >= 0
        out_idx[order[s:e][sel]] = idxs[pos[sel]]
    return pd.Series(out_idx, index=df5.index)


def run(cfg: dict) -> dict:
    panel = pd.read_parquet("data/stage3/panel_5m.parquet")
    h15 = pd.read_parquet("data/stage3/panel_15m.parquet")
    h30 = pd.read_parquet("data/stage3/panel_30m.parquet")
    df = panel.reset_index(drop=True)
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    fb = FB()
    F = pd.DataFrame(index=df.index)
    FS = cfg["features"]

    # ---------- вспомогательные ----------
    atr14 = ind.atr(h, l, c, 14)
    atr7 = ind.atr(h, l, c, 7)
    atr21 = ind.atr(h, l, c, 21)
    F["atr_14"] = atr14.astype("float32").values
    F["atr_7"] = atr7.astype("float32").values
    atr_pct = atr14 / c * 100.0

    # ---------- 7.1 скользящие средние ----------
    ma = {}
    for t in FS["ma_types"]:
        for p in FS["ma_periods"]:
            ma[(t, p)] = ind.ma_by_type(c, t, p)
    for (t, p), m in ma.items():
        tag = f"{t}_{p}"
        dist = (c - m) / atr14
        fb.ev(f"p_above_{tag}", c > m, "ma_state", f"цена выше {t.upper()}({p})", F)
        fb.ev(f"reclaim_{tag}", (c > m) & (c.shift(1) <= m.shift(1)), "ma_cross",
              f"возврат цены выше {t.upper()}({p})", F)
        fb.ev(f"lose_{tag}", (c < m) & (c.shift(1) >= m.shift(1)), "ma_cross",
              f"потеря уровня {t.upper()}({p})", F)
        slope = m.diff(1)
        fb.ev(f"slope_up_{tag}", slope > 0, "ma_slope", f"наклон {t.upper()}({p}) вверх", F)
        fb.ev(f"slope_dn_{tag}", slope < 0, "ma_slope", f"наклон {t.upper()}({p}) вниз", F)
        fb.ev(f"turn_up_{tag}", (slope > 0) & (slope.shift(1) <= 0), "ma_slope",
              f"изменение наклона {t.upper()}({p}) вверх", F)
        fb.ev(f"turn_dn_{tag}", (slope < 0) & (slope.shift(1) >= 0), "ma_slope",
              f"изменение наклона {t.upper()}({p}) вниз", F)
        ad = dist.abs()
        fb.ev(f"converge_{tag}", (ad < ad.shift(3)) & (ad.shift(3) > ad.shift(6)), "ma_dist",
              f"сближение цены и {t.upper()}({p})", F)
        fb.ev(f"diverge_{tag}", (ad > ad.shift(3)) & (ad.shift(3) > ad.shift(6)), "ma_dist",
              f"расхождение цены и {t.upper()}({p})", F)
        fb.ev(f"rebound_{tag}", (l <= m) & (c > m) & (c.shift(1) > m), "ma_price",
              f"откат к {t.upper()}({p}) и закрытие выше", F)
        if t == "ema" and p in (14, 20, 50):
            fb.num(f"dist_atr_{tag}", dist, "ma_dist", f"расстояние цены до EMA({p}) в ATR", F)
    for f_, s_ in FS["cross_pairs"]:
        for t in FS["ma_types"]:
            fast, slow = ma[(t, f_)], ma[(t, s_)]
            fb.ev(f"cross_up_{t}_{f_}_{s_}", (fast > slow) & (fast.shift(1) <= slow.shift(1)),
                  "ma_cross", f"{t.upper()}({f_}) пересекает {t.upper()}({s_}) снизу вверх", F)
            fb.ev(f"cross_dn_{t}_{f_}_{s_}", (fast < slow) & (fast.shift(1) >= slow.shift(1)),
                  "ma_cross", f"{t.upper()}({f_}) пересекает {t.upper()}({s_}) сверху вниз", F)

    # ---------- 7.2 осцилляторы ----------
    osc = FS["oscillators"]
    rsi7 = ind.rsi(c, osc["rsi"][0])
    rsi14 = ind.rsi(c, osc["rsi"][1])
    for tag, r in (("7", rsi7), ("14", rsi14)):
        fb.ev(f"rsi{tag}_cross_up_30", (r > 30) & (r.shift(1) <= 30), "rsi", f"RSI{tag} выходит из перепроданности (30)", F)
        fb.ev(f"rsi{tag}_cross_up_50", (r > 50) & (r.shift(1) <= 50), "rsi", f"RSI{tag} пересекает 50 вверх", F)
        fb.ev(f"rsi{tag}_rising", (r.diff(1) > 0) & (r.diff(3) > 0), "rsi", f"RSI{tag} растёт", F)
        fb.ev(f"rsi{tag}_falling", (r.diff(1) < 0) & (r.diff(3) < 0), "rsi", f"RSI{tag} падает", F)
        fb.ev(f"rsi{tag}_rev_up", (r.diff(1) > 0) & (r.diff(1).shift(1) < 0), "rsi", f"разворот RSI{tag} вверх", F)
        fb.ev(f"rsi{tag}_accel_up", r.diff(3) >= 5, "rsi", f"ускорение RSI{tag} (>= 5 пунктов за 3 свечи)", F)
        min5 = r.rolling(5).min()
        fb.ev(f"rsi{tag}_recovery", (min5 < 35) & (r.diff(1) > 0), "rsi",
              f"восстановление RSI{tag} после падения (мин 5 свечей < 35)", F)
        # дивергенция без будущих свечей: цена делает минимум ниже, RSI выше (по трейлинг-минимумам)
        p_ll = l.rolling(10).min()
        r_ll = r.rolling(10).min()
        bull_div = (l <= l.rolling(10).min().shift(1)) & (r_ll > r_ll.shift(10))
        fb.ev(f"rsi{tag}_bull_div", bull_div, "rsi", f"бычья дивергенция RSI{tag} (трейлинг, без будущих свечей)", F)
    fb.num("rsi_14", rsi14, "rsi", "RSI14", F)
    fb.num("rsi_7", rsi7, "rsi", "RSI7", F)

    k_line, d_line = ind.stochastic(h, l, c, osc["stoch"]["k"], osc["stoch"]["d"], osc["stoch"]["smooth"])
    fb.ev("stoch_k_cross_d_up", (k_line > d_line) & (k_line.shift(1) <= d_line.shift(1)), "stoch",
          "Stoch %K пересекает %D снизу вверх", F)
    fb.ev("stoch_k_lt20_rising", (k_line < 20) & (k_line.diff(1) > 0), "stoch",
          "Stoch %K < 20 и растёт (выход из перепроданности)", F)
    fb.ev("stoch_k_cross_up_20", (k_line > 20) & (k_line.shift(1) <= 20), "stoch", "Stoch %K пересекает 20 вверх", F)
    fb.num("stoch_k", k_line, "stoch", "Stoch %K", F)

    cci20 = ind.cci(h, l, c, osc["cci_period"])
    fb.ev("cci_cross_up_m100", (cci20 > -100) & (cci20.shift(1) <= -100), "cci", "CCI выходит из зоны -100", F)
    fb.ev("cci_cross_up_0", (cci20 > 0) & (cci20.shift(1) <= 0), "cci", "CCI пересекает 0 вверх", F)
    fb.num("cci_20", cci20, "cci", "CCI20", F)

    wpr = ind.williams_r(h, l, c, osc["williams_period"])
    fb.ev("wpr_cross_up_m80", (wpr > -80) & (wpr.shift(1) <= -80), "williams", "Williams %R выходит из перепроданности", F)
    fb.num("wpr_14", wpr, "williams", "Williams %R", F)

    roc10 = ind.roc(c, osc["roc_period"])
    fb.ev("roc_cross_up_0", (roc10 > 0) & (roc10.shift(1) <= 0), "roc", "ROC пересекает 0 вверх", F)
    fb.num("roc_10", roc10, "roc", "ROC10", F)

    mom10 = ind.momentum(c, osc["momentum_period"])
    fb.ev("mom_cross_up_100", (mom10 > 100) & (mom10.shift(1) <= 100), "momentum", "Momentum пересекает 100 вверх", F)
    fb.num("mom_10", mom10, "momentum", "Momentum10", F)

    mfi14 = ind.mfi(h, l, c, v, osc["mfi_period"])
    fb.ev("mfi_cross_up_20", (mfi14 > 20) & (mfi14.shift(1) <= 20), "mfi", "MFI выходит из перепроданности", F)
    fb.ev("mfi_lt20_rising", (mfi14 < 20) & (mfi14.diff(1) > 0), "mfi", "MFI < 20 и растёт", F)
    fb.num("mfi_14", mfi14, "mfi", "MFI14", F)

    # ---------- 7.3 трендовые ----------
    tr_ = FS["trend"]
    m_ = ind.macd(c, *tr_["macd"])
    fb.ev("macd_hist_cross_up_0", (m_["hist"] > 0) & (m_["hist"].shift(1) <= 0), "macd",
          "MACD-гистограмма пересекает 0 вверх", F)
    fb.ev("macd_cross_up_signal", (m_["macd"] > m_["signal"]) & (m_["macd"].shift(1) <= m_["signal"].shift(1)),
          "macd", "MACD пересекает сигнальную вверх", F)
    fb.ev("macd_hist_turn_up", (m_["hist"].diff(1) > 0) & (m_["hist"].diff(1).shift(1) <= 0), "macd",
          "гистограмма MACD меняет направление вверх", F)
    fb.ev("macd_hist_gt_0", m_["hist"] > 0, "macd", "гистограмма MACD > 0", F)
    fb.num("macd_hist_atr", m_["hist"] / atr14, "macd", "гистограмма MACD в ATR", F)

    a14 = ind.adx(h, l, c, tr_["adx_periods"][0])
    fb.ev("adx14_gt_20", a14["adx"] > 20, "adx", "ADX14 > 20 (есть тренд)", F)
    fb.ev("adx14_rising", (a14["adx"].diff(1) > 0) & (a14["adx"].diff(3) > 0), "adx", "ADX14 растёт", F)
    fb.ev("di_cross_up_14", (a14["pdi"] > a14["ndi"]) & (a14["pdi"].shift(1) <= a14["ndi"].shift(1)),
          "adx", "+DI пересекает -DI снизу вверх", F)
    fb.ev("pdi_gt_ndi_14", a14["pdi"] > a14["ndi"], "adx", "+DI выше -DI", F)
    fb.num("adx_14", a14["adx"], "adx", "ADX14", F)

    for ap, mult in tr_["supertrend"]:
        d, line = ind.supertrend(h, l, c, ap, mult)
        tag = f"{ap}_{str(mult).replace('.', '_')}"
        fb.ev(f"st_flip_up_{tag}", (d == 1) & (d.shift(1) == -1), "supertrend",
              f"Supertrend({ap},{mult}) разворот вверх", F)
        fb.ev(f"st_state_up_{tag}", d == 1, "supertrend", f"Supertrend({ap},{mult}) в бычьем состоянии", F)
        if (ap, mult) == (14, 2.0):
            fb.num(f"st_dist_{tag}", (c - line) / atr14, "supertrend", "расстояние до линии Supertrend в ATR", F)

    psar_dir, psar = ind.parabolic_sar(h, l, c, *tr_["psar"])
    fb.ev("psar_flip_up", (psar_dir == 1) & (psar_dir.shift(1) == -1), "psar", "Parabolic SAR разворот вверх", F)
    fb.ev("psar_state_up", psar_dir == 1, "psar", "SAR под ценой (бычье состояние)", F)

    ar = ind.aroon(h, l, tr_["aroon_period"])
    fb.ev("aroon_cross_up", (ar["aroon_up"] > ar["aroon_dn"]) & (ar["aroon_up"].shift(1) <= ar["aroon_dn"].shift(1)),
          "aroon", "Aroon Up пересекает Aroon Down вверх", F)
    fb.ev("aroon_up_gt_70", ar["aroon_up"] > 70, "aroon", "Aroon Up > 70", F)

    for n in tr_["donchian_periods"]:
        dc_h, dc_l = ind.donchian(h, l, n)
        mid = (dc_h + dc_l) / 2.0
        fb.ev(f"bo_high_{n}", c > dc_h, "donchian", f"пробой верхней границы Donchian({n})", F)
        fb.ev(f"bo_low_{n}", c < dc_l, "donchian", f"пробой нижней границы Donchian({n})", F)
        fb.ev(f"dc_mid_reclaim_{n}", (c > mid) & (c.shift(1) <= mid.shift(1)), "donchian",
              f"возврат выше середины Donchian({n})", F)
        if n == 20:
            fb.num("donch_pos_20", (c - dc_l) / (dc_h - dc_l).replace(0, np.nan), "donchian",
                   "положение в канале Donchian(20) 0..1", F)

    # ---------- 7.4 волатильность ----------
    vol_ = FS["volatility"]
    for p, a_ in (("7", atr7), ("14", atr14), ("21", atr21)):
        ratio = a_ / ind.rolling_mean_prev(a_, 100)
        fb.ev(f"atr{p}_expanding", (a_ > a_.shift(3)) & (ratio > 1.1), "volatility", f"ATR{p} расширяется", F)
        fb.ev(f"atr{p}_contracting", (a_ < a_.shift(3)) & (ratio < 0.9), "volatility", f"ATR{p} сжимается", F)
        fb.ev(f"atr{p}_ratio_hi", ratio >= 1.3, "volatility", f"ATR{p} >= 130% среднего", F)
        fb.ev(f"atr{p}_ratio_lo", ratio <= 0.8, "volatility", f"ATR{p} <= 80% среднего", F)
        if p == "14":
            fb.num("atr_ratio_14", ratio, "volatility", "ATR14 к среднему за 100", F)
    q20 = ind.rolling_quantile_prev(atr_pct, vol_["vol_percentile_window"], 0.2)
    q80 = ind.rolling_quantile_prev(atr_pct, vol_["vol_percentile_window"], 0.8)
    fb.ev("atr_pct_lo", atr_pct <= q20, "volatility", "ATR% в нижних 20% за 200 свечей", F)
    fb.ev("atr_pct_hi", atr_pct >= q80, "volatility", "ATR% в верхних 20% за 200 свечей", F)
    fb.num("atr14_pct", atr_pct, "volatility", "ATR14 в % цены", F)

    bb_mid, bb_up, bb_lo, bb_width = ind.bollinger(c, vol_["bollinger"][0], vol_["bollinger"][1])
    squeeze = bb_width <= ind.rolling_quantile_prev(bb_width, 100, 0.2)
    squeeze_recent = squeeze.rolling(10).max().fillna(0).astype(bool)
    fb.ev("bb_squeeze", squeeze, "bollinger", "сжатие полос BB20 (ширина <= 20-перцентиля за 100)", F)
    fb.ev("bb_squeeze_break_up", squeeze_recent.shift(1) & (c > bb_up), "bollinger",
          "пробой верхней полосы BB20 после сжатия", F)
    fb.ev("bb_close_above_upper", c > bb_up, "bollinger", "закрытие выше верхней полосы BB20", F)
    fb.ev("bb_lower_reclaim", (c > bb_lo) & (c.shift(1) <= bb_lo.shift(1)), "bollinger",
          "возврат цены выше нижней полосы BB20", F)
    fb.ev("bb_width_lo", bb_width <= 0.8 * ind.rolling_mean_prev(bb_width, 100), "bollinger",
          "ширина BB20 ниже 80% средней", F)
    fb.ev("bb_width_expand", bb_width > bb_width.shift(3) * 1.2, "bollinger", "расширение ширины BB20", F)
    posb = (c - bb_lo) / (bb_up - bb_lo).replace(0, np.nan)
    fb.num("bb_posb", posb, "bollinger", "положение цены в BB20 (0..1)", F)

    rng = h - l
    rng_mean_prev = ind.rolling_mean_prev(rng, 20)
    fb.ev("range_expansion", rng > 1.5 * rng_mean_prev, "volatility", "расширение диапазона свечи (>= 1.5 среднего)", F)
    fb.ev("range_contraction", rng < 0.6 * rng_mean_prev, "volatility", "сжатие диапазона свечи (<= 0.6 среднего)", F)

    rv12 = ind.realized_vol(c, vol_["realized_vol_bars"][0])
    rv48 = ind.realized_vol(c, vol_["realized_vol_bars"][1])
    fb.ev("rv_cross_up", (rv12 > rv48) & (rv12.shift(1) <= rv48.shift(1)), "volatility",
          "краткосрочная волатильность пересекает долгосрочную вверх", F)
    fb.num("rv12", rv12, "volatility", "реализованная волатильность 12 свечей", F)
    fb.num("rv48", rv48, "volatility", "реализованная волатильность 48 свечей", F)

    # Keltner
    kc_mid, kc_up, kc_lo = ind.keltner(h, l, c, vol_["keltner"]["ema"], vol_["keltner"]["atr"],
                                       vol_["keltner"]["mult"])
    fb.ev("kc_break_up", c > kc_up, "keltner", "пробой верхней границы Keltner", F)

    # ---------- 7.5 объём ----------
    volf = FS["volume"]
    rvol20 = v / ind.rolling_mean_prev(v, volf["rvol_periods"][0])
    rvol50 = v / ind.rolling_mean_prev(v, volf["rvol_periods"][1])
    for thr in volf["rvol_thresholds"]:
        tag = str(thr).replace(".", "_")
        fb.ev(f"rvol20_ge_{tag}", rvol20 >= thr, "volume", f"RVOL20 >= {thr}", F)
    fb.ev("rvol50_ge_1_5", rvol50 >= 1.5, "volume", "RVOL50 >= 1.5", F)
    fb.ev("rvol_dry", rvol20 < 0.5, "volume", "сухой объём (RVOL20 < 0.5)", F)
    fb.num("rvol_20", rvol20, "volume", "RVOL20", F)
    fb.num("rvol_50", rvol50, "volume", "RVOL50", F)

    vz = (v - ind.rolling_mean_prev(v, volf["zscore_period"])) / ind.rolling_mean_prev(v, volf["zscore_period"]).rolling(100).std(ddof=0).replace(0, np.nan)
    fb.ev("vol_z_hi", vz >= 2.0, "volume", "z-score объёма >= 2", F)
    fb.num("vol_z", vz, "volume", "z-score объёма", F)

    # сезонный объём: сравнение с тем же временем прошлых 20 дней
    slot = df["slot_min"].to_numpy()
    date = df["date"].to_numpy()
    piv = pd.DataFrame({"slot": slot, "date": date, "v": v.to_numpy()}) \
        .pivot_table(index="date", columns="slot", values="v", aggfunc="mean")
    prev_mean = piv.rolling(volf["srvol_days"], min_periods=5).mean().shift(1)
    di = pd.Index(piv.index).get_indexer(pd.Index(pd.unique(date)))
    date_pos = np.full(len(df), -1)
    udays = {d_: i for i, d_ in enumerate(piv.index)}
    for i, d_ in enumerate(date):
        date_pos[i] = udays.get(d_, -1)
    slot_pos = {s: i for i, s in enumerate(piv.columns)}
    sp = np.array([slot_pos.get(s, -1) for s in slot])
    srvol_arr = np.full(len(df), np.nan)
    ok = (date_pos >= 0) & (sp >= 0)
    pm = prev_mean.to_numpy()
    vv = v.to_numpy()
    good = ok & np.isfinite(pm[np.clip(date_pos, 0, len(pm) - 1), np.clip(sp, 0, pm.shape[1] - 1)])
    srvol_arr[good] = vv[good] / pm[date_pos[good], sp[good]]
    srvol = pd.Series(srvol_arr, index=df.index)
    for thr in (1.5, 2.0):
        tag = str(thr).replace(".", "_")
        fb.ev(f"srvol_ge_{tag}", srvol >= thr, "volume", f"объём >= {thr} типичного объёма этого времени суток (PROXY)", F)
    fb.num("srvol_20", srvol, "volume", "PROXY сезонный RVOL (к среднему того же времени за ~20 дней)", F)

    obv_s = ind.obv(c, v)
    obv_slope = obv_s.diff(3)
    fb.ev("obv_slope_up", (obv_slope > 0) & (obv_s.diff(1) > 0), "volume", "OBV растёт (наклон вверх)", F)

    vwap = ind.vwap_intraday(df)
    vwap_dist = (c - vwap) / atr14
    fb.ev("above_vwap", c > vwap, "volume", "цена выше VWAP дня", F)
    fb.ev("vwap_reclaim", (c > vwap) & (c.shift(1) <= vwap.shift(1)), "volume", "возврат цены выше VWAP", F)
    fb.ev("below_vwap_deep", c <= vwap - 1.5 * atr14, "volume", "цена ниже VWAP более чем на 1.5 ATR", F)
    fb.num("vwap_dist_atr", vwap_dist, "volume", "расстояние до VWAP в ATR", F)

    # накопленный дневной объём против максимума того же времени за прошлые 10 дней
    cum_v = v.groupby(df["date"]).cumsum()
    pivc = pd.DataFrame({"slot": slot, "date": date, "cv": cum_v.to_numpy()}) \
        .pivot_table(index="date", columns="slot", values="cv", aggfunc="last")
    prev_max = pivc.rolling(10, min_periods=3).max().shift(1)
    cv_arr = np.full(len(df), np.nan)
    cvals = prev_max.to_numpy()
    good = ok & np.isfinite(cvals[np.clip(date_pos, 0, len(cvals) - 1), np.clip(sp, 0, cvals.shape[1] - 1)])
    cv_arr[good] = cum_v.to_numpy()[good] / cvals[date_pos[good], sp[good]]
    fb.ev("cum_vol_new_max", pd.Series(cv_arr, index=df.index) > 1.0, "volume",
          "накопленный дневной объём выше максимума того же времени за 10 дней", F)

    fb.ev("vol_rising3", (v > v.shift(1)) & (v.shift(1) > v.shift(2)), "volume", "объём растёт 3 свечи подряд", F)
    fb.ev("p_up_vol_up", (c > c.shift(1)) & (v > v.shift(1)), "volume", "рост цены при росте объёма", F)
    fb.ev("p_up_vol_dn", (c > c.shift(1)) & (v < v.shift(1)), "volume", "рост цены при падении объёма", F)
    green = c > o
    fb.ev("green_rvol", green & (rvol20 >= 1.5), "volume", "зелёная свеча с RVOL20 >= 1.5", F)
    fb.ev("red_rvol", (c < o) & (rvol20 >= 2.0), "volume", "красная свеча с RVOL20 >= 2", F)

    # ---------- 8 свечные признаки и паттерны ----------
    pat = FS["patterns"]
    body = (c - o).abs()
    rng_s = rng.replace(0, np.nan)
    close_pos = (c - l) / rng_s
    up_sh = h - np.maximum(o, c)
    dn_sh = np.minimum(o, c) - l
    fb.num("body_atr", body / atr14, "candle", "тело свечи в ATR", F)
    fb.num("range_atr", rng / atr14, "candle", "диапазон свечи в ATR", F)
    fb.num("close_pos", close_pos, "candle", "положение закрытия в диапазоне", F)
    fb.num("up_shadow_atr", up_sh / atr14, "candle", "верхняя тень в ATR", F)
    fb.num("dn_shadow_atr", dn_sh / atr14, "candle", "нижняя тень в ATR", F)

    small = body < pat["small_body_atr"] * atr14
    large = body > pat["large_body_atr"] * atr14
    fb.ev("c_green", green, "candle", "зелёная свеча (Close > Open)", F)
    fb.ev("c_red", c < o, "candle", "красная свеча", F)
    fb.ev("c_doji", (body < 0.1 * atr14) & (rng > 0), "candle", "доджи (тело < 0.1 ATR)", F)
    fb.ev("c_small_body", small, "candle", "маленькое тело (< 0.3 ATR)", F)
    fb.ev("c_large_body_green", green & large, "candle", "зелёная свеча с большим телом (> 1.2 ATR)", F)
    fb.ev("c_upper_shadow_long", up_sh >= pat["shadow_ratio"] * rng, "candle", "длинная верхняя тень (>= 60% диапазона)", F)
    fb.ev("c_lower_shadow_long", dn_sh >= pat["shadow_ratio"] * rng, "candle", "длинная нижняя тень (>= 60% диапазона)", F)
    hammer = (dn_sh >= 2 * up_sh) & (dn_sh >= 0.5 * rng) & (close_pos >= 0.5)
    fb.ev("p_hammer", hammer, "pattern", "молот (нижняя тень >= 2x верхней, >= 50% диапазона, закрытие в верхней половине)", F)
    fb.ev("p_long_lower_shadow", dn_sh >= pat["shadow_ratio"] * rng, "pattern", "длинная нижняя тень", F)
    eng_up = green & (c > o.shift(1)) & (o < c.shift(1)) & (c < o).shift(1)
    fb.ev("p_bull_engulfing", eng_up, "pattern", "бычье поглощение", F)
    fb.ev("p_inside_bar", (h < h.shift(1)) & (l > l.shift(1)), "pattern", "внутренний бар", F)
    fb.ev("p_outside_bar", (h > h.shift(1)) & (l < l.shift(1)), "pattern", "внешний бар", F)
    fb.ev("p_small_series_3", small & small.shift(1, fill_value=False) & small.shift(2, fill_value=False),
          "pattern", "серия из 3 маленьких свечей", F)
    fb.ev("p_large_series_3", large & large.shift(1, fill_value=False) & large.shift(2, fill_value=False),
          "pattern", "серия из 3 больших свечей", F)
    fb.ev("p_range_expansion", rng > 1.5 * rng_mean_prev, "pattern", "расширение диапазона", F)
    fb.ev("p_range_contraction", rng < 0.6 * rng_mean_prev, "pattern", "сжатие диапазона", F)
    fb.ev("p_bo_prev_high", c > h.shift(1), "pattern", "пробой максимума предыдущей свечи", F)
    for n in pat["breakout_lookbacks"][1:]:
        fb.ev(f"p_bo_high_{n}", c > ind.rolling_max_prev(h, n), "pattern", f"пробой максимума последних {n} свечей", F)
    fb_fk = ind.rolling_min_prev(l, pat["false_break_lookback"])
    fb.ev("p_false_break_dn", (l < fb_fk) & (c > fb_fk), "pattern",
          "ложный пробой вниз (low ниже минимума 20 свечей, close выше)", F)
    loc_min5 = ind.rolling_min_prev(l, 5)
    fb.ev("p_reclaim_local_min", (l <= loc_min5) & (c > loc_min5), "pattern",
          "возврат выше локального минимума 5 свечей", F)
    fb.ev("p_higher_highs_3", (h > h.shift(1)) & (h.shift(1) > h.shift(2)) & (h.shift(2) > h.shift(3)),
          "pattern", "3 повышающихся максимума", F)
    fb.ev("p_higher_lows_3", (l > l.shift(1)) & (l.shift(1) > l.shift(2)) & (l.shift(2) > l.shift(3)),
          "pattern", "3 повышающихся минимума", F)
    fb.ev("c_close_pos_hi", close_pos >= 0.8, "candle", "закрытие в верхних 20% диапазона", F)
    fb.ev("c_close_pos_lo", close_pos <= 0.2, "candle", "закрытие в нижних 20% диапазона", F)
    fb.ev("gap_up", o > h.shift(1), "candle", "гэп вверх между свечами", F)
    fb.ev("gap_dn", o < l.shift(1), "candle", "гэп вниз между свечами", F)

    # предшествующее движение (контекст)
    ret6 = c / c.shift(6) - 1.0
    ret12 = c / c.shift(12) - 1.0
    ret48 = c / c.shift(48) - 1.0
    fb.num("ret_6", ret6, "context", "доходность последних 6 свечей (30 мин)", F)
    fb.num("ret_12", ret12, "context", "доходность последних 12 свечей (1 ч)", F)
    fb.num("ret_48", ret48, "context", "доходность последних 48 свечей (4 ч)", F)

    # ---------- MTF-контекст (только закрытые бары 15m/30m) ----------
    mtf = FS["mtf_context"]
    htfs = {"15m": _compute_htf(h15, "15m"), "30m": _compute_htf(h30, "30m")}
    for tf, dhtf in htfs.items():
        idx = _asof_map(df, dhtf.reset_index(), tf)
        val = {}
        for col in ("ema20", "ema20_slope", "rsi14", "adx", "pdi", "ndi", "bb_width", "bb_w_q20",
                    "dc_hi", "dc_lo", "atr14", "ret4"):
            arr = dhtf[col].reindex(idx.values).to_numpy()
            arr[idx.values < 0] = np.nan
            val[col] = arr
        tag = tf.replace("m", "")
        fb.ev(f"mtf{tag}_up_trend", (c.to_numpy() > val["ema20"]) & (val["ema20_slope"] > 0),
              "mtf", f"{tf}: восходящий тренд (close > EMA20 и EMA растёт)", F)
        fb.ev(f"mtf{tag}_dn_trend", (c.to_numpy() < val["ema20"]) & (val["ema20_slope"] < 0),
              "mtf", f"{tf}: нисходящий тренд", F)
        fb.ev(f"mtf{tag}_rsi_lt_40", val["rsi14"] < 40, "mtf", f"{tf}: RSI14 < 40", F)
        fb.ev(f"mtf{tag}_rsi_gt_60", val["rsi14"] > 60, "mtf", f"{tf}: RSI14 > 60", F)
        fb.ev(f"mtf{tag}_adx_trend", (val["adx"] > 20) & (val["pdi"] > val["ndi"]), "mtf",
              f"{tf}: ADX > 20 и +DI > -DI", F)
        fb.ev(f"mtf{tag}_squeeze", val["bb_width"] <= val["bb_w_q20"], "mtf", f"{tf}: сжатие BB", F)
        dcpos = (c.to_numpy() - val["dc_lo"]) / np.where((val["dc_hi"] - val["dc_lo"]) == 0, np.nan,
                                                          val["dc_hi"] - val["dc_lo"])
        fb.ev(f"mtf{tag}_donch_hi", dcpos > 0.8, "mtf", f"{tf}: цена в верхних 20% канала Donchian(20)", F)
        fb.ev(f"mtf{tag}_donch_lo", dcpos < 0.2, "mtf", f"{tf}: цена в нижних 20% канала Donchian(20)", F)
        fb.ev(f"mtf{tag}_ret4_up", val["ret4"] > 0, "mtf", f"{tf}: рост за последние 4 бара этого ТФ", F)
        fb.num(f"mtf{tag}_rsi", val["rsi14"], "mtf", f"{tf}: RSI14 последней закрытой свечи", F)
        fb.num(f"mtf{tag}_dist_atr", (c.to_numpy() - val["ema20"]) / val["atr14"], "mtf",
               f"{tf}: расстояние до EMA20 в ATR этого ТФ", F)
        fb.num(f"mtf{tag}_ret4", val["ret4"], "mtf", f"{tf}: доходность последних 4 баров", F)

    # ---------- служебные поля ----------
    F["hour"] = df["dt"].dt.hour
    F["tod_bucket"] = "h" + F["hour"].astype(str)
    F["weekday"] = df["dt"].dt.dayofweek
    F["month"] = df["dt"].dt.strftime("%Y-%m")
    F["date"] = df["date"]
    F["slot_min"] = df["slot_min"]
    F["split"] = df["split"].values
    F["embargo"] = df["embargo"].values
    F["volume"] = v.astype("float64").values
    F["open"] = o.values
    F["high"] = h.values
    F["low"] = l.values
    F["close"] = c.values
    F["dt"] = df["dt"]  # tz-aware Europe/Moscow, не .values (иначе naive UTC)
    F["prior_dir"] = np.select([ret6 > 0.001, ret6 < -0.001], ["up", "down"], default="flat")

    # ---------- метки исходов ----------
    from src.stage3.labels import build_labels
    df_l = df.copy()
    df_l["atr_14"] = atr14.to_numpy()  # ATR-пара TP/SL считается по ATR на момент сигнала
    L = build_labels(df_l, cfg)
    for col in L.columns:
        F[col] = L[col].values

    F.to_parquet("data/stage3/features.parquet")
    import json
    with open("data/stage3/features_catalog.json", "w", encoding="utf-8") as f:
        json.dump(fb.catalog, f, ensure_ascii=False, indent=1)
    n_ev = sum(1 for x in fb.catalog if x["kind"] == "event")
    print(f"[features] колонок: {F.shape[1]}, событий: {n_ev}, числовых: {len(fb.catalog) - n_ev}")
    return {"n_features": len(fb.catalog), "n_events": n_ev}
