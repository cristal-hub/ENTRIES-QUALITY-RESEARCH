# -*- coding: utf-8 -*-
"""Расчёт признаков (ТЗ, раздел 6) без заглядывания в будущее.

Признак вычисляется на закрытии свечи t и может использовать данные до t включительно.
Вход выполняется по open свечи t+1 (см. entry_labels.build_labels).

Все событийные признаки — булевы (int8) и попадают в каталог features_catalog.json;
числовые признаки используются для карточек кандидатов, сопоставимой контрольной
выборки и примеров сделок.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import indicators as ind
from src.entry_labels import build_labels
from src.util import load_df, paths, save_df, save_json


def bars_since(cond: pd.Series) -> pd.Series:
    idx = np.arange(len(cond))
    c = cond.to_numpy(dtype=bool)
    last = pd.Series(np.where(c, idx, np.nan), index=cond.index).ffill()
    return pd.Series(idx, index=cond.index) - last


def bool_series(cond) -> pd.Series:
    s = pd.Series(cond).fillna(False).astype(bool)
    return s


class FeatureBuilder:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.catalog = []

    def ev(self, name: str, cond, group: str, desc: str, F: pd.DataFrame) -> None:
        F[name] = bool_series(cond).astype("int8")
        self.catalog.append({"name": name, "group": group, "kind": "event", "description": desc})

    def num(self, name: str, series: pd.Series, group: str, desc: str, F: pd.DataFrame) -> None:
        F[name] = series.astype(float)
        self.catalog.append({"name": name, "group": group, "kind": "numeric", "description": desc})


def run(cfg: dict) -> list:
    P = paths()
    df = load_df(P["processed"] / "candles.csv")
    df["datetime"] = df["datetime"].astype(str)
    df = df.sort_values("datetime").reset_index(drop=True)
    intraday = ("T" in df["datetime"].iloc[0]) or (" " in df["datetime"].iloc[0])

    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    fb = FeatureBuilder(cfg)
    F = pd.DataFrame(index=df.index)
    I = cfg["indicators"]

    # ---------- 6.1 скользящие средние ----------
    ma = {}
    for t in I["ma_types"]:
        for p in I["ma_periods"]:
            ma[(t, p)] = ind.ma_by_type(c, t, p)
    cross_pairs = [(t, f, s) for t in I["ma_types"] for f in I["cross_fast"] for s in I["cross_slow"] if f < s]
    cross_pairs += [("ema", f, s) for f, s in I["extra_cross_pairs_ema"] if f < s]
    seen = set()
    for t, f, s in cross_pairs:
        if (t, f, s) in seen:
            continue
        seen.add((t, f, s))
        fast, slow = ma[(t, f)], ma[(t, s)]
        cross_up = (fast > slow) & (fast.shift(1) <= slow.shift(1))
        cross_dn = (fast < slow) & (fast.shift(1) >= slow.shift(1))
        fb.ev(f"{t}_cross_up_{f}_{s}", cross_up, "ma_cross",
              f"{t.upper()} {f} пересекает {s} снизу вверх", F)
        fb.ev(f"{t}_cross_dn_{f}_{s}", cross_dn, "ma_cross",
              f"{t.upper()} {f} пересекает {s} сверху вниз", F)
    # направление и количество свечей после пересечения (для базовой пары 9/26)
    base_up = bool_series(ma[("ema", 9)] > ma[("ema", 26)])
    bs_cross = bars_since((base_up != base_up.shift(1)).fillna(False))
    fb.num("bars_since_ema_cross_9_26", bs_cross, "ma_cross", "свечей после последнего пересечения EMA 9/26", F)
    for t in I["ma_types"]:
        for p in I["slope_periods"]:
            m = ma[(t, p)]
            up = (m.diff(1) > 0) & (m.diff(3) > 0)
            dn = (m.diff(1) < 0) & (m.diff(3) < 0)
            fb.ev(f"{t}_{p}_slope_up", up, "ma_slope", f"наклон {t.upper()} {p} вверх", F)
            fb.ev(f"{t}_{p}_slope_dn", dn, "ma_slope", f"наклон {t.upper()} {p} вниз", F)
    for t in ["ema"]:
        for p in I["price_ma_periods"]:
            m = ma[(t, p)]
            touch = (l <= m) & (c > m) & (c.shift(1) > m)
            fb.ev(f"rebound_up_{t}_{p}", touch, "ma_price",
                  f"откат к {t.upper()} {p} и удержание выше (низ касается, закрытие выше)", F)
            reclaim = (c > m) & (c.shift(1) <= m)
            fb.ev(f"reclaim_{t}_{p}", reclaim, "ma_price",
                  f"возврат цены выше {t.upper()} {p}", F)
    d926 = (ma[("ema", 9)] - ma[("ema", 26)]) / ma[("ema", 26)] * 100.0
    atr14 = ind.atr(h, l, c, 14)
    fb.num("dist_pct_ema_9_26", d926, "ma_dist", "расстояние EMA9-EMA26 в %", F)
    fb.num("dist_atr_ema_9_26", d926 / 100.0 * c / atr14, "ma_dist", "расстояние EMA9-EMA26 в ATR", F)
    d2050 = (ma[("ema", 20)] - ma[("ema", 50)]) / ma[("ema", 50)] * 100.0
    fb.num("dist_pct_ema_20_50", d2050, "ma_dist", "расстояние EMA20-EMA50 в %", F)

    # ---------- 6.2 RSI ----------
    rsi_s = {}
    for p in I["rsi_periods"]:
        r = ind.rsi(c, p)
        rsi_s[p] = r
        fb.ev(f"rsi{p}_cross_up_30", (r > 30) & (r.shift(1) <= 30), "rsi", f"RSI{p} пересекает 30 снизу вверх", F)
        fb.ev(f"rsi{p}_cross_up_50", (r > 50) & (r.shift(1) <= 50), "rsi", f"RSI{p} пересекает 50 снизу вверх", F)
        fb.ev(f"rsi{p}_cross_up_60", (r > 60) & (r.shift(1) <= 60), "rsi", f"RSI{p} пересекает 60 снизу вверх", F)
        fb.ev(f"rsi{p}_rising", (r.diff(1) > 0) & (r.diff(3) > 0), "rsi", f"RSI{p} растёт (1 и 3 свечи)", F)
        fb.ev(f"rsi{p}_falling", (r.diff(1) < 0) & (r.diff(3) < 0), "rsi", f"RSI{p} падает", F)
        fb.ev(f"rsi{p}_rev_up", (r.diff(1) > 0) & (r.diff(1).shift(1) < 0), "rsi", f"разворот RSI{p} вверх", F)
        fb.ev(f"rsi{p}_speed_hi", r.diff(3) >= 5, "rsi", f"скорость роста RSI{p} за 3 свечи >= 5 пунктов", F)
    fb.num("rsi_14", rsi_s[14], "rsi", "RSI14", F)

    # ---------- 6.3 Supertrend ----------
    st_cache = {}
    for ap in I["supertrend_atr"]:
        for m in I["supertrend_mult"]:
            d, line = ind.supertrend(h, l, c, ap, m)
            st_cache[(ap, m)] = (d, line)
            tag = f"{ap}_{m:g}".replace(".", "_")
            flip = d != d.shift(1)
            fb.ev(f"st_flip_up_{tag}", (d == 1) & (d.shift(1) == -1), "supertrend",
                  f"Supertrend({ap},{m}) сменил направление вверх", F)
            fb.ev(f"st_flip_dn_{tag}", (d == -1) & (d.shift(1) == 1), "supertrend",
                  f"Supertrend({ap},{m}) сменил направление вниз", F)
            fb.ev(f"st_state_up_{tag}", d == 1, "supertrend",
                  f"Supertrend({ap},{m}) в положительном состоянии (фильтр)", F)
            fb.ev(f"st_state_dn_{tag}", d == -1, "supertrend",
                  f"Supertrend({ap},{m}) в отрицательном состоянии (фильтр)", F)
    for ap, m in I["supertrend_dist_subset"]:
        tag = f"{ap}_{m:g}".replace(".", "_")
        d, line = st_cache[(ap, m)]
        dist_atr = (c - line) / atr14
        fb.num(f"st_dist_{tag}", dist_atr, "supertrend", f"расстояние цены до линии Supertrend({ap},{m}) в ATR", F)
        fb.ev(f"st_dist_hi_{tag}", dist_atr >= 1.0, "supertrend",
              f"цена выше линии Supertrend({ap},{m}) минимум на 1 ATR", F)
        bs_flip = bars_since((d != d.shift(1)).fillna(False))
        fb.num(f"bars_since_st_flip_{tag}", bs_flip, "supertrend", f"свечей после смены направления Supertrend({ap},{m})", F)

    # ---------- 6.4 ADX ----------
    for p in I["adx_periods"]:
        a = ind.adx(h, l, c, p)
        for thr in (15, 20, 25, 30):
            fb.ev(f"adx{p}_gt_{thr}", a["adx"] > thr, "adx", f"ADX{p} выше {thr}", F)
        fb.ev(f"adx{p}_rising", (a["adx"].diff(1) > 0) & (a["adx"].diff(3) > 0), "adx", f"ADX{p} растёт", F)
        fb.ev(f"adx{p}_falling", (a["adx"].diff(1) < 0) & (a["adx"].diff(3) < 0), "adx", f"ADX{p} падает", F)
        fb.ev(f"di_cross_up_{p}", (a["pdi"] > a["ndi"]) & (a["pdi"].shift(1) <= a["ndi"].shift(1)),
              "adx", f"+DI{p} пересекает -DI снизу вверх", F)
        fb.ev(f"pdi_gt_ndi_{p}", a["pdi"] > a["ndi"], "adx", f"+DI{p} выше -DI (фильтр)", F)
        if p == 14:
            fb.num("adx_14", a["adx"], "adx", "ADX14", F)
            fb.num("pdi_14", a["pdi"], "adx", "+DI14", F)
            fb.num("ndi_14", a["ndi"], "adx", "-DI14", F)

    # ---------- 6.5 объём ----------
    rvols = {}
    for p in I["rvol_periods"]:
        rvol = v / ind.rolling_mean_prev(v, p)
        rvols[p] = rvol
        fb.num(f"rvol_{p}", rvol, "volume", f"RVOL: объём к среднему объёму предыдущих {p} свечей", F)
        for thr in I["rvol_thresholds"]:
            tag = str(thr).replace(".", "_")
            fb.ev(f"rvol{p}_ge_{tag}", rvol >= thr, "volume", f"RVOL{p} >= {thr}", F)
    # внутридневная сезонность объёма (только для интрадей): сравнение с тем же временем
    # предыдущих торговых дней
    if intraday:
        dts = pd.to_datetime(df["datetime"])
        slot = dts.dt.strftime("%H:%M").to_numpy()
        date = dts.dt.strftime("%Y-%m-%d").to_numpy()
        piv = pd.DataFrame({"slot": slot, "date": date, "v": v.to_numpy()}) \
            .pivot_table(index="date", columns="slot", values="v", aggfunc="mean")
        prev_mean = piv.rolling(10, min_periods=3).mean().shift(1)  # среднее по тем же временным слотам прошлых дней
        ratio = piv / prev_mean
        di = ratio.index.get_indexer(date)
        si = ratio.columns.get_indexer(slot)
        ok = (di >= 0) & (si >= 0)
        arr = np.full(len(df), np.nan)
        arr[ok] = ratio.to_numpy()[di[ok], si[ok]]
        srvol = pd.Series(arr, index=df.index)
        for thr in I["srvol_thresholds"]:
            tag = str(thr).replace(".", "_")
            fb.ev(f"srvol_ge_{tag}", srvol >= thr, "volume",
                  f"PROXY сезонный RVOL (к тому же времени прошлых дней) >= {thr}", F)
        fb.num("srvol_20", srvol, "volume", "PROXY сезонный RVOL к среднему за ~10 дней по тому же времени дня", F)
    fb.ev("vol_rising3", (v > v.shift(1)) & (v.shift(1) > v.shift(2)), "volume", "объём растёт три свечи подряд", F)
    fb.ev("p_up_vol_up", (c > c.shift(1)) & (v > v.shift(1)), "volume", "рост цены при росте объёма", F)
    fb.ev("p_up_vol_dn", (c > c.shift(1)) & (v < v.shift(1)), "volume", "рост цены при падении объёма", F)
    fb.ev("p_dn_vol_up", (c < c.shift(1)) & (v > v.shift(1)), "volume", "падение цены при росте объёма", F)
    fb.ev("green_rvol", (c > o) & (rvols[20] >= 1.5), "volume", "растущая свеча с RVOL20 >= 1.5", F)
    fb.ev("red_rvol", (c < o) & (rvols[20] >= 2.0), "volume", "падающая свеча с RVOL20 >= 2", F)
    # PROXY покупательского давления (агрессивные покупки/продажи в ISS недоступны)
    up_vol = np.where(c > o, v, 0.0)
    up_share20 = pd.Series(up_vol, index=df.index).rolling(20).sum() / v.rolling(20).sum()
    fb.num("up_vol_share20", up_share20, "volume_proxy", "PROXY доля объёма растущих свечей за 20 свечей", F)
    fb.ev("upshare20_ge_60", up_share20 >= 0.6, "volume_proxy", "PROXY доля объёма растущих свечей >= 60%", F)
    cvd20 = (np.sign(c - o) * v)
    cvd20 = pd.Series(cvd20, index=df.index).rolling(20).sum()
    fb.num("cvd20", cvd20, "volume_proxy", "PROXY кумулятивный объёмно-дельта за 20 свечей", F)
    fb.ev("cvd20_pos", cvd20 > 0, "volume_proxy", "PROXY CVD20 положительный", F)

    # ---------- 6.6 волатильность ----------
    for p in I["atr_periods"]:
        a = ind.atr(h, l, c, p)
        fb.num(f"atr_{p}", a, "volatility", f"ATR{p}", F)
        fb.num(f"atr_{p}_pct", a / c * 100.0, "volatility", f"ATR{p} в % от цены", F)
        ratio = a / ind.rolling_mean_prev(a, 100)
        fb.num(f"atr_{p}_ratio", ratio, "volatility", f"ATR{p} к среднему ATR{p} за 100 свечей", F)
        fb.ev(f"atr{p}_rising", a > a.shift(3), "volatility", f"ATR{p} растёт", F)
        fb.ev(f"atr{p}_expanding", (a > a.shift(3)) & (ratio > 1.1), "volatility", f"ATR{p} растёт и выше среднего", F)
        fb.ev(f"atr{p}_contracting", (a < a.shift(3)) & (ratio < 0.9), "volatility", f"ATR{p} падает и ниже среднего", F)
        fb.ev(f"atr{p}_ratio_hi", ratio >= 1.3, "volatility", f"ATR{p} >= 130% среднего", F)
        fb.ev(f"atr{p}_ratio_lo", ratio <= 0.8, "volatility", f"ATR{p} <= 80% среднего", F)
        rng = h - l
        fb.ev(f"range_exp_{p}", rng > 1.5 * ind.rolling_mean_prev(rng, 20), "volatility",
              f"диапазон свечи в 1.5 раза больше среднего за 20 свечей (ATR{p})", F)
    fb.num("atr_ratio_14", F["atr_14_ratio"], "volatility", "ATR14 к среднему (дубль для сопоставления)", F)

    # ---------- 6.7 Bollinger Bands ----------
    for p in I["bb_periods"]:
        mid, up, lo, width = ind.bollinger(c, p, I["bb_mult_events"])
        tag_k = str(I["bb_mult_events"]).replace(".", "_")
        fb.ev(f"bb{p}_close_above_upper", c > up, "bollinger", f"закрытие выше верхней полосы BB{p}/{tag_k}", F)
        fb.ev(f"bb{p}_back_inside", (c < up) & (c.shift(1) > up.shift(1)), "bollinger",
              f"возврат цены внутрь диапазона BB{p}", F)
        q20 = width.rolling(100).quantile(0.2).shift(1)
        squeeze = width <= q20
        fb.ev(f"bb{p}_squeeze", squeeze, "bollinger", f"сжатие полос BB{p} (ширина <= 20-перцентиль за 100)", F)
        squeeze_recent = squeeze.rolling(10).max().fillna(0)
        fb.ev(f"bb{p}_squeeze_break", (squeeze_recent > 0) & (c > up), "bollinger",
              f"пробой верхней полосы BB{p} после сжатия за последние 10 свечей", F)
        fb.ev(f"bb{p}_expand", width > width.shift(3) * 1.2, "bollinger", f"расширение полос BB{p}", F)
        fb.ev(f"bb{p}_width_lo", width <= 0.8 * ind.rolling_mean_prev(width, 100), "bollinger",
              f"ширина BB{p} ниже 80% средней", F)
        if p == 20:
            fb.num("bb_width_20", width, "bollinger", "ширина BB20 в % от средней", F)

    # ---------- 6.8 структура цены ----------
    for n in I["structure_lookbacks"]:
        fb.ev(f"bo_high_{n}", c > ind.rolling_max_prev(h, n), "structure",
              f"пробой максимума предыдущих {n} свечей по закрытию", F)
    fb.ev("bo_close_10", c > ind.rolling_max_prev(c, 10), "structure", "пробой максимума закрытий за 10 свечей", F)
    hh = (h > h.shift(1)) & (h.shift(1) > h.shift(2))
    hl = (l > l.shift(1)) & (l.shift(1) > l.shift(2))
    fb.ev("higher_highs_2", hh, "structure", "повышающиеся максимумы (2 свечи подряд)", F)
    fb.ev("higher_lows_2", hl, "structure", "повышающиеся минимумы (2 свечи подряд)", F)
    green = c > o
    fb.ev("up_series_3", green & green.shift(1, fill_value=False) & green.shift(2, fill_value=False),
          "structure", "серия из 3 растущих свечей", F)
    fb.ev("up_series_5", green & green.shift(1, fill_value=False) & green.shift(2, fill_value=False)
          & green.shift(3, fill_value=False) & green.shift(4, fill_value=False),
          "structure", "серия из 5 растущих свечей", F)
    body = (c - o).abs()
    fb.num("body_atr", body / atr14, "structure", "размер тела свечи относительно ATR14", F)
    fb.ev("impulse_15", (body >= 1.5 * atr14) & green, "structure", "импульсная растущая свеча (тело >= 1.5 ATR14)", F)
    fb.ev("impulse_20", (body >= 2.0 * atr14) & green, "structure", "сильная импульсная свеча (тело >= 2 ATR14)", F)
    trend_up = ma[("ema", 20)] > ma[("ema", 50)]
    fb.ev("pullback_ema20_trend", trend_up & (l <= ma[("ema", 20)]) & (c > ma[("ema", 20)]), "structure",
          "откат к EMA20 в восходящем тренде (EMA20 > EMA50) с закрытием выше", F)
    fb.ev("gap_up", o > h.shift(1), "structure", "гэп вверх (открытие выше максимума прошлой свечи)", F)
    fb.ev("gap_dn", o < l.shift(1), "structure", "гэп вниз", F)
    rng_s = (h - l).replace(0, np.nan)
    close_pos = (c - l) / rng_s
    fb.num("close_pos", close_pos, "structure", "положение закрытия внутри диапазона свечи (0..1)", F)
    fb.ev("close_pos_hi", close_pos >= 0.8, "structure", "закрытие в верхних 20% диапазона свечи", F)
    fb.ev("close_pos_lo", close_pos <= 0.2, "structure", "закрытие в нижних 20% диапазона свечи", F)

    # ---------- служебные поля для сопоставимой контрольной выборки ----------
    if intraday:
        dts = pd.to_datetime(df["datetime"])
        F["hour"] = dts.dt.hour
        F["tod_bucket"] = "h" + F["hour"].astype(str)
    else:
        F["hour"] = np.nan
        F["tod_bucket"] = "D"
    F["month"] = df["datetime"].str.slice(0, 7)
    F["date"] = df["datetime"].str.slice(0, 10)

    # ---------- разметка (ТЗ раздел 5) ----------
    L = build_labels(df, cfg)
    for col in L.columns:
        F[col] = L[col].values

    panel = pd.concat([df, F], axis=1)
    out_path = P["processed"] / "panel.csv.gz"
    panel.to_csv(out_path, index=False, encoding="utf-8", compression="gzip")
    save_json(P["processed"] / "features_catalog.json", fb.catalog)
    n_events = sum(1 for x in fb.catalog if x["kind"] == "event")
    print(f"[features] признаков: {len(fb.catalog)} (событийных: {n_events}) | строк панели: {len(panel)}")
    return [out_path, P["processed"] / "features_catalog.json"]
