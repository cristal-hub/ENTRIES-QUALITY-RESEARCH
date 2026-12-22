# -*- coding: utf-8 -*-
"""Шаги скрининга Stage 3: одиночные признаки, предвестники роста,
сценарии A-J (ТЗ раздел 9), мультитаймфреймовые комбинации (ТЗ раздел 10).

Определения сценариев зафиксированы ниже и в METHODOLOGY.md до просмотра результатов.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stage3.hypotheses import Runner, add_fdr_and_categories
from src.stage3.stats import benjamini_hochberg, net_from_gross

PRIMARY_H = 30


def _valid_base(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    valid = df[f"label_valid_{PRIMARY_H}"].to_numpy() == 1
    not_emb = ~df["embargo"].to_numpy(dtype=bool)
    return valid & not_emb


def run_singles(df: pd.DataFrame, cfg: dict, runner: Runner) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Одиночные признаки (ТЗ 15 уровень 1) + свечные паттерны (ТЗ 8) + предвестники (ТЗ 6)."""
    catalog = pd.read_json("data/stage3/features_catalog.json")
    events = catalog[catalog["kind"] == "event"]
    base = _valid_base(df, cfg)
    growth_flag = (df["fwd_ret_30"].to_numpy() >= 0.002) & base
    p_growth_base = float(growth_flag[base].mean())

    lift_rows = []
    for _, ev in events.iterrows():
        name = ev["name"]
        col = df[name].to_numpy() == 1
        n = int((col & base).sum())
        if n < 30:
            continue
        runner.run_mask(name, ev["group"], col & base, meta={"condition": name, "tf": "5m"})
        mps = runner.month_pos_share(col & base)
        runner.rows[-1]["month_pos_share"] = mps
        # предвестник: условная вероятность роста ≥ 0.2% за 30 мин и lift
        p_g = float((growth_flag & col & base).sum() / max(n, 1))
        lift_rows.append({
            "feature": name,
            "group": ev["group"],
            "description": ev["description"],
            "n_isval": n,
            "p_growth_30": p_g,
            "p_growth_base": p_growth_base,
            "lift_growth": p_g / p_growth_base if p_growth_base > 0 else np.nan,
            "n_growth": int((growth_flag & col & base).sum()),
        })
    rows = runner.finalize()
    rows = add_fdr_and_categories(rows, cfg)
    lifts = pd.DataFrame(lift_rows).sort_values("lift_growth", ascending=False)
    return rows, lifts


def run_scenarios(df: pd.DataFrame, cfg: dict, runner: Runner) -> pd.DataFrame:
    """Сценарии A-J (ТЗ раздел 9). Определения фиксированы до расчёта результатов."""
    base = _valid_base(df, cfg)
    g = lambda name: (df[name].to_numpy() == 1)

    # переиспользуемые состояния
    green = g("c_green")
    rsi14 = df["rsi_14"].to_numpy()
    rsi7 = df["rsi_7"].to_numpy()
    rvol = df["rvol_20"].to_numpy()
    atr14 = df["atr_14"].to_numpy()
    body = df["body_atr"].to_numpy()
    close_pos = df["close_pos"].to_numpy()
    ret6 = df["ret_6"].to_numpy()
    vwap_dist = df["vwap_dist_atr"].to_numpy()
    range_atr = df["range_atr"].to_numpy()
    slot = df["slot_min"].to_numpy()
    rsi14_min10 = pd.Series(rsi14).rolling(10).min().to_numpy()
    rsi14_min5 = pd.Series(rsi14).rolling(5).min().to_numpy()
    rsi14_d1 = pd.Series(rsi14).diff(1).to_numpy()
    rng_mean_prev = df["range_atr"].to_numpy()  # не то же самое; считаем отдельно ниже
    rng = (df["high"] - df["low"]).to_numpy()
    rng_mean20 = pd.Series(rng).rolling(20).mean().shift(1).to_numpy()
    squeeze10 = pd.Series(g("bb_squeeze").astype(float)).rolling(10).max().shift(1).fillna(0).to_numpy() > 0
    hh20 = pd.Series(df["high"].to_numpy()).rolling(20).max().shift(1).to_numpy()
    ll20 = pd.Series(df["low"].to_numpy()).rolling(20).min().shift(1).to_numpy()
    small5 = pd.Series((body < 0.3).astype(float)).rolling(5).min().to_numpy() == 1
    green_eng = g("p_bull_engulfing")
    hammer = g("p_hammer")
    wpr = df["wpr_14"].to_numpy()
    wpr_prev = pd.Series(wpr).shift(1).to_numpy()

    S = {}
    # A: продолжение тренда (30m тренд + 5m откат + возобновление)
    a_base = g("mtf30_up_trend") & ((rsi14 < 45) | (df["close"].to_numpy() < df["open"].to_numpy()))
    S["A1_trend_pullback_resume_rsi45"] = a_base & green & (rsi14_d1 > 0)
    S["A2_trend_pullback_resume_rsi38"] = g("mtf30_up_trend") & (rsi14_min5 < 38) & green & (rsi14_d1 > 0)
    S["A3_trend_reclaim_ema20"] = g("mtf30_up_trend") & g("reclaim_ema_20")
    # B: разворот после падения
    S["B1_rsi_exit_oversold"] = (rsi14_min10 < 35) & (rsi14 > 35) & (pd.Series(rsi14).shift(1).to_numpy() <= 35)
    S["B2_rsi_low_engulfing"] = (rsi14_min10 < 38) & green_eng
    S["B3_wpr_exit_oversold"] = (wpr_prev <= -80) & (wpr > -80)
    # C: пробой диапазона
    S["C1_squeeze_breakout"] = squeeze10 & (df["close"].to_numpy() > hh20)
    S["C2_squeeze_breakout_vol"] = squeeze10 & (df["close"].to_numpy() > hh20) & (rvol >= 1.5)
    S["C3_narrow_breakout"] = (df["bb_squeeze"].to_numpy() == 1) & green & (df["close"].to_numpy() > hh20)
    # D: выход из низкой волатильности
    S["D1_lowvol_expansion"] = squeeze10 & green & (range_atr > 1.2)
    S["D2_atr_lo_expansion"] = g("atr_pct_lo") & (rng > 1.5 * rng_mean20) & green
    # E: импульсное продолжение
    S["E1_impulse_cont"] = (ret6 > 0.003) & green & (body >= 0.5) & (close_pos >= 0.6)
    S["E2_impulse_cont_bo"] = (ret6 > 0.003) & (df["close"].to_numpy() > hh20)
    S["E3_impulse_fade"] = (ret6 > 0.005) & (df["close"].to_numpy() < df["open"].to_numpy()) & (close_pos < 0.4)
    # F: ложный пробой вниз
    S["F1_false_break_reclaim"] = g("p_false_break_dn")
    S["F2_false_break_next_bar"] = (pd.Series(g("p_false_break_dn")).shift(1).fillna(False).to_numpy()
                                    & green)
    # G: возврат к среднему
    S["G1_vwap_deep_green"] = (vwap_dist <= -1.5) & green & (body >= 0.5)
    S["G2_vwap_deep_any"] = (vwap_dist <= -2.0) & green
    S["G3_ma_deep_rebound"] = g("rebound_ema_20") & (vwap_dist < 0)
    # H: рост после аномального объёма
    vol_hi = rvol >= 2.0
    S["H1_bigvol_green_body"] = vol_hi & green & (body >= 1.0)
    S["H2_bigvol_hammer"] = vol_hi & hammer
    S["H3_bigvol_engulf"] = vol_hi & green_eng
    S["H4_bigvol_after_dn"] = vol_hi & green & (ret6 < -0.002)
    # I: ускорение после накопления
    S["I1_accum_expansion"] = small5 & (range_atr > 1.2) & green
    S["I2_accum_expansion_vol"] = small5 & (range_atr > 1.2) & green & (rvol >= 1.5)
    # J: начало сессии (первые 15/30/60/90 минут)
    S["J1_first15_green"] = (slot < 15) & green
    S["J2_first30_green"] = (slot < 30) & green
    S["J3_first60_green"] = (slot < 60) & green
    S["J4_first90_green"] = (slot < 90) & green
    S["J5_first30_reclaim_vwap"] = (slot < 30) & g("vwap_reclaim")

    meta_desc = {
        "A": "продолжение тренда", "B": "разворот после падения", "C": "пробой диапазона",
        "D": "выход из низкой волатильности", "E": "импульсное продолжение",
        "F": "ложный пробой вниз", "G": "возврат к среднему", "H": "рост после аномального объёма",
        "I": "ускорение после накопления", "J": "начало торговой сессии",
    }
    for name, mask in S.items():
        m = mask & base
        runner.run_mask(name, "scenario", m, meta={"condition": _describe_scenario(name), "tf": "5m"})
        runner.rows[-1]["month_pos_share"] = runner.month_pos_share(m)
        runner.rows[-1]["scenario_class"] = name.split("_")[0]
        runner.rows[-1]["scenario_desc"] = meta_desc.get(name.split("_")[0], "")
    return runner.finalize()


def _describe_scenario(name: str) -> str:
    return {
        "A1_trend_pullback_resume_rsi45": "30m тренд вверх + откат (RSI<45 или красная) + зелёная свеча с разворотом RSI вверх",
        "A2_trend_pullback_resume_rsi38": "30m тренд вверх + минимум RSI за 5 свечей < 38 + зелёная свеча с ростом RSI",
        "A3_trend_reclaim_ema20": "30m тренд вверх + возврат цены выше EMA20(5m)",
        "B1_rsi_exit_oversold": "RSI14 был < 35 за последние 10 свечей и пересёк 35 вверх",
        "B2_rsi_low_engulfing": "минимум RSI14 за 10 свечей < 38 + бычье поглощение",
        "B3_wpr_exit_oversold": "Williams %R был <= -80 и вышел вверх",
        "C1_squeeze_breakout": "сжатие BB за 10 свечей + закрытие выше максимума 20 свечей",
        "C2_squeeze_breakout_vol": "как C1 + RVOL20 >= 1.5",
        "C3_narrow_breakout": "сжатие BB сейчас + зелёная свеча + пробой максимума 20 свечей",
        "D1_lowvol_expansion": "сжатие BB за 10 свечей + зелёная свеча с диапазоном > 1.2 ATR",
        "D2_atr_lo_expansion": "ATR% в нижних 20% + диапазон > 1.5 среднего + зелёная",
        "E1_impulse_cont": "рост 30 мин > 0.3% + зелёная свеча (тело >= 0.5 ATR, закрытие в верхних 40%)",
        "E2_impulse_cont_bo": "рост 30 мин > 0.3% + пробой максимума 20 свечей",
        "E3_impulse_fade": "рост 30 мин > 0.5% + красная свеча с закрытием в нижних 40% (проверка затухания)",
        "F1_false_break_reclaim": "ложный пробой вниз (low ниже минимума 20 свечей, close выше)",
        "F2_false_break_next_bar": "ложный пробой вниз на прошлой свече + зелёная текущая",
        "G1_vwap_deep_green": "цена <= VWAP - 1.5 ATR + зелёная свеча (тело >= 0.5 ATR)",
        "G2_vwap_deep_any": "цена <= VWAP - 2 ATR + зелёная свеча",
        "G3_ma_deep_rebound": "откат к EMA20 с закрытием выше + цена ниже VWAP",
        "H1_bigvol_green_body": "RVOL20 >= 2 + зелёная с телом >= 1 ATR",
        "H2_bigvol_hammer": "RVOL20 >= 2 + молот",
        "H3_bigvol_engulf": "RVOL20 >= 2 + бычье поглощение",
        "H4_bigvol_after_dn": "RVOL20 >= 2 + зелёная после падения 30 мин < -0.2%",
        "I1_accum_expansion": "5 свечей с телом < 0.3 ATR + диапазон > 1.2 ATR + зелёная",
        "I2_accum_expansion_vol": "как I1 + RVOL20 >= 1.5",
        "J1_first15_green": "зелёная свеча в первые 15 минут сессии",
        "J2_first30_green": "зелёная свеча в первые 30 минут",
        "J3_first60_green": "зелёная свеча в первый час",
        "J4_first90_green": "зелёная свеча в первые 90 минут",
        "J5_first30_reclaim_vwap": "возврат выше VWAP в первые 30 минут",
    }.get(name, name)


def run_mtf(df: pd.DataFrame, cfg: dict, runner: Runner) -> pd.DataFrame:
    """Мультитаймфреймовые сигналы (ТЗ раздел 10): только закрытые бары старших ТФ."""
    base = _valid_base(df, cfg)
    g = lambda name: (df[name].to_numpy() == 1)
    rvol = df["rvol_20"].to_numpy()
    rsi15 = df["mtf15_rsi"].to_numpy()
    rsi15_prev = pd.Series(rsi15).shift(1).to_numpy()
    green = g("c_green")

    S = {}
    S["MTF1_30trend_15pullback_5resume"] = (g("mtf30_up_trend") & (rsi15 < 45)
                                            & green & (pd.Series(rsi14_rising(df)).to_numpy()))
    S["MTF2_30squeeze_15range_5bo_vol"] = (g("mtf30_squeeze") & g("mtf15_squeeze")
                                           & (df["close"].to_numpy() > pd.Series(df["high"].to_numpy()).rolling(20).max().shift(1).to_numpy())
                                           & (rvol >= 1.3))
    S["MTF3_15trend_5pullback_ema"] = (g("mtf15_up_trend") & g("rebound_ema_20"))
    S["MTF4_30trend_5bo20"] = g("mtf30_up_trend") & g("p_bo_high_20")
    S["MTF5_30adx_15macd_up"] = g("mtf30_adx_trend") & (df["macd_hist_atr"].to_numpy() > 0) \
        & (pd.Series(df["macd_hist_atr"].to_numpy()).shift(1).to_numpy() <= 0)
    S["MTF6_30trend_15rsi_low_5green_vol"] = (g("mtf30_up_trend") & (rsi15 < 45) & (rsi15 > rsi15_prev)
                                              & green & (rvol >= 1.2))
    S["MTF7_5only_bo20_vol"] = g("p_bo_high_20") & (rvol >= 1.5)
    S["MTF8_30up_15up_5green"] = g("mtf30_up_trend") & g("mtf15_up_trend") & green
    S["MTF9_30dn_15oversold_5rev"] = g("mtf30_dn_trend") & (rsi15 < 35) & (rsi15 > rsi15_prev) & green

    for name, mask in S.items():
        m = mask & base
        runner.run_mask(name, "mtf", m, meta={"condition": name, "tf": "5m+15m+30m"})
        runner.rows[-1]["month_pos_share"] = runner.month_pos_share(m)
    return runner.finalize()


def rsi14_rising(df: pd.DataFrame) -> np.ndarray:
    r = df["rsi_14"].to_numpy()
    return (pd.Series(r).diff(1) > 0).to_numpy()
