# -*- coding: utf-8 -*-
"""Управление стопами и защитными уровнями (варианты сопровождения A/B/C/D).

Общие правила для всех вариантов:
- ATR(14) для первоначального стопа фиксируется на момент формирования
  сигнала (закрытая 15-минутная свеча, на которой возник сигнал);
- стоп только повышается, никогда не снижается;
- новый стоп, рассчитанный по закрытой 15-минутной свече, действует только
  со следующей 5-минутной свечи;
- обновления выполняются только на закрытии 15-минутных свечей.

Вариант A — оригинальная идея друга (исправленная исполнимая интерпретация):
  SL0 = entry - 2*ATR; процентный трейлинг ступенями по МАКСИМАЛЬНОЙ
  благоприятной цене (max high закрытых 15m баров после входа), дистанция от
  этой максимальной цены: +0.8% -> 0.4%, +1.2% -> 0.8%, +1.8% -> 1.2%,
  +2.5% -> 1.8%; дополнительно ATR-трейлинг close - 1.5*ATR, активируется
  после первой положительной динамики цены относительно входа (первый
  закрытый 15m бар с close > цены входа). Фиксированного TP нет.
Вариант B — контрольный: SL = entry - 2*ATR, TP = entry + 3*ATR (ATR при
  входе), без трейлинга и без безубытка.
Вариант C — ATR-трейлинг: SL0 = entry - 2*ATR; после достижения
  положительного движения стоп подтягивается на 1.5*ATR от close; только
  повышается; TP нет.
Вариант D — SL + Breakeven + трейлинг: SL0 = entry - 2*ATR; при +1R
  активируется Breakeven (цена, покрывающая комиссии и проскальзывание
  выхода); при +1.5R активируется ATR-трейлинг 1.5*ATR от close.
"""
from __future__ import annotations

import math

VARIANTS = ("A", "B", "C", "D")


def round_up_to_tick(price: float, tick: float) -> float:
    """Округление ВВЕРХ до шага цены (консервативно для стопа)."""
    if tick <= 0:
        return price
    return math.ceil(round(price / tick, 9)) * tick


def breakeven_price(entry_price_eff: float, cfg: dict) -> float:
    """Цена продажи (базовая), при которой выручка покрывает расходы на вход:
    p*(1-комиссия)*(1-проскальзывание) = entry_eff*(1+комиссия).
    Округляется вверх до шага цены."""
    b = entry_price_eff * (1.0 + cfg["commission_buy"]) / \
        ((1.0 - cfg["commission_sell"]) * (1.0 - cfg["slippage_sell"]))
    return round_up_to_tick(b, cfg["min_price_increment"])


def initial_stop_price(entry_price_eff: float, atr0: float, cfg: dict) -> float:
    return entry_price_eff - cfg["atr_mult_initial_sl"] * atr0


def take_profit_price(entry_price_eff: float, atr0: float, cfg: dict) -> float:
    return entry_price_eff + cfg["atr_mult_tp"] * atr0


def new_position(entry_price_eff: float, atr0: float, variant: str, cfg: dict) -> dict:
    """Состояние позиции на момент входа."""
    pos = {
        "entry": entry_price_eff,
        "atr0": atr0,
        "stop": initial_stop_price(entry_price_eff, atr0, cfg),
        "stop_kind": "SL",
        "tp": take_profit_price(entry_price_eff, atr0, cfg) if variant == "B" else None,
        "highest_high15": entry_price_eff,   # макс. благоприятная цена (15m high, после входа)
        "atr_trail_on": False,
        "be_on": False,
        "trail_on": False,
        "variant": variant,
    }
    return pos


def update_stop(pos: dict, bar_close: float, bar_high: float, bar_atr: float,
                cfg: dict) -> dict:
    """Обновление стопа по ЗАКРЫТОЙ 15-минутной свече. Возвращает позицию;
    стоп может только вырасти."""
    entry = pos["entry"]
    v = pos["variant"]
    pos["highest_high15"] = max(pos["highest_high15"], bar_high)
    gain = pos["highest_high15"] / entry - 1.0
    # R — первоначальный денежный риск на акцию: вход .. первоначальный стоп
    r = cfg["atr_mult_initial_sl"] * pos["atr0"]

    candidates = []
    if v == "A":
        for thr, dist in cfg["pct_trail_steps"]:
            if gain >= thr:
                candidates.append((pos["highest_high15"] * (1.0 - dist), "TRAILING"))
        if not pos["atr_trail_on"] and bar_close > entry:
            pos["atr_trail_on"] = True
        if pos["atr_trail_on"]:
            candidates.append((bar_close - cfg["atr_mult_trail"] * bar_atr, "TRAILING"))
    elif v == "C":
        if not pos["atr_trail_on"] and bar_close > entry:
            pos["atr_trail_on"] = True
        if pos["atr_trail_on"]:
            candidates.append((bar_close - cfg["atr_mult_trail"] * bar_atr, "TRAILING"))
    elif v == "D":
        favorable = pos["highest_high15"] - entry
        if not pos["be_on"] and favorable >= cfg["be_trigger_r"] * r:
            pos["be_on"] = True
        if not pos["trail_on"] and favorable >= cfg["trail_trigger_r"] * r:
            pos["trail_on"] = True
        if pos["be_on"]:
            candidates.append((breakeven_price(entry, cfg), "BE"))
        if pos["trail_on"]:
            candidates.append((bar_close - cfg["atr_mult_trail"] * bar_atr, "TRAILING"))

    for price, kind in candidates:
        if price > pos["stop"]:
            pos["stop"] = price
            pos["stop_kind"] = kind
    return pos
