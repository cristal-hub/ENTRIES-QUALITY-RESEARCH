# -*- coding: utf-8 -*-
"""Тесты управления рисками Stage 6 (ТЗ п.13: T16, T18, правила стопов)."""
from __future__ import annotations

import numpy as np

from helpers import CFG, cfg_mod
from risk_management import (breakeven_price, initial_stop_price, new_position,
                             round_up_to_tick, take_profit_price, update_stop)


# ------------------------------------------------------- T16 стоп не снижается
def test_t16_stop_never_decreases():
    c = CFG
    pos = new_position(entry_price_eff=100.02, atr0=1.0, variant="A", cfg=c)
    stops = [pos["stop"]]
    bars = [
        (close, high, atr)
        for close, high, atr in [
            (101.0, 101.5, 1.0),    # +1.48% -> шаг 0.8%: стоп = 101.5*0.996
            (103.0, 104.0, 1.0),    # +3.98% -> шаг 2.5%: стоп = 104*0.982
            (99.0, 99.5, 1.0),      # откат: кандидаты ниже текущего стопа
            (95.0, 96.0, 1.0),      # сильный откат: стоп обязан остаться
        ]
    ]
    for close, high, atr in bars:
        update_stop(pos, close, high, atr, c)
        stops.append(pos["stop"])
    for a, b in zip(stops, stops[1:]):
        assert b >= a - 1e-12, "стоп снизился"
    assert pos["stop"] >= 104.0 * 0.982 - 1e-9


# ------------------------------------------------------- T18 безубыток с издержками
def test_t18_breakeven_covers_costs():
    c = CFG
    entry = 100.0 * (1 + c["slippage_buy"])          # 100.02
    be = breakeven_price(entry, c)
    # продажа по BE: выручка >= расход на вход (комиссии и проскальзывание учтены)
    proceeds = be * (1 - c["slippage_sell"]) * (1 - c["commission_sell"])
    cost = entry * (1 + c["commission_buy"])
    assert proceeds >= cost - 1e-9
    assert be >= entry                                # BE не ниже входа
    # округление вверх до шага цены
    assert round_up_to_tick(100.1401, 0.05) == 100.15
    assert round_up_to_tick(100.15, 0.05) == 100.15


# ------------------------------------------------------- варианты: инициализация
def test_variants_initialization():
    c = CFG
    entry = 100.02
    p = new_position(entry, 1.0, "B", c)
    assert np.isclose(p["stop"], entry - 2.0) and np.isclose(p["tp"], entry + 3.0)
    p = new_position(entry, 1.0, "A", c)
    assert p["tp"] is None and not p["atr_trail_on"]
    p = new_position(entry, 1.0, "C", c)
    assert p["tp"] is None and not p["atr_trail_on"]
    p = new_position(entry, 1.0, "D", c)
    assert p["tp"] is None and not p["be_on"] and not p["trail_on"]
    # ATR фиксирован на момент сигнала, стоп не пересчитывается от нового ATR
    assert np.isclose(initial_stop_price(entry, 1.0, c), entry - 2.0 * 1.0)
    assert np.isclose(take_profit_price(entry, 1.0, c), entry + 3.0 * 1.0)


# ------------------------------------------------------- вариант D: BE и трейлинг по R
def test_variant_d_be_and_trailing_activation():
    c = CFG
    entry = 100.02
    pos = new_position(entry, 1.0, "D", cfg_mod())   # R = 2.0
    be = breakeven_price(entry, c)
    # +1R (high 102.2 >= entry+2=102.02): активируется BE
    update_stop(pos, 102.0, 102.2, 1.0, c)
    assert pos["be_on"] and pos["stop"] >= be - 1e-9
    assert not pos["trail_on"]
    # +1.5R (high 103.2 >= entry+3=103.02): активируется ATR-трейлинг
    update_stop(pos, 103.0, 103.2, 0.5, c)
    assert pos["trail_on"]
    expected_trail = 103.0 - 1.5 * 0.5               # 102.25
    assert np.isclose(pos["stop"], max(be, expected_trail), atol=1e-9)


# ------------------------------------------------------- вариант A: ATR-трейлинг активация
def test_variant_a_atr_trail_activation_after_positive_move():
    c = CFG
    entry = 100.02
    pos = new_position(entry, 1.0, "A", c)
    # первое движение ВНИЗ: трейлинг не активируется
    update_stop(pos, 99.5, 99.8, 1.0, c)
    assert not pos["atr_trail_on"]
    # первое движение ВВЕРХ (close > входа): активируется
    update_stop(pos, 100.5, 100.9, 0.8, c)
    assert pos["atr_trail_on"]
    assert pos["stop"] >= 100.5 - 1.5 * 0.8 - 1e-9
    # максимум благоприятной цены учитывается от high закрытых 15m баров
    assert pos["highest_high15"] == 100.9


# ------------------------------------------------------- вариант C: трейлинг от close
def test_variant_c_trail_only_up():
    c = CFG
    pos = new_position(100.02, 1.0, "C", c)
    update_stop(pos, 101.0, 101.4, 1.0, c)
    s1 = pos["stop"]
    assert s1 >= 101.0 - 1.5 * 1.0 - 1e-9
    update_stop(pos, 100.0, 100.4, 1.0, c)            # откат
    assert pos["stop"] == s1                          # не снижается
