# -*- coding: utf-8 -*-
"""Торговые кандидаты Stage 5 (ТЗ п.9, 11): <=12, LONG, формальные правила.

Каждый кандидат = детерминированный фильтр над событиями соответствующей семьи.
Все пороги численно зафиксированы ДО прогона на OOS; выбор вариантов
сопровождения выполняется только на IS+VAL.

Варианты сопровождения (фиксированный набор, ТЗ п.11):
  BASE - только SL (базовое качество входа)
  A1/A15/A2/A3 - фиксированный SL + TP с R:R 1:1 / 1:1.5 / 1:2 / 1:3
  B  - SL + трейлинг (2 ATR5 по закрытым 5m свечам)
  C  - SL + безубыток при +1R (с учётом издержек) + трейлинг
  D  - SL + структурный выход (закрытие 5m ниже минимума последних 12x5m)
  E  - SL + временной выход 90 минут
"""
import numpy as np
import pandas as pd

EXIT_VARIANTS = {
    "BASE": dict(),
    "A1": dict(tp_rr=1.0),
    "A15": dict(tp_rr=1.5),
    "A2": dict(tp_rr=2.0),
    "A3": dict(tp_rr=3.0),
    "B": dict(trail=True, trail_atr_mult=2.0),
    "C": dict(trail=True, trail_atr_mult=2.0, breakeven_rr=1.0),
    "D": dict(structure_K=12),
    "E": dict(hold_minutes=90),
}

CANDIDATE_SPECS = [
    # (id, name, family, direction, tf, доп. фильтр по колонке/значению, гипотеза, описание стопа)
    ("C01", "impulse_dry_pullback_15m", "H1_impulse_pullback", "up", 15, None,
     "H1: импульс -> неглубокий откат (25-65%) на сухом объёме (rvol<1.0)",
     "структурный: минимум импульса+отката - 0.2*ATR15"),
    ("C02", "range_breakout_30m", "H2_range_breakout", "up", 30, None,
     "H2: сжатие диапазона (ширина<=2 ATR20, сжатие ATR5<ATR20 или сухой объём) -> пробой вверх",
     "структурный: середина диапазона"),
    ("C03", "range_breakout_15m", "H2_range_breakout", "up", 15, None,
     "H2 на 15m: аналогично C02",
     "структурный: середина диапазона"),
    ("C04", "breakout_retest_15m", "H3_retest_retest", "up", 15, None,
     "H3: пробой (H2 15m) -> ретест уровня -> закрытие выше уровня",
     "структурный: минимум бара ретеста - 0.1*ATR15"),
    ("C05", "false_breakout_reclaim_15m", "H4_false_breakout", "up", 15, None,
     "H4: пробой 20-барного минимума -> возврат выше уровня за 3 бара",
     "структурный: минимум ложного пробоя - 0.1*ATR15"),
    ("C06", "false_breakout_reclaim_30m", "H4_false_breakout", "up", 30, None,
     "H4 на 30m: аналогично C05",
     "структурный: минимум ложного пробоя - 0.1*ATR30"),
    ("C07", "capitulation_stabilization_30m", "H5_capitulation", "up", 30, None,
     "H5: падение >=2.5 ATR -> 3 бара без новых минимумов, прогресс<50%",
     "структурный: минимум падения - 0.2*ATR30"),
    ("C08", "morning_impulse_continuation", "H6_morning_impulse", "up", 5, None,
     "H6: утренний диапазон >=0.8%, закрытие в верхних 25% диапазона",
     "структурный: минимум утра - 10% утреннего диапазона"),
    ("C09", "impulse_pullback_15m_1h_up", "H1_impulse_pullback", "up", 15,
     ("h1h_trend", "up"),
     "H1 15m + фильтр H7: часовой тренд вверх (наклон SMA60 >= 0.5 ATR1H)",
     "как C01"),
    ("C10", "vol_expansion_15m", "H8_vol_expansion", "up", 15, None,
     "H8: бар с диапазоном >=1.8 ATR, rvol>=1.5, закрытие в верхних 30% бара",
     "структурный: середина бар-расширения"),
    ("C11", "range_breakout_1h", "H2_range_breakout", "up", 60, None,
     "H2 на 1H: аналогично C02 на часовом ТФ",
     "структурный: середина диапазона"),
    ("C12", "failed_down_breakout_reclaim_15m", "H3_retest_failed", "down", 15, None,
     "H3 (зеркально): неудачный ретест СНИЗУ пробитого диапазона - цена вернулась выше уровня",
     "структурный: нижняя граница диапазона - 0.2*ATR15"),
]


def build_signals(events):
    """Из событий строит сигналы кандидатов. Возвращает dict cand_id -> список сигналов."""
    sig = {}
    for cid, name, fam, direction, tf, filt, hyp, stop_desc in CANDIDATE_SPECS:
        sub = events[(events["family"] == fam) & (events["direction"] == direction)]
        if tf is not None:
            sub = sub[sub["tf"] == tf]
        if filt is not None:
            col, val = filt
            sub = sub[sub[col] == val]
        sub = sub[sub["entry_ref"].notna()].drop_duplicates(subset=["decision_time"])
        signals = []
        for _, ev in sub.iterrows():
            stop = ev.get("initial_stop")
            if stop is None or (isinstance(stop, float) and np.isnan(stop)):
                continue
            signals.append({
                "decision_time": ev["decision_time"],
                "initial_stop": float(stop),
                "signal_tf": tf,
                "context_tf": 60 if cid in ("C09",) else (tf if tf != 5 else 15),
                "regime": ev.get("regime", ""),
                "cand_id": cid,
                "strategy_name": name,
                "day": ev["day"],
            })
        signals.sort(key=lambda x: x["decision_time"])
        sig[cid] = signals
    return sig


def candidate_meta():
    return [
        {"candidate_id": cid, "strategy_name": name, "hypothesis_family": fam,
         "direction": direction, "signal_tf": tf,
         "extra_filter": f"{filt[0]}=={filt[1]}" if filt else "нет",
         "market_hypothesis": hyp, "stop_rule": stop_desc,
         "context_tf": 60 if cid == "C09" else (tf if tf != 5 else 15),
         "entry_rule": "open следующей доступной 5m свечи после закрытия сигнального бара",
         "cancel_rule": "нет допустимой 5m свечи исполнения до конца дня; уже открытая позиция",
         "time_limit": "закрытие по последней 5m свече дня (без переноса через ночь)"}
        for cid, name, fam, direction, tf, filt, hyp, stop_desc in CANDIDATE_SPECS
    ]


def select_variant(variant_stats, min_trades=30):
    """Выбор варианта сопровождения на IS+VAL: максимальная средняя чистая доходность
    сделки при достаточном числе сделок; при недостатке сделок - BASE."""
    ok = variant_stats[variant_stats["n_trades"] >= min_trades]
    pool = ok if len(ok) else variant_stats
    if len(pool) == 0:
        return "BASE"
    row = pool.sort_values("avg_net_ret_per_trade", ascending=False).iloc[0]
    return row["variant"]
