# -*- coding: utf-8 -*-
"""Модель виртуального исполнения (ТЗ, раздел 11) и исследование сопровождения (раздел 10).

Правила исполнения:
- сигнал формируется только по закрытию свечи t;
- вход — не ранее открытия свечи t+1 (open[t+1]);
- комиссия 0.05% на сторону, базовое проскальзывание 0.02% на сторону
  (эффективная цена покупки выше, продажи ниже);
- если защитный уровень и цель достижимы внутри одной свечи — консервативно
  предполагается, что первым достигается неблагоприятный уровень (стоп);
- гэп-открытие: если открытие свечи хуже стоп-уровня, исполнение по открытию;
- выход по обратному сигналу и по времени — по закрытию свечи;
- только LONG без плеча; уровень лота учитывается через security_info (исследование ведётся
  в долях цены, лот не влияет на процентные результаты).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.statistics import side_cost


def entry_cost(c_side: float) -> float:
    return c_side


def simulate_trades(df: pd.DataFrame, signal_idx: np.ndarray, rule: dict, c_side: float,
                    max_bars: int = 120) -> pd.DataFrame:
    """Симуляция сделок по набору правил выхода.

    rule:
      sl (float|None), tp (float|None), trail_atr (float|None), trail_pct (float|None),
      breakeven_at (float|None), time_bars (int|None), opposite_mask (pd.Series|None)
    Возвращает DataFrame сделок.
    """
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    dt = df["datetime"].to_numpy()
    atr_arr = df["atr_14"].to_numpy(dtype=float) if "atr_14" in df.columns else np.full(len(df), np.nan)
    opp = rule.get("opposite_mask")
    opp_arr = opp.to_numpy(dtype=bool) if opp is not None else None
    n = len(df)
    rows = []
    for si in signal_idx:
        ei = si + 1
        if ei >= n or not np.isfinite(o[ei]):
            continue
        entry = o[ei]
        eff_buy = entry * (1.0 + c_side)
        stop = entry * (1.0 + rule["sl"]) if rule.get("sl") is not None else None
        target = entry * (1.0 + rule["tp"]) if rule.get("tp") is not None else None
        trail_atr = rule.get("trail_atr")
        trail_pct = rule.get("trail_pct")
        be_at = rule.get("breakeven_at")
        be_on = False
        be_activated_at = None
        time_bars = rule.get("time_bars")
        hh = entry  # максимум с момента входа
        exit_i = None
        exit_price = None
        reason = None
        atr0 = atr_arr[si] if np.isfinite(atr_arr[si]) else np.nan
        j = ei
        last_j = min(n - 1, ei + (int(time_bars) if time_bars else max_bars) - 1)
        while j <= last_j:
            # 1) защитный уровень (консервативно — первым)
            cur_stop = stop
            if cur_stop is None and not be_on:
                # трейлинг рассчитывается по данным до начала текущей свечи
                if trail_atr is not None and np.isfinite(atr0):
                    cur_stop = hh - trail_atr * atr0
                elif trail_pct is not None:
                    cur_stop = hh * (1.0 - trail_pct)
            if be_on:
                cur_stop = stop  # стоп перенесён в безубыток
            if cur_stop is not None and l[j] <= cur_stop:
                exit_price = o[j] if o[j] <= cur_stop else cur_stop
                exit_i = j
                reason = "sl_trail_be" if (be_on or trail_atr is not None or trail_pct is not None) else "sl"
                break
            # 2) цель
            if target is not None and h[j] >= target:
                exit_price = o[j] if o[j] >= target else target
                exit_i = j
                reason = "tp"
                break
            # 3) обновление максимума и активация breakeven (для следующей свечи)
            hh = max(hh, h[j])
            if be_at is not None and not be_on and h[j] >= entry * (1.0 + be_at):
                be_on = True
                be_activated_at = j
                stop = max(stop, entry) if stop is not None else entry
            # 4) выход по обратному сигналу (по закрытию)
            if opp_arr is not None and opp_arr[j]:
                exit_price = c[j]
                exit_i = j
                reason = "opposite"
                break
            # 5) выход по времени
            if time_bars is not None and j - ei + 1 >= time_bars:
                exit_price = c[j]
                exit_i = j
                reason = "time"
                break
            j += 1
        if exit_i is None:
            exit_i = last_j
            exit_price = c[last_j]
            reason = "end_of_data"
        eff_sell = exit_price * (1.0 - c_side)
        net = eff_sell / eff_buy - 1.0
        mfe_gross = h[ei: exit_i + 1].max() / entry - 1.0
        mae_gross = l[ei: exit_i + 1].min() / entry - 1.0
        rows.append({
            "signal_idx": int(si),
            "datetime_signal": dt[si],
            "datetime_entry": dt[ei],
            "entry": entry,
            "exit": exit_price,
            "exit_datetime": dt[exit_i],
            "bars_held": int(exit_i - ei + 1),
            "net_ret": net,
            "gross_mfe": mfe_gross,
            "gross_mae": mae_gross,
            "reason": reason,
            "breakeven_used": bool(be_on),
        })
    return pd.DataFrame(rows)


def exit_variants(cfg: dict) -> list:
    """Предопределённые варианты защитных уровней (ТЗ раздел 10): без подбора по финальной выборке."""
    variants = []
    for sl in (-0.005, -0.01, -0.015, -0.02):
        variants.append({"name": f"SL {sl*100:.1f}%", "rule": {"sl": sl}})
    for tp in (0.01, 0.02, 0.03):
        variants.append({"name": f"TP +{tp*100:.0f}%", "rule": {"tp": tp, "time_bars": 120}})
    variants += [
        {"name": "TP1/SL0.5", "rule": {"tp": 0.01, "sl": -0.005}},
        {"name": "TP2/SL1", "rule": {"tp": 0.02, "sl": -0.01}},
        {"name": "TP3/SL1.5", "rule": {"tp": 0.03, "sl": -0.015}},
        {"name": "Trailing 1 ATR", "rule": {"trail_atr": 1.0, "time_bars": 120}},
        {"name": "Trailing 2 ATR", "rule": {"trail_atr": 2.0, "time_bars": 120}},
        {"name": "Trailing 3 ATR", "rule": {"trail_atr": 3.0, "time_bars": 120}},
        {"name": "Trailing 1%", "rule": {"trail_pct": 0.01, "time_bars": 120}},
        {"name": "Trailing 2%", "rule": {"trail_pct": 0.02, "time_bars": 120}},
        {"name": "BE +0.5% / SL -1%", "rule": {"sl": -0.01, "breakeven_at": 0.005, "time_bars": 120}},
        {"name": "BE +1% / SL -1%", "rule": {"sl": -0.01, "breakeven_at": 0.01, "time_bars": 120}},
        {"name": "Time 10", "rule": {"time_bars": 10}},
        {"name": "Time 20", "rule": {"time_bars": 20}},
        {"name": "Time 30", "rule": {"time_bars": 30}},
        {"name": "Time 60", "rule": {"time_bars": 60}},
        # масштаб 5-минутного таймфрейма (Stage 2)
        {"name": "SL -0.3%", "rule": {"sl": -0.003, "time_bars": 120}},
        {"name": "SL -0.5%", "rule": {"sl": -0.005, "time_bars": 120}},
        {"name": "TP +0.5%", "rule": {"tp": 0.005, "time_bars": 120}},
        {"name": "TP +1%", "rule": {"tp": 0.01, "time_bars": 120}},
        {"name": "TP0.5/SL0.3", "rule": {"tp": 0.005, "sl": -0.003}},
        {"name": "TP1/SL0.5", "rule": {"tp": 0.01, "sl": -0.005}},
        {"name": "Trailing 0.5 ATR", "rule": {"trail_atr": 0.5, "time_bars": 120}},
        {"name": "Trailing 1 ATR (5m)", "rule": {"trail_atr": 1.0, "time_bars": 120}},
        {"name": "Trailing 0.5%", "rule": {"trail_pct": 0.005, "time_bars": 120}},
        {"name": "BE +0.3% / SL -0.5%", "rule": {"sl": -0.005, "breakeven_at": 0.003, "time_bars": 120}},
    ]
    return variants


def aggregate_trades(tr: pd.DataFrame) -> dict:
    if tr is None or len(tr) == 0:
        return {"n": 0}
    return {
        "n": int(len(tr)),
        "mean_net": float(tr["net_ret"].mean()),
        "median_net": float(tr["net_ret"].median()),
        "win_rate": float((tr["net_ret"] > 0).mean()),
        "mean_bars": float(tr["bars_held"].mean()),
        "mean_mfe": float(tr["gross_mfe"].mean()),
        "mean_mae": float(tr["gross_mae"].mean()),
        "p_profit_then_loss": float(((tr["gross_mfe"] >= 0.01) & (tr["net_ret"] < 0)).mean()),
    }
