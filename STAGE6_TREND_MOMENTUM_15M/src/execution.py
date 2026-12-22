# -*- coding: utf-8 -*-
"""Причинная модель исполнения Stage 6 (LONG, внутридневная, без плеча).

Хронология обработки каждой 5-минутной свечи (ТЗ п.5.4):
  1) применяются новые стопы, рассчитанные по ЗАКРЫТЫМ 15m барам
     (действуют со следующей свечи);
  2) проверяются активные защитные уровни: сначала гэп по open, затем
     касания внутри свечи; принудительное закрытие сессии — по open свечи,
     открывшейся в session_close_msk (23:45) или позже;
  3) свеча закрывается; сигналы, чей 15m бар закрылся не позже открытия
     текущей свечи, исполняются по открытию ЭТОЙ свечи (первое доступное
     открытие после закрытия сигнального бара; вход по цене закрытия
     сигнальной свечи запрещён).

Консервативные правила:
- гэп через стоп -> исполнение по open (без гарантии стоп-цены);
- одновременное достижение SL и TP в одной свече -> сначала SL, случай
  считается в diag["ambiguous_sltp"];
- после выхода на свече повторный вход на той же свече невозможен;
- сигнал с закрытием >= entry_cancel_after_msk (23:45) не исполняется;
- позиции не переносятся через ночь: если день кончился раньше правила
  сессии, выход по open последней свечи дня (fallback, counted).

Издержки: buy: цена = open*1.0002, комиссия 0.05% от оборота; sell:
цена = база*0.9998, комиссия 0.05% от оборота. Издержки считаются точно
по каждой стороне, а не вычитанием фиксированного процента из результата.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from risk_management import (breakeven_price, initial_stop_price, new_position,
                             take_profit_price, update_stop)

EXIT_REASON_BY_KIND = {"SL": "SL", "BE": "BE", "TRAILING": "TRAILING"}


def run_backtest(exec5: pd.DataFrame, sig15: pd.DataFrame, sig_mask: np.ndarray,
                 entry_cfg: str, variant: str, cfg: dict,
                 collect_stop_history: bool = False):
    """Запуск одного комбинационного бэктеста.

    exec5 : DataFrame [dt, open, high, low, close, volume] — 5m свечи (naive MSK).
    sig15 : DataFrame [dt, bar_close_time, close, high, atr14, rsi14, adx14,
            sma9, sma21, sma100, vol_ma20, volume] — 15m свечи с индикаторами.
    sig_mask : bool[len(sig15)] — бар i формирует сигнал.
    Возвращает (trades, equity, diag).
    """
    cap = cfg["capital"]
    lot = int(cfg["lot"])
    comm_b, comm_s = cfg["commission_buy"], cfg["commission_sell"]
    slip_b, slip_s = cfg["slippage_buy"], cfg["slippage_sell"]
    tick = cfg["min_price_increment"]

    session_close_min = _hhmm_to_min(cfg["session_close_msk"])
    cancel_after_min = _hhmm_to_min(cfg["entry_cancel_after_msk"])

    e_dt = exec5["dt"].values                     # datetime64[ns], naive MSK
    e_o = exec5["open"].values.astype(float)
    e_h = exec5["high"].values.astype(float)
    e_l = exec5["low"].values.astype(float)
    e_day = e_dt.astype("datetime64[D]").astype(int)
    e_tod = ((e_dt - e_dt.astype("datetime64[D]")).astype(
        "timedelta64[m]").astype(int))
    e_ts = list(exec5["dt"])                      # Timestamps для журнала

    s_dt = sig15["dt"].values
    s_close = sig15["close"].values.astype(float)
    s_high = sig15["high"].values.astype(float)
    s_atr = sig15["atr14"].values.astype(float)
    s_close_time = sig15["bar_close_time"].values

    sig_idx = np.where(sig_mask)[0]
    sig_events = [(pd.Timestamp(s_close_time[i]), int(i)) for i in sig_idx]
    sig_events.sort(key=lambda x: x[0])

    trades, equity = [], []
    diag = {"n_signals": len(sig_events), "repeat_signals": 0,
            "entries_taken": 0, "cancelled_session_end": 0,
            "skipped_capital": 0, "ambiguous_sltp": 0, "gap_sl_exits": 0,
            "session_closes": 0, "fallback_session_closes": 0,
            "entry_skipped_after_exit": 0}
    cash = cap
    pos = None
    last_exit_time = None
    si = 0
    ji = 0                                        # указатель 15m закрытий
    cur_day = int(e_day[0]) if len(e_day) else None
    last_open_of_day, last_ts_of_day = None, None
    trade_counter = 0

    def close_pos(i, base_price, reason, fallback=False):
        nonlocal cash, pos, last_exit_time, trade_counter
        exit_eff = base_price * (1.0 - slip_s)
        turnover_out = pos["qty"] * exit_eff
        comm_out = comm_s * turnover_out
        cash_new = cash + turnover_out - comm_out
        # net = выручка выхода (минус комиссия) минус полные затраты на вход
        net = (turnover_out - comm_out) - (pos["turnover_in"] + pos["comm_in"])
        cash = cash_new
        gross = (base_price - pos["entry_raw"]) * pos["qty"]
        mfe_ps = pos["mfe"] - pos["entry"]
        mae_ps = pos["mae"] - pos["entry"]
        risk_ps = pos["entry"] - pos["initial_stop"]
        t = {
            "trade_id": trade_counter + 1,
            "ticker": cfg["ticker"],
            "entry_config": entry_cfg,
            "exit_config": variant,
            "signal_time": pos["signal_time"],
            "entry_time": pos["entry_time"],
            "exit_time": e_ts[i],
            "entry_price_raw": pos["entry_raw"],
            "entry_price": pos["entry"],
            "exit_price_raw": base_price,
            "exit_price": exit_eff,
            "quantity": pos["qty"],
            "lots": pos["qty"] // lot,
            "initial_atr": pos["atr0"],
            "initial_stop": pos["initial_stop"],
            "final_stop": pos["stop"],
            "take_profit": pos["tp"] if pos["tp"] is not None else np.nan,
            "entry_commission": pos["comm_in"],
            "exit_commission": comm_out,
            "entry_slippage": (pos["entry"] - pos["entry_raw"]) * pos["qty"],
            "exit_slippage": (exit_eff - base_price) * pos["qty"],
            "gross_pnl": gross,
            "net_pnl": net,
            "return_pct": net / (pos["turnover_in"] + pos["comm_in"]) * 100.0,
            "initial_risk": risk_ps,
            "result_r": net / (risk_ps * pos["qty"]) if risk_ps > 0 else np.nan,
            "exit_reason": reason,
            "holding_minutes": (e_ts[i] - pos["entry_time"]).total_seconds() / 60.0,
            "maximum_favorable_excursion": mfe_ps,
            "maximum_adverse_excursion": mae_ps,
            "adx_at_entry": pos["adx"], "rsi_at_entry": pos["rsi"],
            "atr_at_entry": pos["atr0"], "volume_ratio": pos["vol_ratio"],
            "sma9": pos["sma9"], "sma21": pos["sma21"], "sma100": pos["sma100"],
            "breakeven_activated": pos["be_on"],
            "trailing_activated": pos["atr_trail_on"] or pos["trail_on"],
            "session_close_fallback": fallback,
            "cash_after": cash,
        }
        if collect_stop_history:
            t["stop_history"] = list(pos["stop_history"])
        trades.append(t)
        equity.append((e_ts[i], cash))
        trade_counter += 1
        last_exit_time = e_ts[i]
        pos = None

    for i in range(len(e_dt)):
        dt_i, o, h, l = e_dt[i], e_o[i], e_h[i], e_l[i]
        day_i, tod_i = int(e_day[i]), int(e_tod[i])

        # --- переход на новый торговый день: закрыть "зависшую" позицию ---
        if day_i != cur_day:
            if pos is not None:
                # выход по open последней свечи предыдущего дня (цена была
                # известна в этот момент; позиция не переносится через ночь)
                idx_prev = i - 1
                close_pos(idx_prev, e_o[idx_prev], "SESSION_CLOSE", fallback=True)
                diag["fallback_session_closes"] += 1
                diag["session_closes"] += 1
            cur_day = day_i
            last_open_of_day, last_ts_of_day = None, None

        # --- 1) новые стопы из закрытых 15m баров (действуют со этой свечи) ---
        while ji < len(s_dt) and s_close_time[ji] <= dt_i:
            if pos is not None:
                update_stop(pos, float(s_close[ji]), float(s_high[ji]),
                            float(s_atr[ji]), cfg)
                if collect_stop_history:
                    pos["stop_history"].append(
                        (pd.Timestamp(s_close_time[ji]), pos["stop"], pos["stop_kind"]))
            ji += 1

        # --- 2) защитные уровни и принудительное закрытие сессии ---
        if pos is not None:
            pos["mfe"] = max(pos["mfe"], h)
            pos["mae"] = min(pos["mae"], l)
            if tod_i >= session_close_min:
                close_pos(i, o, "SESSION_CLOSE")
                diag["session_closes"] += 1
            else:
                stop = pos["stop"]
                tp = pos["tp"]
                exited = False
                if o <= stop:                              # гэп вниз через стоп
                    close_pos(i, o, EXIT_REASON_BY_KIND[pos["stop_kind"]])
                    diag["gap_sl_exits"] += 1
                    exited = True
                elif l <= stop:                            # касание стопа внутри свечи
                    if tp is not None and h >= tp:
                        diag["ambiguous_sltp"] += 1
                    close_pos(i, stop, EXIT_REASON_BY_KIND[pos["stop_kind"]])
                    exited = True
                elif tp is not None and o >= tp:           # гэп вверх через TP
                    close_pos(i, o, "TP")
                    exited = True
                elif tp is not None and h >= tp:
                    close_pos(i, tp, "TP")
                    exited = True
                if exited:
                    continue

        # --- 3) сигналы, закрытые не позже открытия текущей свечи ---
        while si < len(sig_events) and sig_events[si][0] <= dt_i:
            sig_t, bidx = sig_events[si]
            si += 1
            if tod_i >= cancel_after_min:
                diag["cancelled_session_end"] += 1
                continue
            if pos is not None:
                diag["repeat_signals"] += 1
                continue
            if last_exit_time is not None and sig_t <= last_exit_time:
                # сигнальный бар закрылся до выхода из предыдущей позиции —
                # повторный вход возможен только по НОВОМУ сигнальному бару
                diag["repeat_signals"] += 1
                continue
            # --- вход по открытию текущей свечи (от текущего остатка) ---
            entry_raw = float(o)
            entry_eff = entry_raw * (1.0 + slip_b)
            turnover_full = lot * entry_eff * (1.0 + comm_b)
            lots = int(cash // turnover_full) if turnover_full > 0 else 0
            qty = lots * lot
            if qty <= 0:
                diag["skipped_capital"] += 1
                continue
            turnover_in = qty * entry_eff
            comm_in = comm_b * turnover_in
            cash_new = cash - turnover_in - comm_in
            if cash_new < 0:                               # защита от отрицательного остатка
                diag["skipped_capital"] += 1
                continue
            cash = cash_new
            atr0 = float(s_atr[bidx])
            p = new_position(entry_eff, atr0, variant, cfg)
            p.update({
                "qty": qty, "entry_raw": entry_raw, "signal_time": sig_t,
                "entry_time": e_ts[i], "turnover_in": turnover_in,
                "comm_in": comm_in, "mfe": h, "mae": l,
                "initial_stop": p["stop"],
                "adx": float(s_adx := sig15["adx14"].values[bidx]),
                "rsi": float(sig15["rsi14"].values[bidx]),
                "vol_ratio": float(sig15["volume"].values[bidx] /
                                   sig15["vol_ma20"].values[bidx])
                if sig15["vol_ma20"].values[bidx] > 0 else np.nan,
                "sma9": float(sig15["sma9"].values[bidx]),
                "sma21": float(sig15["sma21"].values[bidx]),
                "sma100": float(sig15["sma100"].values[bidx]),
                "stop_history": [(sig_t, p["stop"], "SL")],
            })
            pos = p
            diag["entries_taken"] += 1
            # --- проверка стопа/TP на остатке той же входной свечи ---
            stop = pos["stop"]
            tp = pos["tp"]
            if l <= stop:
                if tp is not None and h >= tp:
                    diag["ambiguous_sltp"] += 1
                close_pos(i, stop, EXIT_REASON_BY_KIND[pos["stop_kind"]])
            elif tp is not None and h >= tp:
                close_pos(i, tp, "TP")

        last_open_of_day, last_ts_of_day = o, e_ts[i]

    # конец данных: закрыть зависшую позицию по open последней свечи
    if pos is not None:
        idx_last = len(e_dt) - 1
        close_pos(idx_last, e_o[idx_last], "SESSION_CLOSE", fallback=True)
        diag["fallback_session_closes"] += 1
        diag["session_closes"] += 1

    return trades, equity, diag


def _hhmm_to_min(s: str) -> int:
    hh, mm = s.split(":")
    return int(hh) * 60 + int(mm)
