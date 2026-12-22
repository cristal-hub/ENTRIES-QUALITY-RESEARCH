# -*- coding: utf-8 -*-
"""Движок последовательного виртуального исполнения (ТЗ п.10, 12).

Модель:
- LONG только; одна открытая позиция по VKCO одновременно.
- Сигнал формируется после закрытия сигнальной свечи (decision_time).
- Вход - открытие следующей доступной 5m свечи (ts >= decision_time).
- SL: гэп -> исполнение по open; обычное касание -> по уровню; проскальзывание на стороне.
- TP: гэп вверх -> по open; касание -> по уровню.
- SL и TP в одной свече и порядок неизвестен -> консервативно: сначала SL.
- Trailing/BE: уровень рассчитывается по ЗАКРЫТЫМ свечам, активен со СЛЕДУЮЩЕЙ свечи.
- Breakeven учитывает комиссии и проскальзывание обеих сторон.
- Время/структура: выход по open следующей свечи.
- Все позиции закрываются внутри торгового дня (последняя свеча дня, по close).
- Без плеча; размер позиции ограничен капиталом, риском и лотом.
"""
import numpy as np
import pandas as pd

EXIT_REASONS = {
    "sl", "sl_gap", "tp", "tp_gap", "trail", "breakeven", "structure",
    "time_exit", "session_end",
}


class Engine:
    def __init__(self, df5, cost, capital_cfg, day_last_idx=None):
        """df5: реальные 5m свечи (наивные MSK), отсортированы.
        cost: dict(fee, slip). capital_cfg: dict(initial, risk_per_trade, lot)."""
        self.ts = df5["ts"].values.astype("datetime64[m]")
        self.o = df5["o"].values.astype(float)
        self.h = df5["h"].values.astype(float)
        self.l = df5["l"].values.astype(float)
        self.c = df5["c"].values.astype(float)
        self.n = len(df5)
        self.fee = cost["fee"]
        self.slip = cost["slip"]
        self.cap0 = capital_cfg["initial"]
        self.risk_pct = capital_cfg["risk_per_trade"]
        self.lot = capital_cfg.get("lot", 1)
        # граница дня: последний индекс каждого дня
        dates = df5["date"].values
        self.day_last = np.nonzero(np.concatenate([dates[1:] != dates[:-1], [True]]))[0]
        self.day_of = np.searchsorted(self.day_last, np.arange(self.n), side="left")
        # ATR(14) на 5m для трейлинга
        prev_c = np.concatenate([[np.nan], self.c[:-1]])
        tr = np.maximum(self.h - self.l, np.maximum(np.abs(self.h - prev_c), np.abs(self.l - prev_c)))
        tr[0] = self.h[0] - self.l[0]
        tr_s = pd.Series(tr)
        self.atr5 = tr_s.rolling(14, min_periods=14).mean().values

    # ---------- служебные ----------
    def _next_candle_after(self, t64):
        """Индекс первой 5m свечи с ts >= t64, либо None."""
        i = np.searchsorted(self.ts, t64, side="left")
        return int(i) if i < self.n else None

    def _be_price(self, entry_exec):
        # цена, при которой чистый результат = 0 с учётом комиссий и проскальзывания
        fee, slip = self.fee, self.slip
        return entry_exec * (1 + fee) / ((1 - slip) * (1 - fee))

    # ---------- основной прогон ----------
    def run(self, signals, exit_cfg, cand_id="?", strat_name="?", meta_regime=None):
        """signals: список dict с ключом decision_time (pd.Timestamp) и доп. полями.
        exit_cfg: dict с ключами:
          stop_kind: "atr"|"struct_level" (уровень задан в сигнале как initial_stop)
          initial_stop: float|None - если задан в сигнале, используется он
          atr_mult: float - если stop не задан в сигнале: SL = entry - atr5*mult
          tp_rr: float|None - TP = entry + rr*(entry-SL)
          trail: bool, trail_atr_mult: float
          breakeven_rr: float|None (триггер по close >= entry + rr*(entry-SL))
          structure_K: int|None - выход при close < min low последних K баров 5m
          hold_minutes: float|None - выход по времени
        Возвращает (trades, signal_status)."""
        trades = []
        status = []
        equity = self.cap0
        peak = equity
        pos = None  # dict текущей позиции
        sig_sorted = sorted(signals, key=lambda s: s["decision_time"])
        si = 0
        mfe = mae = 0.0
        max_close_since_entry = None

        for i in range(self.n):
            ts_i = self.ts[i]
            # --- trailing/breakeven/structure обновления активны для этой свечи (по закрытым ранее свечам)
            if pos is not None:
                j = i - 1
                if j >= 0:
                    pos["max_close"] = max(pos.get("max_close", pos["entry_raw"]), self.c[j])
                    # трейлинг по закрытой 5m свече j
                    if exit_cfg.get("trail") and not np.isnan(self.atr5[j]):
                        cand_stop = pos["max_close"] - exit_cfg.get("trail_atr_mult", 2.0) * self.atr5[j]
                        if cand_stop > pos["stop"] and cand_stop < self.c[j]:
                            pos["stop"] = float(cand_stop)
                            pos["stop_kind_now"] = "trail"
                    # breakeven по закрытию j
                    be_rr = exit_cfg.get("breakeven_rr")
                    if be_rr is not None and not pos.get("be_done") and self.c[j] >= pos["entry_raw"] + be_rr * pos["risk_unit"]:
                        be_price = self._be_price(pos["entry_exec"])
                        if be_price > pos["stop"]:
                            pos["stop"] = float(be_price)
                            pos["stop_kind_now"] = "breakeven"
                        pos["be_done"] = True
            # --- выход по времени / структуре: решаются на open этой свечи
            if pos is not None:
                time_due = exit_cfg.get("hold_minutes") is not None and \
                    ts_i >= pos["entry_ts64"] + np.timedelta64(int(round(exit_cfg["hold_minutes"] * 60)), "s")
                struct_hit = False
                if exit_cfg.get("structure_K"):
                    K = int(exit_cfg["structure_K"])
                    if i >= K + 1:
                        lowK = self.l[i - K - 1:i - 1].min()
                        # уровень строился по свечам ДО прошлой; сравниваем закрытие прошлой свечи
                        if self.c[i - 1] < lowK:
                            struct_hit = True
                if time_due:
                    self._close_pos(pos, i, self.o[i], "time_exit", trades)
                    equity = pos["equity_after"]
                    pos = None
                elif struct_hit:
                    self._close_pos(pos, i, self.o[i], "structure", trades)
                    equity = pos["equity_after"]
                    pos = None
            # --- входы, назначенные на эту свечу
            while si < len(sig_sorted):
                s = sig_sorted[si]
                d64 = np.datetime64(pd.Timestamp(s["decision_time"]), "m")
                if d64 > ts_i:
                    break
                # сигнал должен исполниться: эта свеча - первая с ts >= decision_time
                if pos is None:
                    last_of_day = self.day_last[self.day_of[i]] == i
                    if last_of_day:
                        status.append(self._sig_status(s, "no_exec_candle_day_end"))
                        si += 1
                        continue
                    stop0 = s.get("initial_stop")
                    if stop0 is None or (isinstance(stop0, float) and np.isnan(stop0)):
                        atr_i = self.atr5[i]
                        if np.isnan(atr_i):
                            status.append(self._sig_status(s, "no_atr"))
                            si += 1
                            continue
                        stop0 = self.o[i] - exit_cfg.get("atr_mult", 1.5) * atr_i
                    entry_raw = float(self.o[i])
                    entry_exec = entry_raw * (1 + self.slip)
                    stop_exec = stop0 * (1 - self.slip)
                    risk_unit = entry_raw - stop0
                    if risk_unit <= 0:
                        status.append(self._sig_status(s, "invalid_stop"))
                        si += 1
                        continue
                    risk_money = equity * self.risk_pct
                    afford = equity / (entry_exec * (1 + self.fee))
                    qty_raw = min(risk_money / (entry_exec - stop_exec), afford)
                    qty = int(qty_raw // self.lot * self.lot)
                    if qty < self.lot or qty <= 0:
                        status.append(self._sig_status(s, "no_size"))
                        si += 1
                        continue
                    cost_buy = qty * entry_exec * (1 + self.fee)
                    if cost_buy > equity + 1e-9:
                        status.append(self._sig_status(s, "no_size"))
                        si += 1
                        continue
                    tp = None
                    tp_rr = exit_cfg.get("tp_rr")
                    if tp_rr:
                        tp = entry_raw + tp_rr * risk_unit
                    pos = {
                        "cand_id": cand_id, "strat_name": strat_name,
                        "signal_time": pd.Timestamp(s["decision_time"]),
                        "signal_tf": s.get("signal_tf", ""), "context_tf": s.get("context_tf", ""),
                        "regime": s.get("regime", ""),
                        "i_entry": i, "entry_ts64": ts_i,
                        "entry_time": pd.Timestamp(ts_i),
                        "entry_raw": entry_raw, "entry_exec": entry_exec,
                        "stop0": float(stop0), "stop": float(stop0), "stop_kind_now": "sl",
                        "tp": tp, "qty": int(qty),
                        "risk_unit": float(risk_unit),
                        "equity_before": equity,
                        "mfe": 0.0, "mae": 0.0, "max_close": entry_raw,
                        "signal_meta": {k: v for k, v in s.items() if k not in ("decision_time",)},
                    }
                    status.append(self._sig_status(s, "filled"))
                    si += 1
                else:
                    status.append(self._sig_status(s, "position_open"))
                    si += 1
            # --- проверки выхода внутри этой свечи (после возможного входа)
            if pos is not None:
                exit_px, reason = None, None
                if self.o[i] <= pos["stop"]:
                    exit_px = self.o[i]
                    reason = "sl_gap" if pos["stop_kind_now"] == "sl" else pos["stop_kind_now"] + "_gap"
                elif self.l[i] <= pos["stop"]:
                    exit_px = pos["stop"]
                    reason = "sl" if pos["stop_kind_now"] == "sl" else pos["stop_kind_now"]
                elif pos["tp"] is not None:
                    if self.o[i] >= pos["tp"]:
                        exit_px, reason = self.o[i], "tp_gap"
                    elif self.h[i] >= pos["tp"]:
                        exit_px, reason = pos["tp"], "tp"
                last_of_day = self.day_last[self.day_of[i]] == i
                if exit_px is None and last_of_day:
                    exit_px, reason = self.c[i], "session_end"
                if exit_px is not None:
                    self._close_pos(pos, i, exit_px, reason, trades)
                    equity = pos["equity_after"]
                    pos = None
                else:
                    # обновление MFE/MAE внутри позиции
                    r = (self.h[i] - pos["entry_exec"]) / pos["entry_exec"]
                    pos["mfe"] = max(pos["mfe"], r)
                    rr = (self.l[i] - pos["entry_exec"]) / pos["entry_exec"]
                    pos["mae"] = min(pos["mae"], rr)
                    peak = max(peak, equity)
        # незакрытых позиций быть не должно (session_end гарантирован)
        for t in trades:
            t["drawdown_pct"] = t.get("drawdown_pct", 0.0)
        return pd.DataFrame(trades), pd.DataFrame(status)

    # ---------- helpers ----------
    def _close_pos(self, pos, i, px, reason, trades):
        fee, slip = self.fee, self.slip
        exit_raw = float(px)
        exit_exec = exit_raw * (1 - slip)
        qty = pos["qty"]
        gross = (exit_raw - pos["entry_raw"]) * qty
        slip_cost = (pos["entry_raw"] * slip + exit_raw * slip) * qty
        commission = fee * qty * (pos["entry_exec"] + exit_exec)
        net = gross - slip_cost - commission
        equity_after = pos["equity_before"] + net
        # MFE/MAE на момент выхода включают текущую свечу
        r_now_hi = (self.h[i] - pos["entry_exec"]) / pos["entry_exec"]
        r_now_lo = (self.l[i] - pos["entry_exec"]) / pos["entry_exec"]
        mfe = max(pos["mfe"], r_now_hi)
        mae = min(pos["mae"], r_now_lo)
        peak = max(pos["equity_before"], equity_after)
        dd = (max(0.0, peak - equity_after)) / peak if peak > 0 else 0.0
        trades.append({
            "candidate_id": pos["cand_id"], "strategy_name": pos["strat_name"],
            "signal_time": pos["signal_time"], "entry_time": pos["entry_time"],
            "exit_time": pd.Timestamp(self.ts[i]),
            "signal_timeframe": pos["signal_tf"], "context_timeframe": pos["context_tf"],
            "market_regime": pos["regime"],
            "entry_price": round(pos["entry_raw"], 4), "exit_price": round(exit_raw, 4),
            "quantity": qty,
            "initial_stop": round(pos["stop0"], 4), "final_stop": round(pos["stop"], 4),
            "take_profit": round(pos["tp"], 4) if pos["tp"] is not None else None,
            "exit_reason": reason,
            "gross_pnl": round(gross, 2), "commission": round(commission, 2),
            "slippage": round(slip_cost, 2), "net_pnl": round(net, 2),
            "gross_return_pct": round(gross / (qty * pos["entry_raw"]), 6),
            "net_return_pct": round(net / (qty * pos["entry_exec"]), 6),
            "holding_minutes": float((self.ts[i] - pos["entry_ts64"]) / np.timedelta64(1, "m")),
            "MAE_pct": round(mae, 6), "MFE_pct": round(mfe, 6),
            "equity_before": round(pos["equity_before"], 2),
            "equity_after": round(equity_after, 2),
            "drawdown_pct": round(dd, 6),
            "exit_price_exec": round(exit_exec, 4), "entry_price_exec": round(pos["entry_exec"], 4),
        })
        pos["equity_after"] = equity_after

    @staticmethod
    def _sig_status(s, st):
        return {"decision_time": s["decision_time"], "status": st,
                "signal_tf": s.get("signal_tf", ""), "cand_id": s.get("cand_id", "")}
