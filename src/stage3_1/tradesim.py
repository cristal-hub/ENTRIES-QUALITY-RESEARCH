# -*- coding: utf-8 -*-
"""Последовательный симулятор виртуальных сделок (ТЗ Stage 3.1 разд. 8, Stage 4 разд. 19-20).

Правила (общие, зафиксированы до расчёта):
- сигнал формируется по закрытию свечи-сигнала t;
- вход по open следующей доступной свечи того же дня (t+1); если следующей свечи нет
  (конец дня) - сделка не открывается;
- только одна открытая позиция; пересекающиеся сигналы пропускаются;
- издержки на обе стороны: покупка по open*(1+c_side), продажа по exit*(1-c_side);
- консервативная внутрисвечная неопределённость: если стоп достижим в свече - выход по стопу
  (при гэпе вниз - по open, если open хуже стопа); стоп проверяется раньше ограничения по времени;
- позиции не переходят через ночь (только интрадей).

Варианты выхода:
- time: выход по close бара, отстоящего от сигнала на kb баров (H минут / 5);
- stop: стоп = entry*(1 - mult*ATR%/100... по доле atr_pct сигнальной свечи); если стоп не
  достигнут до конца дня - выход по close последней свечи дня;
- stop_time: стоп + ограничение времени H минут (что наступит раньше).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate(df: pd.DataFrame, sig_idx: np.ndarray, exit_spec: dict, c_side: float,
             date_arr: np.ndarray | None = None, o_arr: np.ndarray | None = None,
             h_arr: np.ndarray | None = None, l_arr: np.ndarray | None = None,
             c_arr: np.ndarray | None = None, atr_pct_arr: np.ndarray | None = None) -> pd.DataFrame:
    """Последовательная симуляция сделок по списку индексов сигнальных баров.

    exit_spec:
      {"mode": "time", "H": 30}
      {"mode": "stop", "mult": 1.0}
      {"mode": "stop_time", "mult": 1.0, "H": 30}
    Возвращает журнал сделок.
    """
    if date_arr is None:
        date_arr = df["date"].to_numpy()
    if o_arr is None:
        o_arr = df["open"].to_numpy(float)
    if h_arr is None:
        h_arr = df["high"].to_numpy(float)
    if l_arr is None:
        l_arr = df["low"].to_numpy(float)
    if c_arr is None:
        c_arr = df["close"].to_numpy(float)
    if atr_pct_arr is None:
        atr_pct_arr = (df["atr_14"] / df["close"]).to_numpy(float)

    mode = exit_spec["mode"]
    kb = int(exit_spec["H"] // 5) if "H" in exit_spec else None
    mult = float(exit_spec.get("mult", 1.0))
    n = len(df)
    dt_arr = df["dt"].to_numpy()
    split_arr = df["split"].to_numpy() if "split" in df.columns else np.full(n, "")

    rows = []
    busy_until = -1  # последний бар, занятый позицией
    for i in sig_idx:
        i = int(i)
        j0 = i + 1  # бар входа
        if j0 >= n or date_arr[j0] != date_arr[i]:
            continue  # нет следующей свечи в том же дне
        if j0 <= busy_until:
            continue  # пересекающаяся сделка пропускается
        entry = o_arr[j0]
        stop = None
        if mode in ("stop", "stop_time"):
            ap = atr_pct_arr[i]
            if not np.isfinite(ap):
                continue
            stop = entry * (1.0 - mult * ap)

        jx_limit = (i + kb) if kb is not None else None
        exit_price, exit_j, reason = None, None, None
        j = j0
        while j < n and date_arr[j] == date_arr[j0]:
            if stop is not None:
                if o_arr[j] <= stop:  # гэп хуже стопа
                    exit_price, exit_j, reason = o_arr[j], j, "stop_gap"
                    break
                if l_arr[j] <= stop:  # стоп внутри бара (консервативно раньше времени)
                    exit_price, exit_j, reason = stop, j, "stop"
                    break
            if jx_limit is not None and j >= jx_limit:
                exit_price, exit_j, reason = c_arr[j], j, "time"
                break
            j += 1
            if j >= n or date_arr[j] != date_arr[j0]:
                # конец дня: выход по close последней свечи дня
                exit_price, exit_j, reason = c_arr[j - 1], j - 1, "eod"
                break
        if exit_price is None:  # страховка (не должно происходить)
            continue
        busy_until = max(busy_until, exit_j)
        gross = exit_price / entry - 1.0
        net = (exit_price * (1.0 - c_side)) / (entry * (1.0 + c_side)) - 1.0
        mfe = float(np.max(h_arr[j0: exit_j + 1]) / entry - 1.0)
        mae = float(np.min(l_arr[j0: exit_j + 1]) / entry - 1.0)
        rows.append({
            "sig_i": i, "date": date_arr[i], "split": split_arr[i],
            "dt_signal": dt_arr[i], "dt_entry": dt_arr[j0], "dt_exit": dt_arr[exit_j],
            "entry_price": entry, "exit_price": exit_price, "exit_reason": reason,
            "hold_bars": exit_j - j0 + 1, "gross": gross, "net": net,
            "mfe": mfe, "mae": mae,
        })
    jr = pd.DataFrame(rows)
    if len(jr):
        jr = jr.sort_values("sig_i").reset_index(drop=True)
    return jr


def journal_metrics(jr: pd.DataFrame, cost_mult: float = 1.0) -> dict:
    """Метрики ТЗ раздел 8/20 по журналу сделок (после издержек)."""
    out = {"n_trades": int(len(jr))}
    if not len(jr):
        return out
    net = jr["net"].to_numpy(float)
    out["total_net_compounded"] = float(np.prod(1.0 + net) - 1.0)
    out["mean_net"] = float(np.mean(net))
    out["median_net"] = float(np.median(net))
    out["win_rate"] = float(np.mean(net > 0))
    wins = net[net > 0]
    losses = net[net <= 0]
    out["avg_profit"] = float(np.mean(wins)) if len(wins) else 0.0
    out["avg_loss"] = float(np.mean(losses)) if len(losses) else 0.0
    gw = float(wins.sum())
    gl = float(-losses.sum())
    out["profit_factor"] = float(gw / gl) if gl > 0 else float("inf")
    out["expectancy"] = out["mean_net"]
    # максимальная просадка по кривой капитала
    eq = np.cumprod(1.0 + net)
    peak = np.maximum.accumulate(eq)
    out["max_dd"] = float(np.min(eq / peak - 1.0))
    # максимальная серия убытков
    is_loss = (net <= 0).astype(int)
    max_run = run = 0
    for v in is_loss:
        run = run + 1 if v else 0
        max_run = max(max_run, run)
    out["max_losing_streak"] = int(max_run)
    out["avg_hold_bars"] = float(jr["hold_bars"].mean())
    out["n_days"] = int(jr["date"].nunique())
    out["mean_mfe"] = float(jr["mfe"].mean())
    out["mean_mae"] = float(jr["mae"].mean())
    # месячная доходность (компаундинг внутри месяца)
    m = jr.groupby(jr["date"].str[:7])["net"].apply(lambda s: float(np.prod(1 + s) - 1))
    out["monthly"] = {k: float(v) for k, v in m.items()}
    out["n_months_pos"] = int((m > 0).sum())
    out["n_months"] = int(len(m))
    # дневная доходность
    d = jr.groupby("date")["net"].apply(lambda s: float(np.prod(1 + s) - 1))
    out["daily"] = {k: float(v) for k, v in d.items()}
    pos_days = float((d > 0).mean()) if len(d) else np.nan
    out["share_pos_days"] = pos_days
    # концентрация по дням: доля суммарной прибыли (по сумме net) топ-5 дней
    s = jr.groupby("date")["net"].sum().sort_values(ascending=False)
    tot = float(s.sum())
    out["top5_day_profit_share"] = float(s.iloc[:5].sum() / tot) if tot > 0 else np.nan
    return out


def stress_journal(jr: pd.DataFrame, mult: float) -> pd.DataFrame:
    """Стресс-пересчёт журнала: множитель только на проскальзывание.

    slippage_side = 0.0002 * mult; комиссия без изменений.
    net(m) = (exit*(1-c0-m*s))/(entry*(1+c0+m*s)) - 1, где c0 - комиссия, s - базовый слиппедж.
    """
    if not len(jr):
        return jr
    c0 = 0.0005
    s = 0.0002 * mult
    e = jr["entry_price"].to_numpy(float)
    x = jr["exit_price"].to_numpy(float)
    net = (x * (1 - c0 - s)) / (e * (1 + c0 + s)) - 1.0
    out = jr.copy()
    out["net"] = net
    return out
