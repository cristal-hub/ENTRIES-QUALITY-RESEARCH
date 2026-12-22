# -*- coding: utf-8 -*-
"""Финансовые показатели Stage 6 (ТЗ п.10).

Profit Factor = сумма положительных ЧИСТЫХ результатов / |сумма отрицательных|.
Не считается как отношение средних. Если убытков нет — специальный статус
NO_LOSSES, а не произвольное число. Просадка — по накопленной кривой капитала
(капитал не сбрасывается после сделки).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def equity_curve(trades_df: pd.DataFrame, capital: float) -> pd.DataFrame:
    if len(trades_df) == 0:
        return pd.DataFrame(columns=["exit_time", "equity", "peak", "drawdown_rub",
                                     "drawdown_pct"])
    eq = trades_df[["exit_time", "cash_after"]].rename(columns={"cash_after": "equity"}).copy()
    eq["peak"] = eq["equity"].cummax()
    eq["drawdown_rub"] = eq["peak"] - eq["equity"]
    eq["drawdown_pct"] = np.where(eq["peak"] > 0,
                                  eq["drawdown_rub"] / eq["peak"] * 100.0, 0.0)
    return eq


def profit_factor(net: np.ndarray):
    gp = float(net[net > 0].sum())
    gl = float(-net[net < 0].sum())
    if gl == 0 and gp > 0:
        return float("inf"), "NO_LOSSES"
    if gl == 0 and gp == 0:
        return 0.0, "NO_TRADES_PROFIT"
    return gp / gl, "OK"


def compute_metrics(trades_df: pd.DataFrame, capital: float) -> dict:
    out = {"n_trades": len(trades_df)}
    if len(trades_df) == 0:
        out.update({"wins": 0, "losses": 0, "win_rate_pct": np.nan,
                    "gross_profit": 0.0, "gross_loss": 0.0, "net_profit": 0.0,
                    "net_return_pct": 0.0, "profit_factor": 0.0, "pf_status": "NO_TRADES",
                    "avg_trade": np.nan, "median_trade": np.nan, "avg_win": np.nan,
                    "avg_loss": np.nan, "payoff_ratio": np.nan, "expectancy": np.nan,
                    "max_drawdown_rub": 0.0, "max_drawdown_pct": 0.0,
                    "max_loss_streak": 0, "avg_holding_minutes": np.nan,
                    "median_holding_minutes": np.nan, "avg_result_r": np.nan,
                    "total_commission": 0.0, "total_slippage": 0.0,
                    "cost_share_of_result_pct": np.nan, "gross_pnl_sum": 0.0,
                    "total_costs": 0.0,
                    "exits_SL": 0, "exits_TP": 0, "exits_BE": 0,
                    "exits_TRAILING": 0, "exits_SESSION_CLOSE": 0,
                    "avg_return_pct": np.nan, "median_return_pct": np.nan})
        return out
    net = trades_df["net_pnl"].values.astype(float)
    wins = net > 0
    losses = net < 0
    pf, pf_status = profit_factor(net)
    eq = equity_curve(trades_df, capital)
    out.update({
        "wins": int(wins.sum()), "losses": int(losses.sum()),
        "win_rate_pct": wins.mean() * 100.0,
        "gross_profit": float(net[wins].sum()),
        "gross_loss": float(-net[losses].sum()),
        "net_profit": float(net.sum()),
        "net_return_pct": float(net.sum() / capital * 100.0),
        "profit_factor": pf, "pf_status": pf_status,
        "avg_trade": float(net.mean()),
        "median_trade": float(np.median(net)),
        "avg_win": float(net[wins].mean()) if wins.any() else np.nan,
        "avg_loss": float(net[losses].mean()) if losses.any() else np.nan,
        "payoff_ratio": (float(net[wins].mean() / abs(net[losses].mean()))
                         if wins.any() and losses.any() else np.nan),
        "expectancy": float(net.mean()),
        "max_drawdown_rub": float(eq["drawdown_rub"].max()) if len(eq) else 0.0,
        "max_drawdown_pct": float(eq["drawdown_pct"].max()) if len(eq) else 0.0,
        "avg_holding_minutes": float(trades_df["holding_minutes"].mean()),
        "median_holding_minutes": float(trades_df["holding_minutes"].median()),
        "avg_result_r": float(trades_df["result_r"].mean()),
        "total_commission": float(trades_df["entry_commission"].sum() +
                                  trades_df["exit_commission"].sum()),
        "total_slippage": float(trades_df["entry_slippage"].sum() -
                                trades_df["exit_slippage"].sum()),
        "avg_return_pct": float(trades_df["return_pct"].mean()),
        "median_return_pct": float(trades_df["return_pct"].median()),
        "exits_SL": int((trades_df["exit_reason"] == "SL").sum()),
        "exits_TP": int((trades_df["exit_reason"] == "TP").sum()),
        "exits_BE": int((trades_df["exit_reason"] == "BE").sum()),
        "exits_TRAILING": int((trades_df["exit_reason"] == "TRAILING").sum()),
        "exits_SESSION_CLOSE": int((trades_df["exit_reason"] == "SESSION_CLOSE").sum()),
    })
    # доля грубого результата, потерянная на издержках: определена только при
    # положительном суммарном грубом PnL; иначе приводятся абсолютные суммы
    gross_sum = float(trades_df["gross_pnl"].sum())
    out["gross_pnl_sum"] = gross_sum
    total_costs = out["total_commission"] + out["total_slippage"]
    out["cost_share_of_result_pct"] = (
        (gross_sum - out["net_profit"]) / gross_sum * 100.0
        if gross_sum > 1e-9 else np.nan)
    out["total_costs"] = total_costs
    # максимальная серия убытков (подряд идущие net < 0)
    streak = max_streak = 0
    for x in net:
        if x < 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0
    out["max_loss_streak"] = max_streak
    return out


def split_of(date, split_dates: dict) -> str:
    for name, (d1, d2) in split_dates.items():
        if d1 <= date <= d2:
            return name
    return "unknown"
