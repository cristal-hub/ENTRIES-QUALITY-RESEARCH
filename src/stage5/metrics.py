# -*- coding: utf-8 -*-
"""Финансовые метрики (ТЗ п.16): доходность, качество, риск, стабильность."""
import numpy as np
import pandas as pd


def safe_div(a, b):
    return a / b if b not in (0, None) and not pd.isna(b) else np.nan


def metrics_from_trades(trades, equity_curve=None, initial_capital=1_000_000.0):
    """trades: DataFrame с колонками net_pnl, gross_pnl, commission, slippage,
    entry_time, exit_time, MAE_pct, MFE_pct, quantity."""
    m = {}
    if trades is None or len(trades) == 0:
        return {"n_trades": 0}
    net = trades["net_pnl"].astype(float)
    gross = trades["gross_pnl"].astype(float)
    wins = net[net > 0]
    losses = net[net <= 0]
    m["n_trades"] = int(len(trades))
    m["n_wins"] = int(len(wins))
    m["n_losses"] = int(len(losses))
    m["win_rate"] = float(len(wins) / len(trades))
    m["gross_pnl_total"] = float(gross.sum())
    m["net_pnl_total"] = float(net.sum())
    m["commission_total"] = float(trades["commission"].sum()) if "commission" in trades else 0.0
    m["slippage_total"] = float(trades["slippage"].sum()) if "slippage" in trades else 0.0
    gross_ret = trades["gross_return_pct"].astype(float) if "gross_return_pct" in trades else gross / (trades["entry_price"] * trades["quantity"])
    net_ret = trades["net_return_pct"].astype(float) if "net_return_pct" in trades else net / (trades["entry_price"] * trades["quantity"])
    m["gross_return_pct_total"] = float(gross.sum() / initial_capital)
    m["net_return_pct_total"] = float(net.sum() / initial_capital)
    m["avg_gross_ret_per_trade"] = float(gross_ret.mean())
    m["avg_net_ret_per_trade"] = float(net_ret.mean())
    m["median_net_ret_per_trade"] = float(net_ret.median())
    m["profit_factor"] = float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else (np.inf if len(wins) else np.nan)
    m["expectancy_per_trade"] = float(net.mean())
    m["avg_win"] = float(wins.mean()) if len(wins) else np.nan
    m["avg_loss"] = float(losses.mean()) if len(losses) else np.nan
    m["payoff_ratio"] = float(abs(safe_div(wins.mean(), losses.mean()))) if len(wins) and len(losses) else np.nan
    # серии
    sign = (net > 0).astype(int).values
    m["max_loss_streak"] = _max_streak(sign, val=0)
    m["max_win_streak"] = _max_streak(sign, val=1)
    # просадка по кривой капитала на закрытиях сделок (от начального капитала,
    # включая просадку после первой сделки - ТЗ п.16)
    eq = (initial_capital + net.cumsum()).values
    peak = np.maximum.accumulate(np.concatenate([[initial_capital], eq]))[1:]
    dd = (peak - eq) / peak
    m["max_drawdown_pct"] = float(dd.max())
    m["max_drawdown_money"] = float((peak - eq).max())
    if len(dd):
        i_max = int(np.argmax(dd))
        # длительность просадки: число сделок до восстановления пика
        peak_val = peak[i_max]
        rec_after = np.nonzero(eq[i_max:] >= peak_val)[0]
        m["drawdown_trades_len"] = int(rec_after[0]) if len(rec_after) else int(len(dd) - i_max)
    else:
        m["drawdown_trades_len"] = 0
    m["avg_mae_pct"] = float(trades["MAE_pct"].mean()) if "MAE_pct" in trades else np.nan
    m["max_mae_pct"] = float(trades["MAE_pct"].min()) if "MAE_pct" in trades else np.nan
    m["avg_mfe_pct"] = float(trades["MFE_pct"].mean()) if "MFE_pct" in trades else np.nan
    m["avg_holding_minutes"] = float(trades["holding_minutes"].mean()) if "holding_minutes" in trades else np.nan
    m["max_holding_minutes"] = float(trades["holding_minutes"].max()) if "holding_minutes" in trades else np.nan
    return m


def _max_streak(sign, val):
    best = cur = 0
    for s in sign:
        if s == val:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def monthly_table(trades):
    """Чистый PnL и число сделок по месяцам."""
    if trades is None or len(trades) == 0:
        return pd.DataFrame()
    t = trades.copy()
    t["month"] = pd.to_datetime(t["entry_time"]).dt.to_period("M").astype(str)
    g = t.groupby("month").agg(net_pnl=("net_pnl", "sum"), n_trades=("net_pnl", "size"),
                               win_rate=("net_pnl", lambda s: float((s > 0).mean())))
    return g.reset_index()


def period_breakdown(trades, freq="Q"):
    if trades is None or len(trades) == 0:
        return pd.DataFrame()
    t = trades.copy()
    t["p"] = pd.to_datetime(t["entry_time"]).dt.to_period(freq).astype(str)
    return t.groupby("p").agg(net_pnl=("net_pnl", "sum"), n_trades=("net_pnl", "size")).reset_index()


def equity_curve_by_day(trades, dates, initial_capital=1_000_000.0):
    """Дневная кривая капитала: PnL сделок относится к дате закрытия сделки."""
    if trades is None or len(trades) == 0:
        return pd.DataFrame({"date": dates, "equity": initial_capital})
    pnl_by_day = pd.to_datetime(trades["exit_time"]).dt.date.groupby(trades["exit_time"]).size()
    t = trades.copy()
    t["exit_day"] = pd.to_datetime(t["exit_time"]).dt.date
    m = t.groupby("exit_day")["net_pnl"].sum()
    s = pd.Series(index=[pd.Timestamp(d).date() for d in dates], dtype=float)
    s = s.fillna(0.0)
    for d, v in m.items():
        if d in s.index:
            s.loc[d] += v
    eq = initial_capital + s.cumsum()
    return pd.DataFrame({"date": list(s.index), "equity": eq.values})
