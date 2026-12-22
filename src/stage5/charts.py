# -*- coding: utf-8 -*-
"""Графики Stage 5 (ТЗ п.25). Все подписи - на русском, шрифт DejaVu Sans (кириллица)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110

COLORS = plt.cm.tab20.colors


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_movements(R, charts_dir):
    fp = R.fresh_per_session.groupby(["threshold_pct", "direction"])["fresh_moves"].mean().unstack()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = fp.index.values
    ax[0].bar(x - 0.02, fp["up"], width=0.04, label="вверх", color="#2e7d32")
    ax[0].bar(x + 0.02, fp["down"], width=0.04, label="вниз", color="#c62828")
    ax[0].set_title("Свежих движений за сессию (в среднем)")
    ax[0].set_xlabel("Порог движения, %")
    ax[0].legend()
    sc = R.threshold_scan[R.threshold_scan["horizon_min"] == 0]
    for d, c in (("up", "#2e7d32"), ("down", "#c62828")):
        s = sc[sc["direction"] == d].sort_values("threshold_pct")
        ax[1].plot(s["threshold_pct"], s["median_time_to_target_min"], marker="o", color=c, label=d)
    ax[1].set_title("Медианное время достижения цели")
    ax[1].set_xlabel("Порог движения, %")
    ax[1].set_ylabel("минут")
    ax[1].legend()
    _save(fig, f"{charts_dir}/movement_size_duration.png")


def chart_pullback_depth(R, charts_dir):
    ev = R.events
    h1 = ev[(ev["family"] == "H1_impulse_pullback") & (ev["tf"] == 15)]
    fig, ax = plt.subplots(figsize=(7, 4))
    if len(h1):
        ax.hist(h1["pullback_depth"], bins=20, color="#1565c0", alpha=0.8)
    ax.set_title("Глубина отката после импульса (H1, 15m)")
    ax.set_xlabel("Доля импульса, откат")
    ax.set_ylabel("Событий")
    _save(fig, f"{charts_dir}/pullback_depth.png")


def chart_tf_comparison(R, charts_dir):
    ev = R.events
    base = ev[ev["family"].isin(["H1_impulse_pullback", "H2_range_breakout"]) &
              (ev["direction"] == "up") & ev["entry_ref"].notna()]
    rows = [("15m/15m", base[base["tf"] == 15]), ("30m/30m", base[base["tf"] == 30]),
            ("1H/1H", base[base["tf"] == 60]),
            ("1H/30m", base[(base["tf"] == 30) & (base["h1h_trend"] == "up")]),
            ("1H/15m", base[(base["tf"] == 15) & (base["h1h_trend"] == "up")]),
            ("30m/15m", base[(base["tf"] == 15) & (base["h30_trend"] == "up")])]
    labels, rets, succ = [], [], []
    for lab, df in rows:
        labels.append(lab)
        rets.append(df["ret_60"].mean() * 100 if len(df) else np.nan)
        succ.append(df["success_08_04"].mean() * 100 if len(df) else np.nan)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar(labels, rets, color=["#2e7d32" if v and v > 0 else "#c62828" for v in rets])
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].axhline(0.14, color="#f9a825", ls="--", label="издержки 0.14%")
    ax[0].set_title("Средний ret60 по конфигурациям контекст/сигнал")
    ax[0].set_ylabel("%")
    ax[0].legend()
    ax[0].tick_params(axis="x", rotation=20)
    ax[1].bar(labels, succ, color="#1565c0")
    ax[1].set_title("Доля успеха (+0.8% раньше -0.4%)")
    ax[1].set_ylabel("%")
    ax[1].tick_params(axis="x", rotation=20)
    _save(fig, f"{charts_dir}/timeframe_comparison.png")


def chart_time_of_day(R, charts_dir):
    ev = R.events
    sub = ev[ev["family"].isin(["H1_impulse_pullback", "H2_range_breakout", "H8_vol_expansion"]) &
             (ev["direction"] == "up") & ev["entry_ref"].notna()]
    g = sub.groupby(["family", "hour_bucket"])["ret_60"].mean().unstack() * 100
    order = ["h_morning", "h_10_13", "h_14_16", "h_17_23"]
    g = g[[c for c in order if c in g.columns]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    g.plot(kind="bar", ax=ax)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("Средний ret60 (up-события) по времени суток")
    ax.set_ylabel("%")
    ax.set_xlabel("")
    ax.legend(["утро<10", "10-13", "14-16", "17-23"], fontsize=8)
    _save(fig, f"{charts_dir}/time_of_day.png")


def chart_regimes(R, charts_dir):
    ev = R.events
    sub = ev[(ev["family"].isin(["H1_impulse_pullback", "H2_range_breakout"])) &
             (ev["tf"] == 15) & (ev["direction"] == "up") & ev["entry_ref"].notna()]
    g = sub.groupby("trend_dir")["ret_60"].agg(["mean", "size"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(g["trend_dir"], g["mean"] * 100, color="#1565c0")
    for i, (_, r) in enumerate(g.iterrows()):
        ax.text(i, r["mean"] * 100, f"n={int(r['size'])}", ha="center", va="bottom", fontsize=8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("Средний ret60 15m-событий по режиму тренда")
    ax.set_ylabel("%")
    _save(fig, f"{charts_dir}/regime_performance.png")


def chart_equity(R, charts_dir):
    from .metrics import equity_curve_by_day
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, cid in enumerate(sorted(set(k[0] for k in R.results.keys()))):
        v = R.selected_variant.get(cid, "BASE")
        tr = R.results[(cid, v)]
        eq = equity_curve_by_day(tr, R.real_dates, R.cfg["capital"]["initial"])
        ax.plot(pd.to_datetime(eq["date"]), eq["equity"] / 1e6, lw=1.0, alpha=0.85, label=f"{cid} ({v})", color=COLORS[i % 20])
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_title("Кривые капитала выбранных вариантов (млн RUB)")
    ax.set_ylabel("млн RUB")
    ax.legend(fontsize=7, ncol=3, loc="lower left")
    _save(fig, f"{charts_dir}/equity_curves.png")


def chart_drawdown(R, charts_dir):
    from .metrics import equity_curve_by_day
    vs = R.variant_summary
    sel = vs[(vs["split"] == "ALL")]
    sel = sel[sel.apply(lambda r: r["variant"] == R.selected_variant.get(r["candidate_id"]), axis=1)]
    best = sel.sort_values("net_pnl", ascending=False).iloc[0]
    cid, v = best["candidate_id"], best["variant"]
    tr = R.results[(cid, v)]
    eq = equity_curve_by_day(tr, R.real_dates, R.cfg["capital"]["initial"])
    peak = eq["equity"].cummax()
    dd = (peak - eq["equity"]) / peak * 100
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(pd.to_datetime(eq["date"]), -dd, 0, color="#c62828", alpha=0.6)
    ax.set_title(f"Просадка лучшего кандидата {cid} ({v})")
    ax.set_ylabel("% от пика")
    _save(fig, f"{charts_dir}/drawdown_best.png")


def chart_monthly(R, charts_dir):
    from .metrics import monthly_table
    vs = R.variant_summary
    sel = vs[(vs["split"] == "ALL")]
    sel = sel[sel.apply(lambda r: r["variant"] == R.selected_variant.get(r["candidate_id"]), axis=1)]
    top = sel.sort_values("net_pnl", ascending=False).head(4)["candidate_id"].tolist()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, cid in enumerate(top):
        v = R.selected_variant.get(cid, "BASE")
        m = monthly_table(R.results[(cid, v)])
        if len(m) == 0:
            continue
        ax.plot(m["month"], m["net_pnl"] / 1000, marker="o", ms=3, lw=1, label=f"{cid} ({v})", color=COLORS[i])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("Помесячный чистый PnL лучших кандидатов, тыс. RUB")
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    ax.legend(fontsize=8)
    _save(fig, f"{charts_dir}/monthly_returns.png")


def chart_gross_net(R, charts_dir):
    vs = R.variant_summary
    sel = vs[(vs["split"] == "ALL")]
    sel = sel[sel.apply(lambda r: r["variant"] == R.selected_variant.get(r["candidate_id"]), axis=1)].sort_values("candidate_id")
    x = np.arange(len(sel))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - 0.2, sel["gross_pnl"] / 1000, width=0.4, label="валовый", color="#2e7d32")
    ax.bar(x + 0.2, sel["net_pnl"] / 1000, width=0.4, label="чистый", color="#c62828")
    ax.set_xticks(x)
    ax.set_xticklabels(sel["candidate_id"])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("Валовый и чистый итог по кандидатам (выбранные варианты), тыс. RUB")
    ax.legend()
    _save(fig, f"{charts_dir}/gross_vs_net.png")


def chart_cost_sensitivity(R, charts_dir):
    cs = R.cost_sens
    scens = ["no_costs", "base", "high_slip", "stress"]
    fig, ax = plt.subplots(figsize=(10, 5))
    cids = sorted(cs["candidate_id"].unique())
    for i, cid in enumerate(cids):
        v = R.selected_variant.get(cid, "BASE")
        vals = []
        for sc in scens:
            r = cs[(cs["candidate_id"] == cid) & (cs["scenario"] == sc) & (cs["variant"] == v)]
            vals.append(r.iloc[0]["net_pnl"] / 1000 if len(r) else np.nan)
        ax.plot(scens, vals, marker="o", ms=4, lw=1, label=cid, color=COLORS[i % 20])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("Чувствительность чистого PnL к издержкам (тыс. RUB)")
    ax.set_ylabel("тыс. RUB")
    ax.legend(fontsize=7, ncol=3)
    _save(fig, f"{charts_dir}/cost_sensitivity.png")


def chart_walk_forward(R, charts_dir):
    wf = R.wf
    piv = wf.pivot_table(index="window", columns="candidate_id", values="net_pnl", aggfunc="sum") / 1000
    fig, ax = plt.subplots(figsize=(11, 5))
    bottom = np.zeros(len(piv))
    colors = iter(COLORS)
    for cid in piv.columns:
        vals = piv[cid].fillna(0).values
        ax.bar(piv.index, vals, bottom=bottom, label=cid, color=next(colors), width=0.6)
        bottom += vals
    ax.axhline(0, color="k", lw=1)
    ax.set_title("Walk-forward: чистый PnL по окнам, тыс. RUB (сумма по кандидатам)")
    ax.set_xlabel("Окно WF")
    ax.legend(fontsize=7, ncol=4)
    _save(fig, f"{charts_dir}/walk_forward.png")


def chart_trade_examples(R, charts_dir, n_examples=6):
    """Реальные исторические примеры сделок: успех, неудача, SL, трейлинг, время, ложный пробой."""
    df_real = R.df_real
    ts5 = df_real["ts"].values.astype("datetime64[m]")
    o5, h5, l5, c5 = (df_real[k].values.astype(float) for k in ["o", "h", "l", "c"])
    d5 = df_real["date"].values
    last_idx = {}
    for j, d in enumerate(d5):
        last_idx[d] = j
    # собираем пул сделок выбранных вариантов
    pool = []
    for (cid, vname), tr in R.results.items():
        if vname != R.selected_variant.get(cid):
            continue
        for _, t in tr.iterrows():
            pool.append((cid, t))
    if not pool:
        return []
    def find(pred, default=None):
        for cid, t in pool:
            if pred(t):
                return cid, t
        return default

    picks = {}
    picks["successful_entry"] = find(lambda t: t["net_pnl"] > 0, None)
    # самый прибыльный
    mx = max(pool, key=lambda x: x[1]["net_pnl"])
    picks["successful_entry"] = mx
    picks["failed_entry"] = min(pool, key=lambda x: x[1]["net_pnl"])
    picks["sl_hit"] = find(lambda t: t["exit_reason"] == "sl")
    picks["trailing_exit"] = find(lambda t: t["exit_reason"] in ("trail", "breakeven"))
    picks["time_exit"] = find(lambda t: t["exit_reason"] == "time_exit")
    picks["false_breakout"] = find(lambda t: t["candidate_id"] in ("C05", "C06") and t["exit_reason"] == "sl")
    picks["tp_hit"] = find(lambda t: t["exit_reason"] == "tp")
    files = []
    kinds = [("successful_entry", "Успешный вход"),
             ("failed_entry", "Неудачный вход"),
             ("false_breakout", "Ложный пробой (SL)"),
             ("sl_hit", "Срабатывание SL"),
             ("tp_hit", "Срабатывание TP"),
             ("trailing_exit", "Выход по трейлингу"),
             ("time_exit", "Выход по времени")]
    for key, title in kinds:
        hit = picks.get(key)
        if not hit:
            continue
        cid, t = hit
        i0 = np.searchsorted(ts5, np.datetime64(pd.Timestamp(t["entry_time"]), "m"), side="left")
        dl = last_idx.get(pd.Timestamp(t["entry_time"]).date())
        if dl is None:
            continue
        a = max(0, i0 - 24)
        b = min(dl, i0 + 60)
        if b <= a:
            continue
        fig, ax = plt.subplots(figsize=(10, 4))
        xs = np.arange(b - a)
        for k in range(a, b):
            col = "#2e7d32" if c5[k] >= o5[k] else "#c62828"
            ax.vlines(k - a, l5[k], h5[k], color=col, lw=0.7)
            ax.plot([k - a - 0.25, k - a + 0.25], [o5[k], o5[k]], color=col, lw=1.2)
        i_entry = i0 - a
        i_exit = np.searchsorted(ts5[a:b + 1], np.datetime64(pd.Timestamp(t["exit_time"]), "m"), side="left")
        ax.axvline(i_entry - 0.5, color="#1565c0", ls="--", lw=1, label="вход")
        if 0 < i_exit < b - a:
            ax.axvline(i_exit - 0.5, color="#6a1b9a", ls="--", lw=1, label="выход")
        if t.get("initial_stop"):
            ax.axhline(t["initial_stop"], color="#c62828", lw=0.8, ls=":", label="SL")
        if t.get("take_profit") and not pd.isna(t.get("take_profit")):
            ax.axhline(t["take_profit"], color="#2e7d32", lw=0.8, ls=":", label="TP")
        ax.set_title(f"{title}: {cid} ({t['variant']}) {pd.Timestamp(t['entry_time']).date()}  net {t['net_pnl']:,.0f} RUB")
        ax.legend(fontsize=8, loc="best")
        ax.set_ylabel("Цена, RUB")
        p = f"{charts_dir}/example_{key}.png"
        _save(fig, p)
        files.append(p)
    return files


def write_all_charts(R, charts_dir):
    os.makedirs(charts_dir, exist_ok=True)
    chart_movements(R, charts_dir)
    chart_pullback_depth(R, charts_dir)
    chart_tf_comparison(R, charts_dir)
    chart_time_of_day(R, charts_dir)
    chart_regimes(R, charts_dir)
    chart_equity(R, charts_dir)
    chart_drawdown(R, charts_dir)
    chart_monthly(R, charts_dir)
    chart_gross_net(R, charts_dir)
    chart_cost_sensitivity(R, charts_dir)
    chart_walk_forward(R, charts_dir)
    ex = chart_trade_examples(R, charts_dir)
    return ex
