# -*- coding: utf-8 -*-
"""Финальные отчёты, графики и машиночитаемый JSON (ТЗ, разделы 14, 15, 18, 19)."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import indicators as ind  # noqa: E402
from src.execution import simulate_trades  # noqa: E402
from src.signal_search import prepare  # noqa: E402
from src.statistics import net_from_gross, side_cost  # noqa: E402
from src.util import fmt_pct, load_df, load_json, paths, save_json  # noqa: E402

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _status_note(status: str) -> str:
    return {
        "PROMISING": "перспективный",
        "WEAK": "слабое преимущество",
        "UNSTABLE": "неустойчивый",
        "NO_EDGE": "преимущество не обнаружено",
        "INSUFFICIENT_DATA": "недостаточно данных",
    }.get(status, status)


def draw_candles(ax, df: pd.DataFrame):
    x = np.arange(len(df))
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    up = c >= o
    ax.vlines(x, l, h, color=np.where(up, "#2e7d32", "#c62828"), linewidth=0.7)
    ax.bar(x[up], (c - o)[up], bottom=o[up], width=0.6, color="#2e7d32")
    ax.bar(x[~up], (c - o)[~up], bottom=o[~up], width=0.6, color="#c62828")


def trade_chart(panel: pd.DataFrame, sig_gi: int, exit_info: dict, overlay: dict, path,
                title: str, window_back: int = 60, window_fwd: int = 40):
    i0 = max(0, sig_gi - window_back)
    i1 = min(len(panel) - 1, sig_gi + window_fwd)
    sl = panel.iloc[i0: i1 + 1].reset_index(drop=True)
    pos = int(np.where(sl["gidx"].to_numpy() == sig_gi)[0][0])
    fig, (ax, axv) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]}, constrained_layout=True)
    draw_candles(ax, sl)
    if "ema9" in overlay:
        ax.plot(np.arange(len(sl)), overlay["ema9"], color="#1565c0", lw=1.0, label="EMA 9")
    if "ema26" in overlay:
        ax.plot(np.arange(len(sl)), overlay["ema26"], color="#ef6c00", lw=1.0, label="EMA 26")
    if "st" in overlay:
        ax.plot(np.arange(len(sl)), overlay["st"], color="#6a1b9a", lw=1.0, label="Supertrend 10/3")
    if pos + 1 < len(sl):
        ax.scatter([pos + 1], [sl["open"].iloc[pos + 1]], marker="^", s=70, color="#00c853", zorder=5,
                   label="вход (open сл. свечи)")
        if exit_info.get("exit_gidx") is not None and exit_info["exit_gidx"] in set(sl["gidx"]):
            ex_pos = int(np.where(sl["gidx"].to_numpy() == exit_info["exit_gidx"])[0][0])
            ax.scatter([ex_pos], [exit_info["exit_price"]], marker="x", s=70, color="#d50000", zorder=5,
                       label=f"выход ({exit_info['reason']})")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.25)
    axv.bar(np.arange(len(sl)), sl["volume"] / 1e6, color="#90a4ae", width=0.6)
    axv.set_ylabel("объём, млн шт.", fontsize=8)
    axv.grid(alpha=0.25)
    axv.set_xticks(np.arange(0, len(sl), max(1, len(sl) // 8)))
    axv.set_xticklabels([s[:10] for s in sl["datetime"].iloc[::max(1, len(sl) // 8)]], fontsize=7, rotation=30)
    fig.savefig(path, dpi=115)
    plt.close(fig)


def build_charts(cfg: dict, panel: pd.DataFrame, cands: list, c_side: float) -> list:
    P = paths()
    charts = P["charts"]
    made = []

    # 1. обзор цены и границы выборок
    splits = load_json(P["processed"] / "splits.json", default={})
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    ax.plot(pd.to_datetime(panel["datetime"]), panel["close"], lw=0.9, color="#1a237e")
    if splits:
        for d, lab, colr in ((splits.get("train_end"), "граница train/val", "#ef6c00"),
                             (splits.get("val_end"), "граница val/test", "#c62828")):
            if d:
                ax.axvline(pd.to_datetime(d), color=colr, lw=1.0, linestyle="--")
                ax.text(pd.to_datetime(d), ax.get_ylim()[1] * 0.98, " " + lab, fontsize=8, color=colr)
    ax.set_title(f"{cfg['symbol']} — закрытие, ТФ {cfg['timeframe']} (период исследования)")
    ax.grid(alpha=0.25)
    fig.savefig(charts / "price_overview.png", dpi=115)
    plt.close(fig)
    made.append(charts / "price_overview.png")

    # 2. базовая доходность по горизонтам
    baseline = load_json(P["processed"] / "baseline.json", default={})
    if baseline:
        horizons = cfg["horizons"]
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        w = 0.26
        for k, (sp, colr) in enumerate((("train", "#1a237e"), ("val", "#ef6c00"), ("test", "#c62828"))):
            vals = [baseline.get(sp, {}).get(f"mean_net_h{h}", np.nan) * 100 for h in horizons]
            ax.bar(np.arange(len(horizons)) + (k - 1) * w, vals, width=w, label=sp, color=colr)
        ax.set_xticks(np.arange(len(horizons)))
        ax.set_xticklabels([f"h{h}" for h in horizons])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title("Базовая чистая доходность всех свечей по горизонтам, %")
        ax.set_ylabel("%")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        fig.savefig(charts / "baseline_horizons.png", dpi=115)
        plt.close(fig)
        made.append(charts / "baseline_horizons.png")

    # 3. топ факторов по uplift
    study = load_json(P["processed"] / "study_results.json", default=[])
    if study:
        sdf = pd.DataFrame(study)
        sdf = sdf[pd.to_numeric(sdf["n"], errors="coerce") >= cfg["min_signals"]["n"]]
        sdf = sdf.sort_values("uplift_ctrl", ascending=False)
        top = pd.concat([sdf.head(12), sdf.tail(8)])
        fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
        names = [c[:44] for c in top["condition"]]
        colors = ["#2e7d32" if v >= 0 else "#c62828" for v in top["uplift_ctrl"]]
        ax.barh(np.arange(len(top))[::-1], top["uplift_ctrl"] * 100, color=colors)
        ax.set_yticks(np.arange(len(top))[::-1])
        ax.set_yticklabels(names, fontsize=7)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("uplift к контролю, п.п. чистой доходности (train)")
        ax.set_title("Факторы: преимущество против сопоставимой контрольной выборки")
        ax.grid(alpha=0.25)
        fig.savefig(charts / "top_factors.png", dpi=115)
        plt.close(fig)
        made.append(charts / "top_factors.png")

    # 4. тепловая карта устойчивости параметров
    ps = load_json(P["processed"] / "param_stability.json", default={})
    grid = pd.DataFrame(ps.get("grid", []))
    if len(grid) and "supertrend" in grid.columns:
        g = grid[grid["supertrend"] != "нет"]
        piv = g.pivot_table(index=["ema_fast", "ema_slow"], columns="supertrend", values="mean_net")
        if len(piv):
            fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
            data = piv.to_numpy() * 100
            im = ax.imshow(data, cmap="RdYlGn", aspect="auto")
            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels(piv.columns, fontsize=8)
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels([f"EMA {a}/{b}" for a, b in piv.index], fontsize=8)
            for i in range(data.shape[0]):
                for j in range(data.shape[1]):
                    v = data[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
            ax.set_title("Чистая доходность h10 (train, %): сетка EMA x Supertrend (+RVOL>=1.5)")
            fig.colorbar(im, ax=ax, shrink=0.8)
            fig.savefig(charts / "param_stability_heatmap.png", dpi=115)
            plt.close(fig)
            made.append(charts / "param_stability_heatmap.png")

    # 5-7. графики по кандидатам + примеры сделок
    df_tv = panel[panel["split"].isin(["train", "val"])].reset_index(names="gidx")
    gidx_of_local = {int(k): int(v) for k, v in zip(df_tv.index.to_numpy(), df_tv["gidx"].to_numpy())}

    for ci, cand in enumerate(cands[:cfg["top_candidates_deep"]]):
        conds = cand["condition"].split(" & ")
        mask = pd.Series(True, index=df_tv.index)
        for cn in conds:
            mask &= df_tv[cn] == 1
        mask &= df_tv["label_valid"] == 1
        sig_local = df_tv.index[mask.to_numpy()].to_numpy()
        sig_gidx = df_tv.loc[sig_local, "gidx"].to_numpy()
        tr = simulate_trades(df_tv, sig_local, {"tp": 0.01, "sl": -0.01}, c_side)
        if len(tr) == 0:
            continue
        tag = f"cand{ci + 1}"
        # MFE/MAE
        fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
        h1 = int(cfg["primary_horizon"])
        ax.scatter(df_tv.loc[sig_local, f"mae_{h1}"] * 100, df_tv.loc[sig_local, f"mfe_{h1}"] * 100,
                   s=8, alpha=0.5, color="#1a237e")
        ax.axhline(1.0, color="#2e7d32", lw=0.8, linestyle="--")
        ax.axvline(-1.0, color="#c62828", lw=0.8, linestyle="--")
        ax.set_xlabel("MAE h10, %")
        ax.set_ylabel("MFE h10, %")
        ax.set_title(f"MFE/MAE сигналов: {cand['condition'][:60]}")
        ax.grid(alpha=0.25)
        fig.savefig(charts / f"mfe_mae_{tag}.png", dpi=115)
        plt.close(fig)
        made.append(charts / f"mfe_mae_{tag}.png")
        # месячная устойчивость
        mm = df_tv.loc[sig_local].groupby("month")["fwd_ret_10"].mean()
        mm = net_from_gross(mm, c_side)
        fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
        ax.bar(range(len(mm)), mm * 100, color=["#2e7d32" if x > 0 else "#c62828" for x in mm])
        ax.set_xticks(range(len(mm)))
        ax.set_xticklabels(mm.index, rotation=45, fontsize=7)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"Чистая доходность h10 по месяцам (train+val): {cand['condition'][:52]}")
        ax.grid(alpha=0.25)
        fig.savefig(charts / f"monthly_{tag}.png", dpi=115)
        plt.close(fig)
        made.append(charts / f"monthly_{tag}.png")
        # примеры сделок: 2 лучших / 2 худших / 2 пограничных
        order = tr.sort_values("net_ret")
        picks = {"best": order.index[-2:].tolist() if len(order) >= 2 else order.index.tolist(),
                 "worst": order.index[:2].tolist() if len(order) >= 2 else order.index.tolist(),
                 "mid": [order.index[len(order) // 2]]}
        for kind, ids in picks.items():
            for k, ti in enumerate(ids):
                t = tr.loc[ti]
                sig_pos = int(t["signal_idx"])
                sig_gi = gidx_of_local[sig_pos]
                overlay = {}
                sl_slice = df_tv.iloc[max(0, sig_pos - 60): sig_pos + 41]
                if "close" in sl_slice.columns:
                    overlay["ema9"] = ind.ema(sl_slice["close"], 9).to_numpy()
                    overlay["ema26"] = ind.ema(sl_slice["close"], 26).to_numpy()
                    d, line = ind.supertrend(sl_slice["high"], sl_slice["low"], sl_slice["close"], 10, 3.0)
                    overlay["st"] = line.to_numpy()
                exit_gi = None
                if pd.notna(t.get("exit_datetime")):
                    m = df_tv.index[df_tv["datetime"] == t["exit_datetime"]]
                    if len(m):
                        exit_gi = gidx_of_local[int(m[0])]
                title = (f"{kind} | вход {t['datetime_entry']} @ {t['entry']:.2f} -> "
                         f"{t['exit_datetime']} @ {t['exit']:.2f} ({t['reason']}), "
                         f"net {t['net_ret'] * 100:.2f}%")
                path = charts / f"trade_{tag}_{kind}_{k}.png"
                trade_chart(df_tv, sig_pos, {"exit_gidx": exit_gi, "exit_price": t["exit"], "reason": t["reason"]},
                            overlay, path, title)
                made.append(path)
    return made


def _f(x, digits: int = 2, pct: bool = True) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    if not np.isfinite(v):
        return "-"
    return f"{v * 100:.{digits}f}%" if pct else f"{v:.{digits}f}"


def run(cfg: dict) -> list:
    P = paths()
    panel = prepare(cfg)
    c_side = side_cost(cfg)
    cand_list = load_json(P["processed"] / "candidates.json", default=[])
    study = pd.DataFrame(load_json(P["processed"] / "study_results.json", default=[]))
    combos = pd.DataFrame(load_json(P["processed"] / "combinations.json", default=[]))
    prec_table = load_df(P["reports"] / "PRECURSOR_LIFTS.csv") if (P["reports"] / "PRECURSOR_LIFTS.csv").exists() else pd.DataFrame()
    movement = load_df(P["reports"] / "MOVEMENT_STUDY.csv") if (P["reports"] / "MOVEMENT_STUDY.csv").exists() else pd.DataFrame()
    vsum = load_json(P["processed"] / "validation_summary.json", default={})
    baseline = load_json(P["processed"] / "baseline.json", default={})
    splits = load_json(P["processed"] / "splits.json", default={})
    meta = load_json(P["raw"] / "meta.json", default={})
    exit_df = load_df(P["reports"] / "EXIT_STUDY.csv") if (P["reports"] / "EXIT_STUDY.csv").exists() else pd.DataFrame()
    wf_df = load_df(P["reports"] / "WALK_FORWARD.csv") if (P["reports"] / "WALK_FORWARD.csv").exists() else pd.DataFrame()
    ex_df = load_df(P["reports"] / "TRADE_EXAMPLES.csv") if (P["reports"] / "TRADE_EXAMPLES.csv").exists() else pd.DataFrame()
    paramstab = load_json(P["processed"] / "param_stability.json", default={})

    from src.util import df_to_md

    h1 = int(cfg["primary_horizon"])
    tf_eff = meta.get("tf_effective", cfg["timeframe"])
    tf_note = ""
    if cfg["timeframe"] == "5m" and tf_eff != "5m":
        tf_note = ("**ВНИМАНИЕ:** конфигурация запрошена на ТФ 5m, но интрадей-свечи ISS недоступны "
                   f"из текущей среды (гео-ограничение MOEX). Фактически исследование выполнено на ТФ **{tf_eff}**. "
                   "Для полного 5-минутного исследования запустите `py -3.11 run_research.py download` "
                   "с российского IP, затем `py -3.11 run_research.py all`.")

    charts_made = build_charts(cfg, panel, cand_list, c_side)

    # ---------------- основной отчёт ----------------
    R = []
    R.append("# ENTRY RESEARCH REPORT — исследование качества точек входа VKCO")
    R.append("")
    R.append(f"Инструмент: **{cfg['symbol']}** (MOEX, борд {cfg['board']}). Таймфрейм фактически: **{tf_eff}**. "
             f"Период данных: {vsum.get('period_from')} .. {vsum.get('period_till')} "
             f"({vsum.get('n_days')} торговых дней, {vsum.get('n_rows')} строк).")
    if tf_note:
        R.append("")
        R.append(tf_note)
    R.append("")
    R.append("## 1. Сводка")
    R.append("")
    st_counts = pd.Series([c.get("status") for c in cand_list]).value_counts().to_dict() if cand_list else {}
    R.append(f"- Изучено факторов/условий: {len(study)}; гипотез-комбинаций: {combos['hypothesis'].nunique() if len(combos) else 0}.")
    R.append(f"- Кандидатов прошли независимую проверку: {len(cand_list)}; статусы: {st_counts}.")
    best = cand_list[0] if cand_list else None
    if best:
        R.append(f"- Лучший кандидат по рейтингу (train+val, без test): `{best['condition']}` — "
                 f"uplift к контролю {fmt_pct(best.get('uplift_ctrl'))} (train h{h1}), "
                 f"валидация {fmt_pct(best.get('val_uplift_ctrl'))}, статус **{best['status']}** ({_status_note(best['status'])}).")
    R.append(f"- Расходы в модели: комиссия 0.05%/сторона + проскальзывание 0.02%/сторона "
             f"(круглая сделка ~{side_cost(cfg) * 2 * 100:.2f}%); стресс 0.05% и 0.10%/сторона учтены отдельно.")
    R.append("")
    R.append("## 2. Качество данных")
    R.append("")
    R.append(f"Источник: {vsum.get('source_used')}. Дубликаты: {vsum.get('duplicates_removed')}; "
             f"нарушений OHLC: {vsum.get('ohlc_violations')}; строк с нулевым объёмом: {vsum.get('zero_volume_rows')}; "
             f"будних дней без свечей: {vsum.get('nontrading_weekdays_n')}. "
             f"Детали — в [DATA_QUALITY_REPORT.md](DATA_QUALITY_REPORT.md).")
    if meta.get("intraday_restriction"):
        R.append(f"- Зафиксировано: {meta['intraday_restriction'].get('reason')}.")
    R.append("")
    R.append("## 3. Методология")
    R.append("")
    R.append("1. Сигнал формируется только по закрытию свечи t; вход — по открытию свечи t+1; будущие свечи "
             "при расчёте признаков не используются (каузальность проверяется тестами tests/test_causality.py).")
    R.append("2. Разметка качества входа: forward returns (3/5/10/20/30/60 свечей), MFE/MAE, время до уровней "
             "+0.5/+1/+2/+3/+5% и −0.5/−1/−1.5/−2%, порядок достижения цели и стопа (при неоднозначности внутри "
             "одной свечи консервативно первым считается неблагоприятный уровень).")
    R.append("3. Хронологическое разделение: 60% train / 20% val / 20% test "
             f"(train до {splits.get('train_end')}, val до {splits.get('val_end')}). Отбор и подбор порогов — только train; "
             "валидация — фильтр кандидатов; тест — один раз, без переоптимизации.")
    R.append("4. Сопоставимая контрольная выборка: свечи с тем же временем дня (бакеты по часам) и тем же терцилем "
             "волатильности ATR% (границы терцилей — только по train). Отчётом является uplift к контролю, "
             "а не просто средняя доходность.")
    R.append("5. Статистика: кластерная по дням t-статистика, поправка Бенджамини-Хохберга по всему семейству "
             "факторов, блочный bootstrap по дням для кандидатов. Статусы: PROMISING/WEAK/UNSTABLE/NO_EDGE/"
             "INSUFFICIENT_DATA — критерии в [README.md](../README.md) и src/statistics.py.")
    R.append("6. Расходы: покупка = open*(1+0.0005+slip), продажа = price*(1−0.0005−slip); slip 0.02% базово, "
             "стресс-сценарии 0.05% и 0.10%. LONG без плеча.")
    R.append("")
    R.append("## 4. Базовое поведение (все свечи, контроль без условий)")
    R.append("")
    if baseline:
        bl_rows = []
        for sp in ("train", "val", "test"):
            row = {"split": sp, "n": baseline[sp]["n"]}
            for h in cfg["horizons"]:
                row[f"mean_net_h{h}"] = fmt_pct(baseline[sp].get(f"mean_net_h{h}"))
                row[f"win_h{h}"] = f"{baseline[sp].get(f'win_rate_h{h}', float('nan')) * 100:.1f}%"
            bl_rows.append(row)
        R.append(df_to_md(pd.DataFrame(bl_rows), max_rows=6))
    R.append("")
    R.append("## 5. Исследование движений (этап 1 ТЗ)")
    R.append("")
    if len(movement):
        sel = movement[movement["threshold_kind"] == "pct"]
        R.append("Движения по фиксированным порогам (эпизоды с соседними стартами объединены, "
                 "соседние свечи не считаются независимыми открытиями):")
        R.append("")
        R.append(df_to_md(sel[["horizon_candles", "threshold", "episodes", "mean_change", "mean_max_rise",
                               "mean_max_fall", "mean_up_candles", "mean_max_drawdown", "mean_speed_per_candle",
                               "median_rel_volume"]], max_rows=14))
        R.append("")
        R.append("Движения в единицах ATR14 (порог kind=atr в [MOVEMENT_STUDY.csv](MOVEMENT_STUDY.csv)): "
                 f"эпизодов 1 ATR/10 свечей: {movement[(movement['threshold_kind']=='atr') & (movement['horizon_candles']==10) & (movement['threshold']==1.0)]['episodes'].sum() if len(movement) else 0}.")
    R.append("")
    R.append("## 6. Что чаще предшествует сильному росту (вопрос 1 ТЗ)")
    R.append("")
    if len(prec_table):
        t1 = prec_table[(prec_table["target"] == "mfe10>=1%") & (prec_table["rate_overall"] > 0.02)]
        t1 = t1.sort_values("lift", ascending=False).head(15)
        R.append("Лифт частоты признака перед MFE(h10) >= +1% (lift = P(признак|цель)/P(признак|все), train):")
        R.append("")
        R.append(df_to_md(t1[["feature", "group", "rate_in_target", "rate_overall", "lift", "lift_pp"]], max_rows=15))
    R.append("")
    R.append("## 7. Исследование отдельных факторов (вопросы 2, 3, 8 ТЗ)")
    R.append("")
    if len(study):
        top = study[pd.to_numeric(study["n"], errors="coerce") >= cfg["min_signals"]["n"]].head(20)
        R.append("Топ-20 факторов по uplift к контролю (train, чистая h10):")
        R.append("")
        R.append(df_to_md(top[["condition", "group", "n", "n_days", "mean_net", "median_net", "win_rate",
                               "mean_mfe", "mean_mae", "uplift_ctrl", "q_bh", "month_pos_share", "status"]], max_rows=20))
        worst = study[pd.to_numeric(study["n"], errors="coerce") >= cfg["min_signals"]["n"]].tail(10)
        R.append("")
        R.append("Наименее полезные (uplift отрицателен или нулевой):")
        R.append("")
        R.append(df_to_md(worst[["condition", "n", "mean_net", "uplift_ctrl", "q_bh", "status"]], max_rows=10))
        mae_best = study[(pd.to_numeric(study["n"], errors="coerce") >= cfg["min_signals"]["n"])
                         & (pd.to_numeric(study["uplift_ctrl"], errors="coerce") > 0)] \
            .sort_values("mean_init_adverse_3", ascending=False).head(5)
        R.append("")
        R.append("Наименьшее начальное неблагоприятное движение (среди факторов с uplift>0):")
        R.append("")
        R.append(df_to_md(mae_best[["condition", "n", "mean_init_adverse_3", "p_init_adverse_gt_05",
                                    "uplift_ctrl"]], max_rows=5))
    R.append("")
    R.append("## 8. Комбинации факторов (гипотезы A–H, вопрос 4, 5, 7 ТЗ)")
    R.append("")
    if len(combos):
        R.append(df_to_md(combos[["hypothesis", "variant", "condition", "n", "mean_net", "win_rate",
                                  "uplift_ctrl", "delta_uplift_vs_prev", "filter_added_value",
                                  "q_bh", "status"]], max_rows=26))
    R.append("")
    R.append("## 9. Устойчивость параметров (вопрос 6 ТЗ)")
    R.append("")
    nb = paramstab.get("neighborhoods", [])
    if nb:
        R.append(df_to_md(pd.DataFrame(nb), max_rows=12))
    R.append("")
    R.append("Сетка целиком — [PARAMETER_STABILITY.csv](PARAMETER_STABILITY.csv), тепловая карта — "
             "charts/param_stability_heatmap.png.")
    R.append("")
    R.append("## 10. Независимая проверка (train/val/test + walk-forward)")
    R.append("")
    if cand_list:
        rows = []
        for c in cand_list:
            rows.append({"condition": c["condition"], "status": c["status"],
                         "train_mean_net": fmt_pct(c.get("mean_net")), "val_mean_net": fmt_pct(c.get("val_mean_net")),
                         "test_mean_net": fmt_pct(c.get("test_mean_net")),
                         "train_uplift": fmt_pct(c.get("uplift_ctrl")),
                         "val_uplift": fmt_pct(c.get("val_uplift_ctrl")),
                         "test_uplift": fmt_pct(c.get("test_uplift_ctrl")),
                         "boot95": f"[{fmt_pct(c.get('boot_ci_lo'))}; {fmt_pct(c.get('boot_ci_hi'))}]",
                         "stress05": fmt_pct(c.get("mean_net_stress05")),
                         "stress10": fmt_pct(c.get("mean_net_stress10"))})
        R.append(df_to_md(pd.DataFrame(rows), max_rows=14))
    R.append("")
    if len(wf_df):
        R.append("Walk-forward (фолды по 60 дней, параметры зафиксированы): средний uplift по фолдам — "
                 f"{fmt_pct(wf_df['uplift_ctrl'].mean())}; положительных фолдов: "
                 f"{(wf_df['uplift_ctrl'] > 0).sum()} из {len(wf_df)}. Детали — [WALK_FORWARD.csv](WALK_FORWARD.csv).")
    R.append("")
    R.append("## 11. Рейтинг кандидатов и карточки закономерностей")
    R.append("")
    for i, c in enumerate(cand_list, start=1):
        R.append(f"### Карточка {i}: `{c['condition']}`")
        R.append("")
        R.append(f"- **Статус**: {c['status']} ({_status_note(c['status'])}).")
        R.append(f"- **Критерий статуса**: {c.get('status_reasons', '-')}")
        R.append(f"- **Точное условие входа**: {c['condition']} — сигнал на закрытии свечи t, вход по open t+1, ТФ {tf_eff}.")
        R.append(f"- **Количество сигналов**: train {c.get('n')} (дней {c.get('n_days')}), val {c.get('val_n')}, test {c.get('test_n')}.")
        R.append(f"- **Средняя чистая доходность h{h1}**: train {fmt_pct(c.get('mean_net'))}, val {fmt_pct(c.get('val_mean_net'))}, test {fmt_pct(c.get('test_mean_net'))}.")
        R.append(f"- **Медианная чистая доходность h{h1}**: train {fmt_pct(c.get('median_net'))}.")
        R.append(f"- **MFE/MAE h{h1}** (грязные экскурсии): {fmt_pct(c.get('mean_mfe'))} / {fmt_pct(c.get('mean_mae'))}.")
        R.append(f"- **Вероятность достичь TP +1% раньше SL −1%** (консервативно): {_f(c.get('p_win_ref_tp1_sl1'), 1)}.")
        R.append(f"- **Среднее время до +0.5%**: {_f(c.get('median_bars_to_05'), 0, pct=False)} свечей (медиана, где достигнуто); "
                 f"доля достигших +0.5% в окне: {fmt_pct(c.get('hit_05_rate'))}.")
        R.append(f"- **Начальное движение**: средний adverse первых 3 свечей {fmt_pct(c.get('mean_init_adverse_3'))}; "
                 f"доля входов с откатом хуже −0.5% сразу: {fmt_pct(c.get('p_init_adverse_gt_05'))}.")
        R.append(f"- **Устойчивость по месяцам**: доля положительных месяцев {_f(c.get('month_pos_share'), 2, pct=False)} "
                 f"(из {c.get('months_with_signals')}).")
        R.append(f"- **Статистическая надёжность**: q_BH {_f(c.get('q_bh'), 3, pct=False)}, кластерная t {_f(c.get('clustered_t'), 2, pct=False)}, "
                 f"bootstrap 95% CI [{fmt_pct(c.get('boot_ci_lo'))}; {fmt_pct(c.get('boot_ci_hi'))}].")
        R.append(f"- **Результат после расходов**: включён во все чистые цифры (базовый slip 0.02%/сторона); "
                 f"стресс 0.05%: {fmt_pct(c.get('mean_net_stress05'))}, 0.10%: {fmt_pct(c.get('mean_net_stress10'))}.")
        R.append(f"- **Слабые стороны**: {'совмещение условий повышает риск подгонки; ' if ' & ' in c['condition'] else ''}"
                 f"см. статус и критерии; результат test получен один раз и не использовался для отбора.")
        R.append("")
        # блок сравнения с лабораторией
        R.append(f"**Блок для сравнения с MOEX-STRATEGY-LAB (раздел 19 ТЗ):** формула `{c['condition']}`; "
                 f"параметры — в названиях признаков; ТФ {tf_eff}; период train до {splits.get('train_end')}, "
                 f"val до {splits.get('val_end')}, test после; модель исполнения — сигнал по закрытию, вход по "
                 f"открытию следующей свечи, LONG, без плеча; расходы {side_cost(cfg) * 2 * 100:.2f}% круглая; "
                 f"горизонт оценки h{h1}; обработка неоднозначностей — консервативная (стоп первым). "
                 f"Результаты по периодам: train {fmt_pct(c.get('mean_net'))}, val {fmt_pct(c.get('val_mean_net'))}, "
                 f"test {fmt_pct(c.get('test_mean_net'))}.")
        R.append("")
        R.append("> Совпадение результатов двух программ на одной истории является воспроизводимостью расчётов, "
                 "а НЕ независимым подтверждением прибыльности. Независимое подтверждение возможно только "
                 "на новых данных, недоступных при исследовании.")
        R.append("")
    R.append("## 12. Исследование сопровождения (выходы) — вопросы 9, 10 ТЗ")
    R.append("")
    if len(exit_df):
        for cond, g in exit_df.groupby("condition"):
            best_tr = g.sort_values("mean_net", ascending=False).head(6)
            R.append(f"`{cond}` — лучшие варианты выхода по средней чистой доходности (train+val):")
            R.append("")
            R.append(df_to_md(best_tr[["variant", "n", "mean_net", "median_net", "win_rate", "mean_bars",
                                       "mean_mfe", "p_profit_then_loss"]], max_rows=6))
            R.append("")
    R.append("## 13. Примеры сделок (раздел 15 ТЗ)")
    R.append("")
    if len(ex_df):
        cnt = ex_df.groupby(["condition", "kind"]).size().unstack(fill_value=0)
        R.append(df_to_md(cnt.reset_index(), max_rows=6))
        R.append("")
        R.append("Полные таблицы — [TRADE_EXAMPLES.csv](TRADE_EXAMPLES.csv); свечные графики с отметками "
                 "входа/выхода и индикаторами — в каталоге charts/ (файлы trade_*.png). Примеры сопровождаются "
                 "общей статистикой в EXIT_STUDY.csv и карточках выше, чтобы исключить выбор только удачных случаев.")
    R.append("")
    R.append("## 14. Ответы на обязательные вопросы (раздел 18 ТЗ)")
    R.append("")
    answers = []
    if len(prec_table):
        t = prec_table[prec_table["target"] == "mfe10>=1%"].sort_values("lift", ascending=False).head(8)
        answers.append("1. Чаще всего сильному росту предшествуют: " + "; ".join(t["feature"].tolist()))
    if len(study):
        good = study[(pd.to_numeric(study["n"], errors="coerce") >= cfg["min_signals"]["n"])
                     & (pd.to_numeric(study["uplift_ctrl"], errors="coerce") > 0.0015)].head(8)
        answers.append("2. Реальное преимущество к контролю (uplift>0.15%): "
                       + ("; ".join(good["condition"].tolist()) if len(good) else "не обнаружено ни у одного фактора"))
        bad = study[(pd.to_numeric(study["n"], errors="coerce") >= cfg["min_signals"]["n"])
                    & (pd.to_numeric(study["uplift_ctrl"], errors="coerce") <= 0)].head(8)
        answers.append("3. Бесполезные (uplift<=0): " + ("; ".join(bad["condition"].tolist()) if len(bad) else "—"))
    if len(combos):
        fv = combos[combos["filter_added_value"] == "да"].head(8)
        answers.append("4. Фильтры, улучшившие вход: "
                       + ("; ".join((fv["hypothesis"] + ": " + fv["condition"]).tolist()) if len(fv) else "не выявлены"))
        fnv = combos[(combos["filter_added_value"] == "нет") & (combos["n_conditions"] > 1)].head(8)
        answers.append("5. Фильтры, только уменьшившие количество сделок без роста uplift: "
                       + ("; ".join((fnv["hypothesis"] + ": " + fnv["condition"]).tolist()) if len(fnv) else "—"))
    if nb:
        answers.append("6. Устойчивые области параметров: " + "; ".join(
            f"{r['param']} (соседи mean {fmt_pct(r['neighborhood_mean_net'])})" for r in nb[:5]))
    if cand_list:
        surv = [c["condition"] for c in cand_list if (c.get("val_uplift_ctrl") or -1) > 0]
        answers.append("7. Комбинации, выдержавшие независимую проверку (val uplift > 0): "
                       + ("; ".join(surv) if surv else "ни одна"))
        mae_sorted = sorted(cand_list, key=lambda c: (c.get("mean_init_adverse_3") or -1), reverse=True)
        answers.append("8. Наименьшее начальное неблагоприятное движение: " + "; ".join(
            f"{c['condition']} ({fmt_pct(c.get('mean_init_adverse_3'))})" for c in mae_sorted[:3]))
    if len(exit_df):
        tr_best = exit_df[exit_df["variant"].str.contains("Trailing")].sort_values("mean_net", ascending=False).head(3)
        answers.append("9. Потенциально подходят для trailing: "
                       + ("; ".join((tr_best["condition"] + " -> " + tr_best["variant"]).tolist()) if len(tr_best) else "не выявлено"))
        be_best = exit_df[exit_df["variant"].str.contains("BE")].sort_values("mean_net", ascending=False).head(3)
        answers.append("10. Потенциально подходят для breakeven: "
                       + ("; ".join((be_best["condition"] + " -> " + be_best["variant"]).tolist()) if len(be_best) else "не выявлено"))
    if len(combos):
        hyps = combos[combos["variant"] == "base"][["hypothesis", "uplift_ctrl", "n"]].sort_values("uplift_ctrl", ascending=False).head(5)
        answers.append("11. Гипотезы, достойные проверки на других акциях: " + "; ".join(
            f"{r['hypothesis']} (uplift {fmt_pct(r['uplift_ctrl'])}, n={r['n']})" for _, r in hyps.iterrows()))
    answers.append("12. Ненадёжными следует считать: результаты с q_BH >= 0.2; кандидатов со статусом "
                   "INSUFFICIENT_DATA и UNSTABLE; все цифры, полученные на не-5m таймфрейме (если применимо); "
                   "сигналы, качество которых не подтверждено на val/test.")
    R.extend(answers)
    R.append("")
    R.append("## 15. Ограничения и допущения")
    R.append("")
    R.append("- Одна бумага (VKCO) и один период; результаты не переносятся автоматически на другие инструменты.")
    R.append("- Модель расходов упрощена (фиксированные проценты без стакана); ликвидность учтена только "
             "качественно (обороты в DATA_QUALITY_REPORT).")
    R.append("- Горизонты пересекаются: соседние сигналы зависимы; учтено кластеризацией по дням и объединением "
             "эпизодов движений, но зависимость сигналов внутри дня сохраняется.")
    R.append("- Поправка БХ применяется к семейству тестов и консервативна; отсутствие значимости не трактуется "
             "как доказательство отсутствия эффекта.")
    R.append("- Объёмы агрессивных покупок/продаж недоступны; использованы помеченные PROXY-приближения.")
    R.append("- Все сделки виртуальные; торговые операции не совершаются; брокерские API не подключаются.")
    R.append("")
    R.append("## 16. Файлы исследования")
    R.append("")
    R.append("- DATA_QUALITY_REPORT.md, ENTRY_RESEARCH_REPORT.md (этот файл), RESEARCH_CONCLUSIONS.md")
    R.append("- INDICATOR_STUDY.csv, FACTOR_COMBINATIONS.csv, ENTRY_CANDIDATES.csv, OOS_VALIDATION.csv, "
             "PARAMETER_STABILITY.csv, TRADE_EXAMPLES.csv, WALK_FORWARD.csv, EXIT_STUDY.csv, MOVEMENT_STUDY.csv, "
             "PRECURSOR_LIFTS.csv")
    R.append("- candidates_results.json (машиночитаемые результаты кандидатов)")
    R.append("- charts/*.png — графики")
    R.append("")
    report_path = P["reports"] / "ENTRY_RESEARCH_REPORT.md"
    report_path.write_text("\n".join(R), encoding="utf-8")

    # ---------------- краткие выводы ----------------
    C = []
    C.append("# RESEARCH CONCLUSIONS — выводы исследования входов VKCO")
    C.append("")
    C.append(f"Фактический ТФ: **{tf_eff}**; период {vsum.get('period_from')}..{vsum.get('period_till')}. "
             f"Отрицательные результаты сохранены наравне с положительными.")
    C.append("")
    if cand_list:
        C.append("## Статусы кандидатов")
        C.append("")
        for c in cand_list:
            C.append(f"- `{c['condition']}` — **{c['status']}** ({_status_note(c['status'])}): "
                     f"train {fmt_pct(c.get('mean_net'))} (uplift {fmt_pct(c.get('uplift_ctrl'))}), "
                     f"val {fmt_pct(c.get('val_mean_net'))}, test {fmt_pct(c.get('test_mean_net'))}; "
                     f"{c.get('status_reasons', '')}")
        C.append("")
    else:
        C.append("Кандидатов не отобрано: ни один фактор не превысил порог uplift на train.")
        C.append("")
    C.append("## Что это значит для Samsung-V4-CORE")
    C.append("")
    prom = [c for c in cand_list if c["status"] in ("PROMISING", "WEAK")]
    if prom:
        C.append(f"- Для прототипирования в основном бэктестере передать {len(prom)} кандидатов "
                 f"с точными формулами (см. карточки в ENTRY_RESEARCH_REPORT.md и candidates_results.json).")
        C.append("- Начать с рекомендаций по сопровождению из EXIT_STUDY.csv (раздел 12 отчёта).")
    else:
        C.append("- Передавать в основной бэктестер нечего: кандидатов с подтверждённым преимуществом не найдено. "
                 "Это корректный отрицательный результат: экономия ресурсов основного бэктестера.")
    C.append("- Не переносить в V4-CORE комбинации с q_BH >= 0.2 и статусы UNSTABLE/INSUFFICIENT_DATA.")
    C.append("")
    C.append("## Ключевые ограничения")
    C.append("")
    C.append(f"- Таймфрейм фактически: {tf_eff}" + (" (5m недоступен из среды запуска — см. DATA_QUALITY_REPORT.md)" if tf_eff != cfg["timeframe"] else "."))
    C.append("- Одна бумага, один период, горизонт с пересекающимися окнами; контрольная выборка приближённая.")
    C.append("- Выводы о прибыльности стратегии НЕ делаются: исследование оценивает качество входа, а не стратегию.")
    concl_path = P["reports"] / "RESEARCH_CONCLUSIONS.md"
    concl_path.write_text("\n".join(C), encoding="utf-8")

    # ---------------- машиночитаемый JSON ----------------
    out = {
        "meta": {
            "symbol": cfg["symbol"], "tf_effective": tf_eff, "tf_requested": cfg["timeframe"],
            "period": [vsum.get("period_from"), vsum.get("period_till")],
            "splits": splits, "costs": cfg["costs"], "source": vsum.get("source_used"),
            "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "note": "Результаты качества входа; не являются утверждением о прибыльности стратегии.",
        },
        "candidates": [
            {
                "condition": c["condition"],
                "status": c["status"],
                "status_reasons": c.get("status_reasons"),
                "formula": {"signal_time": "close of candle t", "entry": "open of candle t+1",
                            "conditions": c["condition"].split(" & "), "timeframe": tf_eff,
                            "candle_handling": "conservative (stop first inside ambiguous candle)"},
                "periods": {"train": {"n": c.get("n"), "mean_net": c.get("mean_net"),
                                      "median_net": c.get("median_net"), "win_rate": c.get("win_rate"),
                                      "uplift_ctrl": c.get("uplift_ctrl")},
                            "val": {"n": c.get("val_n"), "mean_net": c.get("val_mean_net"),
                                    "uplift_ctrl": c.get("val_uplift_ctrl")},
                            "test": {"n": c.get("test_n"), "mean_net": c.get("test_mean_net"),
                                     "uplift_ctrl": c.get("test_uplift_ctrl")}},
                "excursions": {"mfe": c.get("mean_mfe"), "mae": c.get("mean_mae"),
                               "init_adverse_3": c.get("mean_init_adverse_3"),
                               "median_bars_to_05": c.get("median_bars_to_05"),
                               "hit_05_rate": c.get("hit_05_rate")},
                "statistics": {"q_bh": c.get("q_bh"), "clustered_t": c.get("clustered_t"),
                               "boot_ci": [c.get("boot_ci_lo"), c.get("boot_ci_hi")],
                               "month_pos_share": c.get("month_pos_share")},
                "stress": {"slip05": c.get("mean_net_stress05"), "slip10": c.get("mean_net_stress10")},
                "reference_rule": {"tp1_sl1_win_rate": c.get("p_win_ref_tp1_sl1"),
                                   "tp1_sl1_expected_net": c.get("exp_net_ref_tp1_sl1")},
            }
            for c in cand_list
        ],
    }
    save_json(P["reports"] / "candidates_results.json", out)
    print(f"[report] отчёты: ENTRY_RESEARCH_REPORT.md, RESEARCH_CONCLUSIONS.md, candidates_results.json; графиков: {len(charts_made)}")
    return [report_path, concl_path, P["reports"] / "candidates_results.json"]
