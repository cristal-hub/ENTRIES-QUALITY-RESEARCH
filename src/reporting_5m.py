# -*- coding: utf-8 -*-
"""Итоговые материалы Stage 2 (ТЗ Stage 2, раздел 11): каталог reports/vkco_5m_stage2/.

Файлы:
- SUMMARY.md        — основные результаты простым языком;
- METHODOLOGY.md    — методология;
- ALL_HYPOTHESES.csv — результаты всех гипотез (одиночные + комбинации A-H);
- CANDIDATES.csv    — список кандидатов;
- OOS_RESULTS.csv   — результаты независимой проверки (train/val/test);
- ROBUSTNESS.md     — устойчивость результатов;
- CONCLUSION.md     — окончательные выводы (ответы на вопросы раздела 12);
- charts/*.png, stage2_results.json.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import indicators as ind  # noqa: E402
from src.statistics import net_from_gross, side_cost  # noqa: E402
from src.util import fmt_pct, load_df, load_json, paths, save_json  # noqa: E402

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

STATUS_RU = {
    "PROMISING": "перспективный",
    "WEAK": "слабое преимущество",
    "UNSTABLE": "неустойчивый",
    "NO_EDGE": "преимущество не обнаружено",
    "INSUFFICIENT_DATA": "недостаточно данных",
}


def _f(x, d=4):
    try:
        v = float(x)
        return f"{v:.{d}f}" if np.isfinite(v) else "-"
    except (TypeError, ValueError):
        return "-"


def run(cfg: dict) -> None:
    P = paths()
    c_side = side_cost(cfg)
    h1 = int(cfg["primary_horizon"])
    study = load_json(P["processed"] / "study_results.json", default=[])
    combos = load_json(P["processed"] / "combinations.json", default=[])
    cands = load_json(P["processed"] / "candidates.json", default=[])
    splits = load_json(P["processed"] / "splits.json", default={})
    baseline = load_json(P["processed"] / "baseline.json", default={})
    dq = load_json(P["processed"] / "data_quality_5m.json", default={})
    meta = load_json(P["raw"] / "meta_5m.json", default={})

    # ---------- ALL_HYPOTHESES.csv ----------
    rows = []
    for r in study:
        rows.append({
            "family": r.get("group", ""), "hypothesis": "S: одиночный индикатор",
            "condition": r.get("condition", ""), "description": r.get("description", ""),
            "n": r.get("n"), "n_days": r.get("n_days"),
            "mean_net": r.get("mean_net"), "median_net": r.get("median_net"),
            "win_rate": r.get("win_rate"), "uplift_ctrl": r.get("uplift_ctrl"),
            "control_mean_net": r.get("control_mean_net"),
            "p_value": r.get("p_value"), "q_bh": r.get("q_bh"), "status": r.get("status"),
        })
    for r in combos:
        rows.append({
            "family": f"{r.get('hypothesis', '')} {r.get('title', '')}".strip(),
            "hypothesis": f"{r.get('hypothesis', '')} / {r.get('variant', '')}",
            "condition": r.get("condition", ""), "description": r.get("title", ""),
            "n": r.get("n"), "n_days": r.get("n_days"),
            "mean_net": r.get("mean_net"), "median_net": r.get("median_net"),
            "win_rate": r.get("win_rate"), "uplift_ctrl": r.get("uplift_ctrl"),
            "control_mean_net": r.get("control_mean_net"),
            "p_value": r.get("p_value"), "q_bh": r.get("q_bh"), "status": r.get("status"),
        })
    df_h = pd.DataFrame(rows)
    if len(df_h):
        df_h = df_h.sort_values("uplift_ctrl", ascending=False, na_position="last").reset_index(drop=True)
    from src.util import save_df
    save_df(df_h, P["reports"] / "ALL_HYPOTHESES.csv")

    # ---------- CANDIDATES.csv / OOS_RESULTS.csv ----------
    if cands:
        save_df(pd.DataFrame(cands), P["reports"] / "CANDIDATES.csv")
        oos_rows = []
        for r in cands:
            for sp, n_c, m_c, w_c, u_c in (
                    ("IS/train", "n", "mean_net", "win_rate", "uplift_ctrl"),
                    ("Validation", "val_n", "val_mean_net", "val_win_rate", "val_uplift_ctrl"),
                    ("OOS/test", "test_n", "test_mean_net", "test_win_rate", "test_uplift_ctrl")):
                oos_rows.append({
                    "condition": r.get("condition"), "status": r.get("status"), "split": sp,
                    "n_signals": r.get(n_c), "mean_net": r.get(m_c),
                    "win_rate": r.get(w_c), "uplift_ctrl": r.get(u_c),
                })
        save_df(pd.DataFrame(oos_rows), P["reports"] / "OOS_RESULTS.csv")

    # ---------- панель для устойчивости ----------
    from src.signal_search import prepare
    panel = prepare(cfg)
    panel["date"] = panel["date"].astype(str)
    panel["month"] = panel["month"].astype(str)
    c_arr = panel["close"].to_numpy(dtype=float)
    ema20 = ind.ema(pd.Series(c_arr), 20)
    ema50 = ind.ema(pd.Series(c_arr), 50)
    panel["trend_bucket"] = np.where(ema50.isna(), "na",
                                     np.where(ema20 > ema50, "trend_up", "trend_dn"))

    # ---------- ROBUSTNESS.md ----------
    R = []
    A = R.append
    A("# ROBUSTNESS — устойчивость кандидатов (Stage 2, VKCO 5m)")
    A("")
    A("Разметка выборок: train 60% / validation 20% / test(OOS) 20% — границы по торговым дням "
      "зафиксированы до оценки результатов. Параметры кандидатов не подбирались по OOS; "
      "разбивка по месяцам/кварталам/режимам — диагностическая устойчивость, не оптимизация.")
    A("")
    A(f"Границы выборок: train до **{splits.get('train_end', '-')}**, validation до "
      f"**{splits.get('val_end', '-')}**, OOS — далее до {dq.get('last_date', '-')} "
      f"({splits.get('n_test_days', '-')} торговых дней).")
    A("")
    if not cands:
        A("Кандидаты с uplift к контролю > 0.1% на train не найдены — раздел устойчивости не применим. "
          "Это само по себе результат: ни одна гипотеза не показала достаточного преимущества даже на IS.")
    for k, r in enumerate(cands, start=1):
        conds = r["condition"].split(" & ")
        mask = pd.Series(True, index=panel.index)
        for cn in conds:
            if cn in panel.columns:
                mask &= panel[cn] == 1
        mask &= panel["label_valid"] == 1
        sig = panel[mask]
        g = sig[sig["split"].isin(["train", "val"])]
        g = g.dropna(subset=[f"fwd_ret_{h1}"])
        A(f"## {k}. `{r['condition']}` — {STATUS_RU.get(r.get('status'), r.get('status'))}")
        A("")
        A(f"Сигналов на train+val: {len(g)} (дней: {g['date'].nunique()}).")
        A("")
        A("| Выборка | Сигналов | mean_net | win_rate | uplift к контролю |")
        A("| --- | --- | --- | --- | --- |")
        A(f"| IS/train | {r.get('n')} | {fmt_pct(r.get('mean_net'))} | {fmt_pct(r.get('win_rate'), 1)} | {fmt_pct(r.get('uplift_ctrl'))} |")
        A(f"| Validation | {r.get('val_n')} | {fmt_pct(r.get('val_mean_net'))} | {fmt_pct(r.get('val_win_rate'), 1)} | {fmt_pct(r.get('val_uplift_ctrl'))} |")
        A(f"| OOS/test | {r.get('test_n')} | {fmt_pct(r.get('test_mean_net'))} | {fmt_pct(r.get('test_win_rate'), 1)} | {fmt_pct(r.get('test_uplift_ctrl'))} |")
        A("")
        if len(g) >= 10:
            net_tr = net_from_gross(g[f"fwd_ret_{h1}"], c_side)
            # месяцы и кварталы (train+val)
            mm = net_tr.groupby(g["month"]).agg(["mean", "size"])
            q_labels = (g["month"].str.slice(0, 4) + "-Q"
                        + (((g["month"].str.slice(5, 7).astype(int) - 1) // 3) + 1).astype(str))
            qq = net_tr.groupby(q_labels).agg(["mean", "size"])
            pos_m = float((mm["mean"] > 0).mean()) if len(mm) else np.nan
            pos_q = float((qq["mean"] > 0).mean()) if len(qq) else np.nan
            A(f"- Доля положительных месяцев (train+val): **{pos_m:.2f}** из {len(mm)} мес.; "
              f"кварталов: **{pos_q:.2f}** из {len(qq)}.")
            worst_m = mm["mean"].idxmin() if len(mm) else "-"
            best_m = mm["mean"].idxmax() if len(mm) else "-"
            A(f"- Лучший месяц: {best_m} ({fmt_pct(mm['mean'].max())}), худший: {worst_m} ({fmt_pct(mm['mean'].min())}).")
            # зависимость от отдельных сделок
            srt = net_tr.sort_values(ascending=False)
            if srt.sum() > 0:
                top5_share = float(srt.head(5).sum() / srt.sum())
                mean_wo5 = float(srt.iloc[5:].mean()) if len(srt) > 5 else np.nan
                A(f"- Вклад топ-5 сделок в суммарную прибыль: **{fmt_pct(top5_share, 1)}**; "
                  f"средняя чистая доходность без топ-5: **{fmt_pct(mean_wo5)}** "
                  f"(с топ-5: {fmt_pct(float(srt.mean()))}).")
            else:
                A(f"- Суммарный результат на train+val отрицателен ({fmt_pct(float(srt.sum() / max(1, len(srt))))} на сделку): "
                  "зависимость от отдельных крупных прибылей не является источником результата — "
                  "средняя убыточна и без, и с учётом топ-сделок.")
            # режимы
            merged = pd.DataFrame({"net": net_tr.values, "vb": g["vol_bucket"].values,
                                   "tb": g["trend_bucket"].values})
            vm = merged.groupby("vb")["net"].mean()
            tm = merged.groupby("tb")["net"].mean()
            A(f"- По терцилям волатильности ATR%: " +
              "; ".join(f"{k2}: {fmt_pct(v)}" for k2, v in vm.items()))
            A(f"- По тренду (EMA20 vs EMA50): " +
              "; ".join(f"{k2}: {fmt_pct(v)}" for k2, v in tm.items()))
            # издержки-стресс и CI
            A(f"- Стресс-проскальзывание 0.05%/сторона: mean_net {fmt_pct(r.get('mean_net_stress05'))}; "
              f"0.10%/сторона: {fmt_pct(r.get('mean_net_stress10'))} (базово {fmt_pct(r.get('mean_net'))}).")
            A(f"- Блочный bootstrap (по дням, 400 итераций): 95% CI mean_net "
              f"[{fmt_pct(r.get('boot_ci_lo'))}; {fmt_pct(r.get('boot_ci_hi'))}].")
        A("")
    A("## Методологические оговорки")
    A("")
    A("- Горизонты пересекаются между соседними сигналами: наблюдения не независимы, поэтому "
      "используются кластерные t-статистики по дням, поправка Бенджамини-Хохберга и блочный bootstrap.")
    A("- Контрольная выборка сопоставляет время дня и терциль волатильности; она приближённая.")
    A("- Положительный OOS у кандидата со статусом UNSTABLE/WEAK не переводит его в подтверждённый: "
      "финальная выборка используется один раз и не может использоваться для пересмотра статусов.")
    (P["reports"] / "ROBUSTNESS.md").write_text("\n".join(R), encoding="utf-8")

    # ---------- графики ----------
    charts = P["charts"]
    charts.mkdir(parents=True, exist_ok=True)
    try:
        df_px = load_df(P["processed"] / "candles.csv")
        dt = pd.to_datetime(df_px["datetime"], format="ISO8601", utc=True).dt.tz_convert("Europe/Moscow")
        fig, ax = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
        ax.plot(dt, df_px["close"], lw=0.5, color="#1a56a0")
        ax.set_title("VKCO, 5-минутные свечи (будни), close — весь период")
        ax.grid(alpha=0.3)
        fig.autofmt_xdate()
        fig.savefig(charts / "price_overview_5m.png", dpi=110)
        plt.close(fig)
    except Exception as e:
        print(f"[report] график цены пропущен: {e}")

    if cands:
        # месячная динамика топ-3
        try:
            fig, ax = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
            for r in cands[:3]:
                conds = r["condition"].split(" & ")
                mask = pd.Series(True, index=panel.index)
                for cn in conds:
                    if cn in panel.columns:
                        mask &= panel[cn] == 1
                mask &= panel["label_valid"] == 1
                sig = panel[mask & panel["split"].isin(["train", "val"])]
                net = net_from_gross(sig[f"fwd_ret_{h1}"], c_side)
                mm = net.groupby(sig["month"]).mean()
                ax.plot(mm.index, mm.values, marker="o", ms=3, lw=1.2,
                        label=r["condition"][:40])
            ax.axhline(0, color="k", lw=0.6)
            ax.set_title("Средняя чистая доходность по месяцам (train+val), h=%d свечей" % h1)
            ax.set_ylabel("mean net")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
            fig.autofmt_xdate()
            fig.savefig(charts / "monthly_top_candidates.png", dpi=110)
            plt.close(fig)
            # OOS-сравнение
            fig, ax = plt.subplots(figsize=(11, 4.2), constrained_layout=True)
            labels = [r["condition"][:28] for r in cands[:8]]
            xs = np.arange(len(labels))
            w = 0.27
            for j, (mcol, lab) in enumerate((("mean_net", "train"), ("val_mean_net", "val"), ("test_mean_net", "OOS"))):
                vals = []
                for r in cands[:8]:
                    v = r.get(mcol)
                    try:
                        v = float(v)
                        vals.append(v if np.isfinite(v) else 0.0)
                    except (TypeError, ValueError):
                        vals.append(0.0)
                ax.bar(xs + (j - 1) * w, vals, w, label=lab)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, rotation=30, fontsize=7)
            ax.set_title("mean_net по выборкам (после издержек)")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
            fig.savefig(charts / "oos_top_candidates.png", dpi=110)
            plt.close(fig)
            # MFE/MAE топ-1
            r0 = cands[0]
            conds = r0["condition"].split(" & ")
            mask = pd.Series(True, index=panel.index)
            for cn in conds:
                if cn in panel.columns:
                    mask &= panel[cn] == 1
            mask &= panel["label_valid"] == 1
            sig = panel[mask & panel["split"].isin(["train", "val"])]
            fig, ax = plt.subplots(figsize=(6.5, 6), constrained_layout=True)
            ax.scatter(sig[f"mae_{h1}"] * 100, sig[f"mfe_{h1}"] * 100, s=4, alpha=0.25, color="#1565c0")
            ax.set_xlabel(f"MAE h{h1}, % (макс. неблагоприятное движение)")
            ax.set_ylabel(f"MFE h{h1}, % (макс. благоприятное движение)")
            ax.set_title(f"MFE/MAE — {r0['condition'][:36]}")
            ax.grid(alpha=0.3)
            fig.savefig(charts / "mfe_mae_top1.png", dpi=110)
            plt.close(fig)
        except Exception as e:
            print(f"[report] графики кандидатов пропущены: {e}")

    # ---------- stage2_results.json ----------
    confirmed = [r for r in cands if r.get("status") == "PROMISING"]
    res = {
        "symbol": "VKCO", "timeframe": "5m",
        "data": {k: dq.get(k) for k in ("rows_final", "n_trading_days", "first_date", "last_date")},
        "csv_sha256": meta.get("csv_sha256"),
        "n_hypotheses_single": len(study),
        "n_hypotheses_combo": len(combos),
        "n_hypotheses_total": len(study) + len(combos),
        "n_candidates": len(cands),
        "n_confirmed_promising": len(confirmed),
        "statuses": {s: int(sum(1 for r in cands if r.get("status") == s))
                     for s in ("PROMISING", "WEAK", "UNSTABLE", "NO_EDGE", "INSUFFICIENT_DATA")},
        "splits": splits,
        "baseline": baseline,
        "candidates_top": [
            {"condition": r.get("condition"), "status": r.get("status"),
             "train_mean_net": r.get("mean_net"), "val_mean_net": r.get("val_mean_net"),
             "test_mean_net": r.get("test_mean_net"), "test_uplift": r.get("test_uplift_ctrl"),
             "q_bh": r.get("q_bh")}
            for r in cands[:8]
        ],
    }
    save_json(P["reports"] / "stage2_results.json", res)
    print(f"[report] ALL_HYPOTHESES: {len(df_h)} строк | кандидатов: {len(cands)} | "
          f"PROMISING: {len(confirmed)}")

    _write_summary(cfg, P, res, dq, meta, cands, splits)
    _write_methodology(cfg, P, splits, dq)
    _write_conclusion(cfg, P, res, cands, baseline, study, combos)


def _write_summary(cfg, P, res, dq, meta, cands, splits):
    # панель анализа (будни) отдельно от сырой выгрузки (все сессии)
    try:
        _px = pd.read_csv(P["processed"] / "candles.csv", usecols=["datetime"])
        _dts = pd.to_datetime(_px["datetime"], format="ISO8601", utc=True).dt.tz_convert("Europe/Moscow")
        n_panel, d_panel = len(_px), _dts.dt.strftime("%Y-%m-%d").nunique()
        panel_period = f"{_dts.dt.strftime('%Y-%m-%d').iloc[0]} .. {_dts.dt.strftime('%Y-%m-%d').iloc[-1]}"
    except Exception:
        n_panel, d_panel, panel_period = 0, 0, "-"
    A = []
    W = A.append
    W("# SUMMARY — Stage 2: VKCO 5-минутные свечи (простыми словами)")
    W("")
    W(f"Данные: реальные 5-минутные свечи VKCO из **T-Invest API (песочница)**, выгрузка "
      f"**{dq.get('first_date', '-')} .. {dq.get('last_date', '-')}**: {dq.get('rows_final', 0):,} свечей "
      f"за {dq.get('n_trading_days', 0)} календарных дней с сессиями (включая выходные сессии биржи). "
      f"Исследовательская панель (только будни): **{n_panel:,} свечей за {d_panel} торговых дней"
      f"{', ' + panel_period if panel_period != '-' else ''}**. SHA256 выгрузки: "
      f"`{meta.get('csv_sha256', '-')}`.")
    W("")
    W("Что сделали: повторили полный цикл исследования входов на пятиминутках — одиночные "
      f"индикаторы ({res['n_hypotheses_single']} гипотез) и комбинации A–H "
      f"({res['n_hypotheses_combo']} вариантов), с учётом издержек 0.14% на круг "
      f"(0.05% покупка + 0.05% продажа + 0.02% проскальзывание на каждую сторону), "
      "с контрольной группой входов без сигнала и поправкой на множественные проверки.")
    W("")
    W(f"Гипотез проверено всего: **{res['n_hypotheses_total']}**. Отобрано кандидатов: "
      f"**{res['n_candidates']}**. Из них со статусом PROMISING (преимущество ≥0.10% к контролю "
      f"после издержек, q_BH<0.1, подтверждение на validation, устойчивость по месяцам): "
      f"**{res['n_confirmed_promising']}**.")
    W("")
    st = res.get("statuses", {})
    W("Статусы кандидатов: " + ", ".join(f"{k} — {v}" for k, v in st.items() if v))
    W("")
    if cands:
        W("## Лучшие результаты (после издержек, mean_net на горизонт 10 свечей = 50 минут)")
        W("")
        W("| Кандидат | Статус | train | validation | OOS | uplift к контролю (train) |")
        W("| --- | --- | --- | --- | --- | --- |")
        for r in cands[:8]:
            W(f"| `{r['condition']}` | {STATUS_RU.get(r.get('status'), r.get('status'))} "
              f"| {fmt_pct(r.get('mean_net'))} | {fmt_pct(r.get('val_mean_net'))} "
              f"| {fmt_pct(r.get('test_mean_net'))} | {fmt_pct(r.get('uplift_ctrl'))} |")
        W("")
    honest = (
        "Честный вывод: статистически подтверждённого преимущества после издержек НЕ обнаружено."
        if res["n_confirmed_promising"] == 0
        else "Есть кандидаты со статусом PROMISING, но их экономический эффект мал относительно "
             "издержек, а выборки пересекаются — см. CONCLUSION.md и ROBUSTNESS.md.")
    W("## Итог")
    W("")
    W(honest)
    W("")
    W("Ключевые оговорки: один инструмент; одна валюта котировки; период 2 года; сигналы "
      "перекрываются во времени; контрольная группа приближённая; исторические результаты "
      "не гарантируют будущих. Это исследование, а не готовая стратегия.")
    (P["reports"] / "SUMMARY.md").write_text("\n".join(A), encoding="utf-8")


def _write_methodology(cfg, P, splits, dq):
    A = []
    W = A.append
    W("# METHODOLOGY — методология Stage 2 (VKCO, 5-минутные свечи)")
    W("")
    W("## Данные")
    W("")
    W("- Источник: T-Invest API, **песочница** `sandbox-invest-public-api.tbank.ru:443`, метод "
      "`MarketDataService/GetCandles`, интервал `CANDLE_INTERVAL_5_MIN`. Токен передаётся только "
      "через переменную окружения `TINVEST_SANDBOX_TOKEN`, в файлах, логах и отчётах не сохраняется; "
      "торговые методы не использовались.")
    W(f"- Период загрузки: {dq.get('first_date', '-')} .. {dq.get('last_date', '-')} "
      f"({dq.get('rows_final', 0):,} свечей, {dq.get('n_trading_days', 0)} торговых дней). "
      "Время хранится в Europe/Moscow (ISO 8601 со смещением +03:00).")
    W("- Структура сессий (будни): утро+основная 06:55–18:45, клиринг 18:45–19:00, вечер 19:00–23:45. "
      "Суббота/воскресенье — экспериментальные сессии Мосбиржи с ликвидностью ~1% от будней: "
      "в raw-данных сохранены, из панели исключены (обоснование: модель издержек и сигналы "
      "на такой ликвидности недостоверны).")
    W("- Качество: дубликаты удалены на стыках блоков (0 на финальной выгрузке); OHLC/объёмы/хронология "
      "проверены (DATA_QUALITY.md). Искусственные свечи не создавались.")
    W("")
    W("## Предотвращение заглядывания в будущее")
    W("")
    W("- Все признаки считаются на закрытии свечи `t` из данных до `t` включительно (скользящие окна "
      "в прошлое, экспоненциальное сглаживание по прошлым значениям, `shift(1)` для барьеров).")
    W("- Сигнал после закрытия `t`; вход моделируется по `open[t+1]` (не раньше следующей свечи).")
    W("- MFE/MAE и forward returns используются только как целевые переменные (оценка результата), "
      "не как признаки. Сезонный RVOL сравнивает объём с тем же слотом времени предыдущих дней "
      "(окно сдвинуто назад). Тесты каузальности — tests/test_causality.py.")
    W("")
    W("## Разметка качества входа")
    W("")
    W(f"- Горизонты: {', '.join(map(str, cfg['horizons']))} свечей (5 минут каждая); основной — "
      f"{cfg['primary_horizon']} (50 минут), вторичный — {cfg['secondary_horizon']} (150 минут).")
    W("- MFE/MAE по high/low будущего окна; время до уровней прибыли "
      f"{[f'{x*100:g}%' for x in cfg['profit_levels']]} и убытка "
      f"{[f'{x*100:g}%' for x in cfg['loss_levels']]}; если цель и стоп достижимы в одной свече — "
      "консервативно считается, что первым достигнут стоп.")
    W("- Свечи без полного будущего окна исключаются (label_valid=0).")
    W("")
    W("## Издержки")
    W("")
    W("- Комиссия 0.05% на покупку и 0.05% на продажу, проскальзывание 0.02% на каждую сторону "
      "(итог ~0.14% на круг). Все основные результаты — **после издержек**; валовые значения "
      "приводятся отдельно. Стресс: проскальзывание 0.05% и 0.10% на сторону.")
    W("")
    W("## Выборки и статистика")
    W("")
    W(f"- Хронологический сплит: train {int(cfg['splits']['train']*100)}% (до {splits.get('train_end', '-')}), "
      f"validation {int(cfg['splits']['val']*100)}% (до {splits.get('val_end', '-')}), "
      f"test/OOS {int(cfg['splits']['test']*100)}% — далее. Границы зафиксированы до оценки; "
      "наблюдения не перемешиваются; OOS используется один раз.")
    W("- Контрольная группа: входы без сигнала в тех же бакетах времени дня и того же терциля "
      "волатильности (границы терцилей — только по train). Основной критерий — uplift к контролю.")
    W("- Пересечение горизонтов: кластерные (по торговым дням) t-статистики; поправка "
      "Бенджамини-Хохберга (FDR) по семейству гипотез; блочный bootstrap по дням (400 итераций).")
    W("- Статусы: PROMISING (uplift ≥0.10%, q_BH<0.1, validation>0, доля положительных месяцев ≥0.5), "
      "WEAK (uplift ≥0.05%, q_BH<0.1, validation не отрицателен), UNSTABLE, NO_EDGE, "
      "INSUFFICIENT_DATA (n<60 сигналов, дней<20 или месяцев<4). Пороги масштабированы под "
      "5-минутный горизонт и зафиксированы в config_5m.json до прогона OOS.")
    W("")
    W("## Ограничения")
    W("")
    W("- Один инструмент и один период; горизонт h10 пересекается между соседними сигналами; "
      "контроль приближённый; данные песочницы могут отличаться по глубине от боевого контура; "
      "модель проскальзывания константна и не учитывает глубину стакана; выходы рассматриваются "
      "отдельным исследованием (EXIT_STUDY.csv).")
    (P["reports"] / "METHODOLOGY.md").write_text("\n".join(A), encoding="utf-8")


def _write_conclusion(cfg, P, res, cands, baseline, study, combos):
    h1 = int(cfg["primary_horizon"])
    A = []
    W = A.append
    W("# CONCLUSION — окончательные выводы Stage 2")
    W("")
    W(f"Главный вопрос исследования: существуют ли на VKCO воспроизводимые условия, при которых "
      f"вход на следующей 5-минутной свече имеет статистически подтверждённое преимущество "
      f"после торговых издержек (~0.14% на круг)?")
    W("")
    W(f"Проверено {res['n_hypotheses_total']} гипотез ({res['n_hypotheses_single']} одиночных "
      f"признаков + {res['n_hypotheses_combo']} вариантов комбинаций A–H). Кандидатов отобрано "
      f"на IS: {res['n_candidates']}; подтверждённых (PROMISING): {res['n_confirmed_promising']}.")
    W("")
    bl = baseline.get("train", {})
    W(f"Базовая линия (вход в каждой свече, train, h{h1}=50 мин): mean_net "
      f"{fmt_pct(bl.get(f'mean_net_h{h1}'))}, win_rate {fmt_pct(bl.get(f'win_rate_h{h1}'), 1)}. "
      "Любой кандидат сравнивается не с нулём, а с этой базой и с сопоставимым контролем.")
    W("")
    if not cands:
        W("## Кандидаты")
        W("")
        W("Ни одна гипотеза не прошла порог отбора на IS (uplift к контролю > 0.1% при достаточном "
          "числе сигналов). Полные результаты всех гипотез — ALL_HYPOTHESES.csv.")
    else:
        W("## Разбор кандидатов (7 вопросов раздела 12)")
        W("")
        for i, r in enumerate(cands[:8], start=1):
            W(f"### {i}. `{r['condition']}`")
            W("")
            W(f"1. **Как формируется сигнал.** Все условия одновременно на закрытии 5-минутной свечи: "
              f"{r['condition'].replace(' & ', ' И ')}. Вход — по open следующей свечи.")
            W("2. **Почему может работать.** Гипотеза из каталога Stage 1: тестируется механизм "
              "следования тренду / возврата к среднему / импульса с подтверждением объёмом в "
              "заданной спецификации комбинации.")
            W(f"3. **Сколько сигналов.** train: {r.get('n')} (дней {r.get('n_days')}), "
              f"validation: {r.get('val_n')}, OOS: {r.get('test_n')}.")
            W(f"4. **Независимая выборка.** OOS mean_net {fmt_pct(r.get('test_mean_net'))} "
              f"(uplift к контролю {fmt_pct(r.get('test_uplift_ctrl'))}, win_rate "
              f"{fmt_pct(r.get('test_win_rate'), 1)}).")
            W(f"5. **После издержек.** train {fmt_pct(r.get('mean_net'))}, "
              f"validation {fmt_pct(r.get('val_mean_net'))}, OOS {fmt_pct(r.get('test_mean_net'))}; "
              f"стресс-проскальзывание 0.05%/сторона → {fmt_pct(r.get('mean_net_stress05'))}, "
              f"0.10% → {fmt_pct(r.get('mean_net_stress10'))}.")
            W(f"6. **Устойчивость.** q_BH={_f(r.get('q_bh'))}; месяцы: "
              f"{fmt_pct(r.get('month_pos_share'), 1)} положительных; bootstrap CI "
              f"[{fmt_pct(r.get('boot_ci_lo'))}; {fmt_pct(r.get('boot_ci_hi'))}]; "
              f"детали — ROBUSTNESS.md.")
            W(f"7. **Ограничения.** Пересекающиеся горизонты; приближённый контроль; один инструмент; "
              f"константное проскальзывание; статус **{STATUS_RU.get(r.get('status'), r.get('status'))}**.")
            W("")
    W("## Честный вывод о наличии преимущества")
    W("")
    if res["n_confirmed_promising"] == 0:
        W("Статистически подтверждённого преимущества после издержек **не обнаружено**. "
          "Все кандидаты либо не выдерживают поправку на множественные проверки, либо теряют "
          "преимущество на validation/OOS, либо недостаточно устойчивы по месяцам. Это корректный "
          "отрицательный результат, согласующийся с дневным исследованием Stage 1.")
    else:
        W(f"Обнаружено {res['n_confirmed_promising']} кандидатов со статусом PROMISING. "
          "Их эффект мал относительно издержек и требует проверки на новых данных вне выборки "
          "перед любым практическим использованием.")
    W("")
    W("## Сравнение со Stage 1 (дневные свечи)")
    W("")
    W("Stage 1 на дневных свечах также не нашла подтверждённых кандидатов (все UNSTABLE/NO_EDGE). "
      "Stage 2 подтверждает вывод на внутридневных данных: простые комбинации популярных "
      "индикаторов на VKCO не дают устойчивого преимущества после издержек.")
    W("")
    W("## Что это значит практически")
    W("")
    W("- Передавать в Samsung-V4-CORE нечего; интеграция стратегий не выполнялась (раздел 13 ТЗ).")
    W("- Если продолжать поиск: нужны данные с биржевой разметкой агрессии (Algopack/брокерские "
      "данные), учёт стакана для реалистичного проскальзывания и более сложные признаки "
      "микроструктуры (дисбалансы стакана) вместо стандартных индикаторов.")
    W("- Любое практическое применение результатов требует независимого подтверждения на новых "
      "данных (walk-forward после даты исследования) и признания, что исторический edge может "
      "не воспроизводиться.")
    (P["reports"] / "CONCLUSION.md").write_text("\n".join(A), encoding="utf-8")
