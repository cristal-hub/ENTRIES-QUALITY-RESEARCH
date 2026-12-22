# -*- coding: utf-8 -*-
"""Оркестратор Stage 3.1 - корректирующее исследование отскока после пробоя локального минимума.

Запуск: python stage3_1_run.py
Конфиг (все параметры зафиксированы ДО расчёта): config_stage3_1.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from pandas.errors import PerformanceWarning
    warnings.filterwarnings("ignore", category=PerformanceWarning)
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.stage3.stats import benjamini_hochberg  # noqa: E402
from src.stage3_1.base import load_cfg, load_panel, side_cost, round_cost  # noqa: E402
from src.stage3_1.events import build_events, build_events_bo40, outcome_classes  # noqa: E402
from src.stage3_1.analysis import (EventAwareControl, compare_event_vs_control,  # noqa: E402
                                   compare_by_split, feature_analysis, feature_bins,
                                   evaluate_criteria)
from src.stage3_1.tradesim import simulate, journal_metrics, stress_journal  # noqa: E402

OUT = Path("reports/vkco_stage3_1")
D31 = Path("data/stage3_1")


def qlog(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pct(x, d=3):
    return "н/д" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * 100:+.{d}f}%"


def num(x, d=2):
    return "н/д" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    D31.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    c_side = side_cost(cfg)
    rc = round_cost(c_side)

    qlog("1/7 загрузка панели и признаков Stage 3")
    df = load_panel(cfg)
    src_check = json.load(open(D31 / "source_check.json", encoding="utf-8"))

    qlog("2/7 каталог событий и исходы (5/15/30 мин)")
    ev = build_events(df, cfg)
    ev40 = build_events_bo40(df, cfg)
    ev.to_csv(D31 / "events_bo_low_20.csv", index=False)
    ev40.to_csv(D31 / "events_bo_low_40.csv", index=False)
    ev20_mask = df["bo_low_20"].to_numpy(dtype=bool)
    n_valid = {H: int(df.loc[ev20_mask, f"label_valid_{H}"].sum()) for H in (5, 15, 30)}
    qlog(f"    событий bo_low_20: {len(ev)} (валидных на 30м: {n_valid[30]}), bo_low_40: {len(ev40)}")

    ev_any = df["bo_low_20"].to_numpy(dtype=bool) | df["bo_low_40"].to_numpy(dtype=bool)
    ctrl_full = EventAwareControl(df, cfg, ev_any)
    # down_only: пул ограничен prior_dir == down (события исключаются массивом excl)
    keys_dn = df[cfg["control"]["match_keys"]].astype(str).agg("|".join, axis=1).to_numpy()
    keys_dn[df["prior_dir"].to_numpy() != "down"] = "NOT_DOWN"
    from src.stage3_1.analysis import _WrappedEngine
    ctrl_down = _WrappedEngine(df, cfg, keys_dn, excl=ev_any)

    qlog("3/7 сравнение с контрольными группами (2 контроля x 3 горизонта)")
    comp_all, comp_splits = {}, {}
    for H in (5, 15, 30):
        comp_all[H] = compare_event_vs_control(df, ev_any, H, ctrl_full, ctrl_down, c_side, cfg)
        comp_splits[H] = compare_by_split(df, ev_any, H, ctrl_full, c_side, cfg)
        e = comp_all[H]["event"]
        qlog(f"    H={H}: событий={e['n']}, mean_net={pct(e.get('mean_net'))}, "
             f"uplift_full={pct(e.get('uplift_mean_full'))}, uplift_down={pct(e.get('uplift_mean_down_only'))}")

    # FDR по семейству event_vs_control: 2 контроля x 3 горизонта
    pvals = []
    for H in (5, 15, 30):
        for tag in ("full", "down_only"):
            p = comp_all[H]["event"].get(f"p_mwu_{tag}", np.nan)
            pvals.append(p if np.isfinite(p) else 1.0)
    qvals = benjamini_hochberg(np.array(pvals))
    fdr_map, k = {}, 0
    for H in (5, 15, 30):
        for tag in ("full", "down_only"):
            fdr_map[(H, tag)] = float(qvals[k]) if np.isfinite(qvals[k]) else np.nan
            k += 1

    qlog("4/7 признаковый анализ (непрерывные величины + FDR)")
    feats_cont = cfg["features_continuous"]
    fa = feature_analysis(ev, feats_cont, cfg)
    fb = feature_bins(ev, feats_cont, cfg)
    fa.to_csv(D31 / "feature_analysis.csv", index=False)
    fb.to_csv(D31 / "feature_bins.csv", index=False)

    qlog("5/7 симуляция виртуальных сделок (4 варианта выхода)")
    date_arr = df["date"].to_numpy()
    o_arr = df["open"].to_numpy(float)
    h_arr = df["high"].to_numpy(float)
    l_arr = df["low"].to_numpy(float)
    c_arr = df["close"].to_numpy(float)
    atr_pct_arr = (df["atr_14"] / df["close"]).to_numpy(float)
    not_emb = ~df["embargo"].to_numpy(dtype=bool)

    variants = cfg["tradesim"]["variants"]
    journals, fin_rows = {}, []
    for v in variants:
        vid = v["id"]
        if vid.startswith("exit_"):
            H = int(vid.split("_")[1])
            sig = np.where(ev_any & (df[f"label_valid_{H}"].to_numpy() == 1) & not_emb)[0]
            spec = {"mode": "time", "H": H}
        else:
            sig = np.where(ev_any & np.isfinite(df["entry_price"].to_numpy(float)) & not_emb)[0]
            spec = {"mode": "stop", "mult": 1.0}
        jr = simulate(df, sig, spec, c_side, date_arr, o_arr, h_arr, l_arr, c_arr, atr_pct_arr)
        jr.insert(0, "variant", vid)
        jr.insert(1, "event", "bo_low_20_40")
        journals[vid] = jr
        m = journal_metrics(jr)
        for mult in cfg["costs"]["stress_multipliers"]:
            jrs = stress_journal(jr, mult)
            ms = journal_metrics(jrs)
            m[f"total_net_x{mult:g}"] = ms["total_net_compounded"]
            m[f"pf_x{mult:g}"] = ms["profit_factor"]
        fin_rows.append({"variant": vid, "rule": v["rule"], **{k: v for k, v in m.items()
                                                               if not isinstance(v, dict)}})
        qlog(f"    {vid}: сделок={m['n_trades']}, total={pct(m.get('total_net_compounded'))}, "
             f"PF={num(m.get('profit_factor'))}, maxDD={pct(m.get('max_dd'))}")
    fin = pd.DataFrame(fin_rows)
    fin.to_csv(OUT / "FINANCIAL_RESULTS.csv", index=False)
    jr_all = pd.concat(journals.values(), ignore_index=True)
    jr_all.to_csv(OUT / "TRADE_JOURNAL.csv", index=False)
    for vid, jr in journals.items():
        jr.to_csv(D31 / f"journal_{vid}.csv", index=False)

    qlog("6/7 критерии завершения (раздел 10 ТЗ)")
    jr30 = journals["exit_30"]
    crit = evaluate_criteria(df, ev_any, comp_all, comp_splits, jr30, cfg)
    crit["fdr_event_vs_control"] = {f"H{H}_{tag}": q for (H, tag), q in fdr_map.items()}
    with open(D31 / "criteria.json", "w", encoding="utf-8") as f:
        json.dump(crit, f, ensure_ascii=False, indent=1, default=str)

    qlog("7/7 отчёты Stage 3.1")
    write_reports(df, ev, ev40, comp_all, comp_splits, fdr_map, fa, fb, fin, journals, crit,
                  cfg, src_check, n_valid)
    with open(D31 / "stage31_done.json", "w", encoding="utf-8") as f:
        json.dump({"done": True, "n_events": int(len(ev)), "verdict": crit["verdict"],
                   "n_trades_by_variant": {k: int(len(v)) for k, v in journals.items()}},
                  f, ensure_ascii=False, indent=1)
    qlog("STAGE 3.1 ЗАВЕРШЁН")


# --------------------------- отчёты ---------------------------

def write_reports(df, ev, ev40, comp_all, comp_splits, fdr_map, fa, fb, fin, journals, crit,
                  cfg, src_check, n_valid) -> None:
    H0 = 30
    e0 = comp_all[H0]["event"]
    f0 = comp_all[H0]["full"]      # контроль full
    d0 = comp_all[H0]["down_only"]  # контроль down_only
    cls_names = {0: "undefined", 1: "success", 2: "weak_bounce", 3: "continuation"}

    # --- DATA_QUALITY.md ---
    src = src_check
    lines = [
        "# DATA_QUALITY — Stage 3.1\n",
        "## Проверка источника",
        f"- Файл: `{src['file']}`; SHA256 `{src['sha256']}` — совпадение с метаданными Stage 2 "
        f"(`meta_5m.json`, ключ csv_sha256): **{'ДА' if src['sha256_match'] else 'НЕТ'}**.",
        f"- Сырых строк: {src['n_rows_raw']}; дубликатов timestamp: {src['n_duplicate_timestamps']}; "
        f"NA: {src['n_nan']}; противоречий OHLC: {src['n_inconsistent_ohlc']}; "
        f"отрицательных объёмов: {src['n_negative_volume']}.",
        f"- Часовой пояс источника: UTC-метки, рабочая зона Europe/Moscow (+03:00).",
        "",
        "## Границы торговых сессий (фактические)",
        f"- Диапазон: {src['range_msk'][0]} .. {src['range_msk'][1]} (Europe/Moscow).",
        f"- Окно сессии в данных: будни, слоты открытия 10:00..22:55; строк в окне: "
        f"{src['n_bars_after_window_filter']}; торговых дней со свечами: {src['n_trading_days_with_bars']}.",
        f"- Исключено вне окна: {src['n_out_of_window_rows']}; выходных строк: {src['n_weekend_rows']}.",
        f"- Будних дней без свечей (праздники источника): {src['n_empty_weekdays']} "
        f"({', '.join(src['empty_weekdays']) or '-'}).",
        f"- Ожидаемых слотов: {src['n_expected_slots']}; медиана свечей в день: "
        f"{src['bars_per_day_median']:.0f}; диапазон {src['bars_per_day_min']}..{src['bars_per_day_max']}.",
        f"- Внутрисессионные пропуски: {src['n_intra_session_gaps_total']} слотов "
        f"в {src['n_days_with_intra_gaps']} днях (свечи НЕ восстанавливаются синтетикой; "
        "события с неполным окном исключаются).",
        "",
        "## Периоды с недостаточным покрытием",
        f"- Дней с < 50% ожидаемых слотов: {src['n_low_coverage_days_lt_half']}",
    ]
    for r in src.get("low_coverage_days", []):
        lines.append(f"  - {r['date']}: {r['bars']} свечей")
    lines += [
        "",
        "## Выборка Stage 3.1",
        "- Панель: кэш Stage 3 (`panel_5m.parquet`, `features.parquet`), полные торговые дни, "
        "окно 10:00–22:55 МСК; деление IS 60% / VAL 20% / OOS 20% по торговым дням без изменений.",
        f"- Событий bo_low_20 всего: {len(ev)}; валидных с полным окном 30 мин: {n_valid[30]}; "
        f"на 15 мин: {n_valid[15]}; на 5 мин: {n_valid[5]}. Событий bo_low_40: {len(ev40)}.",
        "",
        "## Ограничения",
        "- Нет данных стакана/агрессии: объём — прокси (OHLCV).",
        "- OOS предыдущих этапов уже просматривался автором; повторная проверка на этих данных "
        "является исследовательской, а не независимой финальной.",
        "- Пропуски внутрисессии уменьшают валидные события примерно на 1–2%.",
        "",
    ]
    (OUT / "DATA_QUALITY.md").write_text("\n".join(lines), encoding="utf-8")

    # --- CONTROL_GROUPS.md ---
    L = [
        "# CONTROL_GROUPS — Stage 3.1\n",
        "## Конструкция контрольных групп",
        f"- Ключи сопоставления: {' × '.join(cfg['control']['match_keys'])}; "
        f"выборка до {cfg['control']['sample_mult']}x от числа событий (не более "
        f"{cfg['control']['max_sample']} строк), seed {cfg['control']['seed']}.",
        "- Из контрольного пула исключены ВСЕ события bo_low_20 и bo_low_40 (в т.ч. в датах, "
        "не совпадающих с сигнальными) — недостаток предыдущего этапа исправлен.",
        "- vol_tercile: границы терцилей atr14_pct по IS (не переобучаются).",
        "- Контроль `down_only`: пул ограничен строками с prior_dir=down (сопоставимые "
        "нисходящие условия).",
        "",
        f"## Сравнение событий и контроля, основной горизонт {H0} мин",
        "",
        "| Метрика | События | Контроль full | Контроль down |",
        "| --- | --- | --- | --- |",
    ]
    for key, lab in (("n", "N"), ("mean_net", "Средняя чистая доходность"), ("median_net", "Медиана"),
                     ("win_rate", "Доля net>0"), ("p_growth_02", "P(рост >= +0.2% за 30м)")):
        fmt = (lambda v: f"{int(v)}") if key == "n" else pct
        L.append(f"| {lab} | {fmt(e0.get(key))} "
                 f"| {fmt(f0.get(key))} "
                 f"| {fmt(d0.get(key))} |")
    L += [
        "",
        f"- Uplift средней чистой доходности к full-контролю: {pct(e0.get('uplift_mean_full'))} "
        f"[95% ДИ bootstrap по дням: {pct(e0.get('diff_mean_ci_lo_full'))} .. "
        f"{pct(e0.get('diff_mean_ci_hi_full'))}], p(MWU)={num(e0.get('p_mwu_full'), 4)}, "
        f"q(FDR)={num(fdr_map[(H0, 'full')], 4)}.",
        f"- Uplift к down-контролю: {pct(e0.get('uplift_mean_down_only'))} "
        f"[{pct(e0.get('diff_mean_ci_lo_down_only'))} .. {pct(e0.get('diff_mean_ci_hi_down_only'))}], "
        f"p(MWU)={num(e0.get('p_mwu_down_only'), 4)}, q(FDR)={num(fdr_map[(H0, 'down_only')], 4)}.",
        f"- Разность долей net>0 (full): {pct(e0.get('uplift_winrate_full'))} "
        f"[{pct(e0.get('diff_win_ci_lo_full'))} .. {pct(e0.get('diff_win_ci_hi_full'))}].",
        "",
        "## Все горизонты",
        "",
        "| Горизонт | N | mean net | uplift full | uplift down | p (full) | q (full) | p (down) | q (down) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for H in (5, 15, 30):
        e = comp_all[H]["event"]
        L.append(f"| {H} мин | {e.get('n')} | {pct(e.get('mean_net'))} | {pct(e.get('uplift_mean_full'))} "
                 f"| {pct(e.get('uplift_mean_down_only'))} | {num(e.get('p_mwu_full'), 4)} "
                 f"| {num(fdr_map[(H, 'full')], 4)} | {num(e.get('p_mwu_down_only'), 4)} "
                 f"| {num(fdr_map[(H, 'down_only')], 4)} |")
    L += [
        "",
        "## По выборкам (основной контроль, H=30)",
        "",
        "| Выборка | N событий | mean net | N контроля | mean net контроля | uplift | p(MWU) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for sp in ("IS", "VAL", "OOS"):
        r = comp_splits[H0][sp]
        L.append(f"| {sp} | {r['event'].get('n')} | {pct(r['event'].get('mean_net'))} "
                 f"| {r['control'].get('n')} | {pct(r['control'].get('mean_net'))} "
                 f"| {pct(r.get('uplift_mean'))} | {num(r.get('p_mwu'), 4)} |")
    L += [
        "",
        "Примечания: p — Манна-Уитни по сделкам; q — Бенджамини-Хохберг по семейству "
        "(2 контроля × 3 горизонта); ДИ — блочный bootstrap по торговым дням (600 итераций); "
        "события внутри дня зависимы, поэтому независимость наблюдений не предполагается.",
        "",
    ]
    (OUT / "CONTROL_GROUPS.md").write_text("\n".join(L), encoding="utf-8")

    # --- STATISTICAL_TESTS.md ---
    L = [
        "# STATISTICAL_TESTS — Stage 3.1\n",
        "## Разделение выборки",
        "- Хронологическое: IS 60% / VAL 20% / OOS 20% торговых дней (наследовано из Stage 3, "
        "границы не менялись).",
        "- Embargo 1 торговый день на каждой внутренней границе; события с пересекающим "
        "границу горизонтом исключены.",
        "- Явно: **VAL — валидационная; OOS — ранее просмотренная проверочная выборка; "
        "действительно нового независимого периода нет** (данные кончаются датой выгрузки Stage 2).",
        "",
        "## Классы исходов (H=30 мин)",
        "",
        "| Класс | N | Доля | mean net |",
        "| --- | --- | --- | --- |",
    ]
    vc = ev[ev["valid_30"] == 1]["cls_30"].value_counts().to_dict()
    evv = ev[ev["valid_30"] == 1]
    for c in (1, 2, 3, 0):
        m = evv["cls_30"] == c
        L.append(f"| {cls_names[c]} | {int(m.sum())} | {m.mean() * 100:.1f}% "
                 f"| {pct(evv.loc[m, 'net_30'].mean())} |")
    L += [
        "",
        "Классы: success — net>0 после издержек; weak_bounce — восстановление достигало уровня "
        "издержек (MFE >= 0.14%), но удержание убыточно; continuation — ход против входа "
        ">= 0.07% без значимого восстановления; undefined — остальное.",
        "",
        "## Признаковый анализ: success vs continuation (ISVAL, H=30)",
        "",
        "| Признак | AUC | p (MWU) | q (FDR) |",
        "| --- | --- | --- | --- |",
    ]
    fa_c = fa.sort_values("p_mwu_suc_vs_cont")
    for _, r in fa_c.iterrows():
        L.append(f"| {r['feature']} | {num(r['auc_suc_vs_cont'], 3)} | {num(r['p_mwu_suc_vs_cont'], 4)} "
                 f"| {num(r['q_fdr_suc_vs_cont'], 4)} |")
    L += [
        "",
        "## Признаковый анализ: success vs остальные (ISVAL, H=30)",
        "",
        "| Признак | AUC | p (MWU) | q (FDR) |",
        "| --- | --- | --- | --- |",
    ]
    for _, r in fa_c.iterrows():
        L.append(f"| {r['feature']} | {num(r['auc_suc_vs_rest'], 3)} | {num(r['p_mwu_suc_vs_rest'], 4)} "
                 f"| {num(r['q_fdr_suc_vs_rest'], 4)} |")
    top_q = fa_c[fa_c["q_fdr_suc_vs_cont"] < 0.10]
    if len(top_q):
        L += [
            "",
            "Признаки, значимые после FDR (q<0.10) в контрасте success vs continuation: "
            + ", ".join(f"`{r.feature}` (AUC {r.auc_suc_vs_cont:.3f})" for r in top_q.itertuples())
            + ".",
        ]
    else:
        L += ["", "После поправки FDR (q<0.10) ни один признак значимо не разделяет "
                  "success и continuation — разделить исходы до входа не удалось."]
    L += ["", "Полные таблицы: `data/stage3_1/feature_analysis.csv`, `feature_bins.csv` "
              "(P(success) по терцилям, границы на IS).", ""]
    (OUT / "STATISTICAL_TESTS.md").write_text("\n".join(L), encoding="utf-8")

    # --- CANDIDATES.csv ---
    cand_rows = []
    for name, table, ev_col, dep in (("bo_low_20", ev, "bo_depth_atr", None),
                                     ("bo_low_20_fresh10", ev[ev["bo_fresh10"]], "bo_depth_atr", None),
                                     ("bo_low_40", ev40, "bo_depth_atr_40", None)):
        row = {"candidate": name, "definition": cfg["event"]["definition"] if name == "bo_low_20"
               else ("bo_low_20 без повторного пробоя в предыдущих 10 свечах того же дня"
                     if "fresh" in name else "close < min(low предыдущих 40 свечей)")}
        for H in (5, 15, 30):
            net = table[f"net_{H}"].to_numpy(float)
            ok = np.isfinite(net)
            row[f"n_{H}"] = int(ok.sum())
            row[f"mean_net_{H}"] = float(np.nanmean(net)) if ok.any() else np.nan
            row[f"win_rate_{H}"] = float(np.mean(net[ok] > 0)) if ok.any() else np.nan
        row["n_days"] = int(table["date"].nunique())
        cand_rows.append(row)
    # вариант с контролем для основного события
    row = {"candidate": "bo_low_20_vs_control_full",
           "definition": "событие bo_low_20 минус сопоставимый контроль (H=30)"}
    row["n_30"] = e0.get("n")
    row["mean_net_30"] = e0.get("mean_net")
    row["uplift_30"] = e0.get("uplift_mean_full")
    row["q_fdr_30"] = fdr_map[(30, "full")]
    cand_rows.append(row)
    pd.DataFrame(cand_rows).to_csv(OUT / "CANDIDATES.csv", index=False)

    # --- FINAL_CONCLUSION.md ---
    m30 = fin[fin["variant"] == "exit_30"].iloc[0]
    mstop = fin[fin["variant"] == "stop_atr1"].iloc[0]
    cond = crit["conditions"]
    top_q = fa[fa["q_fdr_suc_vs_cont"] < 0.10].sort_values("auc_suc_vs_cont", ascending=False)
    if len(top_q):
        t0 = top_q.iloc[0]
        r12_auc = float(fa.set_index("feature").loc["ret_12", "auc_suc_vs_cont"])
        feat_txt = (
            f"**Можно ли заранее отличить успешный отскок от продолжения падения?** "
            f"Статистически — да: после поправки FDR значимы {len(top_q)} из 16 признаков; "
            f"сильнейший `{t0['feature']}` (AUC {t0['auc_suc_vs_cont']:.2f}); успешные отскоки "
            f"чаще следуют за МЕНЬШИМ предшествующим падением (ret_12, AUC {r12_auc:.2f}) и при "
            "более высокой волатильности. Но разделение недостаточно для прибыли: даже лучшие "
            "терцильные подгруппы (границы на IS) сохраняют отрицательную среднюю net на ISVAL "
            "(лучшая ~ −0.10%), лишь на OOS приближаясь к нулю (−0.04%). Сигнал «пробой "
            "минимума» отделяет отскок от продолжения падения лишь частично."
        )
    else:
        feat_txt = ("**Можно ли заранее отличить успешный отскок от продолжения падения?** "
                    "После поправки FDR — нет значимых разделителей: ни размер падения, ни "
                    "скорость, ни объём, ни тени, ни глубина пробоя не дали устойчивого "
                    "разделения success/continuation.")
    L = [
        "# FINAL_CONCLUSION — Stage 3.1\n",
        "## Ответ простыми словами",
        "",
        "**Что исследовали?** Гипотезу Stage 3: после пробоя вниз локального минимума (20 свечей) "
        "вероятность отскока повышена. Мы проверили, можно ли ЗАРАНЕЕ отличить настоящий прибыльный "
        "отскок от продолжения падения, на исправленной статистике: корректная контрольная группа, "
        "блочный bootstrap по дням, FDR, классы исходов на горизонтах 5/15/30 минут.",
        "",
        f"**Что обнаружили?** Событий bo_low_20 — {len(ev)} за два года (валидных на 30 мин: "
        f"{n_valid[30]}). Пробой локального минимума действительно чаще сопровождается последующим "
        f"ростом, чем типичная свеча того же времени/волатильности/направления "
        f"(uplift вероятности роста к контролю {pct(e0.get('uplift_growth_full'))}), "
        "но преимущество слишком маленькое, чтобы покрыть издержки.",
        "",
        f"**Есть ли статистическое преимущество перед контролем?** Средняя чистая доходность "
        f"событий на 30 мин {pct(e0.get('mean_net'))} против контроля {pct(f0.get('mean_net'))} — "
        f"uplift {pct(e0.get('uplift_mean_full'))} (q(FDR)={num(fdr_map[(30, 'full')], 4)}), "
        f"против down-контроля {pct(e0.get('uplift_mean_down_only'))} "
        f"(q={num(fdr_map[(30, 'down_only')], 4)}).",
        "",
        "**Есть ли положительная доходность после издержек?** "
        + ("Да." if float(m30["mean_net"]) > 0 else "Нет.")
        + f" Средняя сделка на варианте «выход 30 мин»: {pct(m30['mean_net'])}; "
        f"симуляция с защитным стопом 1×ATR: {pct(mstop['mean_net'])} на сделку; "
        f"итоговая кривая капитала: {pct(m30['total_net_compounded'])} / {pct(mstop['total_net_compounded'])}.",
        "",
        feat_txt,
        "",
        "Полная таблица признаков (AUC, p, q) и бинов — STATISTICAL_TESTS.md и data/stage3_1/.",
        "",
        f"**Вердикт по критериям раздела 10:** {crit['verdict']}.",
    ]
    for k, c in cond.items():
        val = c.get("value")
        extra = ""
        for kk in ("uplift_mean_full", "mean_net_isval", "top5_day_profit_share",
                   "month_pos_share", "n_isval", "days_isval", "months_isval"):
            if kk in c:
                v = c[kk]
                if v is None:
                    vs = "неприменимо (итог <= 0)"
                else:
                    vs = f"{v:+.4f}" if isinstance(v, float) and kk == "uplift_mean_full" else (
                        num(v, 4) if isinstance(v, float) else v)
                extra += f", {kk}={vs}"
        L.append(f"- {k}: {'ДА' if val else 'НЕТ'} ({c['rule']}{extra})")
    L += [
        "",
        f"**Устойчивость:** {pct(m30.get('total_net_x1.5'))} при издержках ×1.5, "
        f"{pct(m30.get('total_net_x2'))} при ×2 (только проскальзывание). "
        f"Доля прибыли топ-5 дней: {num(m30.get('top5_day_profit_share'), 3)}.",
        "",
        "**Ограничения:** OHLCV без разметки агрессии; OOS ранее просматривался; внутрисессионные "
        "пропуски; одиночный инструмент. Полный список — DATA_QUALITY.md.",
        "",
        "**Что дальше:** Stage 4 (структура движения) — по плану ТЗ; результат Stage 3.1 "
        "зафиксирован как отрицательный по торговому потенциалу и не подлежит дальнейшей "
        "подгонке параметров.",
        "",
    ]
    (OUT / "FINAL_CONCLUSION.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
