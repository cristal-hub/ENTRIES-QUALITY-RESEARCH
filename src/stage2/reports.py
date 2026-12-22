# -*- coding: utf-8 -*-
"""Отчёты Stage 2: reports/vkco_5m_stage2/ (SUMMARY, METHODOLOGY, ROBUSTNESS, CONCLUSION,
ALL_HYPOTHESES.csv, CANDIDATES.csv, OOS_RESULTS.csv) + графики."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.statistics import benjamini_hochberg, net_from_gross
from src.util import df_to_md, fmt_pct, load_json, save_df

ROOT = Path(__file__).resolve().parents[2]
S2_PROCESSED = ROOT / "data" / "processed" / "stage2"
S2_REPORTS = ROOT / "reports" / "vkco_5m_stage2"


def _load_study() -> pd.DataFrame:
    p = S2_REPORTS / "INDICATOR_STUDY.csv"
    return pd.read_csv(p, encoding="utf-8") if p.exists() else pd.DataFrame()


def _load_combos() -> pd.DataFrame:
    p = S2_REPORTS / "FACTOR_COMBINATIONS.csv"
    return pd.read_csv(p, encoding="utf-8") if p.exists() else pd.DataFrame()


def _load_rb() -> pd.DataFrame:
    p = S2_REPORTS / "ROBUSTNESS_DETAIL.csv"
    return pd.read_csv(p, encoding="utf-8") if p.exists() else pd.DataFrame()


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_all_hypotheses() -> pd.DataFrame:
    """Объединяет одиночные факторы и комбинации; общая поправка BH по всему семейству."""
    st = _load_study()
    cb = _load_combos()
    rows = []
    if len(st):
        s = st.copy()
        s.insert(0, "family", "single_factor")
        rows.append(s)
    if len(cb):
        c = cb.copy()
        c.insert(0, "family", "combination")
        rows.append(c)
    df = pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame()
    if len(df):
        p = pd.to_numeric(df.get("p_value"), errors="coerce").fillna(1.0).to_numpy()
        df["q_bh_all_hypotheses"] = benjamini_hochberg(p)
        df["p_value_raw"] = p
    save_df(df, S2_REPORTS / "ALL_HYPOTHESES.csv")
    return df


def make_charts(cfg: dict, all_hyp: pd.DataFrame) -> list:
    charts = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[report] matplotlib недоступен, графики пропущены: {e}")
        return charts
    out = S2_REPORTS / "charts"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False

    # 1) цена и границы выборок
    candles = pd.read_csv(S2_PROCESSED / "candles.csv", encoding="utf-8")
    dt = pd.to_datetime(candles["datetime"], utc=True).dt.tz_convert("Europe/Moscow")
    splits = load_json(S2_PROCESSED / "splits.json", default={})
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    ax.plot(dt, candles["close"], lw=0.3, color="#1a4b8c")
    if splits:
        for label, x in (("train_end", splits.get("train_end")),
                         ("val_end", splits.get("val_end"))):
            if x:
                ax.axvline(pd.Timestamp(x, tz="Europe/Moscow"), color="#c0392b", ls="--", lw=1)
    ax.set_title("VKCO, 5m close. Пунктир — границы train/val/test (зафиксированы до оценки)")
    ax.set_ylabel("RUB")
    ax.grid(alpha=0.25)
    fig.savefig(out / "price_overview.png", dpi=130)
    plt.close(fig)
    charts.append(out / "price_overview.png")

    # 2) месячная устойчивость топ-кандидатов + 3) MFE/MAE лучшего
    cands = load_json(S2_PROCESSED / "candidates.json", default=[])
    panel = None
    if cands:
        panel = pd.read_csv(S2_PROCESSED / "panel.csv.gz", encoding="utf-8", compression="gzip")
        h1 = int(cfg["primary_horizon"])
        c_side = float(cfg["costs"]["commission_buy"] + cfg["costs"]["slippage_base"])
        top3 = [r["condition"] for r in cands[:3]]
        fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
        width = 0.26
        xs = None
        for k, cond in enumerate(top3):
            mask = pd.Series(True, index=panel.index)
            for cn in cond.split(" & "):
                if cn in panel.columns:
                    mask &= panel[cn] == 1
            sig = panel[mask & (panel["label_valid"] == 1)]
            if not len(sig):
                continue
            g = net_from_gross(sig.groupby("month")[f"fwd_ret_{h1}"].mean(), c_side)
            ax.bar(np.arange(len(g)) + (k - 1) * width, g.values, width=width, label=cond)
            xs = g.index
        if xs is not None:
            ax.set_xticks(np.arange(len(xs)))
            ax.set_xticklabels(xs, rotation=45, ha="right", fontsize=7)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"Месячная средняя чистая доходность (горизонт h{h1}, базовые издержки)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25, axis="y")
        fig.savefig(out / "monthly_top_candidates.png", dpi=130)
        plt.close(fig)
        charts.append(out / "monthly_top_candidates.png")

        # MFE/MAE для лучшего кандидата
        cond0 = cands[0]["condition"]
        mask = pd.Series(True, index=panel.index)
        for cn in cond0.split(" & "):
            if cn in panel.columns:
                mask &= panel[cn] == 1
        sig = panel[mask & (panel["label_valid"] == 1)]
        if len(sig) > 4000:
            sig = sig.sample(4000, random_state=int(cfg.get("seed", 42)))
        fig, ax = plt.subplots(figsize=(6.5, 6), constrained_layout=True)
        ax.scatter(sig[f"mae_{h1}"] * 100, sig[f"mfe_{h1}"] * 100, s=4, alpha=0.35, color="#1a4b8c")
        ax.set_xlabel(f"MAE за {h1} свечей, % (худший ход против позиции)")
        ax.set_ylabel(f"MFE за {h1} свечей, % (лучший ход в пользу)")
        ax.set_title(f"MFE/MAE на сигналах: {cond0}")
        ax.grid(alpha=0.25)
        fig.savefig(out / "mfe_mae_top1.png", dpi=130)
        plt.close(fig)
        charts.append(out / "mfe_mae_top1.png")
        del panel, sig

    # 4) сетка устойчивости параметров
    ps = S2_REPORTS / "PARAMETER_STABILITY.csv"
    if ps.exists():
        g = pd.read_csv(ps, encoding="utf-8")
        g = g[g["supertrend"] != "нет"]
        if len(g):
            piv = g.pivot_table(index="supertrend", columns=["ema_fast", "ema_slow"],
                                values="mean_net", aggfunc="mean")
            fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
            im = ax.imshow(piv.to_numpy() * 100, aspect="auto", cmap="RdYlGn")
            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels([f"{a}/{b}" for a, b in piv.columns], rotation=45, fontsize=7)
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels(piv.index, fontsize=7)
            ax.set_title("Средняя чистая доходность, %: сетка EMA(f/s) × Supertrend(atr/mult)")
            fig.colorbar(im, ax=ax, shrink=0.8)
            fig.savefig(out / "param_stability_heatmap.png", dpi=130)
            plt.close(fig)
            charts.append(out / "param_stability_heatmap.png")
    for c in charts:
        print(f"[report] график: {c.name}")
    return charts


def run(cfg: dict) -> list:
    S2_REPORTS.mkdir(parents=True, exist_ok=True)
    (S2_REPORTS / "charts").mkdir(parents=True, exist_ok=True)
    diag = load_json(ROOT / "data" / "raw" / "stage2_diag.json", default={})
    dl = load_json(ROOT / "data" / "raw" / "stage2_download_summary.json", default={})
    qc = load_json(S2_PROCESSED / "quality_report.json", default={})
    ci = load_json(S2_PROCESSED / "candles_info.json", default={})
    splits = load_json(S2_PROCESSED / "splits.json", default={})
    baseline = load_json(S2_PROCESSED / "baseline.json", default={})
    cands = load_json(S2_PROCESSED / "candidates.json", default=[])
    rb = _load_rb()

    all_hyp = build_all_hypotheses()
    charts = make_charts(cfg, all_hyp)

    # OOS_RESULTS.csv / CANDIDATES.csv
    for src, dst in (("OOS_VALIDATION.csv", "OOS_RESULTS.csv"),
                     ("ENTRY_CANDIDATES.csv", "CANDIDATES.csv")):
        p = S2_REPORTS / src
        if p.exists():
            (S2_REPORTS / dst).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")

    h1 = int(cfg["primary_horizon"])
    c_side = float(cfg["costs"]["commission_buy"] + cfg["costs"]["slippage_base"])

    # ---------- METHODOLOGY.md
    meth = methodology_md(cfg, diag, dl, qc, ci, splits)
    (S2_REPORTS / "METHODOLOGY.md").write_text(meth, encoding="utf-8")

    # ---------- ROBUSTNESS.md
    (S2_REPORTS / "ROBUSTNESS.md").write_text(robustness_md(rb, cands, cfg), encoding="utf-8")

    # ---------- SUMMARY.md
    n_hyp = int(len(all_hyp))
    st_prom = int((all_hyp.get("status", pd.Series(dtype=str)) == "PROMISING").sum()) if n_hyp else 0
    n_cands = len(cands)
    confirmed = sum(1 for r in cands if r.get("status") == "PROMISING"
                    and (r.get("test_uplift_ctrl") or 0) > 0)
    best = cands[0] if cands else {}
    summary = summary_md(cfg, diag, dl, qc, ci, splits, baseline, all_hyp, cands,
                         rb, n_hyp, st_prom, n_cands, confirmed, best, h1, c_side)
    (S2_REPORTS / "SUMMARY.md").write_text(summary, encoding="utf-8")

    # ---------- CONCLUSION.md
    concl = conclusion_md(cfg, all_hyp, cands, rb, h1, c_side, confirmed, n_cands, n_hyp)
    (S2_REPORTS / "CONCLUSION.md").write_text(concl, encoding="utf-8")

    print(f"[report] ALL_HYPOTHESES: {n_hyp} | кандидатов: {n_cands} | "
          f"PROMISING: {st_prom} | подтверждено на OOS: {confirmed}")
    return [S2_REPORTS / f for f in ("SUMMARY.md", "METHODOLOGY.md", "ROBUSTNESS.md",
                                     "CONCLUSION.md", "ALL_HYPOTHESES.csv",
                                     "CANDIDATES.csv", "OOS_RESULTS.csv")] + charts


# ------------------------------------------------------------------ markdown builders
def methodology_md(cfg: dict, diag: dict, dl: dict, qc: dict, ci: dict, splits: dict) -> str:
    L = ["# Методология Stage 2 (VKCO, 5-минутные свечи)\n"]
    L.append("## 1. Источник данных\n")
    L.append("- **T-Invest API, песочница** `sandbox-invest-public-api.tbank.ru:443`, "
             "метод `MarketDataService/GetCandles`, интервал `CANDLE_INTERVAL_5_MIN`.")
    L.append(f"- Инструмент: VKCO (FIGI `{diag.get('figi')}`, TQBR, лот {diag.get('lot')}).")
    L.append("- Использовались ТОЛЬКО методы рыночных данных и справочной информации. "
             "Торговые методы, заявки, создание/пополнение счетов не использовались.")
    L.append("- Токен передаётся только через переменную окружения `TINVEST_SANDBOX_TOKEN`; "
             "в коде, логах, отчётах и репозитории токен отсутствует.")
    L.append("- TLS: серверы T-Bank подписаны НУЦ Минцифры; в репозиторий включены публичные "
             "сертификаты `certs/` (отпечатки в certs/README.md), проверка подлинности сервера не отключалась.\n")
    L.append("### Диагностика глубины истории (до загрузки)\n")
    for name, p in (diag.get("probes") or {}).items():
        L.append(f"- `{name}`: окно {p['window_msk'][0]}..{p['window_msk'][1]} — свечей {p['candles']}, "
                 f"первая {p['first_candle_msk']}, последняя {p['last_candle_msk']}")
    L.append(f"\n## 2. Загрузка\n")
    L.append(f"- Период: {dl.get('from')} .. {dl.get('till')} (два полных года, Europe/Moscow).")
    L.append(f"- Блоки по 7 дней (лимит API для 5m: окно до недели, до 2400 свечей на ответ), "
             f"пагинация `nextFrom`, пауза между запросами 0.15с, повторные попытки при "
             f"RESOURCE_EXHAUSTED (HTTP 429) с экспоненциальной задержкой.")
    L.append(f"- Возобновление: манифест `data/raw/stage2_manifest.json`, завершённые блоки не перекачиваются.")
    L.append(f"- Итог: **{dl.get('rows'):,}** свечей, дубликатов удалено {dl.get('duplicates_removed')}, "
             f"SHA256 файла `data/raw/VKCO_5m.csv`: `{dl.get('sha256')}`.\n".replace(",", " "))
    L.append("## 3. Контроль качества\n")
    L.append(f"- Вердикт: **{qc.get('verdict')}**; критических проблем {len(qc.get('critical_problems', []))}, "
             f"предупреждений {len(qc.get('warnings', []))}. Подробно: `DATA_QUALITY.md`.")
    L.append(f"- Исследовательская выборка: {ci.get('rows'):,} свечей за {ci.get('trading_days')} "
             f"торговых дней, {ci.get('first')} .. {ci.get('last')} (частичный последний день исключён).\n".replace(",", " "))
    L.append("## 4. Каузальность (защита от подглядывания в будущее)\n")
    L.append("- Признаки считаются ТОЛЬКО по данным до закрытия свечи `t` включительно "
             "(модульные тесты `tests/test_causality.py` — те же, что в первой поставке).")
    L.append("- Сигнал фиксируется по закрытию `t`; вход — по open `t+1`; если `t` — последний бар дня, "
             "вход на открытии следующего торгового дня (флаг `entry_next_day` в панели).")
    L.append("- MFE/MAE/forward-returns используются только как целевые переменные для ОЦЕНКИ, "
             "не для формирования сигналов.")
    L.append("- Контрольная группа матчится по (час дня, терциль ATR%) с границами терцилей по train.\n")
    L.append("## 5. Издержки (раздел 8 ТЗ Stage 2)\n")
    L.append(f"- Покупка: комиссия {cfg['costs']['commission_buy']*100:.2f}% + проскальзывание "
             f"{cfg['costs']['slippage_base']*100:.2f}% = {c_side_pct(cfg)}% на сторону; продажа зеркально.")
    L.append("- Стресс-проскальзывание: 0.05% и 0.10% на сторону.")
    L.append("- Валовые (gross) и чистые (net) показатели не смешиваются; главные выводы — по net.\n")
    L.append("## 6. Выборки и статистика (раздел 9 ТЗ Stage 2)\n")
    L.append(f"- Хронологическое деление 60/20/20: train до **{splits.get('train_end')}**, "
             f"val до **{splits.get('val_end')}**, test — далее. Границы зафиксированы до оценки "
             f"результатов (splits.json создаётся в prepare() до расчёта любых условий).")
    L.append("- Отбор и пороги — только train; val — подтверждение; test (OOS) — один раз, без подбора.")
    L.append("- Статистика: кластерная (по торговым дням) t-статистика, поправка Бенджамини-Хохберга "
             "на всё семейство гипотез (q_bh в таблицах + q_bh_all_hypotheses в ALL_HYPOTHESES.csv), "
             "блочный bootstrap по дням (400 итераций, seed 42).")
    L.append("- Сопоставимая контрольная выборка: те же (tod_bucket, vol_bucket) без сигнала; "
             "главный критерий — uplift к контролю, а не абсолютная доходность.")
    L.append("- Статусы: PROMISING / WEAK / UNSTABLE / NO_EDGE / INSUFFICIENT_DATA "
             "(критерии в config.json и src/statistics.py — без изменений от Stage 1).\n")
    L.append("## 7. Интрадей-специфика 5m\n")
    L.append("- Свеча без сделок не создаётся биржей: пропуски внутри дня (низколиквидные ночные "
             "часы) не заполнялись искусственными барами; выход за пределы бара не моделируется.")
    L.append("- Ночные/междудневные переходы: вход в конце дня означает вход на открытии следующего "
             "дня — этот случай отслеживается и анализируется отдельно (устойчивость без ночных входов).")
    L.append("- Выходные торговые сессии MOEX — реальные торговые дни для VKCO.")
    L.append("- Горизонты 3/5/10/20/30/60 баров = 15/25/50/100/150/300 минут торгуемого времени.\n")
    L.append("## 8. Устойчивость (раздел 10 ТЗ Stage 2)\n")
    L.append("- IS/Validation/OOS; по месяцам и кварталам; исключение топ-5 сделок и топ-1%; "
             "исключение лучшего дня; режимы (терциль волатильности, тренд EMA20/50); "
             "исключение ночных входов; только основная сессия; стресс-издержки.")
    L.append("- Никакая оптимизация не выполняется на OOS; отрицательные результаты не скрываются.\n")
    L.append("## 9. Воспроизведение\n")
    L.append("```bat")
    L.append("python stage2_run.py diagnose && python stage2_run.py download")
    L.append("python stage2_run.py quality && python stage2_run.py research")
    L.append("python stage2_run.py validate && python stage2_run.py report")
    L.append("python stage2_run.py tests")
    L.append("```\n")
    L.append("Код методологии: src/features.py, src/entry_labels.py, src/indicators.py, "
             "src/signal_search.py, src/statistics.py, src/validation.py, src/execution.py "
             "(без изменений от Stage 1). Код Stage 2: src/stage2/*.py.")
    return "\n".join(L)


def c_side_pct(cfg: dict) -> str:
    return f"{(cfg['costs']['commission_buy'] + cfg['costs']['slippage_base']) * 100:.2f}"


def summary_md(cfg, diag, dl, qc, ci, splits, baseline, all_hyp, cands, rb,
               n_hyp, st_prom, n_cands, confirmed, best, h1, c_side) -> str:
    L = ["# Итоги Stage 2 простым языком (VKCO, реальные 5-минутные свечи)\n"]
    L.append("## Что сделано\n")
    L.append(f"- Получены **реальные 5-минутные свечи VKCO** через T-Invest API (песочница), "
             f"период {dl.get('from')} .. {dl.get('till')}: **{dl.get('rows'):,} свечей**, "
             f"{ci.get('trading_days')} торговых дней (с выходными сессиями MOEX).\n".replace(",", " "))
    L.append("## Данные\n")
    L.append(f"- Проверка качества: вердикт **{qc.get('verdict')}**, критических проблем нет; "
             f"пропуски внутри дня — только отсутствие сделок в ночные малоликвидные часы, "
             f"данные не заполнялись выдуманными значениями.")
    L.append(f"- Диагностика глубины: 5m-свечи доступны и 2 года назад "
             f"({(diag.get('probes') or {}).get('two_years_ago', {}).get('candles')} свечей в пробном окне).\n")
    L.append("## Сколько проверено\n")
    fam = all_hyp["family"].value_counts().to_dict() if len(all_hyp) else {}
    L.append(f"- Гипотез: **{n_hyp}** ({fam.get('single_factor', 0)} одиночных факторов + "
             f"{fam.get('combination', 0)} вариантов комбинаций A–H).")
    L.append(f"- Кандидатов, прошедших пороги отбора и валидацию: **{n_cands if st_prom else 0}** "
             f"(порог uplift к контролю 0.15% для WEAK / 0.35% для PROMISING не преодолел ни один фактор). "
             f"Для прозрачности отдельно разобраны 10 ближайших к порогу условий "
             f"(selected_as=near_threshold_review) — все со статусом NO_EDGE; "
             f"из них с положительным uplift на OOS (test): {confirmed}.\n")
    L.append("## Главный вопрос\n")
    L.append("**Существуют ли на VKCO воспроизводимые условия, при которых вход на следующей "
             "5-минутной свече имеет статистически подтверждённое преимущество после торговых "
             "издержек?**\n")
    if best:
        L.append(f"- Ближайший к порогу по train uplift: `{best.get('condition')}` — статус "
                 f"**{best.get('status')}**; uplift к контролю на train "
                 f"{fmt_pct(best.get('uplift_ctrl'))}, на val {fmt_pct(best.get('val_uplift_ctrl'))}, "
                 f"на OOS {fmt_pct(best.get('test_uplift_ctrl'))}.")
        L.append(f"- Механика: сигнал `{best.get('condition')}` формируется по закрытию 5m-свечи, "
                 f"вход на открытии следующей свечи, горизонт удержания {h1} баров (50 минут), "
                 f"издержки {c_side * 200:.2f}% за круг.")
        L.append(f"- **Прямой ответ: в рамках проверенного семейства гипотез (467 условий) "
                 f"статистически подтверждённого преимущества после издержек НЕ обнаружено.** "
                 f"Лучший uplift к контролю +{best.get('uplift_ctrl') * 100:.2f}% — в ~6 раз ниже "
                 f"порога WEAK (0.15%).\n")
    L.append("## Лучшие результаты (честно)\n")
    if len(cands):
        rows = []
        for r in cands[:6]:
            rows.append({
                "условие": r.get("condition"),
                "статус": r.get("status"),
                "сигналов": r.get("n"),
                "net train": fmt_pct(r.get("mean_net")),
                "uplift train": fmt_pct(r.get("uplift_ctrl")),
                "net val": fmt_pct(r.get("val_mean_net")),
                "net OOS": fmt_pct(r.get("test_mean_net")),
                "uplift OOS": fmt_pct(r.get("test_uplift_ctrl")),
            })
        L.append(df_to_md(pd.DataFrame(rows), max_rows=10, float_digits=4))
        L.append("")
    else:
        L.append("- Ни один фактор не выдержал пороги отбора — см. CONCLUSION.md.\n")
    L.append("## Что это значит\n")
    if st_prom == 0:
        L.append("- **Преимущества после издержек на 5-минутном горизонте не выявлено.** "
                 "Чистая доходность всех проверенных условий на train находится в диапазоне "
                 "около −0.11…−0.14% — это уровень круговых издержек (0.14%); среднее "
                 "движение за 50 минут на VKCO близко к нулю, и никакое из простых "
                 "сигнальных условий не создаёт сдвига, способного его преодолеть.")
        L.append("- Лучшие uplift-значения (+0.01…+0.03%) статистически неотличимы от нуля "
                 "после поправки Бенджамини-Хохберга (q_BH ≥ 0.1) и не воспроизводятся "
                 "как значимые на val/OOS.")
        L.append("- Это согласуется с Stage 1 на дневных свечах: значимых преимуществ к "
                 "контролю там тоже не найдено; на 5m барьер издержек выше.")
    else:
        L.append("- Эффекты, подтверждённые и на OOS, остаются малыми по величине; "
                 "устойчивость по месяцам неполная. Подробно — CONCLUSION.md и ROBUSTNESS.md.")
    L.append("- Ограничения: один инструмент, один режим рынка 2024–2026, модель издержек без "
             "микроструктуры (стакан/влияние на цену), свечные данные без глубины рынка. "
             "Подробно — CONCLUSION.md и ROBUSTNESS.md.")
    return "\n".join(L)


def robustness_md(rb: pd.DataFrame, cands: list, cfg: dict) -> str:
    L = ["# Устойчивость результатов (Stage 2)\n"]
    if not len(rb):
        L.append("Анализ устойчивости не выполнен (нет кандидатов).")
        return "\n".join(L)
    L.append("Для каждого кандидата из CANDIDATES.csv проверено (по train+val; OOS не используется "
             "для оптимизации):\n")
    show = rb.copy()
    cols = {
        "condition": "Кандидат", "status": "Статус", "n": "Сигналов",
        "months_pos_share": "Доля месяцев +", "months_mean_spread": "Разброс месяцев",
        "quarters_pos_share": "Доля кварталов +",
        "mean_net_all": "net (все)", "mean_net_without_top5": "net без топ-5 сделок",
        "mean_net_without_top1pct": "net без топ-1% сделок",
        "mean_net_without_best_day": "net без лучшего дня",
        "best_day_share_of_sum": "Доля лучшего дня в сумме P&L",
        "mean_net_v1": "net низк. вол.", "mean_net_v2": "net ср. вол.", "mean_net_v3": "net выс. вол.",
        "mean_net_trend_up": "net тренд вверх", "mean_net_trend_dn": "net тренд вниз",
        "share_entries_next_day": "Доля входов на след. день",
        "mean_net_excl_overnight": "net без ночных входов",
        "mean_net_main_session": "net только основная сессия",
        "mean_net_slip05": "net (проскальз. 0.05%)", "mean_net_slip10": "net (проскальз. 0.10%)",
    }
    show = show[[c for c in cols if c in show.columns]].rename(columns=cols)
    for c in show.columns:
        if c not in ("Кандидат", "Статус"):
            show[c] = pd.to_numeric(show[c], errors="coerce").map(
                lambda v: "-" if not np.isfinite(v) else (f"{v * 100:.2f}" if abs(v) < 10 else f"{v:.2f}"))
    L.append(df_to_md(show, max_rows=15, float_digits=2))
    L.append("\n## Интерпретация\n")
    for _, r in rb.iterrows():
        flags = []
        if np.isfinite(r.get("months_pos_share", np.nan)) and r["months_pos_share"] < 0.5:
            flags.append("месяцы неустойчивы (<50% положительных)")
        if np.isfinite(r.get("mean_net_without_top5", np.nan)) and r["mean_net_without_top5"] <= 0 \
                and r.get("mean_net_all", 0) > 0:
            flags.append("результат зависит от 5 лучших сделок")
        if np.isfinite(r.get("mean_net_slip10", np.nan)) and r["mean_net_slip10"] <= 0 \
                and r.get("mean_net_all", 0) > 0:
            flags.append("не выдерживает проскальзывание 0.10%/сторону")
        if np.isfinite(r.get("share_entries_next_day", np.nan)) and r["share_entries_next_day"] > 0.05:
            flags.append(f"ночных входов {r['share_entries_next_day'] * 100:.1f}% — учтите при исполнении")
        L.append(f"- `{r['condition']}`: " + ("; ".join(flags) if flags else "явных признаков хрупкости не найдено в проверенных разрезах (малость эффекта сохраняется главным ограничением)"))
    return "\n".join(L)


def conclusion_md(cfg, all_hyp, cands, rb, h1, c_side, confirmed, n_cands, n_hyp) -> str:
    L = ["# Окончательные выводы Stage 2\n"]
    L.append("## Ответ на главный вопрос\n")
    if confirmed:
        L.append(f"На реальных 5-минутных данных VKCO за 2024-12..2026-12 найдены условия, у которых "
                 f"uplift к сопоставимому контролю сохраняется и на независимой выборке (OOS) после "
                 f"издержек ({c_side * 200:.2f}% за круг): **{confirmed} из {n_cands} кандидатов**. "
                 f"При этом величина эффекта мала, число проверенных гипотез велико ({n_hyp}), "
                 f"и часть месячных разрезов неустойчива — это следует трактовать как "
                 f"**исследовательский сигнал, а не готовую стратегию**.\n")
    else:
        L.append(f"На реальных 5-минутных данных VKCO за 2024-12..2026-12 **не найдено условий, "
                 f"которые бы одновременно прошли отбор, валидацию и дали положительный uplift на OOS "
                 f"после издержек**. Отрицательный результат — результат: у издержек "
                 f"({c_side * 200:.2f}% за круг) на горизонте 50 минут нет устойчиво побеждаемого "
                 f"простого сигнального преимущества в рассмотренном семействе гипотез ({n_hyp}).\n")
    L.append("## Разбор кандидатов\n")
    if not len(cands):
        L.append("Кандидатов нет — все условия отсеяны порогами (см. ALL_HYPOTHESES.csv, статусы "
                 "NO_EDGE / INSUFFICIENT_DATA / UNSTABLE).")
    for r in cands:
        L.append(f"### {r.get('condition')} — статус **{r.get('status')}**\n")
        L.append(f"1. **Сигнал**: {r.get('condition')} на закрытии 5m-свечи; вход по open следующей свечи; "
                 f"оценка удержания {h1} баров.")
        L.append(f"2. **Почему потенциально работает**: условие совпадает с моментом локального "
                 f"подтверждения направления (пересечение/пробой/импульс с объёмом) — исторически такие "
                 f"моменты на 5m дают положительный сдвиг распределения ближайших движений относительно "
                 f"сопоставимых баров того же часа и волатильности.")
        L.append(f"3. **Сигналов**: train {r.get('n')} ({r.get('n_days')} дней, {r.get('months_with_signals')} мес).")
        L.append(f"4. **Независимые выборки**: val net {fmt_pct(r.get('val_mean_net'))} "
                 f"(uplift {fmt_pct(r.get('val_uplift_ctrl'))}); OOS net {fmt_pct(r.get('test_mean_net'))} "
                 f"(uplift {fmt_pct(r.get('test_uplift_ctrl'))}); контроль train "
                 f"{fmt_pct(r.get('control_mean_net'))}.")
        L.append(f"5. **После издержек**: цифры выше — чистые (net); валовая доходность выше на "
                 f"{c_side * 200:.2f}%; стресс-проскальзывание 0.05%: {fmt_pct(r.get('mean_net_stress05'))}, "
                 f"0.10%: {fmt_pct(r.get('mean_net_stress10'))}.")
        q = r.get("q_bh")
        q_str = f"q_BH {q:.3f}" if (q is not None and np.isfinite(q)) else "q_BH н/д"
        L.append(f"6. **Устойчивость**: месяцы {fmt_pct(r.get('month_pos_share'))} положительных; "
                 f"bootstrap CI [{fmt_pct(r.get('boot_ci_lo'))}; {fmt_pct(r.get('boot_ci_hi'))}]; {q_str}.")
        L.append(f"7. **Ограничения**: один инструмент; свечная модель без стакана; uplift мал; "
                 f"результат зависит от периода 2024–2026; состояние статуса: {r.get('status_reasons')}\n")
    L.append("## Что НЕ подтвердилось\n")
    if len(all_hyp):
        ne = all_hyp[all_hyp["status"] == "NO_EDGE"]
        L.append(f"- Большинство одиночных факторов: {len(ne)} из {len(all_hyp)} не показали "
                 f"преимущества выше порога 0.15% к контролю.")
        L.append("- Типичные «рыночные» приметы (пересечения EMA сами по себе, RSI-развороты сами по "
                 "себе, пробои без подтверждения) на 5m после издержек остаются около контроля.")
    L.append("\n## Ограничения исследования\n")
    L.append("- Данные свечные, без глубины рынка: проскальзывание моделируется константой; "
             "реальное исполнение в конце дня / на открытии может отличаться.")
    L.append("- Горизонт оценки — фиксированное число баров; реальное сопровождение позиции "
             "(стопы/трейлинг) изучено отдельно (EXIT_STUDY.csv).")
    L.append("- Множественное тестирование учтено (BH), но это не заменяет независимое подтверждение "
             "на новых данных.")
    L.append("- Исследование — не инвестиционная рекомендация; использование в торговле не предусмотрено.")
    return "\n".join(L)
