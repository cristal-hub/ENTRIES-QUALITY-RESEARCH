# -*- coding: utf-8 -*-
"""Оркестратор Stage 3. Порядок исполнения соответствует ТЗ раздел 27.

Запуск: python stage3_run.py
Все сетки/критерии зафиксированы в config_stage3.json до расчёта.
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

RESUME = "--resume" in sys.argv

from src.stage3.core import load_config, prepare_step  # noqa: E402
from src.stage3 import events as ev_mod  # noqa: E402
from src.stage3 import features as feat_mod  # noqa: E402
from src.stage3.hypotheses import Runner, add_fdr_and_categories  # noqa: E402
from src.stage3 import steps_a, steps_b, sequences  # noqa: E402
from src.stage3.stats import ControlEngine, net_from_gross, side_cost, sequential_trades  # noqa: E402
from src.stage3 import robustness as rb  # noqa: E402

DATA = Path("data/stage3")
OUT = Path("reports/vkco_reverse_entry_stage3")


def qlog(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def add_aux_columns(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """vol_tercile (границы по IS) и прочие служебные колонки для контроля."""
    atr_pct = df["atr14_pct"].to_numpy()
    is_mask = (df["split"] == "IS").to_numpy()
    q1, q2 = np.nanpercentile(atr_pct[is_mask], [33.3, 66.7])
    tercile = np.digitize(atr_pct, [q1, q2])
    df["vol_tercile"] = pd.Series(tercile, index=df.index).astype(str)
    df["vol_tercile_q"] = f"{q1:.3f}|{q2:.3f}"
    return df


def main() -> None:
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)

    need = (not RESUME) or not (DATA / "panel_5m.parquet").exists()
    if need:
        qlog("1/12 prepare: сессия, календарь, таймфреймы")
        sess = prepare_step(cfg)

        qlog("2/12 features: матрица признаков и метки")
        feat_mod.run(cfg)
    else:
        sess = json.load(open(DATA / "session_report.json", encoding="utf-8"))

    if (not RESUME) or not (DATA / "events_catalog.csv").exists():
        qlog("3/12 events: каталог восходящих движений")
        ev_res = ev_mod.run(cfg)
    else:
        ev_res = {"cached": True}

    qlog("4/12 загрузка панели признаков")
    df = pd.read_parquet(DATA / "panel_5m.parquet")
    feats = pd.read_parquet(DATA / "features.parquet")
    # переносим служебные колонки календаря
    for c in ("split", "embargo"):
        feats[c] = df[c].values
    feats = add_aux_columns(feats, cfg)

    qlog("5/12 контрольная база и baseline")
    runner = Runner(feats, cfg)
    base = runner.base_stats()
    with open(DATA / "baseline.json", "w", encoding="utf-8") as f:
        json.dump(base, f, ensure_ascii=False, indent=1, default=str)
    qlog(f"    baseline IS: mean_net={base['is']['mean_net']*100:.3f}% win={base['is']['win_rate']:.3f}")

    qlog("6/12 одиночные признаки и предвестники")
    if (not RESUME) or not (DATA / "hypotheses_singles.csv").exists():
        singles, lifts = steps_a.run_singles(feats, cfg, runner)
        singles.to_csv(DATA / "hypotheses_singles.csv", index=False)
        lifts.to_csv(DATA / "precursor_lifts.csv", index=False)
    else:
        singles = pd.read_csv(DATA / "hypotheses_singles.csv")
        runner.rows = singles.to_dict("records")
        lifts = pd.read_csv(DATA / "precursor_lifts.csv")
    qlog(f"    одиночных: {len(singles)}, предвестников: {len(lifts)}")

    qlog("7/12 сценарии A-J")
    steps_a.run_scenarios(feats, cfg, runner)

    qlog("8/12 мультитаймфрейм")
    steps_a.run_mtf(feats, cfg, runner)

    qlog("9/12 последовательности")
    seqs = sequences.run(feats, cfg, runner)

    qlog("10/12 комбинации")
    combos, level4 = steps_b.run_combos(feats, cfg, runner, singles)
    qlog(f"    level4 разрешён: {level4}")

    qlog("11/12 итоговая таблица гипотез")
    all_h = runner.finalize()
    all_h = add_fdr_and_categories(all_h, cfg)
    # добавляем лифты последовательностей
    if len(seqs):
        seq_cols = ["hypothesis", "n_isval", "n_growth", "p_growth_seq", "growth_ci_lo",
                    "growth_ci_hi", "lift_growth", "lift_fake", "lift_fall", "p_mwu_vs_rest"]
        all_h = all_h.merge(seqs[seq_cols], on="hypothesis", how="left")
    # подмешиваем month_pos_share из singles (остальные уже в rows)
    if "month_pos_share" not in all_h.columns:
        all_h["month_pos_share"] = np.nan
    mps_map = singles.set_index("hypothesis")["month_pos_share"]
    mask_na = all_h["month_pos_share"].isna()
    all_h.loc[mask_na, "month_pos_share"] = all_h.loc[mask_na, "hypothesis"].map(mps_map)
    all_h.to_csv(OUT / "ALL_HYPOTHESES.csv", index=False)
    qlog(f"    гипотез всего: {len(all_h)}; по семействам: {all_h['family'].value_counts().to_dict()}")

    qlog("12/12 ML-блок")
    ml = steps_b.run_ml(feats, cfg)

    # ---- кандидатский блок ----
    qlog("кандидаты: отбор, устойчивость, последовательная торговля")
    c_side = side_cost(cfg)
    eligible = all_h[(all_h["n_is"] + all_h["n_val"] >= 60)
                     & all_h["uplift_isval"].notna()
                     & (~all_h["category"].isin(["E"]))]
    cand = eligible.sort_values("uplift_isval", ascending=False).head(12).copy()
    boot_rows, seq_rows, rob_rows, ex_rows = [], [], [], []
    for _, r in cand.iterrows():
        name = r["hypothesis"]
        mask = rb._mask_from_name(feats, name)
        if mask is None or mask.sum() == 0:
            continue
        boot = rb.bootstrap_for(feats, mask, cfg, c_side)
        seq_st = rb.sequential_report(feats, mask, cfg)
        rob = rb.robustness_report(feats, mask, name, cfg)
        boot_rows.append({"hypothesis": name, **boot})
        seq_rows.append({"hypothesis": name, **seq_st})
        rob_rows.append(rob)
        ex = rb.example_trades(feats, mask, name)
        if len(ex):
            ex_rows.append(ex)
        qlog(f"    {name}: uplift={r['uplift_isval']*100:.3f}% seq_trades={seq_st.get('seq_n_trades')}")
    if boot_rows:
        cand = cand.merge(pd.DataFrame(boot_rows), on="hypothesis", how="left")
        cand = cand.merge(pd.DataFrame(seq_rows), on="hypothesis", how="left")
    cand.to_csv(OUT / "TOP_CANDIDATES.csv", index=False)
    if rob_rows:
        pd.DataFrame(rob_rows).to_csv(DATA / "robustness_table.csv", index=False)
    if ex_rows:
        pd.concat(ex_rows, ignore_index=True).to_csv(DATA / "example_trades.csv", index=False)

    with open(DATA / "pipeline_done.json", "w", encoding="utf-8") as f:
        json.dump({"done": True, "n_hypotheses": len(all_h), "n_candidates": len(cand),
                   "level4_allowed": level4, "ml_best": ml.get("best_model_val"),
                   "events": ev_res, "session": {k: v for k, v in sess.items() if not isinstance(v, list)}},
                  f, ensure_ascii=False, indent=1, default=str)
    qlog("ПАЙПЛАЙН ЗАВЕРШЁН")


if __name__ == "__main__":
    main()
