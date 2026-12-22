# -*- coding: utf-8 -*-
"""Комбинации признаков (ТЗ раздел 15) и ML-блок (ТЗ раздел 16).

Комбинации: ограниченный перебор — пары и тройки только среди лучших одиночных
признаков IS + именованные комбинации из ТЗ. Уровень 4 только если уровни 1-3
показали устойчивое преимущество (>= 3 гипотез в категориях A/B).

ML: только признаки, доступные на момент решения; все преобразования обучаются
на IS; выбор модели на VAL; OOS используется один раз.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from src.stage3.hypotheses import Runner
from src.stage3.stats import net_from_gross

PRIMARY_H = 30


def _base(df: pd.DataFrame) -> np.ndarray:
    return (df[f"label_valid_{PRIMARY_H}"].to_numpy() == 1) & (~df["embargo"].to_numpy(dtype=bool))


NAMED_COMBOS = [
    ("COMBO_rsi_recovery_vol", ["rsi14_recovery", "rvol20_ge_1_5"]),
    ("COMBO_bo20_range_exp", ["p_bo_high_20", "p_range_expansion"]),
    ("COMBO_above_vwap_rebound_ema", ["above_vwap", "rebound_ema_20"]),
    ("COMBO_lowvol_vol_rising", ["bb_squeeze", "vol_rising3"]),
    ("COMBO_mtf30up_15dn_5green", ["mtf30_up_trend", "mtf15_dn_trend", "c_green"]),
    ("COMBO_lower_shadow_vol", ["p_long_lower_shadow", "rvol20_ge_1_5"]),
    ("COMBO_false_break_above_ma", ["p_false_break_dn", "p_above_sma_20"]),
    ("COMBO_squeeze_bo_vol", ["bb_squeeze_break_up", "rvol20_ge_1_2"]),
    ("COMBO_st_flip_up_vol", ["st_flip_up_10_3_0", "rvol20_ge_1_2"]),
    ("COMBO_reclaim_vwap_rsi_up", ["vwap_reclaim", "rsi14_rising"]),
]


def run_combos(df: pd.DataFrame, cfg: dict, runner: Runner, singles: pd.DataFrame) -> pd.DataFrame:
    base = _base(df)
    feats = df.columns
    available = set(feats)

    def col(name):
        if name not in available:
            return None
        return df[name].to_numpy() == 1

    # топ одиночных по uplift на IS с достаточной выборкой
    cand = singles[(singles["n_is"] >= 200) & singles["uplift_is"].notna() & (singles["uplift_is"] > 0)]
    cand = cand.sort_values("uplift_is", ascending=False)
    top15 = cand.head(15)["hypothesis"].tolist()
    top8 = top15[:8]
    combos = []
    for i in range(len(top15)):
        for j in range(i + 1, len(top15)):
            combos.append((f"PAIR_{top15[i]}+{top15[j]}", [top15[i], top15[j]], 2))
    for a in range(len(top8)):
        for b in range(a + 1, len(top8)):
            for c_ in range(b + 1, len(top8)):
                combos.append((f"TRIPLE_{top8[a]}+{top8[b]}+{top8[c_]}",
                               [top8[a], top8[b], top8[c_]], 3))
    for name, parts in NAMED_COMBOS:
        lvl = len(parts)
        if all(p in available for p in parts):
            combos.append((name, parts, lvl))
    combos = combos[: cfg["hypotheses"]["max_combos_total"]]

    ab_count = int(((singles["category"].isin(["A", "B"]))).sum()) if len(singles) else 0
    level4_allowed = ab_count >= 3
    if level4_allowed and len(top8) >= 4:
        combos.append((f"QUAD_{'+'.join(top8[:4])}", top8[:4], 4))

    masks = {}
    for name, parts, lvl in combos:
        cols = [col(p) for p in parts]
        if any(c is None for c in cols):
            continue
        mask = np.ones(len(df), dtype=bool)
        for c in cols:
            mask &= c
        if (mask & base).sum() < 30:
            continue
        masks[name] = mask
        runner.run_mask(name, "combo", mask & base, meta={"condition": " & ".join(parts)})
        runner.rows[-1]["month_pos_share"] = runner.month_pos_share(mask & base)
        runner.rows[-1]["combo_level"] = lvl
    rows = runner.finalize()
    return rows, level4_allowed


def run_ml(df: pd.DataFrame, cfg: dict) -> dict:
    catalog = pd.read_json("data/stage3/features_catalog.json")
    num_cols = [c for c in catalog[catalog["kind"] == "numeric"]["name"] if c in df.columns]
    ev_cols = [c for c in catalog[catalog["kind"] == "event"]["name"] if c in df.columns]
    feat_cols = num_cols + ev_cols
    base = _base(df)
    valid = df[f"label_valid_{PRIMARY_H}"].to_numpy() == 1
    X_all = df[feat_cols].astype(np.float64)

    gross30 = df[f"fwd_ret_{PRIMARY_H}"].to_numpy()
    net30 = net_from_gross(gross30, 0.0007)
    y_cls = (gross30 >= 0.0064).astype(int)
    y_reg = net30

    tr = base & ((df["split"] == "IS").to_numpy())
    va = base & ((df["split"] == "VAL").to_numpy())
    oos = base & ((df["split"] == "OOS").to_numpy())

    # все преобразования обучаем только на IS
    med = X_all[tr].median()
    Xf = X_all.fillna(med)
    scaler = StandardScaler().fit(Xf[tr])
    Xs = scaler.transform(Xf)

    out = {"n_train": int(tr.sum()), "n_val": int(va.sum()), "n_oos": int(oos.sum()),
           "baseline_cls_rate_train": float(y_cls[tr].mean()),
           "baseline_cls_rate_val": float(y_cls[va].mean()),
           "baseline_cls_rate_oos": float(y_cls[oos].mean()),
           "models": {}}

    models = {
        "logreg": LogisticRegression(C=1.0, max_iter=500, random_state=42),
        "tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=200, random_state=42),
        "rf": RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=100,
                                     n_jobs=2, random_state=42),
        "hgb": HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=0.06,
                                              min_samples_leaf=200, early_stopping=True,
                                              validation_fraction=0.15, random_state=42),
    }
    best_name, best_auc = None, -1
    preds = {}
    for name, mdl in models.items():
        mdl.fit(Xs[tr], y_cls[tr])
        pv = mdl.predict_proba(Xs[va])[:, 1]
        auc_v = roc_auc_score(y_cls[va], pv) if len(np.unique(y_cls[va])) > 1 else np.nan
        po = mdl.predict_proba(Xs[oos])[:, 1]
        auc_o = roc_auc_score(y_cls[oos], po) if len(np.unique(y_cls[oos])) > 1 else np.nan
        # precision в верхнем дециле VAL и OOS
        def top_decile_precision(p, y):
            k = max(1, int(len(p) * 0.1))
            idx = np.argsort(-p)[:k]
            return float(y[idx].mean())
        out["models"][name] = {
            "auc_val": float(auc_v), "auc_oos": float(auc_o),
            "precision_top_decile_val": top_decile_precision(pv, y_cls[va]),
            "precision_top_decile_oos": top_decile_precision(po, y_cls[oos]),
            "base_rate_val": float(y_cls[va].mean()), "base_rate_oos": float(y_cls[oos].mean()),
        }
        if np.isfinite(auc_v) and auc_v > best_auc:
            best_name, best_auc = name, auc_v
        preds[name] = po

    # регрессия: прогноз чистой доходности лучшей по VAL моделью нельзя напрямую;
    # используем HGB-регрессор того же класса простоты + базовую линию (среднее IS)
    from sklearn.ensemble import HistGradientBoostingRegressor
    reg = HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=0.06,
                                        min_samples_leaf=200, early_stopping=True,
                                        validation_fraction=0.15, random_state=42)
    reg.fit(Xs[tr], y_reg[tr])
    pr_oos = reg.predict(Xs[oos])
    baseline_pred = float(np.mean(y_reg[tr]))
    out["regression"] = {
        "oos_mae_model": float(mean_absolute_error(y_reg[oos], pr_oos)),
        "oos_mae_baseline_mean": float(mean_absolute_error(y_reg[oos], np.full(oos.sum(), baseline_pred))),
        "oos_r2_model": float(r2_score(y_reg[oos], pr_oos)),
        "oos_r2_baseline": 0.0,
        "mean_pred_top_decile": float(np.mean(pr_oos[np.argsort(-pr_oos)[:max(1, int(oos.sum() * 0.1))]])),
        "mean_realized_top_decile": float(np.mean(y_reg[oos][np.argsort(-pr_oos)[:max(1, int(oos.sum() * 0.1))]])),
    }

    # важности и правила
    rf = models["rf"]
    imp = pd.Series(rf.feature_importances_, index=feat_cols).sort_values(ascending=False)
    out["rf_top_features"] = [{"feature": k, "importance": float(v)} for k, v in imp.head(15).items()]
    tree_rules = export_text(models["tree"], feature_names=list(feat_cols), max_depth=4)
    out["tree_rules"] = tree_rules[:6000]
    lr = models["logreg"]
    coef = pd.Series(lr.coef_[0], index=feat_cols)
    out["logreg_top_pos"] = [{"feature": k, "coef": float(v)} for k, v in coef.sort_values(ascending=False).head(12).items()]
    out["logreg_top_neg"] = [{"feature": k, "coef": float(v)} for k, v in coef.sort_values().head(12).items()]
    out["best_model_val"] = best_name
    out["best_model_auc_val"] = float(best_auc) if best_name else np.nan

    # предсказания OOS лучшей модели (для сопоставления с рейтингами)
    if best_name:
        pd.DataFrame({
            "dt": df["dt"].to_numpy()[oos], "p_up": preds[best_name],
            "y_cls": y_cls[oos], "net_ret": y_reg[oos],
        }).to_csv("data/stage3/ml_oos_predictions.csv", index=False)
    with open("data/stage3/ml_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print(f"[ml] best={best_name} auc_val={best_auc:.4f}")
    return out
