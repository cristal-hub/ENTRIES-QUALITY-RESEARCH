# -*- coding: utf-8 -*-
"""Движок проверки гипотез Stage 3 (ТЗ разделы 12, 15, 17).

Протокол (зафиксирован в config_stage3.json до расчёта):
- отбор по IS, подтверждение на VAL, финальные цифры на OOS без подбора;
- контрольная группа сопоставимая (бакеты), события исключаются из контроля;
- MWU p-value на IS+VAL, BH-FDR внутри семейства и глобально;
- категории A-E.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stage3.stats import (ControlEngine, assign_category, benjamini_hochberg,
                              evaluate_condition, net_from_gross, side_cost)

PRIMARY_H = 30


class Runner:
    def __init__(self, df: pd.DataFrame, cfg: dict):
        self.df = df
        self.cfg = cfg
        self.h = PRIMARY_H
        self.c_side = side_cost(cfg)
        self.ctrl = ControlEngine(df, cfg)
        self.rows = []

    def base_stats(self) -> dict:
        df = self.df
        valid = df[f"label_valid_{self.h}"].to_numpy() == 1
        not_emb = ~df["embargo"].to_numpy(dtype=bool)
        net = net_from_gross(df[f"fwd_ret_{self.h}"].to_numpy(), self.c_side)
        out = {}
        for tag, sel in (("is", (df["split"] == "IS").to_numpy()), ("val", (df["split"] == "VAL").to_numpy()),
                         ("oos", (df["split"] == "OOS").to_numpy()),
                         ("isval", ((df["split"] == "IS") | (df["split"] == "VAL")).to_numpy())):
            m = valid & not_emb & sel
            out[tag] = {
                "n": int(m.sum()),
                "mean_gross": float(np.nanmean(df[f"fwd_ret_{self.h}"].to_numpy()[m])),
                "mean_net": float(np.nanmean(net[m])),
                "median_net": float(np.nanmedian(net[m])),
                "win_rate": float(np.nanmean(net[m] > 0)),
                "p_negative": float(np.nanmean(net[m] < 0)),
                "mean_mfe": float(np.nanmean(df["mfe_60"].to_numpy()[m])),
                "mean_mae": float(np.nanmean(df["mae_60"].to_numpy()[m])),
                "tp_first_rate": float(np.mean(df["ref_outcome_tp0.005_sl0.005"].to_numpy()[m] == 1)),
                "growth_rate": float(np.mean(df["fwd_ret_30"].to_numpy()[m] >= 0.002)),
            }
        return out

    def run_mask(self, name: str, family: str, mask: np.ndarray, meta: dict | None = None) -> dict:
        res = evaluate_condition(self.df, mask, self.cfg, self.ctrl, self.h, self.c_side, self.cfg["seed"])
        iv = res.get("isval", {})
        row = {
            "hypothesis": name,
            "family": family,
            "condition": (meta or {}).get("condition", name),
            "tf": (meta or {}).get("tf", "5m"),
            "horizon_min": self.h * 5,
            "n_is": int(res.get("is", {}).get("n", 0)),
            "n_val": int(res.get("val", {}).get("n", 0)),
            "n_oos": int(res.get("oos", {}).get("n", 0)),
            "days_isval": iv.get("n_days"),
            "months_isval": iv.get("n_months"),
            "mean_gross_isval": iv.get("mean_gross"),
            "mean_net_is": res.get("is", {}).get("mean_net"),
            "mean_net_val": res.get("val", {}).get("mean_net"),
            "mean_net_oos": res.get("oos", {}).get("mean_net"),
            "mean_net_isval": iv.get("mean_net"),
            "median_net_isval": iv.get("median_net"),
            "win_rate_isval": iv.get("win_rate"),
            "p_negative_isval": iv.get("p_negative"),
            "mean_profit_isval": iv.get("mean_profit"),
            "mean_loss_isval": iv.get("mean_loss"),
            "profit_factor_isval": iv.get("profit_factor"),
            "mfe_isval": iv.get("mean_mfe"),
            "mae_isval": iv.get("mean_mae"),
            "tp_first_rate_isval": iv.get("tp_first_rate"),
            "sl_first_rate_isval": iv.get("sl_first_rate"),
            "uplift_is": res.get("is", {}).get("uplift_ctrl"),
            "uplift_val": res.get("val", {}).get("uplift_ctrl"),
            "uplift_oos": res.get("oos", {}).get("uplift_ctrl"),
            "uplift_isval": iv.get("uplift_ctrl"),
            "ctrl_mean_net_isval": iv.get("ctrl_mean_net"),
            "ctrl_median_net_isval": iv.get("ctrl_median_net"),
            "ctrl_win_rate_isval": iv.get("ctrl_win_rate"),
            "ctrl_p_negative_isval": iv.get("ctrl_p_negative"),
            "ctrl_tp_first_isval": iv.get("ctrl_tp_first_rate"),
            "ctrl_mfe_isval": iv.get("ctrl_mean_mfe"),
            "ctrl_mae_isval": iv.get("ctrl_mean_mae"),
            "p_mwu_isval": iv.get("p_mwu"),
            "clustered_t_isval": iv.get("clustered_t"),
            "ctrl_n_isval": iv.get("ctrl_n"),
        }
        self.rows.append(row)
        return row

    def finalize(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def month_pos_share(self, mask: np.ndarray) -> float:
        df = self.df
        valid = df[f"label_valid_{self.h}"].to_numpy() == 1
        not_emb = ~df["embargo"].to_numpy(dtype=bool)
        net = net_from_gross(df[f"fwd_ret_{self.h}"].to_numpy(), self.c_side)
        isval = ((df["split"] == "IS") | (df["split"] == "VAL")).to_numpy()
        m = mask & valid & not_emb & isval
        if m.sum() == 0:
            return np.nan
        sub = pd.DataFrame({"net": net[m], "month": df["month"].to_numpy()[m]})
        g = sub.groupby("month")["net"].mean()
        return float((g > 0).mean()) if len(g) else np.nan


def add_fdr_and_categories(rows: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """BH-FDR внутри семейства и глобально; категории A-E."""
    rows = rows.copy()
    q_fam = np.full(len(rows), np.nan)
    for fam, grp in rows.groupby("family"):
        q = benjamini_hochberg(grp["p_mwu_isval"].to_numpy())
        q_fam[grp.index.to_numpy()] = q
    rows["q_family"] = q_fam
    rows["q_global"] = benjamini_hochberg(rows["p_mwu_isval"].to_numpy())
    cats, reasons = [], []
    for _, r in rows.iterrows():
        res = {
            "is": {"n": r["n_is"], "n_days": None, "n_months": None, "uplift_ctrl": r["uplift_is"]},
            "val": {"n": r["n_val"], "uplift_ctrl": r["uplift_val"]},
            "oos": {"mean_net": r["mean_net_oos"]},
            "isval": {"uplift_ctrl": r["uplift_isval"], "mean_net": r["mean_net_isval"]},
        }
        # days/months берём из полей rows
        res["is"]["n_days"] = r.get("days_isval", 0)
        res["is"]["n_months"] = r.get("months_isval", 0)
        cat, why = assign_category(res, cfg, r["q_global"])
        cats.append(cat)
        reasons.append(why)
    rows["category"] = cats
    rows["category_reason"] = reasons
    return rows
