# -*- coding: utf-8 -*-
"""Stage 3.1: каталог событий пробоя локального минимума и разметка исходов."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stage3_1.base import D31, side_cost, round_cost


def outcome_classes(df: pd.DataFrame, H: int, rc: float) -> np.ndarray:
    """Классы исходов (precedence: success > weak_bounce > continuation > undefined).

    0=undefined, 1=success, 2=weak_bounce, 3=continuation.
    """
    net = df[f"net_{H}"].to_numpy(float)
    mfe = df[f"mfe_{H}"].to_numpy(float)
    mae = df[f"mae_{H}"].to_numpy(float)
    ok = df[f"label_valid_{H}"].to_numpy() == 1
    cls = np.full(len(df), 0, dtype=np.int8)
    cls[ok & (net > 0)] = 1
    cls[ok & (net <= 0) & (mfe >= rc)] = 2
    cls[ok & (net <= 0) & (mfe < rc) & (mae <= -rc / 2.0)] = 3
    return cls


EVENT_COLS = [
    "dt", "date", "slot_min", "split", "embargo", "close", "entry_price", "bo_depth_atr",
    "bo_depth_pct", "ret_12", "drop_speed", "decline_from_max48", "decline_streak",
    "red_streak", "rvol_20", "srvol_20", "vol_z", "body_atr", "dn_shadow_atr", "close_pos",
    "lower_wick_share", "atr14_pct", "atr_ratio_14", "prior_dir", "tod_bucket", "weekday",
    "cum_vol_new_max", "green_count_6", "bo_fresh10", "rvol_ge_2", "srvol_ge_2",
]


def build_events(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Каталог событий bo_low_20 (основной) + исходы на 5/15/30 мин.

    Событие: close[t] < min(low предыдущих 20 свечей) (bo_low_20, определение Stage 3).
    Все атрибуты - по закрытым свечам до t включительно. Вход: open[t+1].
    """
    rc = round_cost(side_cost(cfg))
    ev_mask = df["bo_low_20"].to_numpy(dtype=bool)
    ev = df.loc[ev_mask, EVENT_COLS].copy()
    ev["depth_atr_40"] = df.loc[ev_mask, "bo_depth_atr_40"]
    for H in cfg["outcomes"]["horizons_min"]:
        ev[f"cls_{H}"] = outcome_classes(df, H, rc)[ev_mask]
        ev[f"valid_{H}"] = df.loc[ev_mask, f"label_valid_{H}"].to_numpy()
        ev[f"net_{H}"] = df.loc[ev_mask, f"net_{H}"]
        ev[f"fwd_ret_{H}"] = df.loc[ev_mask, f"fwd_ret_{H}"]
        ev[f"mfe_{H}"] = df.loc[ev_mask, f"mfe_{H}"]
        ev[f"mae_{H}"] = df.loc[ev_mask, f"mae_{H}"]
    ev["month"] = ev["date"].str[:7]
    ev["event"] = "bo_low_20"
    return ev.reset_index(drop=True)


def build_events_bo40(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Вторичный вариант bo_low_40 (устойчивость определения окна)."""
    rc = round_cost(side_cost(cfg))
    ev_mask = df["bo_low_40"].to_numpy(dtype=bool)
    ev = df.loc[ev_mask, ["dt", "date", "slot_min", "split", "embargo", "close", "entry_price",
                          "bo_depth_atr_40", "atr14_pct", "prior_dir", "tod_bucket", "weekday"]].copy()
    ev["event"] = "bo_low_40"
    for H in cfg["outcomes"]["horizons_min"]:
        ev[f"net_{H}"] = df.loc[ev_mask, f"net_{H}"]
        ev[f"cls_{H}"] = outcome_classes(df, H, rc)[ev_mask]
    return ev.reset_index(drop=True)
