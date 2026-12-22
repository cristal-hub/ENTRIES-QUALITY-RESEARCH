# -*- coding: utf-8 -*-
"""Stage 3.1: базовые утилиты. Реиспользует кэш Stage 3 без изменения данных."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.stage3.stats import ControlEngine, benjamini_hochberg, clustered_t, mann_whitney_p  # noqa: E402,F401

D31 = ROOT / "data" / "stage3_1"


def load_cfg() -> dict:
    with open(ROOT / "config_stage3_1.json", encoding="utf-8") as f:
        return json.load(f)


def side_cost(cfg: dict, mult: float = 1.0) -> float:
    return float(cfg["costs"]["commission_buy"] + cfg["costs"]["slippage_side"] * mult)


def net_from_eff(buy_price: float, sell_price: float, c_side: float) -> float:
    """Чистая доходность через эффективные цены (издержки на обе стороны)."""
    return (sell_price * (1.0 - c_side)) / (buy_price * (1.0 + c_side)) - 1.0


def net_from_gross(g: np.ndarray | float, c_side: float):
    g = np.asarray(g, dtype=float)
    return (1.0 + g) * (1.0 - c_side) / (1.0 + c_side) - 1.0


def round_cost(c_side: float) -> float:
    """Величина круговых издержек как положительная доля цены (0.001399 при c=0.0007).

    Покупка по (1+c), продажа по (1-c): (1-c)/(1+c) = 1 - 0.001399, т.е. ход цены
    должен превысить 0.1399%, чтобы сделка стала прибыльной.
    """
    return 1.0 - (1.0 - c_side) / (1.0 + c_side)


def load_panel(cfg: dict) -> pd.DataFrame:
    """Объединённая панель 5m: OHLCV + отобранные признаки Stage 3 + служебные колонки.

    ВАЖНО: данные Stage 3 не изменяются; здесь собирается рабочая копия для Stage 3.1.
    """
    panel = pd.read_parquet(ROOT / "data/stage3/panel_5m.parquet")
    feats = pd.read_parquet(ROOT / "data/stage3/features.parquet")
    keep = [
        "bo_low_20", "bo_low_40", "atr_14", "rvol_20", "srvol_20", "vol_z", "body_atr",
        "dn_shadow_atr", "close_pos", "atr14_pct", "atr_ratio_14", "prior_dir", "tod_bucket",
        "weekday", "cum_vol_new_max", "ret_6", "ret_12", "green_rvol", "red_rvol",
        "entry_price", "fwd_ret_5", "label_valid_5", "fwd_ret_15", "label_valid_15",
        "fwd_ret_30", "label_valid_30", "fwd_ret_60", "label_valid_60", "mfe_30", "mae_30",
        "mfe_60", "mae_60", "vwap_reclaim", "c_green", "c_red",
    ]
    missing = [c for c in keep if c not in feats.columns]
    if missing:
        raise RuntimeError(f"в features.parquet нет колонок: {missing}")
    df = panel.merge(feats[keep], left_index=True, right_index=True, how="left")
    df = df.sort_values(["date", "slot_min"]).reset_index(drop=True)

    o = df["open"].to_numpy(float); h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float); c = df["close"].to_numpy(float)

    # --- глубина пробоя: Donchian(20) нижняя граница предыдущих 20 свечей (как в Stage 3) ---
    dc_l20 = pd.Series(l, index=df.index).rolling(20).min().shift(1).to_numpy()
    dc_l40 = pd.Series(l, index=df.index).rolling(40).min().shift(1).to_numpy()
    df["dc_l20"] = dc_l20
    df["dc_l40"] = dc_l40
    atr = df["atr_14"].to_numpy(float)
    with np.errstate(all="ignore"):
        df["bo_depth_atr"] = (dc_l20 - c) / atr
        df["bo_depth_pct"] = np.where(c > 0, dc_l20 / c - 1.0, np.nan)
        df["bo_depth_atr_40"] = (dc_l40 - c) / atr

    # --- предшествующее движение ---
    dgrp = df.groupby("date", sort=False)
    max48 = dgrp["close"].transform(lambda s: s.rolling(48, min_periods=1).max()).to_numpy()
    with np.errstate(all="ignore"):
        df["decline_from_max48"] = c / max48 - 1.0
    rng = h - l
    with np.errstate(all="ignore"):
        df["lower_wick_share"] = (np.minimum(o, c) - l) / np.where(rng > 0, rng, np.nan)
        df["drop_speed"] = df["ret_12"] / 12.0
        df["ret12_atr"] = df["ret_12"] / np.where(atr > 0, df["atr14_pct"], np.nan)
    green6 = dgrp["c_green"].transform(lambda s: s.rolling(6, min_periods=1).sum()).to_numpy()
    df["green_count_6"] = green6
    # streak'и и bo_fresh10 (numpy-циклы, быстро)
    n = len(df)
    dates = df["date"].to_numpy()
    red = (c < o).astype(int)
    dec = np.diff(c) < 0  # close[t] < close[t-1]
    red_streak = np.zeros(n, dtype=int)
    dec_streak = np.zeros(n, dtype=int)
    fresh = np.zeros(n, dtype=bool)
    last_bo = -10 ** 9
    bo20 = df["bo_low_20"].to_numpy(dtype=bool)
    for i in range(1, n):
        red_streak[i] = (red_streak[i - 1] + 1) if red[i] else 0
        if dates[i] == dates[i - 1]:
            dec_streak[i] = (dec_streak[i - 1] + 1) if dec[i - 1] else 0
        else:
            dec_streak[i] = 1 if dec[i - 1] else 0
        if bo20[i]:
            if last_bo < 0 or dates[i] != dates[last_bo]:
                fresh[i] = True
            else:
                fresh[i] = (i - last_bo) > 10
            last_bo = i
    df["red_streak"] = red_streak
    df["decline_streak"] = dec_streak
    df["bo_fresh10"] = fresh
    df["rvol_ge_2"] = df["rvol_20"] >= 2.0
    df["srvol_ge_2"] = df["srvol_20"] >= 2.0

    # --- vol_tercile (границы по IS, как в Stage 3) ---
    atr_pct = df["atr14_pct"].to_numpy()
    is_mask = (df["split"] == "IS").to_numpy()
    q1, q2 = np.nanpercentile(atr_pct[is_mask], [33.3, 66.7])
    df["vol_tercile"] = pd.Series(np.digitize(atr_pct, [q1, q2]), index=df.index).astype(str)

    # --- MFE/MAE для горизонтов 5 и 15 (внутридневно, как в labels.py) ---
    for H in (5, 15):
        kb = H // 5
        fmax = dgrp["high"].transform(lambda s: s.rolling(kb).max()).to_numpy()
        fmin = dgrp["low"].transform(lambda s: s.rolling(kb).min()).to_numpy()
        okk = df[f"label_valid_{H}"].to_numpy() == 1
        entry = df["entry_price"].to_numpy(float)
        mfe = np.full(n, np.nan); mae = np.full(n, np.nan)
        mfe[:-kb] = fmax[kb:]; mae[:-kb] = fmin[kb:]
        with np.errstate(all="ignore"):
            df[f"mfe_{H}"] = np.where(okk & np.isfinite(entry), mfe / entry - 1.0, np.nan)
            df[f"mae_{H}"] = np.where(okk & np.isfinite(entry), mae / entry - 1.0, np.nan)
        net = net_from_gross(df[f"fwd_ret_{H}"].to_numpy(float), side_cost(cfg))
        df[f"net_{H}"] = np.where(okk, net, np.nan)
    net30 = net_from_gross(df["fwd_ret_30"].to_numpy(float), side_cost(cfg))
    df["net_30"] = np.where(df["label_valid_30"].to_numpy() == 1, net30, np.nan)
    df["month"] = df["date"].str[:7]
    return df
