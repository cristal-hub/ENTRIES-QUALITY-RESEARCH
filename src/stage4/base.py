# -*- coding: utf-8 -*-
"""Stage 4: базовые утилиты (панель, таймфреймы, ATR на ТФ, зигзаг-свинги).

Правила зафиксированы в config_stage4.json до расчёта результатов.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.stage3.core import aggregate_htf  # noqa: E402  (переиспользование Stage 3)
from src.stage3_1.base import load_panel as load_panel_31  # noqa: E402

D4 = ROOT / "data" / "stage4"


def load_cfg() -> dict:
    with open(ROOT / "config_stage4.json", encoding="utf-8") as f:
        return json.load(f)


def load_df(cfg: dict) -> pd.DataFrame:
    """Рабочая панель 5m Stage 3.1 (те же признаки/метки) для Stage 4."""
    return load_panel_31(cfg)


def build_tf(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """ТФ-панель (15/30/60 мин) внутри торговых дней + ATR14 (rolling TR, min_periods=1).

    Каждому ТФ-бару сопоставлен слот закрытия (close_slot_min) и индекс последней
    5m-строки бара (i5_close) для каузального отображения подтверждений на 5m.
    """
    tf = aggregate_htf(df, minutes)
    parts = []
    for day, grp in tf.groupby("date", sort=False):
        h = grp["high"].to_numpy(float); l = grp["low"].to_numpy(float)
        c = grp["close"].to_numpy(float); o = grp["open"].to_numpy(float)
        pc = np.concatenate([[o[0]], c[:-1]])
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
        g = grp.copy()
        g["atr14"] = pd.Series(tr).rolling(14, min_periods=1).mean().to_numpy()
        parts.append(g)
    tf = pd.concat(parts, ignore_index=True)
    tf["close_slot_min"] = tf["open_time_min"] + minutes - 5
    return tf


def attach_i5_close(tf: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Индекс последней 5m-строки каждого ТФ-бара."""
    m = df.reset_index().set_index(["date", "slot_min"])["index"]
    tf["i5_close"] = [m.get(p, np.nan) for p in zip(tf["date"], tf["close_slot_min"])]
    return tf


def _swing_row(grp: pd.DataFrame, day: str, i_start: int, i_end: int, d: int,
               p_start: float, p_end: float, conf_i: int, is_open: bool,
               mv: np.ndarray) -> dict:
    """Строка свинга: метрики по барам [i_start..i_end] включительно, всё каузально."""
    h = grp["high"].to_numpy(float)[i_start:i_end + 1]
    l = grp["low"].to_numpy(float)[i_start:i_end + 1]
    o = grp["open"].to_numpy(float)[i_start:i_end + 1]
    c = grp["close"].to_numpy(float)[i_start:i_end + 1]
    v = grp["volume"].to_numpy(float)[i_start:i_end + 1]
    atr_arr = grp["atr14"].to_numpy(float)
    atr_s, atr_e = atr_arr[i_start], atr_arr[i_end]
    rng = np.maximum(h - l, 1e-9)
    body = np.abs(c - o)
    sc = atr_s if np.isfinite(atr_s) and atr_s > 0 else np.nan
    i5 = grp["i5_close"].to_numpy() if "i5_close" in grp.columns else np.full(len(grp), np.nan)
    mp = mv[i_start] if i_start < len(mv) else np.nan
    n_b = i_end - i_start + 1
    rvol = float(v.sum() / (mp * n_b)) if np.isfinite(mp) and mp > 0 else np.nan
    return {
        "date": day, "i_start": int(i_start), "i_end": int(i_end), "dir": int(d),
        "p_start": float(p_start), "p_end": float(p_end),
        "net_abs": float(abs(p_end - p_start)),
        "net_pct": float(p_end / p_start - 1.0) if p_start else np.nan,
        "net_atr": float(abs(p_end - p_start) / atr_s)
        if np.isfinite(atr_s) and atr_s > 0 else np.nan,
        "n_bars": int(i_end - i_start),
        "conf_i": int(conf_i), "conf_lag": int(conf_i - i_end), "open": bool(is_open),
        "sum_volume": float(v.sum()),
        "rvol_window": rvol,
        "dir_candles": int((c > o).sum()), "counter_candles": int((c < o).sum()),
        "body_to_range": float(body.sum() / rng.sum()),
        "up_shadow_atr": float((h - np.maximum(o, c)).sum() / sc) if np.isfinite(sc) else np.nan,
        "dn_shadow_atr": float((np.minimum(o, c) - l).sum() / sc) if np.isfinite(sc) else np.nan,
        "atr_end_over_start": float(atr_e / atr_s)
        if np.isfinite(atr_s) and atr_s > 0 else np.nan,
        "i5_start": i5[i_start], "i5_end": i5[i_end], "i5_conf": i5[conf_i],
        "dt_start": grp["dt"].iloc[i_start], "dt_end": grp["dt"].iloc[i_end],
    }


def swings_zigzag(tf: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Зигзаг-свинги на ТФ-барах (внутри дня).

    Подтверждение конца свинга: закрытие отходит от экстремума на >= reversal_atr * ATR14
    (бар подтверждения conf_i - каузальный момент доступности). Экстремумы и цены по close.
    Последний незакрытый свинг дня закрывается по последнему бару с open=True
    (только описательная статистика; в пары импульс-откат-попытка не включается).
    Свинги соседствуют: конец свинга i_end = начало следующего свинга.
    """
    rev = cfg["swing_zigzag"]["reversal_atr"]
    rows = []
    for day, grp in tf.groupby("date", sort=False):
        c = grp["close"].to_numpy(float)
        atr = grp["atr14"].to_numpy(float)
        mv = grp["volume"].rolling(20, min_periods=1).mean().shift(1).to_numpy()
        T = len(c)
        start, pivot, d = 0, c[0], 0
        ext, ext_i = c[0], 0
        for t in range(1, T):
            thr = rev * atr[t] if np.isfinite(atr[t]) else np.inf
            if d == 0:
                if c[t] >= pivot + thr:
                    d, ext, ext_i = 1, c[t], t
                elif c[t] <= pivot - thr:
                    d, ext, ext_i = -1, c[t], t
                continue
            if d == 1:
                if c[t] > ext:
                    ext, ext_i = c[t], t
                elif c[t] <= ext - thr:
                    rows.append(_swing_row(grp, day, start, ext_i, 1, c[start], ext, t, False, mv))
                    start, d, ext, ext_i = ext_i, -1, c[t], t
            else:
                if c[t] < ext:
                    ext, ext_i = c[t], t
                elif c[t] >= ext + thr:
                    rows.append(_swing_row(grp, day, start, ext_i, -1, c[start], ext, t, False, mv))
                    start, d, ext, ext_i = ext_i, 1, c[t], t
        if T > 0:
            rows.append(_swing_row(grp, day, start, ext_i, d if d != 0 else 1,
                                   c[start], ext, T - 1, True, mv))
    sw = pd.DataFrame(rows)
    if len(sw):
        sw["n_bars"] = sw["i_end"] - sw["i_start"]
    return sw
