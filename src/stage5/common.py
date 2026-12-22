# -*- coding: utf-8 -*-
"""Stage 5 common utilities: config, loading, trading calendar, segments.

Правила:
- Работаем только с реальными торговыми днями (календарь строим по объёму).
- Сессии = сегменты внутри дня, разделённые паузами > 5 минут.
- Ничего не интерполируем: отсутствующие свечи не существуют.
"""
import json
import os
import hashlib
import numpy as np
import pandas as pd

TF_MINUTES = [15, 30, 60]
THRESHOLDS_PCT = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]
HORIZONS_MIN = [15, 30, 60, 120, 240, 0]   # 0 = до конца торговой сессии (дня)
COST_SCENARIOS = {
    "no_costs": dict(fee=0.0, slip=0.0),
    "base": dict(fee=0.0005, slip=0.0002),
    "high_slip": dict(fee=0.0005, slip=0.0004),
    "stress": dict(fee=0.0005, slip=0.0006),
}
ROUND_TRIP_BASE_PCT = 0.14

DEFAULT_CONFIG = {
    "data": {
        "path": "data/raw/VKCO_5m.csv",
        "min_main_median_volume": 1000,
        "exclude_incomplete_last_day": True,
    },
    "costs": {"fee": 0.0005, "slip": 0.0002},
    "capital": {"initial": 1_000_000.0, "risk_per_trade": 0.01, "lot": 1},
    "splits": {"is_frac": 0.6, "val_frac": 0.2},
    "walkforward": {"n_windows": 6, "min_trades_select": 30},
    "bootstrap": {"n_iter": 1000, "seed": 42},
    "stats": {"min_events": 100, "min_days": 30},
    "timeframes": TF_MINUTES,
    "thresholds_pct": THRESHOLDS_PCT,
    "horizons_min": HORIZONS_MIN,
    "max_candidates": 12,
}


def find_config(explicit=None):
    """Ищем конфиг: явный путь -> configs/stage5_config.json -> config_stage5.json."""
    cands = []
    if explicit:
        cands.append(explicit)
    cands += ["configs/stage5_config.json", "config_stage5.json"]
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def load_config(explicit=None):
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # deep copy
    path = find_config(explicit)
    if path:
        with open(path, "r", encoding="utf-8") as f:
            user = json.load(f)
        for k, v in user.items():
            if isinstance(v, dict) and k in cfg and isinstance(cfg[k], dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
        cfg["_config_path"] = path
    else:
        cfg["_config_path"] = None
    return cfg


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_candles(path):
    """Загрузка 5m свечей. Возвращает DataFrame с колонками
    ts (datetime, MSK), open, high, low, close, volume, complete(bool)."""
    df = pd.read_csv(path)
    need = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"Нет колонок: {missing}")
    df["ts"] = pd.to_datetime(df["timestamp"])
    if df["ts"].dt.tz is None:
        df["ts"] = df["ts"].dt.tz_localize("Europe/Moscow")
    # дальнейшие расчёты ведём в наивном московском времени (стена часов MSK)
    df["ts"] = df["ts"].dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
    df["date"] = df["ts"].dt.date
    df["complete"] = df["is_complete"].astype(bool) if "is_complete" in df.columns else True
    n_dup_ts = int(df["ts"].duplicated().sum())
    df = df.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
    df.attrs["duplicates_ts"] = n_dup_ts
    keep = ["ts", "date", "open", "high", "low", "close", "volume", "complete"]
    if "volume_buy" in df.columns and "volume_sell" in df.columns:
        keep += ["volume_buy", "volume_sell"]
    return df[keep].rename(columns={"open": "o", "high": "h", "low": "l", "close": "c", "volume": "v"})


def day_main_median_volume(g):
    """Медиана объёма в основной сессии (10:00-18:45)."""
    t = g["ts"].dt.time
    m = (t >= pd.Timestamp("10:00").time()) & (t <= pd.Timestamp("18:45").time())
    return float(g.loc[m, "v"].median()) if m.sum() > 0 else np.nan


def build_calendar(df, min_main_median_volume=1000, exclude_incomplete_last_day=True):
    """Реальный торговый календарь.

    Правило: реальный торговый день = пн-пт И медианный объём основной сессии
    >= min_main_median_volume. Выходные и праздники в сырых данных заполнены
    синтетикой песочницы (низкие объёмы), они исключаются.

    Возвращает (real_dates, diag) где diag - диагностика исключённых дней.
    """
    per_day = df.groupby("date").apply(day_main_median_volume, include_groups=False)
    per_day = per_day.dropna()
    n_candles = df.groupby("date").size()
    last_ts = df.groupby("date")["ts"].max()

    real, weekend_synth, holiday_synth, incomplete = [], [], [], []
    for d, mv in per_day.items():
        wd = pd.Timestamp(d).day_name()
        if wd in ("Saturday", "Sunday"):
            weekend_synth.append(str(d))
            continue
        if mv < min_main_median_volume:
            holiday_synth.append(str(d))
            continue
        real.append(d)
    real = sorted(real)

    if exclude_incomplete_last_day:
        last_d = real[-1]
        # день обрезан, если сессия заканчивается сильно раньше 23:45
        if last_ts[last_d].hour < 20:
            incomplete.append(str(last_d))
            real = real[:-1]

    diag = {
        "calendar_days_in_file": int(per_day.shape[0]),
        "weekend_days_excluded": weekend_synth,
        "holiday_like_days_excluded": holiday_synth,
        "incomplete_days_excluded": incomplete,
        "n_real_days": len(real),
        "min_main_median_volume": min_main_median_volume,
        "first_real_day": str(real[0]) if real else None,
        "last_real_day": str(real[-1]) if real else None,
    }
    return real, diag


def build_segments(df_real):
    """Сегменты внутри реальных дней: разрыв > 5 минут или смена дня = новый сегмент.

    Возвращает список кортежей (seg_id, date, i0, i1, t0, t1) где i0..i1 - индексы
    строк df_real (включительно), t0/t1 - время первого/последнего сегмента.
    """
    ts = df_real["ts"].values
    dates = df_real["date"].values
    n = len(df_real)
    seg = np.zeros(n, dtype=int)
    seg_id = 0
    segs = []
    start = 0
    for i in range(1, n + 1):
        new_seg = False
        if i == n:
            new_seg = True
        else:
            dt = (ts[i] - ts[i - 1]) / np.timedelta64(1, "m")
            if dt > 5.0 or dates[i] != dates[i - 1]:
                new_seg = True
        if new_seg:
            seg[start:i] = seg_id
            segs.append({
                "seg_id": seg_id,
                "date": dates[start],
                "i0": start, "i1": i - 1,
                "t0": pd.Timestamp(ts[start]),
                "t1": pd.Timestamp(ts[i - 1]),
                "n": i - start,
            })
            start = i
            seg_id += 1
    seg_df = pd.DataFrame(segs)
    return seg_df, seg


def session_labels(seg_df):
    """Человекочитаемые метки сегментов: morning/main/other/evening по времени начала."""
    lab = []
    for _, s in seg_df.iterrows():
        t = s["t0"].time()
        if t <= pd.Timestamp("07:30").time():
            lab.append("morning")
        elif pd.Timestamp("09:50").time() <= t <= pd.Timestamp("10:10").time():
            lab.append("main")
        elif pd.Timestamp("18:40").time() <= t <= pd.Timestamp("19:10").time():
            lab.append("auction_or_evening")
        else:
            lab.append("other")
    return lab


def costs_round_trip(fee, slip):
    """Полный круг издержек в долях (по ТЗ: 2*(fee+slip) приблизительно, точно - формула движка)."""
    return 2 * fee + 2 * slip


def fmt_pct(x, nd=2):
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "n/a"
    return f"{x * 100:.{nd}f}%"
