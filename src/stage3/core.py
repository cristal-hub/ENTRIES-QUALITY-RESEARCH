# -*- coding: utf-8 -*-
"""Stage 3 core: загрузка данных, сессионный фильтр, календарь, таймфреймы, сплиты.

Все правила зафиксированы в config_stage3.json до расчёта результатов.
Данные Stage 2 не изменяются; исследовательская панель строится отдельно.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "stage3"
REPORT_DIR = ROOT / "reports" / "vkco_reverse_entry_stage3"

SESSION_START = "10:00"
SESSION_LAST_OPEN = "22:55"
MIN_FULL_DAY_SHARE = 0.9


def load_config() -> dict:
    with open(ROOT / "config_stage3.json", encoding="utf-8") as f:
        return json.load(f)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_source(cfg: dict) -> dict:
    src = ROOT / cfg["data_source"]["file"]
    sha = sha256_of(src)
    ok = sha == cfg["data_source"]["sha256_expected"]
    if not ok:
        raise RuntimeError(f"SHA256 источника не совпал с метаданными Stage 2: {sha}")
    return {"file": str(src), "sha256": sha, "verified": True}


def load_raw(cfg: dict) -> pd.DataFrame:
    src = ROOT / cfg["data_source"]["file"]
    df = pd.read_csv(src)
    ts = pd.to_datetime(df["timestamp"], format="ISO8601")
    # приводим к Europe/Moscow (метки уже с +03:00; унифицируем тип)
    df["dt"] = ts.dt.tz_convert("Europe/Moscow")
    df = df[["dt", "open", "high", "low", "close", "volume"]].sort_values("dt").reset_index(drop=True)
    return df


def session_filter(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Фильтр торговой сессии по ТЗ раздел 3 + фактический календарь источника.

    Возвращает (панель, отчёт). Пропуски не заполняются, дни не склеиваются в
    непрерывную последовательность: колонка date хранит торговый день.
    """
    n_raw = len(df)
    d = df["dt"]
    # 1) выходные
    wd = d.dt.dayofweek
    weekend_mask = wd >= 5
    n_weekend = int(weekend_mask.sum())
    dfw = df.loc[~weekend_mask].copy()
    # 2) окно открытия 10:00..22:55
    minutes = dfw["dt"].dt.hour * 60 + dfw["dt"].dt.minute
    lo = 10 * 60
    hi = 22 * 60 + 55
    win_mask = (minutes >= lo) & (minutes <= hi)
    n_out_of_window = int((~win_mask).sum())
    dfw = dfw.loc[win_mask].copy()
    dfw["date"] = dfw["dt"].dt.strftime("%Y-%m-%d")
    dfw["slot_min"] = minutes.loc[dfw.index] - lo  # 0..775 (кратно 5)

    # 3) фактический календарь источника: будни со свечами
    day_counts = dfw.groupby("date").size()
    all_weekdays = pd.date_range(d.min().normalize(), d.max().normalize(), freq="B")
    weekday_str = set(x.strftime("%Y-%m-%d") for x in all_weekdays)
    days_with_data = set(day_counts.index)
    empty_days = sorted(weekday_str - days_with_data)

    # 4) ожидаемые слоты: слоты, встречающиеся в >= 60% торговых дней
    n_days = len(day_counts)
    slot_days = dfw.groupby("slot_min")["date"].nunique()
    expected_slots = sorted(int(s) for s, c in slot_days.items() if c >= 0.6 * n_days)
    expected_set = set(expected_slots)
    n_expected = len(expected_slots)
    slot_full_str = [f"{10 + (s // 60):02d}:{(s % 60):02d}" for s in expected_slots]
    rare_slots = sorted(int(s) for s in slot_days.index if s not in expected_set)
    rare_full = [f"{10 + (s // 60):02d}:{(s % 60):02d}" for s in rare_slots]

    # 5) полнота дней: нестандартные (сокращённые) дни
    full_days, short_days = [], []
    short_rows = []
    for day, cnt in day_counts.items():
        dd = dfw[dfw["date"] == day]
        last_open = dd["slot_min"].max()
        n_missing = n_expected - int(dd["slot_min"].isin(expected_set).sum())
        # возможные дубликаты слотов уже проверены ранее; считаем полноту
        # last_open — минуты от 10:00; 770 = 22:50, 775 = 22:55 (по правилам конфига:
        # день нестандартный, если нет свечи 22:50..22:55)
        if cnt >= MIN_FULL_DAY_SHARE * n_expected and last_open >= 770 and n_missing <= 0.1 * n_expected:
            full_days.append(day)
        else:
            short_days.append(day)
            short_rows.append({"date": day, "bars": int(cnt), "expected": int(n_expected),
                               "last_open": f"{10 + (last_open // 60):02d}:{(last_open % 60):02d}"})
    dfw["is_short_day"] = dfw["date"].isin(set(short_days))

    # 6) последний незавершённый день
    last_day = dfw["date"].max()
    incomplete_day = None
    if last_day in set(full_days):
        # если последний день полный — он и есть последний торговый день; иначе помечаем
        pass
    if short_days and short_days[-1] == last_day and day_counts[last_day] < n_expected:
        incomplete_day = last_day
    # день выгрузки может быть полным по слотам, но торги шли в момент выгрузки ->
    # сравниваем с типичной последней свечой; если последняя свеча дня раньше 22:55 - незавершённый
    typical_last = dfw.groupby("date")["slot_min"].max().mode().iloc[0]
    if dfw.loc[dfw["date"] == last_day, "slot_min"].max() < typical_last:
        incomplete_day = last_day
        if last_day in full_days:
            full_days.remove(last_day)
            short_days.append(last_day)
        dfw.loc[dfw["date"] == last_day, "is_short_day"] = True

    # 7) внутрисессионные пропуски (ожидаемые слоты, отсутствующие в дне)
    gap_rows = []
    for day, grp in dfw.groupby("date"):
        present = set(grp["slot_min"].tolist())
        miss = sorted(expected_set - present)
        for s in miss:
            gap_rows.append({"date": day, "slot": f"{10 + (s // 60):02d}:{(s % 60):02d}"})

    dfw = dfw.reset_index(drop=True)
    report = {
        "n_raw_rows": int(n_raw),
        "n_rows_after_filter": int(len(dfw)),
        "n_trading_days": int(n_days),
        "n_full_days": len(full_days),
        "n_short_days": len(short_days),
        "n_weekend_rows_excluded": n_weekend,
        "n_out_of_window_rows_excluded": n_out_of_window,
        "n_empty_weekdays_excluded": len(empty_days),
        "empty_weekdays": empty_days,
        "expected_slots_count": n_expected,
        "expected_slots_missing_usually": rare_full,
        "n_days_with_intra_gaps": int(pd.DataFrame(gap_rows)["date"].nunique()) if gap_rows else 0,
        "n_intra_gaps_total": len(gap_rows),
        "short_days": short_rows[:40],
        "incomplete_last_day": incomplete_day,
        "first_day": dfw["date"].min(),
        "last_day": dfw["date"].max(),
        "expected_slot_list_sample": slot_full_str[:6] + ["..."] + slot_full_str[-4:],
    }
    return dfw, report


def aggregate_htf(df5: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Агрегация 5m -> 15m/30m внутри торговых дней.

    Привязка к 10:00; свеча создаётся только если присутствуют ВСЕ ожидаемые
    исходные 5m слоты (неполный набор не агрегируется). Разные дни не смешиваются.
    """
    lo = 10 * 60
    out = []
    df5 = df5.sort_values(["date", "slot_min"])
    for day, grp in df5.groupby("date", sort=True):
        slots = grp["slot_min"].to_numpy()
        o = grp["open"].to_numpy(float); h = grp["high"].to_numpy(float)
        l = grp["low"].to_numpy(float); c = grp["close"].to_numpy(float)
        v = grp["volume"].to_numpy(float)
        by_slot = {int(s): i for i, s in enumerate(slots)}
        step = minutes // 5
        for k in range(0, 780, minutes):
            need = list(range(k, min(k + minutes, 776), 5))
            idxs = [by_slot[s] for s in need if s in by_slot]
            if len(idxs) != len(need):
                continue  # неполный набор: не создаём свечу
            i0, i1 = idxs[0], idxs[-1]
            out.append({
                "date": day,
                "open_time_min": k,
                "dt": grp["dt"].iloc[i0],
                "close_time_min": k + minutes,
                "open": o[i0], "high": float(np.max(h[idxs])),
                "low": float(np.min(l[idxs])), "close": c[i1],
                "volume": float(np.sum(v[idxs])),
                "n_bars": len(idxs),
                "green": int(c[i1] > o[i0]),
            })
    res = pd.DataFrame(out).reset_index(drop=True)
    res["dt_close"] = res["dt"] + pd.Timedelta(minutes=minutes)
    return res


def add_splits(days: list[str], cfg: dict) -> pd.DataFrame:
    n = len(days)
    a = int(round(n * cfg["splits"]["is"]))
    b = int(round(n * (cfg["splits"]["is"] + cfg["splits"]["val"])))
    boundaries = {a - 1, a, b - 1, b}
    rows = []
    for i, day in enumerate(days):
        sp = "IS" if i < a else ("VAL" if i < b else "OOS")
        emb = i in boundaries  # embargo: по 1 торговому дню на каждой внутренней границе
        rows.append({"date": day, "split": sp, "embargo": emb})
    return pd.DataFrame(rows)


def save_parquet(df: pd.DataFrame, name: str) -> Path:
    p = DATA_DIR / name
    df.to_parquet(p, index=False)
    return p


def load_parquet(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / name)


def save_json(obj, name: str) -> Path:
    p = DATA_DIR / name
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=str)
    return p


def load_json(name: str) -> dict:
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def prepare_step(cfg: dict) -> dict:
    """Шаг 1: источник -> сессионная панель 5m + 15m/30m + сплиты."""
    verify = verify_source(cfg)
    raw = load_raw(cfg)
    df5, sess = session_filter(raw, cfg)

    # полные дни (не короткие) — основная выборка; короткие хранятся с флагом
    main_mask = ~df5["is_short_day"]
    panel = df5.loc[main_mask].copy().reset_index(drop=True)

    h15 = aggregate_htf(panel, 15)
    h30 = aggregate_htf(panel, 30)

    days = sorted(panel["date"].unique())
    splits = add_splits(days, cfg)
    panel = panel.merge(splits, on="date", how="left")

    save_parquet(panel, "panel_5m.parquet")
    save_parquet(h15, "panel_15m.parquet")
    save_parquet(h30, "panel_30m.parquet")
    save_parquet(splits, "splits.parquet")
    sess["sha256_verified"] = verify["sha256"]
    sess["n_bars_15m"] = int(len(h15))
    sess["n_bars_30m"] = int(len(h30))
    sess["n_days_main"] = len(days)
    save_json(sess, "session_report.json")
    print(f"[prepare] строк после фильтра: {len(df5)}, полных дней: {len(days)}, "
          f"15m: {len(h15)}, 30m: {len(h30)}")
    return sess
