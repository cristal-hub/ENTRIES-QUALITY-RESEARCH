# -*- coding: utf-8 -*-
"""Stage 3.1 + Stage 4, шаг 0: проверка исходных данных (ТЗ Stage 3.1 раздел 3).

- SHA256 источника сверяется с метаданными Stage 2 (data/raw/stage2_manifest.json);
- полнота свечей, дубликаты, пропуски, временные зоны;
- реальные границы торговых сессий;
- количество доступных свечей и торговых дней;
- периоды с недостаточным покрытием;
- отсутствие восстановления отсутствующих свечей (только фильтрация).
Результат: data/stage3_1/source_check.json (и то же содержимое в data/stage4/source_check.json).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SRC = ROOT / "data/stage3/source_VKCO_5m.csv"
META = ROOT / "data/raw/meta_5m.json"  # метаданные Stage 2 (csv_sha256)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> dict:
    out: dict = {"file": str(SRC)}
    sha = sha256_of(SRC)
    out["sha256"] = sha

    meta = json.load(open(META, encoding="utf-8"))
    expected = None
    for k in ("csv_sha256", "sha256", "sha256_5m", "file_sha256"):
        if isinstance(meta, dict) and k in meta:
            expected = meta[k]
            break
    if expected is None:
        def _find(d):
            if isinstance(d, dict):
                for k, v in d.items():
                    if k == "sha256" and isinstance(v, str):
                        return v
                    r = _find(v)
                    if r:
                        return r
            return None
        expected = _find(meta)
    out["sha256_expected_stage2"] = expected
    out["sha256_match"] = bool(expected == sha)

    df = pd.read_csv(SRC)
    out["n_rows_raw"] = int(len(df))
    out["columns"] = list(df.columns)

    # дубликаты по timestamp
    ts = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    out["n_duplicate_timestamps"] = int(ts.duplicated().sum())
    # tz
    out["tz_of_timestamps"] = str(ts.dt.tz)
    d = ts.dt.tz_convert("Europe/Moscow")
    out["range_msk"] = [str(d.min()), str(d.max())]

    # OHLCV согласованность
    bad = ((df["high"] < df["low"]) | (df["close"] > df["high"]) | (df["close"] < df["low"])
           | (df["open"] > df["high"]) | (df["open"] < df["low"]))
    out["n_inconsistent_ohlc"] = int(bad.sum())
    out["n_zero_or_neg_price"] = int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())
    out["n_nan"] = int(df[["open", "high", "low", "close", "volume"]].isna().any(axis=1).sum())
    out["n_negative_volume"] = int((df["volume"] < 0).sum())

    # окна сессии в фактических данных
    mins = d.dt.hour * 60 + d.dt.minute
    wd = d.dt.dayofweek
    inwin = (mins >= 600) & (mins <= 1375) & (wd < 5)
    out["n_weekend_rows"] = int((wd >= 5).sum())
    out["n_out_of_window_rows"] = int((~inwin).sum())
    dfw = df.loc[inwin].copy()
    dfw["date"] = d.loc[inwin].dt.strftime("%Y-%m-%d")
    dfw["slot"] = mins.loc[inwin] - 600
    day_counts = dfw.groupby("date").size()
    out["n_trading_days_with_bars"] = int(len(day_counts))
    out["n_bars_after_window_filter"] = int(len(dfw))
    # будни без свечей (праздники источника)
    all_bd = pd.date_range(d.min().normalize(), d.max().normalize(), freq="B")
    empty = sorted(set(x.strftime("%Y-%m-%d") for x in all_bd) - set(day_counts.index))
    out["n_empty_weekdays"] = len(empty)
    out["empty_weekdays"] = empty
    # полнота дней: ожидаемые слоты по правилу >= 60% дней
    slot_days = dfw.groupby("slot")["date"].nunique()
    n_days = len(day_counts)
    expected_slots = sorted(int(s) for s, c in slot_days.items() if c >= 0.6 * n_days)
    out["n_expected_slots"] = len(expected_slots)
    # дни с малым числом свечей (недостаточное покрытие)
    low_cov = []
    for day, cnt in day_counts.items():
        if cnt < 0.5 * len(expected_slots):
            low_cov.append({"date": day, "bars": int(cnt)})
    out["n_low_coverage_days_lt_half"] = len(low_cov)
    out["low_coverage_days"] = low_cov[:50]
    # распределение числа свечей в день
    out["bars_per_day_min"] = int(day_counts.min())
    out["bars_per_day_p05"] = float(day_counts.quantile(0.05))
    out["bars_per_day_median"] = float(day_counts.median())
    out["bars_per_day_max"] = int(day_counts.max())
    # внутри-дневные пропуски ожидаемых слотов
    miss_rows = 0
    days_with_gaps = 0
    for day, grp in dfw.groupby("date"):
        present = set(grp["slot"].astype(int))
        miss = len(set(expected_slots) - present)
        miss_rows += miss
        days_with_gaps += int(miss > 0)
    out["n_intra_session_gaps_total"] = int(miss_rows)
    out["n_days_with_intra_gaps"] = int(days_with_gaps)
    out["no_synthetic_fill"] = True

    for name in ("data/stage3_1", "data/stage4"):
        p = ROOT / name
        p.mkdir(parents=True, exist_ok=True)
        with open(p / "source_check.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    main()
