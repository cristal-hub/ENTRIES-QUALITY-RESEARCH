# -*- coding: utf-8 -*-
"""Подготовка исследовательской панели из сырых 5-минутных свечей.

- читает data/raw/VKCO_5m.csv (реальные данные T-Invest API, не изменяются);
- по умолчанию исключает выходные сессии (эксперимент Мосбиржи): ликвидность
  ~1% от будней делает модель издержек и сигналы там недостоверными; в raw-данных
  они сохранены, факт исключения фиксируется в manifest.json;
- результат: data/processed/candles.csv (datetime,open,high,low,close,volume),
  datetime = ISO 8601 с зоной +03:00.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
RAW = PROJ / "data" / "raw" / "VKCO_5m.csv"
PROCESSED = PROJ / "data" / "processed"


def main() -> int:
    include_weekends = "--include-weekends" in sys.argv
    df = pd.read_csv(RAW, dtype={"timestamp": str})
    df = df.drop_duplicates(subset="timestamp", keep="first").copy()
    df["ts"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    df = df.sort_values("ts").reset_index(drop=True)
    dow = df["ts"].dt.tz_convert("Europe/Moscow").dt.dayofweek
    n0 = len(df)
    if not include_weekends:
        df = df[dow < 5].reset_index(drop=True)
    out = pd.DataFrame({
        "datetime": df["timestamp"],
        "open": df["open"], "high": df["high"], "low": df["low"],
        "close": df["close"], "volume": df["volume"],
    })
    out.to_csv(PROCESSED / "candles.csv", index=False, encoding="utf-8")
    print(f"[prepare] строк: {n0} -> {len(out)} (weekends_included={include_weekends})")
    print(f"[prepare] первая: {out['datetime'].iloc[0]} | последняя: {out['datetime'].iloc[-1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
