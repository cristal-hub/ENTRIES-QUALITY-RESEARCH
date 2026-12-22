# -*- coding: utf-8 -*-
"""Качество данных (ТЗ п.3): полный чек-лист проверок 5m свечей VKCO."""
import numpy as np
import pandas as pd

from .common import day_main_median_volume, build_calendar, build_segments, session_labels


def run_quality_checks(df, cfg, prev_samples=None):
    """prev_samples: dict путей к выборкам прошлых этапов для сравнения."""
    q = {}
    df = df.sort_values("ts").reset_index(drop=True)
    q["rows_total"] = int(len(df))
    q["period_first_ts"] = str(df["ts"].min())
    q["period_last_ts"] = str(df["ts"].max())
    q["tz"] = str(df["ts"].dt.tz)
    q["calendar_days_in_file"] = int(df["date"].nunique())
    q["duplicates_ts_removed"] = None  # посчитаем до дедупликации отдельным проходом
    raw = pd.read_csv if False else None

    # дубликаты по полному набору колонок
    dup_full = df.duplicated(subset=["ts", "o", "h", "l", "c", "v"]).sum()
    q["duplicates_rows_full"] = int(dup_full)

    # OHLC корректность
    bad = df[(df["h"] < df["l"]) |
             (df["h"] < df[["o", "c"]].max(axis=1) - 1e-9) |
             (df["l"] > df[["o", "c"]].min(axis=1) + 1e-9)]
    q["bad_ohlc_rows"] = int(len(bad))
    q["nonpositive_price_rows"] = int((df[["o", "h", "l", "c"]] <= 0).any(axis=1).sum())
    q["zero_neg_volume_rows"] = int((df["v"] <= 0).sum())

    # полные/неполные 5m свечи
    if "complete" in df.columns:
        q["candles_marked_incomplete_5m"] = int((~df["complete"]).sum())

    # календарь
    real_dates, diag = build_calendar(
        df,
        min_main_median_volume=cfg["data"]["min_main_median_volume"],
        exclude_incomplete_last_day=cfg["data"]["exclude_incomplete_last_day"],
    )
    q["calendar_diag"] = diag
    q["n_real_days"] = diag["n_real_days"]
    q["first_real_day"] = diag["first_real_day"]
    q["last_real_day"] = diag["last_real_day"]

    # реальные дни: свечи в основной сессии
    df_real = df[df["date"].isin(set(real_dates))].reset_index(drop=True)
    mm = df_real[(df_real["ts"].dt.time >= pd.Timestamp("10:00").time()) &
                 (df_real["ts"].dt.time <= pd.Timestamp("18:45").time())]
    cnt = mm.groupby("date").size()
    q["main_session_candles_per_real_day"] = {
        "min": int(cnt.min()), "median": float(cnt.median()), "max": int(cnt.max()),
        "days_below_105": int((cnt < 105).sum()),
    }

    # сегменты (сессионные разрывы) на реальных днях
    seg_df, seg = build_segments(df_real)
    seg_df = seg_df.copy()
    seg_df["label"] = session_labels(seg_df)
    q["segments_per_real_day"] = seg_df.groupby("date").size().value_counts().sort_index().to_dict()
    q["segment_start_times"] = {str(k): int(v) for k, v in
                                seg_df["t0"].dt.time.value_counts().head(10).items()}
    q["segment_end_times"] = {str(k): int(v) for k, v in
                              seg_df["t1"].dt.time.value_counts().head(10).items()}

    # внутридневные пропуски 5m внутри сегментов реальных дней
    gaps = (df_real["ts"].diff().dt.total_seconds() / 60.0).values
    dates = df_real["date"].values
    same_day = dates[1:] == dates[:-1]
    intragap = (gaps[1:] > 5.0) & same_day
    q["intraday_gaps_gt5min_real_days"] = int(intragap.sum())
    # пропуски внутри основной сессии реальных дней (5-минутная сетка)
    t = mm["ts"].dt.time
    mm2 = mm.assign(_m=t)
    missing_main_total = 0
    days_missing = 0
    for d, g in mm2.groupby("date"):
        times = set(g["ts"].dt.time)
        t0 = min(times); t1 = max(times)
        grid = pd.date_range(pd.Timestamp(d) + pd.Timedelta(hours=t0.hour, minutes=t0.minute),
                             pd.Timestamp(d) + pd.Timedelta(hours=t1.hour, minutes=t1.minute),
                             freq="5min").time
        miss = len([x for x in grid if x not in times])
        missing_main_total += miss
        days_missing += 1 if miss else 0
    q["missing_5m_in_main_session_real_days"] = int(missing_main_total)
    q["real_days_with_missing_main_candles"] = int(days_missing)

    # объёмные характеристики
    q["volume_buy_sell_split_rows"] = int(
        ((df.get("volume_buy", 0) > 0) | (df.get("volume_sell", 0) > 0)).sum()) if "volume_buy" in df.columns else 0
    if "volume_buy" in df.columns:
        first_split = df[(df["volume_buy"] > 0) | (df["volume_sell"] > 0)]["ts"].min()
        q["buy_sell_split_first_ts"] = str(first_split)
        q["buy_sell_split_note"] = "buy/sell разметка доступна только с этой даты; в признаках Stage 5 не используется"
    q["buy_sell_split_consistency_violations"] = int(
        (df["volume_buy"] + df["volume_sell"] - df["v"]).abs().gt(1).sum()) if "volume_buy" in df.columns else 0

    # синтетика выходных: объёмы
    weekend = [d for d in df["date"].unique() if pd.Timestamp(d).day_name() in ("Saturday", "Sunday")]
    wdf = df[df["date"].isin(set(weekend))]
    m10 = df_real[(df_real["ts"].dt.time >= pd.Timestamp("10:00").time()) &
                  (df_real["ts"].dt.time <= pd.Timestamp("18:45").time())]
    q["weekend_days_in_file"] = len(weekend)
    q["weekend_median_volume"] = float(wdf["v"].median()) if len(wdf) else None
    q["real_days_median_volume_main"] = float(m10["v"].median()) if len(m10) else None

    # сравнение с выборками прошлых этапов
    if prev_samples:
        cmp = {}
        for label, path in prev_samples.items():
            try:
                other = pd.read_csv(path)
                other["ts"] = pd.to_datetime(other["timestamp"])
                if other["ts"].dt.tz is not None:
                    other["ts"] = other["ts"].dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
                odates = set(other["ts"].dt.date.unique())
                cur_dates = set(df["date"].unique())
                merged = df.merge(other, on="ts", suffixes=("_cur", "_old"))
                cur_close = "c_cur" if "c_cur" in merged.columns else "c"
                old_close = "c_old" if "c_old" in merged.columns else "close"
                mism = int((merged[cur_close] != merged[old_close]).sum()) if cur_close in merged.columns and old_close in merged.columns else -1
                cmp[label] = {
                    "rows_old": int(len(other)),
                    "rows_current": int(len(df)),
                    "rows_diff": int(len(df) - len(other)),
                    "dates_only_current": len(cur_dates - odates),
                    "dates_only_old": len(odates - cur_dates),
                    "overlap_rows": int(len(merged)),
                    "close_mismatches_overlap": mism,
                    "note": "различия количественно документируются, выводы Stage 5 строятся на текущем файле",
                }
            except Exception as e:  # noqa
                cmp[label] = {"error": str(e)}
        q["prev_samples_comparison"] = cmp
    return q, real_dates
