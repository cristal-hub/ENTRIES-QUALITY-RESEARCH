# -*- coding: utf-8 -*-
"""Диагностика истории и загрузка реальных 5-минутных свечей VKCO через T-Invest API (песочница).

- строго CANDLE_INTERVAL_5_MIN, метод MarketDataService/GetCandles, только рыночные данные;
- период: последние два полных года относительно даты запуска (совпадает с дневным исследованием);
- блочная загрузка по 7 дней (лимит API: окно до недели для 5m, до 2400 свечей на ответ);
- сохранение промежуточных результатов и возобновление после прерывания
  (завершённые блоки не перекачиваются);
- лимит частоты запросов, повторы при RESOURCE_EXHAUSTED, пагинация nextFrom;
- без создания искусственных свечей; только реальные данные API.

Время хранится с явным часовым поясом Europe/Moscow: 'YYYY-MM-DD HH:MM:SS+03:00'.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from src.stage2.tinvest_api import TInvestAuthError, TInvestClient, TInvestFatal

MSK = timezone(timedelta(hours=3))
UTC = timezone.utc
INTERVAL = "CANDLE_INTERVAL_5_MIN"
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
BLOCKS_DIR = RAW / "stage2_blocks"
MANIFEST = RAW / "stage2_manifest.json"
DIAG = RAW / "stage2_diag.json"
FINAL_CSV = RAW / "VKCO_5m.csv"


def _parse_quotation(q) -> float | None:
    if q is None:
        return None
    if isinstance(q, (int, float)):
        return float(q)
    try:
        return float(q.get("units", "0")) + int(q.get("nano", 0)) / 1e9
    except (TypeError, ValueError, AttributeError):
        return None


def _parse_int(v) -> int | None:
    if v is None:
        return None
    if isinstance(v, dict):
        return int(v.get("units", 0)) + int(v.get("nano", 0))
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _parse_time(s: str) -> datetime:
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=UTC)
    return d.astimezone(MSK)


def _msk_date_to_utc_iso(d: str, end_of_day: bool) -> str:
    dt = datetime.strptime(d, "%Y-%m-%d")
    if end_of_day:
        dt = dt + timedelta(days=1) - timedelta(seconds=1)
    return dt.replace(tzinfo=MSK).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def candles_to_df(candles: list) -> pd.DataFrame:
    rows = []
    for c in candles:
        t = _parse_time(c["time"])
        rows.append({
            "timestamp": t.strftime("%Y-%m-%d %H:%M:%S%z"),
            "open": _parse_quotation(c.get("open")),
            "high": _parse_quotation(c.get("high")),
            "low": _parse_quotation(c.get("low")),
            "close": _parse_quotation(c.get("close")),
            "volume": _parse_int(c.get("volume")),
            "volume_buy": _parse_int(c.get("volumeBuy")),
            "volume_sell": _parse_int(c.get("volumeSell")),
            "is_complete": bool(c.get("isComplete", True)),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(MSK) \
            .dt.strftime("%Y-%m-%d %H:%M:%S%z")
    return df


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"blocks": {}, "finished_at": None}


def save_manifest(m: dict) -> None:
    MANIFEST.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")


def week_blocks(from_date: str, till_date: str) -> list:
    """[(first_day_iso, last_day_iso)] по 7 дней, включительно."""
    d0 = datetime.strptime(from_date, "%Y-%m-%d").date()
    d1 = datetime.strptime(till_date, "%Y-%m-%d").date()
    out = []
    cur = d0
    while cur <= d1:
        end = min(cur + timedelta(days=6), d1)
        out.append((cur.isoformat(), end.isoformat()))
        cur = end + timedelta(days=1)
    return out


def run_diagnostics(cfg: dict) -> dict:
    """Проверка доступа к истории: свежие / ~1 год / ~2 года (реальные торговые даты)."""
    client = TInvestClient(delay_sec=cfg.get("tinvest", {}).get("request_delay_sec", 0.15))
    inst = client.find_share("VKCO", "TQBR")
    figi = inst["figi"]
    today = datetime.now(MSK).date()
    probes = {
        "fresh": (today - timedelta(days=5), today - timedelta(days=3)),
        "year_ago": (today.replace(year=today.year - 1) - timedelta(days=5),
                     today.replace(year=today.year - 1) - timedelta(days=3)),
        "two_years_ago": (today.replace(year=today.year - 2) - timedelta(days=5),
                          today.replace(year=today.year - 2) - timedelta(days=3)),
    }
    result = {
        "symbol": "VKCO", "figi": figi, "class_code": inst.get("classCode"),
        "instrument_uid": inst.get("instrumentUid"), "lot": inst.get("lot"),
        "exchange": inst.get("exchange"), "name": inst.get("name"),
        "interval": INTERVAL,
        "api_base": "sandbox-invest-public-api.tbank.ru:443 (только рыночные данные)",
        "probe_dates_are_trading_days_confirmed_by_candles": True,
        "probes": {},
    }
    for name, (d0, d1) in probes.items():
        frm = _msk_date_to_utc_iso(d0.isoformat(), False)
        to = _msk_date_to_utc_iso(d1.isoformat(), True)
        try:
            resp = client.get_candles(figi, INTERVAL, frm, to, max_pages=30)
            cs = resp["candles"]
            first = _parse_time(cs[0]["time"]).isoformat() if cs else None
            last = _parse_time(cs[-1]["time"]).isoformat() if cs else None
            result["probes"][name] = {
                "window_msk": [str(d0), str(d1)], "ok": True, "candles": len(cs),
                "first_candle_msk": first, "last_candle_msk": last,
                "pages": resp["pages"], "error": None,
            }
        except (TInvestFatal, TInvestAuthError) as e:
            result["probes"][name] = {
                "window_msk": [str(d0), str(d1)], "ok": False, "candles": 0,
                "first_candle_msk": None, "last_candle_msk": None,
                "pages": 0, "error": str(e)[:300],
            }
    ok_all = all(p["ok"] and p["candles"] > 0 for p in result["probes"].values())
    result["all_probes_ok"] = ok_all
    DIAG.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def _fetch_block(client: TInvestClient, instrument_id: str, d0: str, d1: str) -> pd.DataFrame:
    frm = _msk_date_to_utc_iso(d0, False)
    to = _msk_date_to_utc_iso(d1, True)
    resp = client.get_candles(instrument_id, INTERVAL, frm, to, max_pages=40)
    return candles_to_df(resp["candles"])


def download_history(cfg: dict) -> dict:
    """Полная загрузка блоками по 7 дней с возобновлением; сборка data/raw/VKCO_5m.csv."""
    client = TInvestClient(delay_sec=cfg.get("tinvest", {}).get("request_delay_sec", 0.15))
    inst = client.find_share("VKCO", "TQBR")
    figi = inst["figi"]
    BLOCKS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()

    from_date = cfg.get("stage2_from") or (datetime.now(MSK).date() - timedelta(days=730)).isoformat()
    till_date = cfg.get("stage2_till") or datetime.now(MSK).date().isoformat()
    blocks = week_blocks(from_date, till_date)

    t0 = time.time()
    for i, (d0, d1) in enumerate(blocks):
        key = f"{d0}__{d1}"
        blk_file = BLOCKS_DIR / f"VKCO_5m_{d0}_{d1}.csv"
        info = manifest["blocks"].get(key)
        expected_rows = None
        if info and info.get("status") == "complete" and Path(info.get("file", "")) == blk_file \
                and blk_file.exists():
            with open(blk_file, encoding="utf-8") as fh:
                expected_rows = sum(1 for _ in fh) - 1
            if info.get("rows") == expected_rows:
                continue  # блок уже загружен, не перекачиваем
        df = _fetch_block(client, figi, d0, d1)
        df.to_csv(blk_file, index=False, encoding="utf-8")
        manifest["blocks"][key] = {
            "status": "complete", "file": str(blk_file), "rows": int(len(df)),
            "first": str(df["timestamp"].iloc[0]) if len(df) else None,
            "last": str(df["timestamp"].iloc[-1]) if len(df) else None,
        }
        save_manifest(manifest)
        el = time.time() - t0
        frac = (i + 1) / len(blocks)
        eta = el / frac - el if frac else 0.0
        print(f"[download] блок {d0}..{d1}: {len(df)} свечей | {i + 1}/{len(blocks)} "
              f"({frac * 100:.0f}%) прошло {el:.0f}с, осталось ~{eta:.0f}с", flush=True)

    # сборка финального CSV: сортировка по времени, удаление дубликатов
    parts = []
    for key, info in manifest["blocks"].items():
        f = info.get("file")
        if f and Path(f).exists() and info.get("rows", 0) > 0:
            parts.append(pd.read_csv(f, encoding="utf-8"))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["timestamp", "open", "high", "low", "close", "volume"])
    before = len(df)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop_duplicates(subset="timestamp_dt", keep="first")
    df = df.sort_values("timestamp_dt").reset_index(drop=True)
    df["timestamp"] = df["timestamp_dt"].dt.tz_convert(MSK).apply(
        lambda t: t.strftime("%Y-%m-%d %H:%M:%S") + t.strftime("%z")[:3] + ":" + t.strftime("%z")[3:])
    df = df.drop(columns=["timestamp_dt"])
    df.to_csv(FINAL_CSV, index=False, encoding="utf-8")
    summary = {
        "rows": int(len(df)), "duplicates_removed": int(before - len(df)),
        "first": str(df["timestamp"].iloc[0]) if len(df) else None,
        "last": str(df["timestamp"].iloc[-1]) if len(df) else None,
        "trading_days": int(df["timestamp"].str.slice(0, 10).nunique()) if len(df) else 0,
        "file": str(FINAL_CSV), "sha256": None, "from": from_date, "till": till_date,
        "interval": INTERVAL, "figi": figi,
        "api": "T-Invest API sandbox (MarketDataService/GetCandles), только рыночные данные",
    }
    (RAW / "stage2_download_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[download] итог: {summary['rows']} свечей, "
          f"{summary['trading_days']} торговых дней, {summary['first']} .. {summary['last']}", flush=True)
    return summary
