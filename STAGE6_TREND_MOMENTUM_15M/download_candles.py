# -*- coding: utf-8 -*-
"""Скачивание реальных свечей VKCO через официальный API Т-Инвестиций (Stage 6).

- Два независимых набора: 15 минут и 5 минут.
- Только рыночные методы API (GetCandles + справочник инструментов). Токен
  читается исключительно из переменной окружения T_INVEST_TOKEN и не
  сохраняется в коде, конфигах, отчётах и логах.
- Чанки по календарным окнам + пагинация nextFrom внутри окна (страница
  API <= 1000 свечей; попадание в лимит страницы НЕ считается концом истории).
- Докачка после прерывания: прогресс в data/raw/download_state.json.
- Дедупликация, сортировка, только завершённые свечи, время в MSK (+03:00).

Запуск (Windows PowerShell):  py -3.11 download_candles.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.tinvest_client import TInvestClient, TInvestAuthError, TInvestFatal  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw"
STATE_FILE = DATA / "download_state.json"
for _d in (DATA, ROOT / "reports", ROOT / "results", ROOT / "logs"):
    _d.mkdir(parents=True, exist_ok=True)

MSK = timezone(timedelta(hours=3))
UTC = timezone.utc
INTERVALS = {"15m": ("CANDLE_INTERVAL_15_MIN", 15),
             "5m": ("CANDLE_INTERVAL_5_MIN", 5)}
# Эмпирика API (проверено 2026-12-23 на production):
#  - ответ ограничен ~1000 свечами; при превышении возвращаются ПОСЛЕДНИЕ
#    свечи окна, поле nextFrom не выставляется -> пагинация невозможна;
#  - действует лимит периода запроса ("maximum request period ... exceeded").
#  Поэтому окно одного запроса должно гарантированно вмещаться в 1000 свечей:
#  15m -> 7 дней (<= ~620 свечей), 5m -> 2 дня (<= ~530 свечей).
CHUNKS = {"15m": timedelta(days=7), "5m": timedelta(days=2)}


def chunk_bounds(kind, start: datetime, end: datetime):
    """Список (from, to) окон фиксированной длины (kind = timedelta)."""
    bounds = []
    cur = start
    step: timedelta = kind
    while cur < end:
        nxt = min(cur + step, end)
        bounds.append((cur, nxt))
        cur = nxt
    return bounds


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_state(state: dict):
    STATE_FILE.write_text(json.dumps(state, indent=1), encoding="utf-8")


def candle_to_row(c: dict, tf_min: int):
    def price(p):
        return round(int(p["units"]) + int(p["nano"]) / 1e9, 6)
    t = datetime.fromisoformat(c["time"].replace("Z", "+00:00")).astimezone(MSK)
    return {"time": t.isoformat(timespec="seconds"),
            "open": price(c["open"]), "high": price(c["high"]),
            "low": price(c["low"]), "close": price(c["close"]),
            "volume": int(c["volume"]),
            "is_complete": 1}


def download_tf(client: TInvestClient, instrument_id: str, tf: str,
                start_utc: datetime, end_utc: datetime, state: dict,
                out_csv: Path) -> dict:
    interval, tf_min = INTERVALS[tf]
    key_tf = f"{tf}_done"
    done = set(state.get(key_tf, []))
    all_rows: list[dict] = []
    stats = {"pages": 0, "chunks": 0, "limit_hits": 0, "raw": 0}
    # если CSV уже есть (докачка): последнее окно перезапрашивается всегда,
    # чтобы получить свечи, появившиеся после предыдущего запуска
    last_candle_utc = None
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        all_rows = prev.to_dict("records")
        last_candle_utc = pd.to_datetime(prev["time"], format="ISO8601", utc=True).max()
        print(f"  [{tf}] существующий файл: {len(all_rows)} строк, "
              f"последняя свеча {last_candle_utc}, докачка", flush=True)

    bounds = chunk_bounds(CHUNKS[tf], start_utc, end_utc)
    for i, (frm, to) in enumerate(bounds):
        ckey = f"{tf}:{frm.strftime('%Y%m%dT%H%M')}"
        skip = (ckey in done) and (last_candle_utc is not None and
                                   to <= last_candle_utc)
        if skip:
            continue
        rows_before = len(all_rows)
        got_pages = 0
        # окно может потребовать несколько страниц (nextFrom)
        local_from = frm
        while True:
            resp = client.get_candles(instrument_id, interval,
                                      local_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                      to.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                      max_pages=30)
            got_pages += 1
            stats["pages"] += 1
            candles = resp.get("candles") or []
            if len(candles) >= 1000:
                raise TInvestFatal(
                    f"[{tf}] ответ API достиг лимита 1000 свечей ({local_from:%Y-%m-%d}..{to:%Y-%m-%d}); "
                    "окно запроса слишком велико — уменьшите размер чанка, чтобы исключить "
                    "молчаливую обрезку данных.")
            stats["raw"] += len(candles)
            for c in candles:
                all_rows.append(candle_to_row(c, tf_min))
            nxt = resp.get("nextFrom")
            if not nxt:
                break
            local_from = datetime.fromisoformat(nxt.replace("Z", "+00:00")).astimezone(UTC)
        stats["chunks"] += 1
        done.add(ckey)
        state[key_tf] = sorted(done)
        state[f"{tf}_req_total"] = state.get(f"{tf}_req_total", 0) + got_pages
        state[f"{tf}_chunk_total"] = state.get(f"{tf}_chunk_total", 0) + 1
        save_state(state)
        if len(all_rows) > rows_before:
            print(f"  [{tf}] чанк {i + 1}/{len(bounds)} {frm:%Y-%m-%d}..{to:%Y-%m-%d}: "
                  f"+{len(all_rows) - rows_before} свечей, страниц {got_pages}", flush=True)

    # финализация: только завершённые свечи, дедупликация, сортировка
    df = pd.DataFrame(all_rows)
    if df.empty:
        raise TInvestFatal(f"[{tf}] API не вернул ни одной свечи.")
    df["dt"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(MSK)
    n_before_dedupe = len(df)
    cutoff = datetime.now(UTC).astimezone(MSK)
    incomplete = (df["dt"] + pd.Timedelta(minutes=tf_min) > pd.Timestamp(cutoff)).sum()
    df = df[df["dt"] + pd.Timedelta(minutes=tf_min) <= pd.Timestamp(cutoff)].copy()
    df["is_complete"] = 1
    df = df.drop_duplicates(subset="time", keep="last").sort_values("dt").reset_index(drop=True)
    df["time"] = df["dt"].map(lambda t: t.isoformat(timespec="seconds"))
    out = df[["time", "open", "high", "low", "close", "volume", "is_complete"]]
    out.to_csv(out_csv, index=False)
    duplicates_removed = n_before_dedupe - len(out)

    meta = {
        "timeframe": tf, "interval_api": interval,
        "rows_final": int(len(out)), "raw_candles": int(stats["raw"]),
        "pages": int(stats["pages"]), "chunks": int(stats["chunks"]),
        "total_requests_cumulative": int(state.get(f"{tf}_req_total", 0)),
        "total_chunks_cumulative": int(state.get(f"{tf}_chunk_total", 0)),
        "incomplete_dropped": int(incomplete),
        "duplicates_removed": int(duplicates_removed),
        "first_candle_msk": str(out["time"].iloc[0]),
        "last_candle_msk": str(out["time"].iloc[-1]),
        "n_trading_days": int(out["time"].str[:10].nunique()),
        "timezone_storage": "Europe/Moscow (ISO 8601, +03:00)",
        "columns": ["time", "open", "high", "low", "close", "volume", "is_complete"],
        "fetched_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "file": str(out_csv.relative_to(ROOT)),
    }
    meta_path = out_csv.parent / f"meta_stage6_{tf}.json"
    meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  [{tf}] итог: {meta['rows_final']} свечей, "
          f"{meta['first_candle_msk']} .. {meta['last_candle_msk']}, "
          f"дней {meta['n_trading_days']}, неполных отброшено {incomplete}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser(description="Stage 6: загрузка свечей VKCO (только рыночные данные)")
    ap.add_argument("--start", default="2024-12-20", help="дата начала (YYYY-MM-DD, MSK)")
    ap.add_argument("--end", default=None, help="дата конца (по умолчанию — сейчас)")
    ap.add_argument("--timeframes", default="15m,5m", help="список TF через запятую")
    args = ap.parse_args()

    start_utc = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=MSK).astimezone(UTC)
    end_utc = datetime.now(UTC) if args.end is None else \
        datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=MSK).astimezone(UTC)
    print(f"Период запроса (UTC): {start_utc.isoformat()} .. {end_utc.isoformat()}", flush=True)

    client = TInvestClient()
    inst = client.find_share("VKCO")
    instrument_id = inst.get("uid") or inst["figi"]
    meta_inst = {k: inst.get(k) for k in
                 ("figi", "uid", "ticker", "classCode", "lot", "currency", "name",
                  "exchange", "tradingStatus") if inst.get(k) is not None}
    meta_inst["minPriceIncrement"] = (int(inst["minPriceIncrement"]["units"]) +
                                      int(inst["minPriceIncrement"]["nano"]) / 1e9)
    meta_inst["first1MinCandleDate"] = str(inst.get("first1MinCandleDate", ""))
    (DATA / "instrument_meta.json").write_text(
        json.dumps(meta_inst, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Инструмент: {meta_inst['ticker']} ({meta_inst['name']}), "
          f"лот {meta_inst['lot']}, шаг цены {meta_inst['minPriceIncrement']}, "
          f"{meta_inst['currency'].upper()}, режим {meta_inst['exchange']}", flush=True)

    state = load_state()
    results = {}
    for tf in [t.strip() for t in args.timeframes.split(",") if t.strip()]:
        if tf not in INTERVALS:
            raise TInvestFatal(f"Неизвестный таймфрейм {tf}")
        print(f"== Загрузка {tf} ==", flush=True)
        results[tf] = download_tf(client, instrument_id, tf, start_utc, end_utc,
                                  state, DATA / f"VKCO_{tf}.csv")
    (DATA / "download_summary.json").write_text(
        json.dumps({"instrument": meta_inst, "timeframes": results},
                   indent=1, ensure_ascii=False), encoding="utf-8")
    print("DOWNLOAD_OK", flush=True)


if __name__ == "__main__":
    try:
        main()
    except TInvestAuthError as e:
        print(f"ОШИБКА АВТОРИЗАЦИИ: {e}", file=sys.stderr)
        sys.exit(2)
    except TInvestFatal as e:
        print(f"ОШИБКА API: {e}", file=sys.stderr)
        sys.exit(3)
