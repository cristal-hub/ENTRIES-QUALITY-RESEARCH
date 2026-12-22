# -*- coding: utf-8 -*-
"""Загрузка реальных 5-минутных свечей VKCO из песочницы T-Invest API
(ТЗ Stage 2, разделы 2 и 4).

Только рыночные данные (MarketDataService/GetCandles) и справочник инструментов.
Загрузка последовательными блоками с учётом ограничений API:
- ограничение частоты запросов (пауза между запросами);
- повторные попытки при временных ошибках и RESOURCE_EXHAUSTED (429);
- сохранение промежуточного результата (дописывание в CSV + state-файл);
- продолжение после прерывания (resume по state);
- не загружает повторно уже полученные блоки;
- контроль лимита свечей в ответе (если ответ упёрся в limit -> сдвиг от последней свечи).

Искусственные свечи не создаются. Время хранится с часовым поясом Europe/Moscow
(ISO 8601 со смещением +03:00).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tinvest_client import TInvestClient, quotation_to_float  # noqa: E402

PROJ = Path(__file__).resolve().parent.parent
RAW = PROJ / "data" / "raw"
PROCESSED = PROJ / "data" / "processed"
RAW.mkdir(parents=True, exist_ok=True)
PROCESSED.mkdir(parents=True, exist_ok=True)

CSV_PATH = RAW / "VKCO_5m.csv"
STATE_PATH = PROCESSED / "download_state.json"
META_PATH = RAW / "meta_5m.json"

INTERVAL = "CANDLE_INTERVAL_5_MIN"
MSK = ZoneInfo("Europe/Moscow")
UTC = timezone.utc

FIGI = "TCS00A106YF0"          # VKCO из диагностического теста (sandbox)
TICKER = "VKCO"
WINDOW_DAYS = 5                 # размер блока в сутках (UTC)
LIMIT_PER_REQ = 1000            # ограничение свечей в ответе
EMPTY_ADVANCE_DAYS = 3          # сдвиг вперёд, если в окне нет данных

# период: последние два полных года относительно даты запуска (2026-12-22)
FROM_UTC = datetime(2024, 12, 22, 0, 0, 0, tzinfo=UTC)
TO_UTC = datetime(2026, 12, 22, 21, 0, 0, tzinfo=UTC)


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_api_time(s: str) -> datetime:
    s = s.replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def candle_row(c: dict) -> list:
    ts = parse_api_time(c["time"]).astimezone(MSK).isoformat(timespec="seconds")
    return [
        ts,
        quotation_to_float(c.get("open")),
        quotation_to_float(c.get("high")),
        quotation_to_float(c.get("low")),
        quotation_to_float(c.get("close")),
        int(c.get("volume", 0)),
    ]


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"chunks": [], "next_from": iso_utc(FROM_UTC), "done": False,
            "n_rows_written": 0, "limit_hits": 0}


def save_state(st: dict) -> None:
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(STATE_PATH)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    resume = "--resume" in sys.argv or True  # всегда умеем продолжать
    st = load_state()
    if CSV_PATH.exists() and not st["chunks"] and not ("--force" in sys.argv):
        # CSV есть, но state нет: не перезаписываем молча, требуем --force
        print("[download] VKCO_5m.csv уже существует без state-файла. Перезапуск с --force.")
        if "--force" not in sys.argv:
            return 0
    if "--force" in sys.argv and not resume:
        pass
    if "--force" in sys.argv:
        st = {"chunks": [], "next_from": iso_utc(FROM_UTC), "done": False,
              "n_rows_written": 0, "limit_hits": 0}
        if CSV_PATH.exists():
            CSV_PATH.unlink()

    client = TInvestClient(delay=0.7, max_retries=8)
    if not CSV_PATH.exists():
        CSV_PATH.write_text("timestamp,open,high,low,close,volume\n", encoding="utf-8")

    next_from = datetime.fromisoformat(st["next_from"].replace("Z", "+00:00"))
    if next_from.tzinfo is None:
        next_from = next_from.replace(tzinfo=UTC)
    est_total = int((TO_UTC - FROM_UTC).total_seconds() / (5 * 60) * 0.5)  # грубая оценка
    t_start = time.time()
    n_done = st["n_rows_written"]

    print(f"[download] период: {iso_utc(FROM_UTC)} .. {iso_utc(TO_UTC)} UTC | блок {WINDOW_DAYS} дн. | "
          f"resume с {st['next_from']}", flush=True)

    with open(CSV_PATH, "a", encoding="utf-8") as fh:
        while next_from < TO_UTC:
            win_to = min(next_from + timedelta(days=WINDOW_DAYS), TO_UTC)
            try:
                candles = client.get_candles(FIGI, INTERVAL, iso_utc(next_from), iso_utc(win_to),
                                             limit=LIMIT_PER_REQ)
            except Exception as e:
                print(f"[download] ОШИБКА блока: {str(e)[:200]}", flush=True)
                print("[download] прогресс сохранён; повторный запуск продолжит с той же точки", flush=True)
                save_state(st)
                return 3
            n = len(candles)
            if n > 0:
                rows = [candle_row(c) for c in candles]
                fh.writelines(",".join(_fmt(x) for x in r) + "\n" for r in rows)
                fh.flush()
                st["n_rows_written"] = n_done + len(rows)
                n_done += len(rows)
                last_dt = parse_api_time(candles[-1]["time"])
                nxt = last_dt + timedelta(minutes=5)
                if n >= LIMIT_PER_REQ:
                    st["limit_hits"] = st.get("limit_hits", 0) + 1
                st["chunks"].append({"from": iso_utc(next_from), "to": iso_utc(win_to),
                                     "n": n, "last": iso_utc(last_dt)})
                next_from = max(nxt, next_from + timedelta(minutes=5))
                if next_from >= win_to and n < LIMIT_PER_REQ:
                    next_from = win_to
            else:
                st["chunks"].append({"from": iso_utc(next_from), "to": iso_utc(win_to), "n": 0})
                next_from = win_to
            st["next_from"] = iso_utc(next_from)
            save_state(st)
            elapsed = time.time() - t_start
            frac = (next_from - FROM_UTC).total_seconds() / (TO_UTC - FROM_UTC).total_seconds()
            eta = elapsed / frac - elapsed if frac > 0 else 0
            print(f"[download] {iso_utc(next_from)} | строк: {n_done} | ETA {eta/60:.1f} мин", flush=True)
        st["done"] = True
        save_state(st)

    print(f"[download] готово: {n_done} строк (с возможными дублями на стыках), "
          f"блоков: {len(st['chunks'])}, ответов с лимитом 1000: {st.get('limit_hits', 0)}", flush=True)
    return 0


def _fmt(x) -> str:
    if isinstance(x, float):
        return f"{x:.10g}"
    return str(x)


if __name__ == "__main__":
    sys.exit(main())
