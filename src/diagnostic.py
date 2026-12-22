# -*- coding: utf-8 -*-
"""Диагностический тест доступа к истории 5-минутных свечей VKCO в песочнице T-Invest
(ТЗ Stage 2, раздел 3).

Проверяет:
1) свежие 5-минутные свечи;
2) свечи примерно годичной давности;
3) свечи примерно двухлетней давности.

Реальные торговые дни (будни), интервал CANDLE_INTERVAL_5_MIN, метод GetCandles.
Результат сохраняется в data/raw/tinvest_diagnostics.json (без токена).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tinvest_client import quotation_to_float  # noqa: E402

PROJ = Path(__file__).resolve().parent.parent
RAW = PROJ / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

INTERVAL = "CANDLE_INTERVAL_5_MIN"

# тестовые окна: реальные торговые дни (будни), UTC-время
PROBES = [
    {"probe": "fresh",      "desc": "свежие свечи (последние 2 торговых дня)",
     "from": "2026-12-21T07:00:00Z", "to": "2026-12-22T20:00:00Z"},
    {"probe": "one_year",   "desc": "около годичной давности (неделя 2025-12-15..19)",
     "from": "2025-12-15T07:00:00Z", "to": "2025-12-19T20:50:00Z"},
    {"probe": "two_years",  "desc": "около двухлетней давности (неделя 2024-12-16..20)",
     "from": "2024-12-16T07:00:00Z", "to": "2024-12-20T20:50:00Z"},
]


def find_vkco(client) -> dict:
    print("[diag] поиск инструмента VKCO в справочнике песочницы...", flush=True)
    shares = client.shares()
    print(f"[diag] всего инструментов в справочнике: {len(shares)}", flush=True)
    matches = [s for s in shares if s.get("ticker") == "VKCO"]
    if not matches:
        raise RuntimeError("Инструмент VKCO не найден в справочнике песочницы")
    info = matches[0]
    out = {
        "figi": info.get("figi"),
        "ticker": info.get("ticker"),
        "class_code": info.get("classCode"),
        "name": info.get("name"),
        "currency": info.get("currency"),
        "exchange": info.get("exchange"),
        "lot": info.get("lot"),
        "trading_status": info.get("tradingStatus"),
    }
    print(f"[diag] VKCO: figi={out['figi']}, classCode={out['class_code']}, name={out['name']}", flush=True)
    return out


def run_probe(client, figi: str, probe: dict) -> dict:
    print(f"[diag] {probe['probe']}: {probe['from']} .. {probe['to']} ({probe['desc']})", flush=True)
    t0 = time.time()
    res = {"probe": probe["probe"], "desc": probe["desc"],
           "from": probe["from"], "to": probe["to"], "ok": False}
    try:
        candles = client.get_candles(figi, INTERVAL, probe["from"], probe["to"], limit=1000)
        res["n_candles"] = len(candles)
        if candles:
            first, last = candles[0], candles[-1]
            res["first_candle_time"] = first.get("time")
            res["last_candle_time"] = last.get("time")
            res["first_candle_close"] = quotation_to_float(first.get("close"))
            res["last_candle_close"] = quotation_to_float(last.get("close"))
        res["ok"] = len(candles) > 0
        res["elapsed_sec"] = round(time.time() - t0, 2)
        print(f"[diag]   -> свечей: {len(candles)}"
              + (f" | первая: {res['first_candle_time']} | последняя: {res['last_candle_time']}"
                 if candles else " | пусто"), flush=True)
    except Exception as e:
        res["error"] = str(e)[:500]
        res["elapsed_sec"] = round(time.time() - t0, 2)
        print(f"[diag]   -> ОШИБКА: {res['error']}", flush=True)
    return res


def main() -> int:
    from tinvest_client import TInvestClient, TokenError
    try:
        client = TInvestClient(delay=0.4)
    except TokenError as e:
        print(f"[diag] БЛОКИРУЮЩАЯ ОШИБКА: {e}", flush=True)
        return 2

    out = {
        "endpoint": "https://sandbox-invest-public-api.tbank.ru:443",
        "interval": INTERVAL,
        "method": "GetCandles",
        "checked_at_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "token_source": "environment variable TINVEST_SANDBOX_TOKEN (not logged)",
        "instrument": None,
        "probes": [],
        "verdict": None,
    }
    try:
        out["instrument"] = find_vkco(client)
    except Exception as e:
        out["probes"].append({"probe": "instrument_lookup", "ok": False, "error": str(e)[:500]})
        print(f"[diag] БЛОКИРУЮЩАЯ ОШИБКА при поиске инструмента: {e}", flush=True)
        (RAW / "tinvest_diagnostics.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        return 2

    for probe in PROBES:
        out["probes"].append(run_probe(client, out["instrument"]["figi"], probe))
        time.sleep(0.5)

    ok = [p for p in out["probes"] if p.get("ok")]
    if len(ok) == 0:
        out["verdict"] = "BLOCKED: доступ к свечам запрещён или история недоступна"
        verdict_print = "СТОП: доступ к 5-минутным свечам НЕ подтверждён (нет данных ни в одном окне)"
        code = 3
    elif all(p.get("ok") for p in out["probes"]):
        out["verdict"] = "OK: 5m история доступна в свежем окне и глубоко в прошлом"
        verdict_print = "ОК: свечи получены во всех трёх окнах -> переходим к полной загрузке"
        code = 0
    else:
        deep_ok = any(p["probe"] == "one_year" and p.get("ok") for p in out["probes"])
        two_ok = any(p["probe"] == "two_years" and p.get("ok") for p in out["probes"])
        if deep_ok or two_ok:
            out["verdict"] = f"PARTIAL: есть свежие свечи, глубокая история: 1y={deep_ok}, 2y={two_ok}"
            verdict_print = f"ЧАСТИЧНО: свежие свечи есть; глубина: 1 год={deep_ok}, 2 года={two_ok}. Загрузка того, что реально доступно."
            code = 1
        else:
            out["verdict"] = "PARTIAL: только свежие свечи, глубокая история недоступна"
            verdict_print = "ЧАСТИЧНО: только свежие свечи; глубокой истории нет — это будет зафиксировано"
            code = 1
    out["verdict_code"] = code
    print(f"[diag] ВЕРДИКТ: {verdict_print}", flush=True)

    path = RAW / "tinvest_diagnostics.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[diag] сохранено: {path}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
