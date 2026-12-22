# -*- coding: utf-8 -*-
"""Загрузка исторических данных VKCO.

Источники (в порядке приоритета, режим "auto"):
1. Официальный MOEX ISS напрямую (работает с российских IP — основной вариант для Windows-машины).
2. MOEX ISS через настраиваемый зеркальный прокси (для сред, где прямой доступ закрыт;
   интрадей-свечи MOEX может ограничивать по географии — это детектируется и фиксируется в метаданных).
3. Finam web export (резерв, только российские IP, интрадей не более ~3-4 месяцев за запрос).

Требования ТЗ:
- не скачивать повторно уже сохранённые данные (реализовано через data/raw/meta.json);
- сохранять исходные данные отдельно от обработанных (data/raw как источник истины);
- если интрадей недоступен — явная фиксация проблемы и (опционально) резервный дневной ТФ
  реальных данных, без подмены синтетикой.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

from src.util import days_back, ensure_dirs, load_json, msk_now, month_ranges, paths, Progress, save_json


class DataUnavailableError(RuntimeError):
    """Данные недоступны из текущей среды — требуется другой IP/источник."""


TF_TO_ISS_INTERVAL = {"1m": 1, "5m": 5, "10m": 10, "15m": 15, "1h": 60, "1d": None}


class IssClient:
    def __init__(self, cfg: dict, use_proxy: bool):
        iss = cfg["source"]["iss"]
        self.base = iss["base_url"].rstrip("/")
        self.delay = float(iss.get("request_delay_sec", 0.15))
        self.timeout = int(iss.get("timeout_sec", 30))
        self.retries = int(iss.get("retries", 3))
        self.engine = cfg["engine"]
        self.market = cfg["market"]
        self.board = cfg["board"]
        self.sec = cfg["symbol"]
        p = cfg["source"].get("proxy", {})
        self.use_proxy = bool(use_proxy and p.get("enabled"))
        self.proxy_url = p.get("url", "https://r.jina.ai/")
        self.proxy_headers = dict(p.get("extra_headers", {}))
        self.proxy_timeout = int(p.get("timeout_sec", 90))
        self.proxy_delay = float(p.get("request_delay_sec", 4.0))
        if self.use_proxy:
            self.retries = max(5, self.retries)  # прокси-редер ищёт нестабильнее — больше попыток
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "vkco-entry-research/1.0 (research; contact: local user)"})

    # ---------- низкий уровень ----------
    def _request(self, url: str, params: dict | None = None) -> dict:
        if url.startswith("/"):
            url = self.base + url
        if self.use_proxy:
            full = url
            if params:
                full = url + "?" + "&".join(f"{k}={quote(str(v), safe='')}" for k, v in params.items())
            proxied = self.proxy_url + quote(full, safe="")
            headers = {"User-Agent": "Mozilla/5.0", **self.proxy_headers}
            attempt = 0
            while True:
                attempt += 1
                try:
                    r = self.session.get(proxied, timeout=self.proxy_timeout, headers=headers)
                except requests.RequestException as e:
                    if attempt >= self.retries:
                        raise RuntimeError(f"Прокси недоступен: {e}")
                    time.sleep(2 * attempt)
                    continue
                if r.status_code == 429:
                    wait = 6.0
                    try:
                        j = r.json()
                        wait = max(3.0, float(j.get("retryAfter", 6.0)))
                    except Exception:
                        pass
                    if attempt >= self.retries + 3:
                        raise RuntimeError("Прокси: исчерпан лимит запросов (429).")
                    time.sleep(wait)
                    continue
                if r.status_code != 200:
                    if attempt >= self.retries:
                        raise RuntimeError(f"Прокси вернул {r.status_code}: {r.content[:120]}")
                    time.sleep(min(30, 4 * attempt + 3))
                    continue
                txt = r.text
                i = txt.find("{")
                if i < 0:
                    if attempt >= self.retries:
                        raise RuntimeError("Прокси вернул не-JSON ответ.")
                    time.sleep(2 * attempt)
                    continue
                import json as _json
                try:
                    return _json.loads(txt[i:])
                except Exception:
                    if attempt >= self.retries:
                        raise RuntimeError("Прокси: не удалось разобрать JSON.")
                    time.sleep(2 * attempt)
                finally:
                    time.sleep(self.proxy_delay)
            # недостижимо
        # прямой режим
        attempt = 0
        while True:
            attempt += 1
            try:
                r = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as e:
                if attempt >= self.retries:
                    raise RuntimeError(f"MOEX ISS недоступен напрямую ({e}). "
                                       f"Для запуска с российским IP включите режим iss без прокси.")
                time.sleep(1.5 * attempt)
                continue
            if r.status_code != 200:
                raise RuntimeError(f"MOEX ISS HTTP {r.status_code}: {r.content[:150]}")
            time.sleep(self.delay)
            return r.json()

    # ---------- эндпоинты ----------
    def security_info(self) -> dict:
        j = self._request(f"/securities/{self.sec}.json", {"iss.meta": "off"})
        return j

    def history_daily_page(self, from_d: str, till_d: str, start: int) -> pd.DataFrame:
        j = self._request(
            f"/history/engines/{self.engine}/markets/{self.market}/boards/{self.board}/securities/{self.sec}.json",
            {"iss.meta": "off", "iss.only": "history", "from": from_d, "till": till_d, "start": start},
        )
        h = j.get("history", {})
        cols = h.get("columns", [])
        return pd.DataFrame(h.get("data", []), columns=cols)

    def history_candles_page(self, from_d: str, till_d: str, interval: int, start: int) -> pd.DataFrame:
        j = self._request(
            f"/history/engines/{self.engine}/markets/{self.market}/boards/{self.board}/securities/{self.sec}/candles.json",
            {"iss.meta": "off", "iss.only": "candles", "interval": interval, "from": from_d, "till": till_d, "start": start},
        )
        c = j.get("candles", {})
        # признак гео-ограничения: вместо блока candles сервер вернул дневной history
        if not c.get("columns") and "history" in j:
            return pd.DataFrame([["__REROUTED_TO_HISTORY__"]], columns=["__flag__"])
        return pd.DataFrame(c.get("data", []), columns=c.get("columns", []))

    def marketdata_candles_page(self, from_d: str, till_d: str, interval: int, start: int) -> pd.DataFrame:
        j = self._request(
            f"/engines/{self.engine}/markets/{self.market}/boards/{self.board}/securities/{self.sec}/candles.json",
            {"iss.meta": "off", "iss.only": "candles", "interval": interval, "from": from_d, "till": till_d, "start": start},
        )
        c = j.get("candles", {})
        return pd.DataFrame(c.get("data", []), columns=c.get("columns", []))


class FinamClient:
    """Резервный источник: Finam web export. Работает только с российских IP.
    em — числовой id инструмента в Finam (задаётся в config.source.finam.em)."""

    def __init__(self, cfg: dict):
        f = cfg["source"]["finam"]
        self.base = f["base_url"].rstrip("/")
        self.market = int(f.get("market", 0))
        self.em = f.get("em")
        self.max_days = int(f.get("max_days_per_chunk", 90))
        self.code = cfg["symbol"]
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})

    def fetch(self, from_d: str, till_d: str, tf: str) -> pd.DataFrame:
        if not self.em:
            raise DataUnavailableError(
                "Для источника finam задайте config.source.finam.em (числовой id инструмента).")
        pmap = {"1m": 2, "5m": 3, "10m": 4, "15m": 5, "1h": 7, "1d": 8}
        period = pmap.get(tf)
        if period is None:
            raise DataUnavailableError(f"Finam: неподдерживаемый ТФ {tf}")
        d0 = datetime.strptime(from_d, "%Y-%m-%d").date()
        d1 = datetime.strptime(till_d, "%Y-%m-%d").date()
        frames = []
        cur = d0
        while cur <= d1:
            end = min(cur + timedelta(days=self.max_days - 1), d1)
            fname = f"{self.code}_{cur.strftime('%Y%m%d')}_{end.strftime('%Y%m%d')}.txt"
            params = {
                "market": self.market, "em": self.em, "code": self.code, "apply": 0,
                "df": cur.day, "mf": cur.month - 1, "yf": cur.year, "from": cur.strftime("%d.%m.%Y"),
                "dt": end.day, "mt": end.month - 1, "yt": end.year, "to": end.strftime("%d.%m.%Y"),
                "p": period, "f": self.code, "e": ".txt", "cn": self.code,
                "dtf": 1, "tmf": 1, "MSOR": 0, "mstimever": 0, "sep": 1, "sep2": 1, "datf": 1, "fp": 0,
            }
            r = self.session.get(f"{self.base}/{fname}", params=params, timeout=60)
            if r.status_code != 200 or not r.content:
                raise DataUnavailableError(
                    f"Finam export вернул HTTP {r.status_code} (с зарубежных IP сервис обычно закрыт). "
                    "Используйте российский IP или MOEX ISS.")
            frames.append(self._parse(r.content.decode("utf-8", "replace"), tf))
            cur = end + timedelta(days=1)
            time.sleep(0.3)
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return df

    @staticmethod
    def _parse(text: str, tf: str) -> pd.DataFrame:
        rows = []
        for line in text.splitlines():
            parts = [x.strip() for x in line.split(",") if x.strip() != ""]
            if len(parts) < 6:
                continue
            try:
                if tf == "1d":
                    d = datetime.strptime(parts[0], "%y%m%d")
                    dt = d.strftime("%Y-%m-%d")
                    o, h, l, c, v = parts[1:6]
                    val, ntr = (parts[6:8] + [None, None])[:2]
                else:
                    d = datetime.strptime(parts[0], "%y%m%d")
                    dt = d.strftime("%Y-%m-%d") + " " + parts[1]
                    o, h, l, c, v = parts[2:7]
                    val, ntr = (parts[7:9] + [None, None])[:2]
                rows.append([dt, float(o), float(h), float(l), float(c), float(v),
                             float(val) if val is not None else None,
                             float(ntr) if ntr is not None else None])
            except Exception:
                continue
        cols = ["datetime", "open", "high", "low", "close", "volume", "value", "numtrades"]
        return pd.DataFrame(rows, columns=cols)


def detect_intraday_restriction(client: IssClient, cfg: dict) -> dict:
    """Детекция гео-ограничения интрадей-свечей MOEX:
    пробуем 5-минутные свечи за последние ~2 недели и сверяем с дневной историей."""
    till = msk_now().strftime("%Y-%m-%d")
    frm = (msk_now() - timedelta(days=14)).strftime("%Y-%m-%d")
    res = {"restricted": False, "reason": None, "probe_window": [frm, till]}
    intraday = client.history_candles_page(frm, till, 5, 0)
    if "__flag__" in intraday.columns:
        res["restricted"] = True
        res["reason"] = "history_candles перенаправлен на дневной блок (гео-ограничение интрадей ISS)"
        return res
    if len(intraday) > 0:
        return res
    md = client.marketdata_candles_page(frm, till, 5, 0)
    if len(md) > 0:
        return res
    daily = client.history_daily_page(frm, till, 0)
    if len(daily) > 0:
        res["restricted"] = True
        res["reason"] = ("блок candles пуст при наличии дневной торговли в том же окне — "
                         "инtradей-свечи MOEX ISS ограничены для текущего (зарубежного) IP")
    else:
        res["reason"] = "нет даже дневных данных в пробном окне (проверьте тикер/борд)"
    return res


def _save_chunk(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def run(cfg: dict, force: bool = False) -> list:
    ensure_dirs()
    P = paths()
    raw_dir = P["raw"]
    meta_path = raw_dir / "meta.json"
    meta = load_json(meta_path, default={}) if not force else {}

    tf = cfg["timeframe"]
    years = cfg["history"]["years_back"]
    from_d = cfg["history"].get("fixed_from") or days_back(years)
    till_d = cfg["history"].get("fixed_till") or msk_now().strftime("%Y-%m-%d")
    meta.setdefault("period", {})
    if meta.get("period", {}).get("from") == from_d and meta.get("tf_effective") and not force:
        # период совпал и уже есть скачанные данные — пропускаем
        pass

    proxy_enabled = bool(cfg["source"]["proxy"].get("enabled"))
    # авто-режим: сначала пробуем прямое подключение ISS, при недоступности включаем прокси
    client = IssClient(cfg, use_proxy=False)
    direct_ok = True
    try:
        client.security_info()
    except Exception as e:
        direct_ok = False
        print(f"[download] Прямой доступ к MOEX ISS недоступен ({str(e)[:90]})")
        if not proxy_enabled:
            raise DataUnavailableError(
                "Прямой доступ к MOEX ISS закрыт, прокси не включён (config.source.proxy.enabled). "
                "Запустите с российского IP или включите зеркальный прокси.")

    sec_info = None
    meta_info = {}
    if direct_ok:
        sec_info = client.security_info()
    else:
        client = IssClient(cfg, use_proxy=True)
        sec_info = client.security_info()

    boards = sec_info.get("boards", {})
    bcols = boards.get("columns", [])
    lot = 1
    primary_board = cfg["board"]
    for row in boards.get("data", []):
        bd = dict(zip(bcols, row))
        if bd.get("boardid") == cfg["board"]:
            lot = int(bd.get("lotsize") or 1)
    names = sec_info.get("description", {}).get("data", [])
    sec_name = cfg["symbol"]
    for n in names:
        if len(n) >= 2 and str(n[0]).upper() in ("NAME", "SHORTNAME", "SECNAME") and n[1]:
            sec_name = str(n[1])
            break
    meta_info = {"lot_size": lot, "board": primary_board, "secid": cfg["symbol"], "name": sec_name}
    _save_chunk(pd.DataFrame([meta_info]), raw_dir / "security_info.csv")

    # --- режим ТФ ---
    tf_effective = tf
    restriction = None
    check_always = bool(cfg["source"].get("intraday_check_always", False))
    if TF_TO_ISS_INTERVAL.get(tf) is not None or (tf == "1d" and check_always):
        print("[download] Проверка доступности интрадей-свечей ISS из текущей среды...")
        restriction = detect_intraday_restriction(client, cfg)
        meta["intraday_check"] = restriction
        if restriction["restricted"]:
            meta["intraday_restriction"] = restriction
            print(f"[download] Зафиксировано: {restriction['reason']}.")
            print("[download] Информация сохранена в data/raw/meta.json и попадёт в DATA_QUALITY_REPORT.md.")
            if TF_TO_ISS_INTERVAL.get(tf) is not None:
                # запрошен интрадей, но он недоступен — возможен резервный дневной ТФ
                if cfg["source"].get("auto_fallback_daily", True):
                    tf_effective = "1d"
                    print("[download] Автоматический резерв: дневной таймфрейм реальных данных ISS "
                          "(исследование 5m в этой среде недоступно; с российского IP используйте ТФ 5m).")
                else:
                    raise DataUnavailableError(restriction["reason"])
    elif TF_TO_ISS_INTERVAL.get(tf) is None:
        pass

    outputs = []
    daily_needed = tf_effective == "1d" or TF_TO_ISS_INTERVAL.get(tf) is not None  # дневные всегда полезны
    months = month_ranges(from_d, till_d)

    if tf_effective == "1d":
        # дневная история ISS (включая NUMTRADES/VALUE), помесячно с пагинацией
        prog = Progress(len(months), "download daily", every=1)
        missing = []
        for a, b in months:
            fname = raw_dir / f"raw_daily_{cfg['symbol']}_{a[:7]}.csv"
            if fname.exists() and not force and (meta.get("chunks", {}).get(fname.name)):
                prog.tick("пропуск (уже скачано)")
                continue
            frames = []
            err = None
            for try_month in range(2):
                try:
                    start = 0
                    frames = []
                    while True:
                        page = client.history_daily_page(a, b, start)
                        if page.empty:
                            break
                        frames.append(page)
                        if len(page) < 100:
                            break
                        start += len(page)
                    err = None
                    break
                except Exception as e:
                    err = e
                    time.sleep(10)
            if err is not None or not frames:
                if frames:
                    pass
                else:
                    missing.append(a[:7])
                    prog.tick(f"{a[:7]} — ОШИБКА ({str(err)[:60] if err else 'пусто'}), пропуск; повторите download")
                    continue
            df = pd.concat(frames, ignore_index=True)
            _save_chunk(df, fname)
            meta.setdefault("chunks", {})[fname.name] = {"rows": int(len(df)), "kind": "daily_iss"}
            outputs.append(fname)
            prog.tick(f"{a[:7]}")
        meta["missing_chunks"] = missing
    else:
        interval = TF_TO_ISS_INTERVAL[tf]
        prog = Progress(len(months), f"download {tf}", every=1)
        for a, b in months:
            fname = raw_dir / f"raw_candles_{cfg['symbol']}_{interval}m_{a[:7]}.csv"
            if fname.exists() and not force and (meta.get("chunks", {}).get(fname.name)):
                prog.tick("пропуск (уже скачано)")
                continue
            frames = []
            start = 0
            while True:
                page = client.history_candles_page(a, b, interval, start)
                if "__flag__" in page.columns:
                    restriction = {"restricted": True,
                                   "reason": "инtradей перенаправлен на дневной блок во время загрузки"}
                    break
                if page.empty:
                    break
                frames.append(page)
                if len(page) < 500:
                    break
                start += len(page)
            if restriction and restriction.get("restricted"):
                raise DataUnavailableError(restriction["reason"])
            if frames:
                df = pd.concat(frames, ignore_index=True)
                _save_chunk(df, fname)
                meta.setdefault("chunks", {})[fname.name] = {"rows": int(len(df)), "kind": f"candles_{interval}m"}
                outputs.append(fname)
            prog.tick(f"{a[:7]}")

        # дневные данные тоже сохраняем (для анализа сессий и гэпов)
        for a, b in months:
            fname = raw_dir / f"raw_daily_{cfg['symbol']}_{a[:7]}.csv"
            if fname.exists() and not force:
                continue
            frames = []
            start = 0
            while True:
                page = client.history_daily_page(a, b, start)
                if page.empty:
                    break
                frames.append(page)
                if len(page) < 100:
                    break
                start += len(page)
            if frames:
                df = pd.concat(frames, ignore_index=True)
                _save_chunk(df, fname)
                meta.setdefault("chunks", {})[fname.name] = {"rows": int(len(df)), "kind": "daily_iss"}
                outputs.append(fname)

    meta.update({
        "symbol": cfg["symbol"],
        "tf_requested": tf,
        "tf_effective": tf_effective,
        "source_used": "moex_iss_proxy" if (not direct_ok) else "moex_iss_direct",
        "proxy_used": not direct_ok,
        "intraday_restriction": restriction,
        "from": from_d,
        "till": till_d,
        "fetched_at": msk_now().strftime("%Y-%m-%d %H:%M:%S"),
        "lot_size": lot,
        "sec_name": sec_name,
    })
    save_json(meta_path, meta)
    if meta.get("missing_chunks"):
        print(f"[download] ВНИМАНИЕ: не удалось скачать месяцы: {', '.join(meta['missing_chunks'])} — "
              f"запустите download ещё раз (существующие чанки не перезакачиваются).")
    print(f"[download] источник: {meta['source_used']} | ТФ фактически: {tf_effective} | период {from_d}..{till_d} | чанков: {len(meta.get('chunks', {}))}")
    return outputs
