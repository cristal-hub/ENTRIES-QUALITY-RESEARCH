# -*- coding: utf-8 -*-
"""Клиент T-Invest API для Stage 6 — ТОЛЬКО рыночные данные (чтение).

Безопасность:
- токен читается ТОЛЬКО из переменной окружения T_INVEST_TOKEN;
- токен не выводится в консоль/логи/отчёты и не сохраняется в файлах;
- используются только методы справочника инструментов и GetCandles.
  Торговые методы не вызываются.

TLS: сертификаты Т-Банка подписаны НУЦ Минцифры; при отсутствии этого CA
в системном хранилище используется публичный bundle из certs/ проекта.
"""
from __future__ import annotations

import os
import ssl
import tempfile
import time
from pathlib import Path

import requests

PROD_BASE = "https://invest-public-api.tbank.ru"
SANDBOX_BASE = "https://sandbox-invest-public-api.tbank.ru"

INSTRUMENTS = "/rest/tinkoff.public.invest.api.contract.v1.InstrumentsService/ShareBy"
CANDLES = "/rest/tinkoff.public.invest.api.contract.v1.MarketDataService/GetCandles"


class TInvestAuthError(RuntimeError):
    """Невалидный токен или запрещённый метод."""


class TInvestFatal(RuntimeError):
    """Блокирующая ошибка API."""


class TInvestClient:
    def __init__(self, delay_sec: float = 0.25, timeout_sec: float = 30.0, retries: int = 6):
        self.token = os.environ.get("T_INVEST_TOKEN")
        if not self.token:
            raise TInvestFatal(
                "Переменная окружения T_INVEST_TOKEN не задана. "
                "Токен должен передаваться только через окружение (не в коде и не в файлах).")
        self.delay = float(delay_sec)
        self.timeout = float(timeout_sec)
        self.retries = int(retries)
        self.verify = self._resolve_ca()
        self.session = requests.Session()
        self.base = None          # выбирается автоматически: prod -> sandbox
        self.last_request_ts = 0.0
        self._pick_base()

    # ------------------------------------------------------------------ TLS
    def _resolve_ca(self):
        project_certs = Path(__file__).resolve().parents[1] / "certs"
        probe = requests.Session()
        try:
            probe.head(PROD_BASE, timeout=self.timeout)
            return True
        except requests.exceptions.SSLError:
            pass
        except requests.exceptions.RequestException:
            return True
        bundle = Path(tempfile.gettempdir()) / "stage6_tinvest_ca_bundle.pem"
        if not bundle.exists():
            root = project_certs / "ru_root.crt"
            sub = project_certs / "ru_sub_2024.crt"
            if not root.exists():
                raise TInvestFatal("TLS: certs/ru_root.crt не найден — проверка сервера невозможна.")
            try:
                system = ssl.get_default_verify_paths().cafile
            except Exception:
                system = None
            parts = []
            if system and Path(system).exists():
                parts.append(Path(system).read_text(encoding="utf-8", errors="ignore"))
            parts.append(root.read_text(encoding="utf-8"))
            if sub.exists():
                parts.append(sub.read_text(encoding="utf-8"))
            bundle.write_text("\n".join(parts), encoding="utf-8")
        print("[tinvest] TLS-верификация через публичный CA НУЦ Минцифры (certs/)", flush=True)
        return str(bundle)

    # ------------------------------------------------------------- выбор базы
    def _pick_base(self):
        for base, name in ((PROD_BASE, "production"), (SANDBOX_BASE, "sandbox")):
            try:
                resp = self.session.post(
                    base + INSTRUMENTS,
                    json={"idType": "INSTRUMENT_ID_TYPE_TICKER", "classCode": "TQBR", "id": "VKCO"},
                    headers=self._headers(), timeout=self.timeout, verify=self.verify)
            except requests.exceptions.RequestException as e:
                print(f"[tinvest] {name}: сеть недоступна ({str(e)[:80]})", flush=True)
                continue
            if resp.status_code == 200 and resp.json().get("instrument"):
                self.base = base
                print(f"[tinvest] Эндпоинт: {name}", flush=True)
                return
            if resp.status_code in (401, 403):
                print(f"[tinvest] {name}: токен не принят ({resp.status_code})", flush=True)
                continue
            # прочие ошибки — считаем эндпоинт рабочим, но инструмент не найден
            self.base = base
            print(f"[tinvest] Эндпоинт {name} отвечает (HTTP {resp.status_code} на пробе инструмента)", flush=True)
            return
        raise TInvestAuthError(
            "Ни production, ни sandbox эндпоинт не приняли токен. "
            "Проверьте корректность токена в переменной окружения T_INVEST_TOKEN.")

    def _headers(self):
        return {"Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "User-Agent": "stage6-trend-momentum-research"}

    # ------------------------------------------------------------- запрос
    def post(self, path: str, body: dict, label: str = "") -> dict:
        url = self.base + path
        last_err = None
        for attempt in range(1, self.retries + 1):
            wait = max(0.0, self.delay - (time.monotonic() - self.last_request_ts))
            if wait > 0:
                time.sleep(wait)
            self.last_request_ts = time.monotonic()
            try:
                r = self.session.post(url, json=body, headers=self._headers(),
                                      timeout=self.timeout, verify=self.verify)
            except requests.exceptions.SSLError as e:
                raise TInvestFatal(f"TLS-ошибка: {str(e)[:200]}") from e
            except requests.exceptions.RequestException as e:
                last_err = f"network: {str(e)[:120]}"
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code == 429:
                last_err = f"HTTP 429 (attempt {attempt}/{self.retries})"
                print(f"[tinvest] {label}: rate limit, пауза {min(2 ** attempt, 60)}с", flush=True)
                time.sleep(min(2 ** attempt, 60))
                continue
            if r.status_code in (401, 403):
                raise TInvestAuthError(
                    f"API вернул {r.status_code} (токен невалиден или метод запрещён).")
            if r.status_code >= 500:
                last_err = f"HTTP {r.status_code} (attempt {attempt}/{self.retries})"
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code != 200:
                try:
                    msg = r.json().get("message", "")
                except Exception:
                    msg = r.text[:150]
                raise TInvestFatal(f"API {r.status_code} на {path}: {str(msg)[:200]}")
            return r.json()
        raise TInvestFatal(f"Запрос {path} не удался после {self.retries} попыток: {last_err}")

    # ------------------------------------------------------------- методы
    def find_share(self, ticker: str = "VKCO", class_code: str = "TQBR") -> dict:
        resp = self.post(INSTRUMENTS,
                         {"idType": "INSTRUMENT_ID_TYPE_TICKER", "classCode": class_code,
                          "id": ticker}, label=f"find {ticker}")
        inst = resp.get("instrument") or {}
        if not inst.get("figi"):
            raise TInvestFatal(f"Инструмент {ticker} не найден в справочнике.")
        return inst

    def get_candles(self, instrument_id: str, interval: str, from_iso: str, to_iso: str,
                    max_pages: int = 40) -> dict:
        """GetCandles с пагинацией nextFrom (лимит страницы <= 1000 свечей)."""
        out, pages, frm = [], 0, from_iso
        while pages < max_pages:
            body = {"instrumentId": instrument_id, "interval": interval,
                    "from": frm, "to": to_iso, "limit": 1000}
            resp = self.post(CANDLES, body, label="candles")
            pages += 1
            out.extend(resp.get("candles") or [])
            nxt = resp.get("nextFrom")
            if not nxt:
                return {"candles": out, "pages": pages, "page_limit_hits":
                        sum(1 for _ in range(1))}
            frm = nxt
        raise TInvestFatal(f"Слишком много страниц (> {max_pages}) для окна {from_iso}..{to_iso}")
