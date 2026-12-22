# -*- coding: utf-8 -*-
"""Минимальный клиент T-Invest API (песочница) для МАРКЕТ-ДАННЫХ.

Правила безопасности (по ТЗ Stage 2):
- токен берётся ТОЛЬКО из переменной окружения TINVEST_SANDBOX_TOKEN;
- токен не пишется в файлы, логи, отчёты и не выводится в терминал;
- запрещены торговые методы: клиент поддерживает только
  InstrumentsService/Shares и MarketDataService/GetCandles.

Адрес песочницы: https://sandbox-invest-public-api.tbank.ru:443
Используется официальный HTTP/JSON-транскодинг (/rest/<полное имя метода>).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import requests

BASE_SANDBOX = "https://sandbox-invest-public-api.tbank.ru"
REST = BASE_SANDBOX + "/rest"

ENV_TOKEN = "TINVEST_SANDBOX_TOKEN"

# Сертификат *.tbank.ru выпущен российским УЦ (Russian Trusted Sub CA), которого нет
# в стандартных бандлах certifi. Публичные сертификаты УЦ (gu-st.ru, официальный
# источник) положены в certs/russian_trusted_ca.pem и используются для проверки TLS.
_BUNDLED_CA = Path(__file__).resolve().parent.parent / "certs" / "russian_trusted_ca.pem"


def tls_verify() -> object:
    """Путь к CA-бандлу для проверки TLS или False (если разрешено явно через env)."""
    env_bundle = os.environ.get("TINVEST_TLS_BUNDLE", "").strip()
    if env_bundle and Path(env_bundle).is_file():
        return env_bundle
    if _BUNDLED_CA.is_file():
        return str(_BUNDLED_CA)
    return True


class TokenError(RuntimeError):
    """Токен недоступен в окружении."""


def get_token() -> str:
    tok = os.environ.get(ENV_TOKEN, "").strip()
    if not tok:
        raise TokenError(
            "Переменная окружения TINVEST_SANDBOX_TOKEN не задана. "
            "Токен песочницы должен передаваться только через окружение."
        )
    return tok


class TInvestClient:
    def __init__(self, timeout: float = 30.0, delay: float = 0.35,
                 max_retries: int = 6, verbose: bool = True):
        self.timeout = timeout
        self.delay = delay
        self.max_retries = max_retries
        self.verbose = verbose
        self.token = get_token()
        self.verify = tls_verify()
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-app-name": "vkco-entry-research-stage2",
        })
        self._last_request_ts = 0.0
        self.total_requests = 0
        self.total_429 = 0

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _post(self, service_method: str, payload: dict) -> dict:
        """POST /rest/<service>/<Method> с обработкой RESOURCE_EXHAUSTED (HTTP 429)."""
        url = f"{REST}/{service_method}"
        attempt = 0
        while True:
            # простое ограничение частоты запросов
            wait = self.delay - (time.monotonic() - self._last_request_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_request_ts = time.monotonic()
            self.total_requests += 1
            try:
                resp = self.session.post(url, json=payload, timeout=self.timeout, verify=self.verify)
            except requests.RequestException as e:
                attempt += 1
                if attempt > self.max_retries:
                    raise RuntimeError(f"Сеть недоступна после {self.max_retries} попыток: {type(e).__name__}")
                sleep_s = min(60.0, 2.0 ** attempt)
                self._log(f"[client] сетевая ошибка {type(e).__name__}, попытка {attempt}, пауза {sleep_s:.0f}s")
                time.sleep(sleep_s)
                continue
            if resp.status_code == 429:
                # RESOURCE_EXHAUSTED: повтор после паузы
                self.total_429 += 1
                attempt += 1
                if attempt > self.max_retries:
                    raise RuntimeError("RESOURCE_EXHAUSTED (429) после повторных попыток")
                ra = resp.headers.get("Retry-After")
                sleep_s = float(ra) if (ra and ra.isdigit()) else min(90.0, 15.0 * attempt)
                self._log(f"[client] 429 RESOURCE_EXHAUSTED, попытка {attempt}, пауза {sleep_s:.0f}s")
                time.sleep(sleep_s)
                continue
            if resp.status_code in (500, 502, 503, 504):
                attempt += 1
                if attempt > self.max_retries:
                    raise RuntimeError(f"HTTP {resp.status_code} после повторных попыток")
                sleep_s = min(60.0, 3.0 * attempt)
                self._log(f"[client] HTTP {resp.status_code}, попытка {attempt}, пауза {sleep_s:.0f}s")
                time.sleep(sleep_s)
                continue
            if resp.status_code != 200:
                # краткая ошибка без чувствительных данных
                try:
                    body = resp.json()
                    msg = str(body.get("message", body))[:300]
                except Exception:
                    msg = resp.text[:300]
                raise RuntimeError(f"HTTP {resp.status_code} на {service_method}: {msg}")
            return resp.json()

    # ---------------- разрешённые методы ----------------
    def shares(self) -> list:
        """InstrumentsService/Shares — справочник инструментов песочницы."""
        data = self._post("tinkoff.public.invest.api.contract.v1.InstrumentsService/Shares", {})
        return data.get("instruments", [])

    def get_candles(self, figi: str, interval: str, iso_from: str, iso_to: str,
                    limit: int = 1000) -> list:
        """MarketDataService/GetCandles. Возвращает список свечей."""
        payload = {
            "figi": figi,
            "interval": interval,
            "from": iso_from,
            "to": iso_to,
            "limit": int(limit),
        }
        data = self._post("tinkoff.public.invest.api.contract.v1.MarketDataService/GetCandles", payload)
        return data.get("candles", [])


def quotation_to_float(q) -> float:
    """Quotation/Price {units, nano} -> float."""
    if q is None:
        return float("nan")
    units = float(q.get("units", 0))
    nano = float(q.get("nano", 0))
    return units + nano / 1e9
