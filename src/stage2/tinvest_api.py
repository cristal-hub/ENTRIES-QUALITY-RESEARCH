# -*- coding: utf-8 -*-
"""Минимальный клиент T-Invest API (песочница) для рыночных данных.

Безопасность:
- токен читается ТОЛЬКО из переменной окружения TINVEST_SANDBOX_TOKEN;
- токен не выводится в логи/отчёты и не сохраняется в файлах;
- разрешены только методы рыночных данных и справочной информации
  (GetCandles, share-by / get-instrument-by). Торговые методы не используются.

TLS: T-Bank подписывает сертификаты НУЦ Минцифры (Russian Trusted Root CA),
которых нет в стандартных хранилищах вне России. Клиент сначала пробует
стандартную верификацию; при SSLCertVerificationError подключает публичные
сертификаты из certs/ (см. certs/README.md).
"""
from __future__ import annotations

import os
import ssl
import tempfile
import time
from pathlib import Path

import requests

BASE_URL = "https://sandbox-invest-public-api.tbank.ru"
REPO_CERTS = Path(__file__).resolve().parents[2] / "certs"


class TInvestAuthError(RuntimeError):
    """Ошибка авторизации (невалидный/просроченный токен)."""


class TInvestFatal(RuntimeError):
    """Блокирующая ошибка API (нет истории и т.п.)."""


class TInvestClient:
    def __init__(self, delay_sec: float = 0.15, timeout_sec: float = 30.0,
                 retries: int = 5, verify: str | None = None):
        self.delay = float(delay_sec)
        self.timeout = float(timeout_sec)
        self.retries = int(retries)
        self.token = os.environ.get("TINVEST_SANDBOX_TOKEN")
        if not self.token:
            raise TInvestFatal(
                "Переменная окружения TINVEST_SANDBOX_TOKEN не задана. "
                "Токен должен передаваться только через окружение, не в коде.")
        self.verify = verify if verify is not None else self._resolve_ca()
        self.session = requests.Session()
        self.last_request_ts = 0.0

    # ---------------------------------------------------------------- TLS
    def _resolve_ca(self) -> str | bool:
        """Стандартная верификация; при отсутствии НУЦ Минцифры — bundle из certs/."""
        probe = requests.Session()
        try:
            probe.head(BASE_URL, timeout=self.timeout)
            return True
        except requests.exceptions.SSLError:
            pass
        except requests.exceptions.RequestException:
            return True  # сеть есть, SSL не виноват — пусть проверки идут штатно
        bundle = Path(tempfile.gettempdir()) / "tinvest_ca_bundle.pem"
        if not bundle.exists():
            root = REPO_CERTS / "ru_root.crt"
            sub = REPO_CERTS / "ru_sub_2024.crt"
            if not root.exists():
                raise TInvestFatal(
                    "TLS: сертификат сервера подписан НУЦ Минцифры, а certs/ru_root.crt "
                    "не найден — проверка подлинности сервера невозможна.")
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

    # ---------------------------------------------------------------- низкоуровневый запрос
    def post(self, path: str, body: dict, label: str = "") -> dict:
        url = BASE_URL + path
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "User-Agent": "vkco-entry-research-stage2",
        }
        last_err = None
        for attempt in range(1, self.retries + 1):
            wait = max(0.0, self.delay - (time.monotonic() - self.last_request_ts))
            if wait > 0:
                time.sleep(wait)
            self.last_request_ts = time.monotonic()
            try:
                r = self.session.post(url, json=body, headers=headers,
                                      timeout=self.timeout, verify=self.verify)
            except requests.exceptions.SSLError as e:
                raise TInvestFatal(f"TLS-ошибка при обращении к API: {str(e)[:200]}") from e
            except requests.exceptions.RequestException as e:
                last_err = f"network: {str(e)[:150]}"
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code == 429:  # RESOURCE_EXHAUSTED (rate limit)
                last_err = f"HTTP 429 RESOURCE_EXHAUSTED (attempt {attempt}/{self.retries})"
                print(f"[tinvest] {label}: лимит запросов, пауза {min(2 ** attempt, 60)}с", flush=True)
                time.sleep(min(2 ** attempt, 60))
                continue
            if r.status_code in (401, 403):
                raise TInvestAuthError(
                    f"API вернул {r.status_code}: токен невалиден/недействителен "
                    "или метод запрещён (подробности в ответе не логируются).")
            if r.status_code >= 500:
                last_err = f"HTTP {r.status_code} (attempt {attempt}/{self.retries})"
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code != 200:
                # 4xx: постоянная ошибка — повторять бессмысленно
                try:
                    msg = r.json().get("message", "")
                except Exception:
                    msg = r.text[:150]
                raise TInvestFatal(f"API {r.status_code} на {path}: {str(msg)[:200]}")
            return r.json()
        raise TInvestFatal(f"Запрос {path} не удался после {self.retries} попыток: {last_err}")

    # ---------------------------------------------------------------- высокоуровневые методы
    def find_share(self, ticker: str, class_code: str = "TQBR") -> dict:
        """Справочная информация об инструменте (только reference data).
        Новый REST-стиль: /rest/tinkoff.public.invest.api.contract.v1.InstrumentsService/ShareBy"""
        paths = (
            ("/rest/tinkoff.public.invest.api.contract.v1.InstrumentsService/ShareBy",
             {"idType": "INSTRUMENT_ID_TYPE_TICKER", "classCode": class_code, "id": ticker}),
        )
        for path, body in paths:
            try:
                resp = self.post(path, body, label=f"find {ticker}")
            except TInvestFatal:
                continue
            inst = resp.get("instrument") or {}
            if inst.get("figi"):
                return inst
        raise TInvestFatal(f"Инструмент {ticker} не найден в справочнике песочницы")

    def get_candles(self, instrument_id: str, interval: str, from_iso: str, to_iso: str,
                    max_pages: int = 60, limit: int = 2400) -> dict:
        """GetCandles (новый REST) с пагинацией nextFrom.
        instrument_id: figi | instrument_uid | 'TICKER_CLASSCODE'.
        from/to: ISO-строки (UTC). Лимит API на 5m: до недели за запрос, 2400 свечей на ответ."""
        out, pages, frm = [], 0, from_iso
        while pages < max_pages:
            body = {"instrumentId": instrument_id, "interval": interval,
                    "from": frm, "to": to_iso, "limit": limit}
            resp = self.post(
                "/rest/tinkoff.public.invest.api.contract.v1.MarketDataService/GetCandles",
                body, label="candles")
            pages += 1
            out.extend(resp.get("candles") or [])
            nxt = resp.get("nextFrom")
            if not nxt:
                return {"candles": out, "pages": pages}
            frm = nxt
        raise TInvestFatal(f"Слишком много страниц пагинации (> {max_pages}) для окна {from_iso}..{to_iso}")
