# -*- coding: utf-8 -*-
"""Общие утилиты проекта: пути, JSON/CSV ввод-вывод, прогресс с ETA, вспомогательные функции."""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

MSK = timezone(timedelta(hours=3))


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def paths() -> dict:
    root = project_root()
    return {
        "root": root,
        "data": root / "data",
        "raw": root / "data" / "raw",
        "processed": root / "data" / "processed",
        "reports": root / "reports",
        "charts": root / "reports" / "charts",
    }


def ensure_dirs() -> None:
    for p in paths().values():
        if p.name in ("raw", "processed", "reports", "charts", "data"):
            p.mkdir(parents=True, exist_ok=True)


def load_json(path: Path, default=None):
    if not Path(path).exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj) -> None:
    import numpy as _np
    import pandas as _pd

    def _default(o):
        try:
            if _pd.isna(o):
                return None
        except Exception:
            pass
        if isinstance(o, _np.integer):
            return int(o)
        if isinstance(o, _np.floating):
            return float(o)
        if isinstance(o, _np.bool_):
            return bool(o)
        if hasattr(o, "isoformat"):
            return str(o)
        return str(o)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=_default)


def save_df(df: pd.DataFrame, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def load_df(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8")


def msk_now() -> datetime:
    return datetime.now(MSK)


def msk_today() -> str:
    return msk_now().strftime("%Y-%m-%d")


def month_ranges(from_date: str, till_date: str) -> list:
    """Список (first_day, last_day) помесячно в ISO-формате."""
    d0 = datetime.strptime(from_date, "%Y-%m-%d").date()
    d1 = datetime.strptime(till_date, "%Y-%m-%d").date()
    out = []
    cur = d0
    while cur <= d1:
        last_of_month = (cur.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        end = min(last_of_month, d1)
        out.append((cur.isoformat(), end.isoformat()))
        cur = end + timedelta(days=1)
    return out


def days_back(n_years: int) -> str:
    return (msk_now() - timedelta(days=int(round(n_years * 365.25)))).strftime("%Y-%m-%d")


class Progress:
    """Простой вывод прогресса с примерным оставшимся временем."""

    def __init__(self, total: int, label: str = "", every: int = 1):
        self.total = max(1, int(total))
        self.label = label
        self.every = max(1, int(every))
        self.i = 0
        self.t0 = time.time()

    def tick(self, extra: str = "") -> None:
        self.i += 1
        if self.i % self.every != 0 and self.i != self.total:
            return
        el = time.time() - self.t0
        frac = self.i / self.total
        eta = el / frac - el if frac > 0 else 0.0
        msg = f"  [{self.label}] {self.i}/{self.total} ({frac * 100:.0f}%) прошло {el:.0f}с, осталось ~{eta:.0f}с"
        if extra:
            msg += f" {extra}"
        print(msg, flush=True)


def df_to_md(df: pd.DataFrame, max_rows: int = 20, float_digits: int = 4) -> str:
    """Минимальный конвертер DataFrame -> Markdown-таблица (без внешних зависимостей)."""
    d = df.copy()
    if max_rows and len(d) > max_rows:
        d = d.head(max_rows)
        truncated = True
    else:
        truncated = False
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in d.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                v = f"{v:.{float_digits}f}".rstrip("0").rstrip(".") if np.isfinite(v) else "-"
            elif v is None:
                v = "-"
            cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    if truncated:
        lines.append(f"_(показано {len(d)} из {len(df)} строк)_")
    return "\n".join(lines)


def fmt_pct(x, digits: int = 2) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    if not np.isfinite(v):
        return "-"
    return f"{v * 100:.{digits}f}%"


def safe_name(s: str) -> str:
    return str(s).replace(".", "_").replace(" ", "_").replace("/", "_").replace(",", "_").replace(":", "_")
