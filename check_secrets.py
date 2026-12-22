# -*- coding: utf-8 -*-
"""Проверка отсутствия секретов в публикуемых файлах (ТЗ раздел 27, п.19).

Сканирует код, отчёты и конфигурацию Stage 3 на паттерны токенов/ключей.
data/ и certs/ исключены (данные и корневой сертификат — не секреты,
но и не публикуются в git: см. .gitignore).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCAN_DIRS = ["src/stage3", "reports/vkco_reverse_entry_stage3", "src", "tests"]
SCAN_FILES = ["stage3_run.py", "verify_causality.py", "check_secrets.py", "config_stage3.json",
              "config.json", "config.stage2.json", "README.md", "stage2_run.py", "run_research.py"]

PATTERNS = [
    (r"t\.[A-Za-z0-9_-]{40,}", "паттерн токена T-Invest (t.xxx длинный)"),
    (r"BEGIN [A-Z ]*PRIVATE KEY", "приватный ключ"),
    (r"(?i)(api[_-]?key|secret|password|passwd)\s*[:=]\s*['\"][^'\"]{8,}", "ключ/секрет в присваивании"),
    (r"Bearer\s+[A-Za-z0-9._-]{20,}", "Bearer-токен"),
    (r"(?i)authorization\s*:", "заголовок авторизации в коде/отчётах"),
    (r"[A-Fa-f0-9]{64}", "шестнадцатеричная строка длиной 64 (возможный ключ)"),
]

ALLOWED_SUBSTR = [
    "5ed41de0eb5e203c2682adc9a32c61a2c99a5798eb4af5a1af489ce81571de3e",  # публичный SHA256 данных
]


def main() -> int:
    findings = []
    targets: list[Path] = []
    for d in SCAN_DIRS:
        p = ROOT / d
        if p.exists():
            targets += [x for x in p.rglob("*") if x.is_file() and x.suffix in
                        {".py", ".md", ".json", ".csv", ".txt", ".yml"}]
    for f in SCAN_FILES:
        p = ROOT / f
        if p.exists():
            targets.append(p)
    for path in targets:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pat, desc in PATTERNS:
            for m in re.finditer(pat, text):
                s = m.group(0)
                if any(a in s for a in ALLOWED_SUBSTR):
                    continue
                line_no = text[: m.start()].count("\n") + 1
                findings.append(f"{path.relative_to(ROOT)}:{line_no}: {desc}: {s[:40]}...")
    if findings:
        print("НАЙДЕНЫ ПОДОЗРИТЕЛЬНЫЕ СТРОКИ:")
        for f in findings:
            print("  ", f)
        return 1
    print("SECRETS OK: токенов и ключей в публикуемых файлах не найдено")
    return 0


if __name__ == "__main__":
    sys.exit(main())
