# -*- coding: utf-8 -*-
"""CLI Stage 2: исследование VKCO на 5-минутных свечах T-Invest API.

Запуск (Windows/Linux, Python 3.11+):
    python stage2_run.py diagnose    # диагностика доступной глубины истории
    python stage2_run.py download    # загрузка 5m истории (возобновляемая)
    python stage2_run.py quality     # контроль качества -> DATA_QUALITY_VKCO_5M.md
    python stage2_run.py research    # признаки + разметка + факторы + комбинации
    python stage2_run.py validate    # IS/Val/OOS, FDR, walk-forward, выходы, примеры
    python stage2_run.py report      # отчёты reports/vkco_5m_stage2/
    python stage2_run.py all         # весь цикл
    python stage2_run.py tests       # модульные тесты проекта (без сети)

Токен песочницы передаётся ТОЛЬКО через переменную окружения TINVEST_SANDBOX_TOKEN.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def load_config() -> dict:
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    s2 = ROOT / "config.stage2.json"
    if s2.exists():
        cfg.update(json.loads(s2.read_text(encoding="utf-8")))
    return cfg


def main() -> int:
    cmds = ("diagnose|download|quality|research|validate|report|all|tests")
    if len(sys.argv) < 2 or sys.argv[1] not in cmds.split("|"):
        print(__doc__)
        return 2
    cmd = sys.argv[1]
    cfg = load_config()

    if cmd == "tests":
        import unittest
        loader = unittest.TestLoader()
        suite = loader.discover(str(ROOT / "tests"))
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    from src.stage2 import download as s2dl

    if cmd == "diagnose":
        diag = s2dl.run_diagnostics(cfg)
        print(json.dumps({k: v for k, v in diag.items() if k != "probes"},
                         ensure_ascii=False, indent=1))
        for name, p in diag["probes"].items():
            print(f"  probe {name}: ok={p['ok']} candles={p['candles']} "
                  f"first={p['first_candle_msk']} last={p['last_candle_msk']} error={p['error']}")
        if not diag["all_probes_ok"]:
            print("ИСТОРИЯ НЕДОСТУПНА: см. data/raw/stage2_diag.json — полная загрузка не выполняется.")
            return 1
        print("Все проверки истории пройдены: можно загружать полные 5m данные.")
        return 0

    if cmd == "download":
        diag_path = s2dl.DIAG
        if not diag_path.exists():
            print("Сначала выполните diagnose (проверка доступа к истории).")
            return 1
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        if not diag.get("all_probes_ok"):
            print("Блокировка: история 5m недоступна (см. data/raw/stage2_diag.json). Загрузка отменена.")
            return 1
        summary = s2dl.download_history(cfg)
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return 0

    # команды исследования подключаются лениво (нужен pandas/panel)
    from src.stage2 import pipeline
    if cmd == "quality":
        pipeline.run_quality(cfg)
    elif cmd == "research":
        pipeline.run_research(cfg)
    elif cmd == "validate":
        pipeline.run_validate(cfg)
    elif cmd == "report":
        pipeline.run_report(cfg)
    elif cmd == "all":
        diag_path = s2dl.DIAG
        if not diag_path.exists():
            diag = s2dl.run_diagnostics(cfg)
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        if not diag.get("all_probes_ok"):
            print("Блокировка: история 5m недоступна (см. data/raw/stage2_diag.json).")
            return 1
        if not s2dl.FINAL_CSV.exists():
            s2dl.download_history(cfg)
        pipeline.run_quality(cfg)
        pipeline.run_research(cfg)
        pipeline.run_validate(cfg)
        pipeline.run_report(cfg)
    print(f"[stage2] команда '{cmd}' завершена")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
