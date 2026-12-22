# -*- coding: utf-8 -*-
"""VKCO ENTRY RESEARCH — точка входа.

Запуск на Windows (Python 3.11):
    py -3.11 run_research.py download
    py -3.11 run_research.py validate
    py -3.11 run_research.py features
    py -3.11 run_research.py study
    py -3.11 run_research.py combinations
    py -3.11 run_research.py verify
    py -3.11 run_research.py report
    py -3.11 run_research.py all

Дополнительно:
    py -3.11 run_research.py tests      — модульные тесты (без сети)
    py -3.11 run_research.py --force all — пересчитать всё с нуля
    py -3.11 run_research.py --config config.sandbox.json all — другой конфиг

Каждый этап сохраняет промежуточные результаты в data/processed и отмечается
в manifest.json: завершённые этапы не пересчитываются без --force.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from src.util import load_json, save_json, paths, ensure_dirs  # noqa: E402

STAGE_ORDER = ["download", "validate", "features", "study", "combinations", "verify", "report"]


def load_config(path: Path) -> dict:
    cfg = load_json(path)
    if not cfg:
        raise SystemExit(f"Конфиг не найден: {path}")
    cfg["_config_path"] = str(path)
    return cfg


def config_hash(cfg: dict) -> str:
    core = {k: v for k, v in cfg.items() if not k.startswith("_")}
    blob = json.dumps(core, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.md5(blob).hexdigest()


def load_manifest() -> dict:
    return load_json(paths()["processed"] / "manifest.json", default={"stages": {}})


def mark_done(stage: str, h: str, outputs: list) -> None:
    m = load_manifest()
    m.setdefault("stages", {})[stage] = {
        "config_hash": h,
        "done": True,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "outputs": [str(o) for o in outputs],
    }
    save_json(paths()["processed"] / "manifest.json", m)


def stage_done(stage: str, h: str) -> bool:
    m = load_manifest()
    st = m.get("stages", {}).get(stage)
    return bool(st and st.get("done") and st.get("config_hash") == h)


def run_stage(stage: str, cfg: dict, force: bool) -> None:
    h = config_hash(cfg)
    if stage_done(stage, h) and not force:
        print(f"[{stage}] этап уже выполнен на этом конфиге — пропуск (--force пересчитает).")
        return
    t0 = time.time()
    if stage == "download":
        from src.data_loader import run as fn
    elif stage == "validate":
        from src.data_validation import run as fn
    elif stage == "features":
        from src.features import run as fn
    elif stage == "study":
        from src.signal_search import run_study as fn
    elif stage == "combinations":
        from src.signal_search import run_combinations as fn
    elif stage == "verify":
        from src.validation import run as fn
    elif stage == "report":
        from src.reporting import run as fn
    else:
        raise SystemExit(f"Неизвестный этап: {stage}")
    outputs = fn(cfg)
    mark_done(stage, h, outputs or [])
    print(f"[{stage}] готово за {time.time() - t0:.1f} c")


def run_tests() -> int:
    tests_dir = ROOT / "tests"
    sys.path.insert(0, str(tests_dir))
    suite = unittest.defaultTestLoader.discover(str(tests_dir), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="VKCO ENTRY RESEARCH")
    ap.add_argument("stage", choices=STAGE_ORDER + ["all", "tests"], help="этап выполнения")
    ap.add_argument("--config", default=str(ROOT / "config.json"), help="путь к config.json")
    ap.add_argument("--force", action="store_true", help="пересчитать этап даже если он завершён")
    args = ap.parse_args()

    ensure_dirs()
    if args.stage == "tests":
        sys.exit(run_tests())

    cfg = load_config(Path(args.config))
    h = config_hash(cfg)
    print(f"Проект: VKCO-ENTRY-RESEARCH | инструмент {cfg['symbol']} | ТФ {cfg['timeframe']} | конфиг {args.config} (hash {h[:8]})")

    if args.stage == "all":
        stages = STAGE_ORDER
    else:
        stages = [args.stage]

    for st in stages:
        run_stage(st, cfg, args.force)
    print("Готово.")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
