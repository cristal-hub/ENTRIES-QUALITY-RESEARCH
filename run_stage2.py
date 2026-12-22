# -*- coding: utf-8 -*-
"""VKCO ENTRY RESEARCH — Stage 2 (5-минутные свечи, T-Invest API sandbox).

Запуск (Linux/Windows):
    python run_stage2.py download      :: загрузка 5m свечей из песочницы (нужен TINVEST_SANDBOX_TOKEN)
    python run_stage2.py diagnose      :: диагностический тест истории (раздел 3 ТЗ)
    python run_stage2.py validate      :: контроль качества -> DATA_QUALITY_VKCO_5M.md
    python run_stage2.py prepare       :: исследовательская панель (будни)
    python run_stage2.py features      :: индикаторы + признаки + разметка (без look-ahead)
    python run_stage2.py study         :: одиночные индикаторы на train (60%)
    python run_stage2.py combinations  :: гипотезы A-H + сетка устойчивости
    python run_stage2.py verify        :: train/val/test, walk-forward, выходы, примеры сделок
    python run_stage2.py report        :: отчёты reports/vkco_5m_stage2/
    python run_stage2.py all           :: полный цикл (кроме download/diagnose — они требуют токен)

Каждый этап сохраняет промежуточные результаты и отмечается в manifest.json;
завершённые этапы не пересчитываются (флаг --force).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from src.util import ensure_dirs, load_json, paths, save_json  # noqa: E402

STAGES = ["prepare", "features", "study", "combinations", "verify", "report"]


def load_config() -> dict:
    cfg = load_json(ROOT / "config_5m.json")
    if not cfg:
        raise SystemExit("config_5m.json не найден")
    return cfg


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.md5(blob).hexdigest()[:12]


def manifest_path() -> Path:
    return paths()["processed"] / "manifest_stage2.json"


def load_manifest() -> dict:
    return load_json(manifest_path(), default={}) or {}


def mark_stage(name: str, cfg: dict, extras: dict | None = None) -> None:
    m = load_manifest()
    m[name] = {"config_hash": config_hash(cfg), "finished_at": str(paths()["processed"].stat().st_mtime)}
    if extras:
        m[name].update(extras)
    save_json(manifest_path(), m)


def stage_done(name: str, cfg: dict) -> bool:
    m = load_manifest()
    return m.get(name, {}).get("config_hash") == config_hash(cfg)


def run_stage(name: str, cfg: dict, force: bool) -> bool:
    if stage_done(name, cfg) and not force:
        print(f"[stage2] {name}: уже выполнено (пропуск, --force для пересчёта)")
        return True
    ensure_dirs()
    t0 = __import__("time").time()
    print(f"[stage2] === {name} ===", flush=True)
    if name == "prepare":
        import src.prepare_5m as mod
        rc = mod.main()
        if rc != 0:
            return False
    elif name == "features":
        import src.features as mod
        mod.run(cfg)
    elif name == "study":
        import src.signal_search as mod
        mod.run_study(cfg)
    elif name == "combinations":
        import src.signal_search as mod
        mod.run_combinations(cfg)
    elif name == "verify":
        import src.validation as mod
        mod.run(cfg)
    elif name == "report":
        import src.reporting_5m as mod
        mod.run(cfg)
    mark_stage(name, cfg)
    print(f"[stage2] === {name}: готово за {__import__('time').time() - t0:.1f}s ===", flush=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="VKCO 5m Stage 2")
    ap.add_argument("stages", nargs="+", help="диагностика/загрузка/проверка/подготовка/анализ признаков/исследование/комбинации/проверка/отчёт/все")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--include-weekends", action="store_true", help="включить выходные сессии в панель")
    args = ap.parse_args()
    cfg = load_config()
    todo = args.stages
    if "all" in todo:
        todo = STAGES
    # внеоркестровые этапы с токеном
    if "download" in todo or "diagnose" in todo or "validate" in todo:
        for name in todo:
            if name == "download":
                import src.download_5m as mod
                rc = mod.main()
                if rc != 0:
                    return rc
            elif name == "diagnose":
                import src.diagnostic as mod
                rc = mod.main()
                if rc != 0:
                    return rc
            elif name == "validate":
                import src.validate_5m as mod
                rc = mod.main()
                if rc != 0:
                    print("[stage2] validate: есть критические проблемы — исследование не запускается")
                    return rc
        remaining = [s for s in todo if s in ("download", "diagnose", "validate")]
        todo = [s for s in todo if s not in remaining]
    for name in todo:
        if name not in STAGES:
            print(f"[stage2] неизвестный этап: {name}; доступно: {STAGES} + download/diagnose/validate")
            return 1
    try:
        if args.include_weekends:
            cfg["weekdays_only"] = False
        for name in todo:
            if not run_stage(name, cfg, args.force):
                print(f"[stage2] этап {name} завершился ошибкой")
                return 1
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
