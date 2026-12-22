# -*- coding: utf-8 -*-
"""Точка входа Stage 5: Multi-Timeframe Intraday Discovery (VKCO).

Запуск (Windows / PowerShell / Python 3.11):
    py -3.11 run_stage5.py                # полный пайплайн: расчёты, отчёты, графики
    py -3.11 run_stage5.py --tests        # только автотесты
    py -3.11 run_stage5.py --data path    # нестандартный путь к 5m свечам
    py -3.11 run_stage5.py --quick        # без графиков (быстро)

Данные по умолчанию: data/raw/VKCO_5m.csv (относительно корня проекта).
"""
import argparse
import os
import sys
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def run_tests():
    """Запуск unittest-набора; возвращает текст результатов."""
    import io
    import unittest
    buf = io.StringIO()
    loader = unittest.TestLoader()
    suite = loader.discover(os.path.join(ROOT, "tests"), pattern="test_stage5.py")
    runner = unittest.TextTestRunner(stream=buf, verbosity=2)
    result = runner.run(suite)
    ok = result.wasSuccessful()
    summary = (f"Ran {result.testsRun} tests. OK" if ok else
               f"Ran {result.testsRun} tests. FAILURES: {len(result.failures)} ERRORS: {len(result.errors)}")
    return buf.getvalue() + "\n" + summary, ok


def main():
    ap = argparse.ArgumentParser(description="Stage 5: Multi-Timeframe Intraday Discovery")
    ap.add_argument("--data", default=None, help="путь к CSV с 5m свечами")
    ap.add_argument("--config", default=None, help="путь к конфигу JSON")
    ap.add_argument("--tests", action="store_true", help="запустить только автотесты")
    ap.add_argument("--quick", action="store_true", help="без графиков")
    args = ap.parse_args()

    if args.tests:
        text, ok = run_tests()
        print(text)
        sys.exit(0 if ok else 1)

    from src.stage5.common import load_config
    cfg = load_config(args.config)
    if args.data:
        cfg["data"]["path"] = args.data

    prev = {}
    for label, p in [("stage3_source", "data/stage3/source_VKCO_5m.csv")]:
        if os.path.exists(p):
            prev[label] = p

    from src.stage5.pipeline import run_pipeline
    R = run_pipeline(cfg, prev_samples=prev)

    from src.stage5.reporting import write_all_reports
    test_text, test_ok = run_tests()
    jr = write_all_reports(R, "reports/stage5", "results/stage5", test_text=test_text)

    charts = []
    if not args.quick:
        from src.stage5.charts import write_all_charts
        charts = write_all_charts(R, "charts/stage5")

    print("\n=== ИТОГИ STAGE 5 ===")
    print(f"Отчёты: reports/stage5 ({len(os.listdir('reports/stage5'))} файлов)")
    print(f"Результаты CSV: results/stage5 ({len(os.listdir('results/stage5'))} файлов)")
    print(f"Графики: charts/stage5 ({len(charts)} PNG)")
    print(f"Автотесты: {'OK' if test_ok else 'ЕСТЬ СБОИ'}")
    sel = R.variant_summary
    best = sel[(sel['split'] == 'ALL')].sort_values('net_pnl', ascending=False).iloc[0]
    print(f"Лучший кандидат: {best['candidate_id']} ({best['variant']}), net {best['net_pnl']:,.0f} RUB, PF {best['profit_factor']:.2f}")
    print("Полный вывод: reports/stage5/STAGE5_FINAL_CONCLUSION.md")


if __name__ == "__main__":
    main()
