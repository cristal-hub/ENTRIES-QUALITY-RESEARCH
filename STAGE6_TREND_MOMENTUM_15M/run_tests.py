# -*- coding: utf-8 -*-
"""Запуск 30 автоматических тестов Stage 6 + теста причинности.

Запуск: py -3.11 run_tests.py
Лог: logs/tests.log. Код возврата 0 — все тесты пройдены.
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tests"))

TEST_ORDER = [
    ("T01", "test_indicators", "test_t01_sma_correct",
     "SMA рассчитывается правильно"),
    ("T02", "test_indicators", "test_t02_rsi_wilder_correct",
     "RSI (Уайлдер) рассчитывается правильно"),
    ("T03", "test_indicators", "test_t03_atr_wilder_correct",
     "ATR (Уайлдер) рассчитывается правильно"),
    ("T04", "test_indicators", "test_t04_adx_wilder_correct",
     "ADX (Уайлдер) рассчитывается правильно"),
    ("T05", "test_indicators", "test_t05_avg_volume_excludes_current",
     "Средний объём не включает текущую свечу"),
    ("T06", "test_execution", "test_t06_t07_entry_after_close_at_next_open",
     "Нет входа до закрытия сигнальной свечи; вход на следующем доступном открытии"),
    ("T08", "test_execution", "test_t08_t10_entry_costs",
     "Комиссия и проскальзывание покупки учтены"),
    ("T09", "test_execution", "test_t09_t11_exit_costs",
     "Комиссия и проскальзывание продажи учтены"),
    ("T12", "test_execution", "test_t12_sl_by_candle_low",
     "SL срабатывает по минимуму свечи"),
    ("T13", "test_execution", "test_t13_gap_through_sl_at_open",
     "Гэп через SL исполняется по доступной цене"),
    ("T14", "test_execution", "test_t14_tp_works",
     "TP работает корректно (в т.ч. гэп вверх)"),
    ("T15", "test_execution", "test_t15_sltp_simultaneous_conservative_sl",
     "При одновременном SL/TP действует консервативное правило"),
    ("T17", "test_execution", "test_t17_updated_stop_active_from_next_candle",
     "Обновлённый стоп действует со следующей свечи"),
    ("T19", "test_execution", "test_t19_no_negative_cash",
     "Нет отрицательного денежного остатка"),
    ("T20", "test_execution", "test_t20_quantity_lot_multiple",
     "Количество акций кратно размеру лота"),
    ("T21", "test_execution", "test_t21_no_two_simultaneous_positions",
     "Нет двух одновременных позиций; повторные сигналы не исполняются"),
    ("T22", "test_execution", "test_t22_no_overnight",
     "Нет переноса позиции через ночь"),
    ("T28", "test_execution", "test_t28_rerun_identical",
     "Повторный запуск даёт идентичный результат"),
    ("T29", "test_execution", "test_t29_t30_journal_cash_consistency",
     "Журнал сделок согласуется с итоговым капиталом"),
    ("T30", "test_execution", "test_t29_t30_journal_cash_consistency",
     "Итоговый PnL согласуется с денежным балансом"),
    ("T16", "test_risk", "test_t16_stop_never_decreases",
     "Стоп никогда не снижается"),
    ("T18", "test_risk", "test_t18_breakeven_covers_costs",
     "Breakeven учитывает комиссии и проскальзывание"),
    ("R01", "test_risk", "test_variants_initialization",
     "Инициализация вариантов A/B/C/D корректна"),
    ("R02", "test_risk", "test_variant_d_be_and_trailing_activation",
     "Вариант D: BE при +1R, трейлинг при +1.5R"),
    ("R03", "test_risk", "test_variant_a_atr_trail_activation_after_positive_move",
     "Вариант A: ATR-трейлинг активируется после положительного движения"),
    ("R04", "test_risk", "test_variant_c_trail_only_up",
     "Вариант C: трейлинг только вверх"),
    ("T23", "test_metrics", "test_t23_profit_factor_by_sums",
     "PF рассчитывается по суммам прибыли и убытков"),
    ("T24", "test_metrics", "test_t24_drawdown_from_equity",
     "Просадка рассчитывается по equity"),
    ("M03", "test_metrics", "test_metrics_misc",
     "Прочие метрики (win rate, expectancy, серии, издержки)"),
    ("T25", "test_causality", "test_indicator_causality",
     "Индикаторы не используют будущие данные (причинность)"),
    ("T25b", "test_causality", "test_engine_causality",
     "Изменение будущих свечей не меняет прошлые сигналы и сделки (причинность)"),
    ("T27", "test_splits", "test_t27_splits_disjoint_contiguous",
     "Границы IS/validation/OOS не пересекаются"),
    ("T26", "test_indicators", "test_t26_incomplete_candles_excluded",
     "Неполные свечи исключаются"),
    ("W01", "test_indicators", "test_warmup_gate",
     "Прогрев индикаторов до валидности всех индикаторов"),
    ("E01", "test_execution", "test_entry_cancelled_near_session_end",
     "Вход у конца сессии отменяется"),
]


def main() -> int:
    log_lines = ["# Stage 6 tests log", ""]
    passed, failed = 0, []
    for tid, mod, func, desc in TEST_ORDER:
        try:
            m = __import__(mod)
            fn = getattr(m, func)
        except Exception:
            log_lines.append(f"[IMPORT-FAIL] {mod}: {traceback.format_exc()}")
            failed.append((tid, mod, func, "import error"))
            continue
        t0 = time.time()
        try:
            fn()
            dt = time.time() - t0
            log_lines.append(f"PASS {tid} {mod}.{func} — {desc} ({dt:.2f}s)")
            passed += 1
        except AssertionError as e:
            log_lines.append(f"FAIL {tid} {mod}.{func} — {desc}")
            log_lines.append(f"     AssertionError: {e}")
            failed.append((tid, mod, func, str(e)))
        except Exception:
            log_lines.append(f"ERROR {tid} {mod}.{func} — {desc}")
            log_lines.append("     " + traceback.format_exc().replace("\n", "\n     "))
            failed.append((tid, mod, func, "exception"))
    log_lines.append("")
    log_lines.append(f"Итого: пройдено {passed}, ошибок {len(failed)} "
                     f"(вызовов тестов: {len(TEST_ORDER)})")
    for tid, mod, func, msg in failed:
        log_lines.append(f"  FAILED: {tid} {mod}.{func}: {msg[:200]}")
    out = ROOT / "logs" / "tests.log"
    out.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\n".join(log_lines))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
