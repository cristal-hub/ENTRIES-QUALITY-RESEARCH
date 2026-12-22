# STAGE6_TREND_MOMENTUM_15M

Исследование торговой гипотезы (Trend Momentum 15M) на реальных данных VKCO MOEX через официальный API Т-Инвестиций. Только рыночные методы API; токен передаётся исключительно через переменную окружения `T_INVEST_TOKEN` и не хранится в файлах проекта.

## Запуск (Windows PowerShell, Python 3.11)

```powershell
py -3.11 -m pip install -r requirements.txt
$env:T_INVEST_TOKEN = "<токен>"   # только чтение рыночных данных
py -3.11 download_candles.py        # загрузка/докачка свечей 15m и 5m
py -3.11 run_tests.py               # 30 автотестов + тест причинности
py -3.11 run_stage6.py              # исследование + отчёты
py -3.11 run_stage6.py --download --test --research   # единый запуск
```

Повторный запуск не скачивает уже сохранённые данные без необходимости (докачивается только хвост после последней сохранённой свечи).

## Фактические данные

- 15m: 53760 свечей, 2024-12-20 07:00:00 .. 2026-12-22 21:00:00 MSK (731 торговых дней)
- 5m: 151174 свечей, 2024-12-20 07:00:00 .. 2026-12-22 21:20:00 MSK (731 торговых дней)
- Время в CSV — ISO 8601 с поясом MSK (+03:00); колонка is_complete=1 для всех сохранённых свечей (незавершённые отброшены при загрузке).

## Структура

```
STAGE6_TREND_MOMENTUM_15M/
    README.md, requirements.txt, config.json
    download_candles.py, run_stage6.py, run_tests.py
    src/   indicators.py signals.py execution.py risk_management.py
           metrics.py validation.py robustness.py entry_quality.py
           tinvest_client.py
    tests/ test_indicators.py test_execution.py test_risk.py
           test_metrics.py test_causality.py test_splits.py
    data/raw/  VKCO_15m.csv VKCO_5m.csv instrument_meta.json ...
    reports/   DATA_QUALITY_REPORT.md STRATEGY_SPECIFICATION.md
               STAGE6_MAIN_REPORT.md EXECUTION_DIAGNOSTICS.md
               ROBUSTNESS_REPORT.md FINAL_CONCLUSIONS.md
    results/   summary_all.csv summary_by_split.csv monthly_results.csv
               trades.csv signal_quality.csv filter_comparison.csv
               walk_forward.csv bootstrap_results.csv equity_curve.csv
               stop_history_E5_A.csv
    logs/      run.log tests.log download.log
```

## Главные отчёты

- reports/STAGE6_MAIN_REPORT.md — 16 разделов ТЗ п.15 + таблица 24 комбинаций
- reports/FINAL_CONCLUSIONS.md — прямые ответы на 10 вопросов + итоговый статус
- reports/ROBUSTNESS_REPORT.md — OOS, walk-forward, bootstrap, месяцы, сессии
- reports/EXECUTION_DIAGNOSTICS.md — повторные сигналы, гэпы, SL+TP, история стопов
- reports/DATA_QUALITY_REPORT.md — качество данных и сверка 5m->15m
- reports/STRATEGY_SPECIFICATION.md — правила, зафиксированные до прогона
