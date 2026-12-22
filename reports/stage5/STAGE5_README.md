# STAGE5_README — навигация по отчётам Stage 5

Проект: ENTRIES-QUALITY-RESEARCH, этап 5 «Multi-Timeframe Intraday Discovery» (VKCO).

| Файл | Содержание |
|---|---|
| STAGE5_DATA_QUALITY.md | Качество 5m данных, календарь, синтетика выходных, сравнение выборок |
| STAGE5_AGGREGATION.md | Правила 5m -> 15m/30m/1H, сегменты, причинная доступность |
| STAGE5_MARKET_STRUCTURE.md | Статистика баров ТФ, MFE/MAE, возвраты к исходной цене |
| STAGE5_MOVEMENT_DISTRIBUTION.md | Масштаб движений 0.3-3%, время, MAE до цели, свежие движения |
| STAGE5_HYPOTHESES.md | H1-H8: события, контроли, uplift, вердикты |
| STAGE5_MARKET_REGIMES.md | Режимы и их связь с исходами |
| STAGE5_MULTITIMEFRAME.md | Конфигурации контекст/сигнал, фильтр H7 |
| STAGE5_CANDIDATES.md | 12 кандидатов, формальные правила, варианты сопровождения |
| STAGE5_FINANCIAL_RESULTS.md | Финансовые итоги по сплитам, риск-сайзинг, причины выхода |
| STAGE5_COST_SENSITIVITY.md | 4 сценария издержек |
| STAGE5_ENTRY_QUALITY.md | MFE/MAE после входа, диагностика проблем |
| STAGE5_WALK_FORWARD.md | 6 окон, каузальный выбор вариантов, стабильность |
| STAGE5_STATISTICAL_VALIDATION.md | Протокол: bootstrap, FDR, размеры эффектов |
| STAGE5_TEST_RESULTS.md | Фактический прогон автотестов |
| STAGE5_FINAL_CONCLUSION.md | Главный вывод + сводная таблица |

Данные: results/*.csv; графики: charts/. Полный журнал сделок: results/trade_journal.csv.
Воспроизведение: `py -3.11 run_stage5.py` (см. корневой README.md).