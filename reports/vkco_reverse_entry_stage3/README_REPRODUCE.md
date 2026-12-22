# README_REPRODUCE — как воспроизвести Stage 3

```bash
# 1) полная пересборка (подготовка данных -> признаки -> события -> гипотезы -> ML -> кандидаты)
python stage3_run.py

# 2) с использованием кэша промежуточных шагов
python stage3_run.py --resume

# 3) проверка отсутствия заглядывания в будущее (пересчёт признаков на префиксах истории)
python verify_causality.py

# 4) проверка отсутствия секретов в публикуемых файлах
python check_secrets.py
```

Требования: Python 3.12, pandas, numpy, scipy, scikit-learn, pyarrow (requirements.txt в корне репозитория).
Конфигурация всех сеток и порогов: `config_stage3.json` — зафиксирована ДО расчёта результатов.
Данные: `data/stage3/source_VKCO_5m.csv` — копия канонического `data/raw/VKCO_5m.csv` Stage 2
(SHA256 5ed41de0... сверяется при запуске; история повторно не скачивается).

Ключевые скрипты:
- `src/stage3/core.py` — сессионный фильтр, календарь, 15m/30m, сплиты IS/VAL/OOS + embargo;
- `src/stage3/indicators.py` — каузальные индикаторы (ядро перенесено из Stage 2, покрыто тестами);
- `src/stage3/features.py` — матрица признаков (семейства ТЗ разделов 7-8) + MTF-контекст;
- `src/stage3/labels.py` — исходы: 9 горизонтов, MFE/MAE, сетка TP/SL, консервативный стоп, внутридневность;
- `src/stage3/events.py` — каталог восходящих движений и классификация типов;
- `src/stage3/stats.py` — издержки, контроль, MWU, кластерная t, BH-FDR, bootstrap по дням, последовательная торговля;
- `src/stage3/hypotheses.py` — протокол оценки гипотез IS/VAL/OOS;
- `src/stage3/steps_a.py` — одиночные признаки, предвестники, сценарии A-J, MTF;
- `src/stage3/sequences.py` — n-граммные последовательности;
- `src/stage3/steps_b.py` — комбинации (ограниченный перебор) и ML-блок;
- `src/stage3/robustness.py` — устойчивость, последовательная торговля, примеры сделок.

Полная методология: METHODOLOGY.md. Все отчёты: reports/vkco_reverse_entry_stage3/.
