# Воспроизведение расчётов Stage 3.1 + Stage 4

## Требования

- Python 3.12, зависимости: `pip install -r requirements.txt` (numpy, pandas, scipy, pyarrow,
  scikit-learn — те же, что для Stage 1-3).
- Исходные данные: `data/stage3/source_VKCO_5m.csv` (копия `VKCO_5m.csv` Stage 2, не изменяется).
  SHA256 обязан совпадать с `data/raw/meta_5m.json` (ключ `csv_sha256`):
  `5ed41de0eb5e203c2682adc9a32c61a2c99a5798eb4af5a1af489ce81571de3e`.
- Кэш Stage 3: `data/stage3/panel_5m.parquet`, `features.parquet`, `splits.parquet`
  (созданы пайплайном Stage 3; если отсутствуют — сначала выполните `python stage3_run.py`).

## Порядок запуска (воспроизведение за ~2 минуты на 8 ГБ RAM)

```bash
# 0) проверка исходных данных (SHA256, дубликаты, сессии, пропуски, покрытие)
python scripts_s31/check_source.py          # -> data/stage3_1/source_check.json, data/stage4/

# 1) Stage 3.1: события, контрольные группы, признаки, симуляция сделок, отчёты
python stage3_1_run.py                       # -> reports/vkco_stage3_1/ (7 файлов), data/stage3_1/

# 2) Stage 4: свинги, импульсы, откаты, продажи, объём, H1-H5, кандидаты, отчёты
python stage4_run.py                         # -> reports/vkco_price_structure_stage4/ (13 файлов), data/stage4/

# 3) сводка двух этапов (раздел 24 ТЗ)
python scripts_s31/make_summary.py           # -> reports/STAGE_3_1_AND_4_SUMMARY.md

# 4) автотесты (10 обязательных проверок раздела 26 ТЗ: 24 теста в двух файлах
#    + 30 ранее существовавших)
python -m pytest tests/ -v

# 5) проверки честности
python check_secrets.py                      # отсутствие токенов/ключей
python verify_causality.py                   # каузальность признаков Stage 3 (основа панели)
```

## Конфигурации (все пороги зафиксированы ДО расчёта результатов)

- `config_stage3_1.json` — определение события (bo_low_20/bo_low_40), классы исходов,
  издержки, контрольные группы, критерии завершения.
- `config_stage4.json` — зигзаг, импульсы, откаты, резкие продажи, объём, H1-H5,
  меню кандидатов, издержки, контроль.

## Идентификаторы экспериментов

| ID | Что | Команда | Результат |
| --- | --- | --- | --- |
| S31-20261222-a | Stage 3.1 (полный прогон) | `python stage3_1_run.py` | `reports/vkco_stage3_1/`, `data/stage3_1/stage31_done.json` |
| S4-20261222-a | Stage 4 (полный прогон) | `python stage4_run.py` | `reports/vkco_price_structure_stage4/`, `data/stage4/stage4_done.json` |
| S31-20261222-check | проверка источника | `python scripts_s31/check_source.py` | `data/stage3_1/source_check.json` |
| SUM-20261222-a | сводка | `python scripts_s31/make_summary.py` | `reports/STAGE_3_1_AND_4_SUMMARY.md` |
| TEST-20261222-a | автотесты | `python -m pytest tests/` | 54 passed |

Seed всех случайных процессов (bootstrap, контроль): 42 (конфиги), детерминированность
проверяется тестом `test_same_seed_same_result`.

## Замечания по воспроизводимости

- Данные не скачиваются повторно и не модифицируются; старые отчёты Stage 1-3 не перезаписываются.
- Пайплайны детерминированы при фиксированном seed; результаты прогона от прогона не меняются.
- Файлы > 25 МБ в архиве разбиты на части (см. архив поставки).
