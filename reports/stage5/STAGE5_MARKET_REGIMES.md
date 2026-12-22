# STAGE5_MARKET_REGIMES — режимы рынка

Причинная классификация (ТЗ п.7), только закрытые бары ТФ:
- тренд: наклон SMA20 за 5 баров / ATR (>= +0.3 - вверх, <= -0.3 - вниз, иначе боковик);
- волатильность: ATR / скользящее среднее ATR(100) (>= 1.3 - высокая, <= 0.75 - низкая);
- режимы пересекаются: `trend_up+high_vol` и т.п.

## Распределение режимов (15m бары)

| Режим | Баров | Доля |
|---|---|---|
| range+normal_vol | 7266 | 21.7% |
| trend_down+normal_vol | 6924 | 20.7% |
| trend_up+normal_vol | 5754 | 17.2% |
| range+low_vol | 3031 | 9.0% |
| trend_down+low_vol | 2348 | 7.0% |
| trend_up+high_vol | 2286 | 6.8% |
| trend_up+low_vol | 2249 | 6.7% |
| trend_down+high_vol | 2104 | 6.3% |
| range+high_vol | 1519 | 4.5% |
| trend_down+unknown | 25 | 0.1% |
| unknown+unknown | 11 | 0.0% |
| range+unknown | 8 | 0.0% |
| trend_up+unknown | 4 | 0.0% |

## Как режимы связаны с исходами гипотез

Статистика исходов (ret 60 мин от входа, успех +0.8%/-0.4%) по режимам для ключевых семей:

| Семья | ТФ | Направление | Режим | Событий | ret60 | Успех |
|---|---|---|---|---|---|---|
| H1_impulse_pullback | 15m | up | trend_up+normal_vol | 128 | 0.011% | 18.8% |
| H1_impulse_pullback | 15m | up | range+normal_vol | 89 | 0.022% | 20.2% |
| H1_impulse_pullback | 15m | up | trend_down+normal_vol | 89 | 0.018% | 15.7% |
| H1_impulse_pullback | 15m | up | trend_up+low_vol | 61 | -0.020% | 11.5% |
| H1_impulse_pullback | 15m | up | range+low_vol | 51 | 0.049% | 11.8% |
| H1_impulse_pullback | 15m | up | trend_up+high_vol | 48 | -0.006% | 25.0% |
| H2_range_breakout | 15m | up | range+normal_vol | 49 | -0.026% | 20.4% |
| H2_range_breakout | 15m | up | trend_up+low_vol | 48 | 0.065% | 14.6% |
| H2_range_breakout | 15m | up | range+low_vol | 44 | -0.128% | 4.5% |
| H2_range_breakout | 15m | up | trend_down+normal_vol | 44 | -0.041% | 25.0% |
| H2_range_breakout | 15m | up | trend_up+normal_vol | 41 | 0.004% | 24.4% |
| H2_range_breakout | 15m | up | trend_down+low_vol | 32 | -0.021% | 6.2% |
| H5_capitulation | 15m | up | trend_down+normal_vol | 639 | -0.018% | 22.1% |
| H5_capitulation | 15m | up | range+normal_vol | 422 | -0.027% | 17.8% |
| H5_capitulation | 15m | up | trend_down+high_vol | 221 | -0.012% | 23.5% |
| H5_capitulation | 15m | up | trend_down+low_vol | 183 | 0.002% | 15.3% |
| H5_capitulation | 15m | up | trend_up+normal_vol | 159 | 0.022% | 18.9% |
| H5_capitulation | 15m | up | range+low_vol | 133 | -0.029% | 12.0% |
| H5_capitulation | 15m | up | range+high_vol | 83 | -0.043% | 25.3% |
| H5_capitulation | 15m | up | trend_up+high_vol | 65 | -0.200% | 26.2% |
| H5_capitulation | 15m | up | trend_up+low_vol | 59 | -0.060% | 8.5% |
| H8_vol_expansion | 15m | up | range+normal_vol | 214 | -0.014% | 25.2% |
| H8_vol_expansion | 15m | up | trend_up+normal_vol | 169 | -0.035% | 24.3% |
| H8_vol_expansion | 15m | up | trend_down+normal_vol | 118 | -0.039% | 22.9% |
| H8_vol_expansion | 15m | up | trend_up+high_vol | 94 | -0.096% | 26.6% |
| H8_vol_expansion | 15m | up | range+low_vol | 70 | -0.070% | 15.7% |
| H8_vol_expansion | 15m | up | range+high_vol | 66 | -0.025% | 31.8% |
| H8_vol_expansion | 15m | up | trend_up+low_vol | 63 | -0.000% | 15.9% |
| H8_vol_expansion | 15m | up | trend_down+high_vol | 44 | -0.014% | 38.6% |
| H8_vol_expansion | 15m | up | trend_down+low_vol | 34 | -0.017% | 11.8% |

Вывод: ни один режим не даёт устойчиво положительного исхода после издержек; наибольшие
средние исходы наблюдаются в `trend_up+normal_vol`, однако различия между режимами
малы по сравнению с издержками 0.14% на круг. Использование режимов как фильтров
рассмотрено в STAGE5_MULTITIMEFRAME.md (H7).