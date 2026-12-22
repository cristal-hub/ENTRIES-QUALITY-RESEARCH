# RATINGS — 10 независимых рейтингов Stage 3 (ТЗ раздел 21)

Рейтинги намеренно не объединены в один скор. Внимание: у большинства лидеров чистая доходность после
издержек отрицательна (категория C) — рейтинг показывает «наименьшее зло» и потенциально интересные
для дальнейшего исследования механики, а не готовые стратегии. OOS не является полностью независимым.

### 1. Лучшие по чистой доходности (IS+VAL)
Критерий: mean_net_isval. чистая средняя доходность на IS+VAL
1. `seq_event_flags_3g_VgVXB` (sequence, n_isval=60, net_isval=0.071%, uplift=0.175%, категория D)
2. `PAIR_turn_up_hma_100+mtf15_rsi_gt_60` (combo, n_isval=92, net_isval=0.017%, uplift=0.105%, категория D)
3. `PAIR_turn_up_hma_100+cross_up_hma_20_50` (combo, n_isval=63, net_isval=0.005%, uplift=0.210%, категория D)
4. `PAIR_cross_up_hma_20_50+rebound_ema_50` (combo, n_isval=86, net_isval=-0.049%, uplift=0.135%, категория C)
5. `PAIR_mtf15_rsi_gt_60+rebound_ema_50` (combo, n_isval=97, net_isval=-0.066%, uplift=0.086%, категория C)
6. `PAIR_atr7_ratio_hi+rebound_ema_50` (combo, n_isval=279, net_isval=-0.071%, uplift=0.111%, категория B)
7. `E3_impulse_fade` (scenario, n_isval=1000, net_isval=-0.077%, uplift=0.067%, категория C)
8. `TRIPLE_st_flip_up_10_3_0+atr7_ratio_hi+psar_flip_up` (combo, n_isval=81, net_isval=-0.084%, uplift=0.069%, категория C)
9. `PAIR_st_flip_up_10_3_0+cross_up_hma_20_50` (combo, n_isval=71, net_isval=-0.088%, uplift=0.079%, категория C)
10. `MTF9_30dn_15oversold_5rev` (mtf, n_isval=372, net_isval=-0.088%, uplift=0.074%, категория C)

### 2. Лучшие по преимуществу над контролем
Критерий: uplift_isval. uplift к сопоставимому контролю
1. `PAIR_turn_up_hma_100+cross_up_hma_20_50` (combo, n_isval=63, net_isval=0.005%, uplift=0.210%, категория D)
2. `seq_event_flags_3g_VgVXB` (sequence, n_isval=60, net_isval=0.071%, uplift=0.175%, категория D)
3. `PAIR_cross_up_hma_20_50+rebound_ema_50` (combo, n_isval=86, net_isval=-0.049%, uplift=0.135%, категория C)
4. `PAIR_atr7_ratio_hi+rebound_ema_50` (combo, n_isval=279, net_isval=-0.071%, uplift=0.111%, категория B)
5. `PAIR_turn_up_hma_100+mtf15_rsi_gt_60` (combo, n_isval=92, net_isval=0.017%, uplift=0.105%, категория D)
6. `PAIR_mtf15_rsi_gt_60+rebound_ema_50` (combo, n_isval=97, net_isval=-0.066%, uplift=0.086%, категория C)
7. `PAIR_st_flip_up_10_3_0+cross_up_hma_20_50` (combo, n_isval=71, net_isval=-0.088%, uplift=0.079%, категория C)
8. `MTF9_30dn_15oversold_5rev` (mtf, n_isval=372, net_isval=-0.088%, uplift=0.074%, категория C)
9. `PAIR_atr7_ratio_hi+psar_flip_up` (combo, n_isval=416, net_isval=-0.103%, uplift=0.072%, категория C)
10. `TRIPLE_st_flip_up_10_3_0+atr7_ratio_hi+psar_flip_up` (combo, n_isval=81, net_isval=-0.084%, uplift=0.069%, категория C)

### 3. Лучшие по устойчивости
Критерий: month_pos_share. доля месяцев с положительной средней чистой доходностью
1. `PAIR_cross_up_hma_20_50+rebound_ema_50` (combo, n_isval=86, net_isval=-0.049%, uplift=0.135%, категория C)
2. `PAIR_turn_up_hma_100+cross_up_hma_20_50` (combo, n_isval=63, net_isval=0.005%, uplift=0.210%, категория D)
3. `PAIR_turn_up_hma_100+mtf15_rsi_gt_60` (combo, n_isval=92, net_isval=0.017%, uplift=0.105%, категория D)
4. `TRIPLE_turn_up_hma_100+atr21_expanding+atr7_ratio_hi` (combo, n_isval=121, net_isval=-0.125%, uplift=0.068%, категория C)
5. `TRIPLE_st_flip_up_10_3_0+atr7_ratio_hi+psar_flip_up` (combo, n_isval=81, net_isval=-0.084%, uplift=0.069%, категория C)
6. `seq_event_flags_3g_VgVXB` (sequence, n_isval=60, net_isval=0.071%, uplift=0.175%, категория D)
7. `PAIR_turn_dn_sma_100+atr21_expanding` (combo, n_isval=217, net_isval=-0.124%, uplift=0.032%, категория C)
8. `TRIPLE_turn_up_hma_100+atr14_expanding+atr7_ratio_hi` (combo, n_isval=140, net_isval=-0.123%, uplift=0.012%, категория C)
9. `PAIR_atr14_expanding+turn_dn_sma_100` (combo, n_isval=243, net_isval=-0.128%, uplift=0.033%, категория C)
10. `PAIR_st_flip_up_10_3_0+atr7_ratio_hi` (combo, n_isval=213, net_isval=-0.108%, uplift=0.051%, категория C)

### 4. Лучшие по Profit Factor
Критерий: profit_factor_isval. PF по чистым сделкам IS+VAL
1. `seq_event_flags_3g_VgVXB` (sequence, n_isval=60, net_isval=0.071%, uplift=0.175%, категория D)
2. `PAIR_turn_up_hma_100+mtf15_rsi_gt_60` (combo, n_isval=92, net_isval=0.017%, uplift=0.105%, категория D)
3. `PAIR_turn_up_hma_100+cross_up_hma_20_50` (combo, n_isval=63, net_isval=0.005%, uplift=0.210%, категория D)
4. `E3_impulse_fade` (scenario, n_isval=1000, net_isval=-0.077%, uplift=0.067%, категория C)
5. `PAIR_cross_up_hma_20_50+rebound_ema_50` (combo, n_isval=86, net_isval=-0.049%, uplift=0.135%, категория C)
6. `PAIR_atr7_ratio_hi+rebound_ema_50` (combo, n_isval=279, net_isval=-0.071%, uplift=0.111%, категория B)
7. `PAIR_mtf15_rsi_gt_60+rebound_ema_50` (combo, n_isval=97, net_isval=-0.066%, uplift=0.086%, категория C)
8. `TRIPLE_st_flip_up_10_3_0+atr7_ratio_hi+psar_flip_up` (combo, n_isval=81, net_isval=-0.084%, uplift=0.069%, категория C)
9. `PAIR_atr14_expanding+mtf15_rsi_gt_60` (combo, n_isval=2611, net_isval=-0.096%, uplift=0.039%, категория C)
10. `PAIR_cross_up_hma_20_50+mtf15_rsi_gt_60` (combo, n_isval=234, net_isval=-0.096%, uplift=0.027%, категория C)

### 5. Лучшие по соотношению MFE/MAE
Критерий: mfe_isval. средний MFE (60 мин) при среднем MAE < 0
1. `E3_impulse_fade` (scenario, n_isval=1000, net_isval=-0.077%, uplift=0.067%, категория C)
2. `TRIPLE_st_flip_up_10_3_0+atr7_ratio_hi+psar_flip_up` (combo, n_isval=81, net_isval=-0.084%, uplift=0.069%, категория C)
3. `seq_event_flags_3g_VgVXB` (sequence, n_isval=60, net_isval=0.071%, uplift=0.175%, категория D)
4. `TRIPLE_st_flip_up_10_3_0+atr21_expanding+psar_flip_up` (combo, n_isval=62, net_isval=-0.133%, uplift=0.049%, категория C)
5. `PAIR_turn_up_hma_100+mtf15_rsi_gt_60` (combo, n_isval=92, net_isval=0.017%, uplift=0.105%, категория D)
6. `TRIPLE_st_flip_up_10_3_0+atr21_expanding+atr7_ratio_hi` (combo, n_isval=157, net_isval=-0.116%, uplift=0.041%, категория C)
7. `TRIPLE_turn_up_hma_100+atr14_expanding+atr7_ratio_hi` (combo, n_isval=140, net_isval=-0.123%, uplift=0.012%, категория C)
8. `TRIPLE_turn_up_hma_100+atr21_expanding+atr7_ratio_hi` (combo, n_isval=121, net_isval=-0.125%, uplift=0.068%, категория C)
9. `PAIR_st_flip_up_10_3_0+atr7_ratio_hi` (combo, n_isval=213, net_isval=-0.108%, uplift=0.051%, категория C)
10. `TRIPLE_atr14_expanding+st_flip_up_10_3_0+atr7_ratio_hi` (combo, n_isval=183, net_isval=-0.115%, uplift=0.031%, категория C)

### 6. Лучшие по количеству независимых событий
Критерий: n_is. число сигналов на IS среди гипотез с uplift > 0
1. `adx14_gt_20` (adx, n_isval=37886, net_isval=-0.137%, uplift=0.008%, категория C)
2. `slope_dn_ema_100` (ma_slope, n_isval=30073, net_isval=-0.144%, uplift=0.004%, категория C)
3. `slope_dn_wma_50` (ma_slope, n_isval=28821, net_isval=-0.141%, uplift=0.004%, категория C)
4. `slope_dn_hma_100` (ma_slope, n_isval=28377, net_isval=-0.138%, uplift=0.010%, категория C)
5. `slope_dn_sma_50` (ma_slope, n_isval=28833, net_isval=-0.142%, uplift=0.005%, категория C)
6. `slope_dn_ema_20` (ma_slope, n_isval=28408, net_isval=-0.139%, uplift=0.001%, категория C)
7. `slope_dn_hma_30` (ma_slope, n_isval=28011, net_isval=-0.138%, uplift=0.001%, категория C)
8. `slope_dn_wma_20` (ma_slope, n_isval=28156, net_isval=-0.137%, uplift=0.004%, категория C)
9. `slope_dn_hma_5` (ma_slope, n_isval=27715, net_isval=-0.136%, uplift=0.003%, категория C)
10. `slope_dn_hma_50` (ma_slope, n_isval=28034, net_isval=-0.137%, uplift=0.013%, категория C)

### 7. Лучшие после повышенных издержек
Критерий: mean_net_oos. суррогат: mean_net на OOS; при издержках x2 все кандидаты отрицательны (ROBUSTNESS.md)
1. `p_large_series_3` (pattern, n_isval=97, net_isval=-0.151%, uplift=0.022%, категория C)
2. `PAIR_turn_up_hma_100+mtf15_rsi_gt_60` (combo, n_isval=92, net_isval=0.017%, uplift=0.105%, категория D)
3. `C3_narrow_breakout` (scenario, n_isval=266, net_isval=-0.183%, uplift=-0.034%, категория D)
4. `PAIR_mtf15_rsi_gt_60+rebound_ema_50` (combo, n_isval=97, net_isval=-0.066%, uplift=0.086%, категория C)
5. `MTF2_30squeeze_15range_5bo_vol` (mtf, n_isval=129, net_isval=-0.174%, uplift=-0.050%, категория D)
6. `PAIR_psar_flip_up+cross_up_hma_20_50` (combo, n_isval=162, net_isval=-0.161%, uplift=0.007%, категория C)
7. `D2_atr_lo_expansion` (scenario, n_isval=754, net_isval=-0.161%, uplift=-0.008%, категория D)
8. `PAIR_turn_dn_sma_100+range_expansion` (combo, n_isval=327, net_isval=-0.176%, uplift=-0.016%, категория D)
9. `PAIR_turn_dn_sma_100+p_range_expansion` (combo, n_isval=327, net_isval=-0.176%, uplift=-0.016%, категория D)
10. `cross_dn_ema_14_50` (ma_cross, n_isval=658, net_isval=-0.157%, uplift=-0.007%, категория D)

### 8. Лучшие мультитаймфреймовые сигналы
Критерий: uplift_isval. семейство mtf
1. `MTF9_30dn_15oversold_5rev` (mtf, n_isval=372, net_isval=-0.088%, uplift=0.074%, категория C)
2. `MTF5_30adx_15macd_up` (mtf, n_isval=604, net_isval=-0.116%, uplift=0.026%, категория C)
3. `mtf15_rsi_gt_60` (mtf, n_isval=10199, net_isval=-0.125%, uplift=0.024%, категория C)
4. `mtf30_donch_hi` (mtf, n_isval=9864, net_isval=-0.125%, uplift=0.023%, категория C)
5. `MTF3_15trend_5pullback_ema` (mtf, n_isval=2303, net_isval=-0.123%, uplift=0.014%, категория C)
6. `mtf15_donch_hi` (mtf, n_isval=9106, net_isval=-0.130%, uplift=0.011%, категория C)
7. `mtf30_up_trend` (mtf, n_isval=21867, net_isval=-0.136%, uplift=0.010%, категория C)
8. `MTF7_5only_bo20_vol` (mtf, n_isval=1643, net_isval=-0.133%, uplift=0.008%, категория C)
9. `mtf15_adx_trend` (mtf, n_isval=18162, net_isval=-0.135%, uplift=0.002%, категория C)
10. `mtf15_up_trend` (mtf, n_isval=23237, net_isval=-0.137%, uplift=0.001%, категория C)

### 9. Лучшие простые сигналы
Критерий: uplift_isval. одиночные признаки
1. `psar_flip_up` (psar, n_isval=1829, net_isval=-0.124%, uplift=0.031%, категория C)
2. `cross_up_hma_20_50` (ma_cross, n_isval=1655, net_isval=-0.114%, uplift=0.029%, категория C)
3. `turn_up_sma_100` (ma_slope, n_isval=1193, net_isval=-0.111%, uplift=0.026%, категория C)
4. `slope_up_hma_14` (ma_slope, n_isval=27106, net_isval=-0.137%, uplift=0.022%, категория C)
5. `cross_dn_wma_20_50` (ma_cross, n_isval=790, net_isval=-0.133%, uplift=0.022%, категория C)
6. `stoch_k_lt20_rising` (stoch, n_isval=3563, net_isval=-0.121%, uplift=0.021%, категория C)
7. `turn_up_hma_30` (ma_slope, n_isval=2297, net_isval=-0.131%, uplift=0.021%, категория C)
8. `macd_cross_up_signal` (macd, n_isval=2119, net_isval=-0.127%, uplift=0.020%, категория C)
9. `macd_hist_cross_up_0` (macd, n_isval=2119, net_isval=-0.127%, uplift=0.020%, категория C)
10. `cross_up_hma_10_30` (ma_cross, n_isval=2820, net_isval=-0.132%, uplift=0.020%, категория C)

### 10. Лучшие комбинации
Критерий: uplift_isval. пары/тройки/именованные
1. `PAIR_turn_up_hma_100+cross_up_hma_20_50` (combo, n_isval=63, net_isval=0.005%, uplift=0.210%, категория D)
2. `PAIR_cross_up_hma_20_50+rebound_ema_50` (combo, n_isval=86, net_isval=-0.049%, uplift=0.135%, категория C)
3. `PAIR_atr7_ratio_hi+rebound_ema_50` (combo, n_isval=279, net_isval=-0.071%, uplift=0.111%, категория B)
4. `PAIR_turn_up_hma_100+mtf15_rsi_gt_60` (combo, n_isval=92, net_isval=0.017%, uplift=0.105%, категория D)
5. `PAIR_mtf15_rsi_gt_60+rebound_ema_50` (combo, n_isval=97, net_isval=-0.066%, uplift=0.086%, категория C)
6. `PAIR_st_flip_up_10_3_0+cross_up_hma_20_50` (combo, n_isval=71, net_isval=-0.088%, uplift=0.079%, категория C)
7. `PAIR_atr7_ratio_hi+psar_flip_up` (combo, n_isval=416, net_isval=-0.103%, uplift=0.072%, категория C)
8. `TRIPLE_st_flip_up_10_3_0+atr7_ratio_hi+psar_flip_up` (combo, n_isval=81, net_isval=-0.084%, uplift=0.069%, категория C)
9. `TRIPLE_turn_up_hma_100+atr21_expanding+atr7_ratio_hi` (combo, n_isval=121, net_isval=-0.125%, uplift=0.068%, категория C)
10. `TRIPLE_atr14_expanding+atr7_ratio_hi+psar_flip_up` (combo, n_isval=323, net_isval=-0.114%, uplift=0.060%, категория C)
