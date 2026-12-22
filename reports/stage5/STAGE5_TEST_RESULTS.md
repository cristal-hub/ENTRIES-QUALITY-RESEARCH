# STAGE5_TEST_RESULTS — автоматические тесты

Запуск: `py -3.11 run_stage5.py --tests` (или `python -m unittest tests.test_stage5 -v`).
Фреймворк: unittest (без внешних зависимостей). Случайность фиксирована seed'ами.

```
test_aggregation_15m (test_stage5.AggregationTests.test_aggregation_15m) ... ok
test_aggregation_1h (test_stage5.AggregationTests.test_aggregation_1h) ... ok
test_aggregation_30m (test_stage5.AggregationTests.test_aggregation_30m) ... ok
test_availability_after_close_only (test_stage5.AggregationTests.test_availability_after_close_only) ... ok
test_gap_between_sessions_no_merge (test_stage5.AggregationTests.test_gap_between_sessions_no_merge) ... ok
test_hour_bar_not_used_before_close (test_stage5.AggregationTests.test_hour_bar_not_used_before_close) ... ok
test_incomplete_bars_flagged (test_stage5.AggregationTests.test_incomplete_bars_flagged) ... ok
test_missing_candles_marked_gappy (test_stage5.AggregationTests.test_missing_candles_marked_gappy) ... ok
test_no_cross_session_merge (test_stage5.AggregationTests.test_no_cross_session_merge) ... ok
test_ohlc_aggregation_values (test_stage5.AggregationTests.test_ohlc_aggregation_values) ... ok
test_breakeven_accounts_costs (test_stage5.EngineTests.test_breakeven_accounts_costs) ... ok
test_capital_and_lot_limits (test_stage5.EngineTests.test_capital_and_lot_limits) ... ok
test_commission_and_slippage_both_sides (test_stage5.EngineTests.test_commission_and_slippage_both_sides) ... ok
test_entry_on_next_candle_open (test_stage5.EngineTests.test_entry_on_next_candle_open) ... ok
test_gap_through_stop_executes_at_open (test_stage5.EngineTests.test_gap_through_stop_executes_at_open) ... ok
test_initial_sl_hit (test_stage5.EngineTests.test_initial_sl_hit) ... ok
test_no_entry_on_last_candle_of_day (test_stage5.EngineTests.test_no_entry_on_last_candle_of_day) ... ok
test_no_simultaneous_positions (test_stage5.EngineTests.test_no_simultaneous_positions) ... ok
test_no_size_when_stop_too_far (test_stage5.EngineTests.test_no_size_when_stop_too_far) ... ok
test_profit_calculation (test_stage5.EngineTests.test_profit_calculation) ... ok
test_session_end_close_no_overnight (test_stage5.EngineTests.test_session_end_close_no_overnight) ... ok
test_sl_priority_in_ambiguous_candle (test_stage5.EngineTests.test_sl_priority_in_ambiguous_candle) ... ok
test_tp_hit (test_stage5.EngineTests.test_tp_hit) ... ok
test_trailing_stop_activation_next_candle (test_stage5.EngineTests.test_trailing_stop_activation_next_candle) ... ok
test_drawdown_after_first_trade_loss (test_stage5.MetricsTests.test_drawdown_after_first_trade_loss) ... ok
test_max_drawdown (test_stage5.MetricsTests.test_max_drawdown) ... ok
test_profit_factor (test_stage5.MetricsTests.test_profit_factor) ... ok
test_win_loss_streaks (test_stage5.MetricsTests.test_win_loss_streaks) ... ok
test_h1_pullback_detection (test_stage5.HypothesisTests.test_h1_pullback_detection) ... ok
test_h2_breakout_detection_causal (test_stage5.HypothesisTests.test_h2_breakout_detection_causal) ... ok
test_h4_false_breakout_detection (test_stage5.HypothesisTests.test_h4_false_breakout_detection) ... ok
test_no_lookahead_in_events (test_stage5.HypothesisTests.test_no_lookahead_in_events) ... ok
test_benjamini_hoffberg (test_stage5.StatsTests.test_benjamini_hoffberg) ... ok
test_fdr_monotone (test_stage5.StatsTests.test_fdr_monotone) ... ok
test_bootstrap_seed_fixed (test_stage5.ReproducibilityTests.test_bootstrap_seed_fixed) ... ok
test_engine_reproducible (test_stage5.ReproducibilityTests.test_engine_reproducible) ... ok
test_incomplete_last_day_excluded (test_stage5.CalendarTests.test_incomplete_last_day_excluded) ... ok
test_weekend_synth_days_excluded (test_stage5.CalendarTests.test_weekend_synth_days_excluded) ... ok

----------------------------------------------------------------------
Ran 38 tests in 0.110s

OK

Ran 38 tests. OK
```

Покрытие требований ТЗ п.22: агрегация 15/30/60, изоляция сессий, пропущенные и неполные
свечи, отсутствие look-ahead, доступность ТФ после закрытия, вход на следующей свече,
SL/TP/приоритет SL/трейлинг/безубыток с издержками/гэп через стоп/комиссии и проскальзывание
обеих сторон/запрет одновременных позиций/закрытие в конце сессии/капитал и лот/расчёт прибыли,
PF и просадки/воспроизводимость.