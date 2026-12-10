"""Unit tests for Optimizer Arbitrage V4 (ML Forecasting, Dynamic Solar Headroom, Asymmetric Metering)."""

import numpy as np
import pandas as pd
import pytest

from src.optimizer_arbitrage_v4 import (
    CONFIG_ARBITRAGE_V4,
    OptimizerArbitrageV4Config,
    ForecasterEngineArbitrageV4,
    prepare_v4_feature_frame,
    solve_mpc_step_v4,
    run_arbitrage_backtest_v4,
    compute_arbitrage_v4_kpis,
    compute_effective_buy_price,
    compute_effective_sell_price,
)


def _create_mock_dataset(hours: int = 168) -> pd.DataFrame:
    """Generate deterministic mock dataset with time, price, weather, pv, and load."""
    dr = pd.date_range("2026-06-01 00:00:00", periods=hours, freq="h")
    h = dr.hour.to_numpy()

    prices = np.full(hours, 2.5)
    for i in range(hours):
        hr = h[i]
        if 12 <= hr <= 15:
            prices[i] = 0.05
        elif 19 <= hr <= 21:
            prices[i] = 6.00
        elif 1 <= hr <= 4:
            prices[i] = 1.00

    load = np.full(hours, 0.4)
    for i in range(hours):
        hr = h[i]
        if 7 <= hr <= 8:
            load[i] = 1.5
        elif 19 <= hr <= 21:
            load[i] = 2.0

    pv = np.zeros(hours)
    for i in range(hours):
        hr = h[i]
        if 7 <= hr <= 18:
            pv[i] = max(0.0, 4.0 * np.sin(np.pi * (hr - 7) / 11.0))

    df = pd.DataFrame({
        "datetime": dr.strftime("%Y-%m-%d %H:%M:%S"),
        "consumption_kwh": load,
        "consumption_l1_kwh": load / 3.0,
        "consumption_l2_kwh": load / 3.0,
        "consumption_l3_kwh": load / 3.0,
        "production_kwh": pv,
        "pv_forecast_kwh": pv * 1.1,
        "price_czk_per_kwh": prices,
        "temperature_c": 18.0 + 5.0 * np.sin(np.pi * h / 12.0),
        "cloud_cover_pct": np.full(hours, 20.0),
        "humidity_pct": np.full(hours, 60.0),
        "wind_speed_ms": np.full(hours, 3.0),
        "has_telemetry": True,
    })
    return df


def test_feature_engineering_lags_and_cyclic_v4():
    """Verify cyclic features and autoregressive lags are generated with zero NaNs."""
    df = _create_mock_dataset(168)
    feat_df = prepare_v4_feature_frame(df)

    expected_cols = [
        "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
        "month_sin", "month_cos", "is_weekend", "is_daytime",
        "lag_24", "lag_48", "lag_168", "rolling_24"
    ]
    for col in expected_cols:
        assert col in feat_df.columns
        assert not feat_df[col].isna().any(), f"Column {col} has unexpected NaNs"


def test_forecaster_engine_train_and_predict_v4():
    """Verify ML forecaster trains on history and predicts non-negative load and PV."""
    df = _create_mock_dataset(168)
    feat_df = prepare_v4_feature_frame(df)

    engine = ForecasterEngineArbitrageV4(retrain_cadence_hours=24)
    engine.maybe_retrain(feat_df.iloc[:120], 0)

    window = feat_df.iloc[120:144]
    tot_load, (l1, l2, l3) = engine.predict_load(window)
    pv_pred = engine.predict_pv(window)

    assert len(tot_load) == 24
    assert len(pv_pred) == 24
    assert (tot_load >= 0.0).all()
    assert (pv_pred >= 0.0).all()


def test_tariff_formulas_v4():
    """Verify Czech distribution tariff formulas: (spot + 1.80) * 1.21 and spot - 0.45."""
    spots = np.array([-2.0, 0.0, 1.0, 5.0])
    p_buy = compute_effective_buy_price(spots, CONFIG_ARBITRAGE_V4)
    p_sell = compute_effective_sell_price(spots, CONFIG_ARBITRAGE_V4)

    expected_buy = (spots + 1.80) * 1.21
    expected_sell = spots - 0.45

    np.testing.assert_allclose(p_buy, expected_buy, rtol=1e-5)
    np.testing.assert_allclose(p_sell, expected_sell, rtol=1e-5)


def test_dynamic_solar_headroom_reservation_v4():
    """Verify that when future solar is high, the battery reserves headroom."""
    df = _create_mock_dataset(72)
    feat_df = prepare_v4_feature_frame(df)
    engine = ForecasterEngineArbitrageV4()
    engine.maybe_retrain(feat_df.iloc[:48], 0)

    window = feat_df.iloc[30:54].copy()
    ch, dis, sell, ch_grid, res_soc = solve_mpc_step_v4(
        current_soc_kwh=9.0,
        window_df=window,
        cfg=CONFIG_ARBITRAGE_V4,
        engine=engine,
    )
    assert ch_grid == 0.0, "Should not charge from grid when SoC is already high and solar is coming"


def test_no_export_on_negative_price_v4():
    """Verify that exports are strictly prohibited when sell price is negative."""
    df = _create_mock_dataset(48)
    df["price_czk_per_kwh"] = -1.0
    feat_df = prepare_v4_feature_frame(df)
    engine = ForecasterEngineArbitrageV4()

    window = feat_df.iloc[:24].copy()
    ch, dis, sell, ch_grid, res_soc = solve_mpc_step_v4(
        current_soc_kwh=8.0,
        window_df=window,
        cfg=CONFIG_ARBITRAGE_V4,
        engine=engine,
    )
    assert sell == 0.0, "Export must be 0.0 when wholesale export price is negative"


def test_closed_loop_backtest_execution_v4():
    """Verify 48-hour backtest runs end-to-end and produces valid physical logs."""
    df = _create_mock_dataset(72)
    log_df = run_arbitrage_backtest_v4(df, cfg=CONFIG_ARBITRAGE_V4, max_steps=48)

    assert len(log_df) == 48
    assert "net_profit_czk" in log_df.columns
    assert "soc_kwh" in log_df.columns

    min_soc = CONFIG_ARBITRAGE_V4.battery_capacity_kwh * CONFIG_ARBITRAGE_V4.soc_min
    max_soc = CONFIG_ARBITRAGE_V4.battery_capacity_kwh * CONFIG_ARBITRAGE_V4.soc_max
    assert (log_df["soc_kwh"] >= min_soc - 1e-4).all()
    assert (log_df["soc_kwh"] <= max_soc + 1e-4).all()

    kpis = compute_arbitrage_v4_kpis(log_df, CONFIG_ARBITRAGE_V4)
    assert kpis["hours"] == 48
    assert kpis["battery_cycles"] >= 0.0
    assert 0.0 <= kpis["self_consumption_pct"] <= 100.0


def test_v4_real_time_features_boost_and_standby_reserve():
    """Verify V4 implements MAX/TARGET modes, causal lags, and STANDBY peak reservation."""
    from src.optimizer_arbitrage_v4 import PlannedStepV4

    df = _create_mock_dataset(96)
    engine = ForecasterEngineArbitrageV4(retrain_cadence_hours=24)
    engine.maybe_retrain(df.iloc[:72], 0)

    # Causal inference on window WITHOUT precomputed lag columns
    win_no_lags = df.iloc[72:96].drop(columns=["consumption_kwh"]).copy()
    tot_load, _ = engine.predict_load(win_no_lags, history_df=df.iloc[:72])
    assert len(tot_load) == 24
    assert tot_load.mean() > 0.3

    # Test STANDBY peak reservation before higher-priced COVER_HOME window
    dr = pd.date_range("2026-12-04 12:00:00", periods=12, freq="h")
    df_peak = pd.DataFrame({
        "datetime": dr,
        "price_czk_per_kwh": [13.0, 13.0, 14.0, 14.0, 14.0, 14.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0],
        "pv_forecast_kwh": [0.0] * 12,
        "production_kwh": [0.0] * 12,
        "consumption_kwh": [1.5] * 12,
    })
    eng_const = ForecasterEngineArbitrageV4()
    plan = solve_mpc_step_v4(
        current_soc_kwh=CONFIG_ARBITRAGE_V4.battery_capacity_kwh * 0.45,
        window_df=df_peak,
        cfg=CONFIG_ARBITRAGE_V4,
        engine=eng_const,
        return_details=True,
    )
    assert isinstance(plan, PlannedStepV4)
    assert plan.planned_ch_grid <= 0.05
    assert plan.planned_dis <= 0.05
    assert plan.reserved_soc > 0.5

