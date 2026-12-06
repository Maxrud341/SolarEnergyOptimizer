"""Unit tests for Optimizer Arbitrage V3 (ML Forecasting, Dynamic Solar Headroom, Daytime Arbitrage)."""

import numpy as np
import pandas as pd
import pytest

from src.optimizer_arbitrage_v3 import (
    CONFIG_ARBITRAGE_V3,
    OptimizerArbitrageV3Config,
    ForecasterEngineArbitrageV3,
    prepare_v3_feature_frame,
    solve_mpc_step_v3,
    run_arbitrage_backtest_v3,
    compute_arbitrage_v3_kpis,
    compute_effective_buy_price,
    compute_effective_sell_price,
)


def _create_mock_dataset(hours: int = 168) -> pd.DataFrame:
    """Generate deterministic mock dataset with time, price, weather, pv, and load."""
    dr = pd.date_range("2026-06-01 00:00:00", periods=hours, freq="h")
    h = dr.hour.to_numpy()
    dow = dr.dayofweek.to_numpy()

    # Deterministic price curve: valley at 12:00-15:00 (0.0 CZK), peak at 19:00-21:00 (5.0 CZK)
    prices = np.full(hours, 2.5)
    for i in range(hours):
        hr = h[i]
        if 12 <= hr <= 15:
            prices[i] = 0.05
        elif 19 <= hr <= 21:
            prices[i] = 6.00
        elif 1 <= hr <= 4:
            prices[i] = 1.00

    # Deterministic load: morning peak at 7-8 (1.5 kW), evening peak at 19-21 (2.0 kW), base 0.4 kW
    load = np.full(hours, 0.4)
    for i in range(hours):
        hr = h[i]
        if 7 <= hr <= 8:
            load[i] = 1.5
        elif 19 <= hr <= 21:
            load[i] = 2.0

    # Deterministic PV: bell curve between 7 and 18, peak at 13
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


def test_feature_engineering_lags_and_cyclic():
    """Verify cyclic features and autoregressive lags are generated with zero NaNs."""
    df = _create_mock_dataset(168)
    feat_df = prepare_v3_feature_frame(df)

    expected_cols = [
        "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
        "month_sin", "month_cos", "is_weekend", "is_daytime",
        "lag_24", "lag_48", "lag_168", "rolling_24"
    ]
    for col in expected_cols:
        assert col in feat_df.columns
        assert not feat_df[col].isna().any(), f"Column {col} has unexpected NaNs"


def test_forecaster_engine_train_and_predict():
    """Verify ML forecaster trains on history and predicts non-negative load and PV."""
    df = _create_mock_dataset(168)
    feat_df = prepare_v3_feature_frame(df)

    engine = ForecasterEngineArbitrageV3(retrain_cadence_hours=24)
    engine.maybe_retrain(feat_df.iloc[:120], 0)

    window = feat_df.iloc[120:144]
    tot_load, (l1, l2, l3) = engine.predict_load(window)
    pv_pred = engine.predict_pv(window)

    assert len(tot_load) == 24
    assert len(pv_pred) == 24
    assert (tot_load >= 0.0).all()
    assert (pv_pred >= 0.0).all()


def test_daytime_grid_charging_when_solar_is_weak():
    """Verify that during a cheap midday price dip with weak solar, the battery charges from grid."""
    df = _create_mock_dataset(48)
    # Set PV to weak (overcast cloudy day)
    df["production_kwh"] = 0.15
    df["pv_forecast_kwh"] = 0.20
    df["cloud_cover_pct"] = 100.0

    feat_df = prepare_v3_feature_frame(df)
    engine = ForecasterEngineArbitrageV3()
    engine.maybe_retrain(feat_df.iloc[:24], 0)

    # Window starting at 12:00 (midday dip, price = 0.05 CZK, evening peak = 6.00 CZK)
    window = feat_df.iloc[12:36]
    cur_soc = 2.05  # battery is at min SoC

    ch, dis, sell, grid_ch, res_soc = solve_mpc_step_v3(cur_soc, window, CONFIG_ARBITRAGE_V3, engine)

    # Must initiate grid charging during cheap midday valley
    assert grid_ch > 1.0, f"Expected grid_ch > 1.0 kW during cheap midday valley, got {grid_ch:.2f}"
    assert dis == 0.0, "Discharge should be 0 during charging window"


def test_dynamic_solar_headroom_reservation_sunny_day():
    """Verify that on a sunny day with ample solar surplus, grid charging leaves headroom for solar."""
    df = _create_mock_dataset(48)
    # Strong solar: peak 6 kW, total surplus ~25 kWh
    for i in range(len(df)):
        hr = pd.to_datetime(df["datetime"].iloc[i]).hour
        if 8 <= hr <= 17:
            df.loc[i, "production_kwh"] = 6.0
            df.loc[i, "pv_forecast_kwh"] = 6.0

    feat_df = prepare_v3_feature_frame(df)
    engine = ForecasterEngineArbitrageV3()
    engine.maybe_retrain(feat_df.iloc[:24], 0)

    # Midday window with massive solar
    window = feat_df.iloc[11:35]
    cur_soc = 4.0

    ch, dis, sell, grid_ch, res_soc = solve_mpc_step_v3(cur_soc, window, CONFIG_ARBITRAGE_V3, engine)

    # When solar is massive, grid charging must be zero because solar will fill the battery completely
    assert grid_ch == 0.0, f"Expected grid_ch == 0.0 on massive sunny day, got {grid_ch:.2f}"


def test_night_precharge_for_morning_peak():
    """Verify that night pre-charging charges for the morning peak when discharged before sunrise."""
    df = _create_mock_dataset(48)
    # Night window starting at 02:00 (cheap price 1.0 CZK, morning peak at 07:00 at 6.0 CZK)
    feat_df = prepare_v3_feature_frame(df)
    engine = ForecasterEngineArbitrageV3()
    engine.maybe_retrain(feat_df.iloc[:24], 0)

    window = feat_df.iloc[2:26]
    cur_soc = 2.05

    ch, dis, sell, grid_ch, res_soc = solve_mpc_step_v3(cur_soc, window, CONFIG_ARBITRAGE_V3, engine)

    assert grid_ch > 0.5, f"Expected night grid pre-charging for morning peak, got {grid_ch:.2f}"


def test_tie_breaker_immediate_charging():
    """Verify that flat price valley charges at step 0 rather than deferring."""
    df = _create_mock_dataset(48)
    # Flat price across all hours
    df["price_czk_per_kwh"] = 0.10
    # High evening peak
    df.loc[19:22, "price_czk_per_kwh"] = 7.00
    df["production_kwh"] = 0.0
    df["pv_forecast_kwh"] = 0.0

    feat_df = prepare_v3_feature_frame(df)
    engine = ForecasterEngineArbitrageV3()
    engine.maybe_retrain(feat_df.iloc[:24], 0)

    window = feat_df.iloc[1:25]
    cur_soc = 2.05

    ch, dis, sell, grid_ch, res_soc = solve_mpc_step_v3(cur_soc, window, CONFIG_ARBITRAGE_V3, engine)
    assert grid_ch > 0.0, "Tie breaker should trigger immediate charging at step 0"


def test_full_backtest_closed_loop_run():
    """Verify closed-loop rolling horizon backtest runs cleanly and outputs valid KPIs."""
    df = _create_mock_dataset(72)
    log = run_arbitrage_backtest_v3(df, CONFIG_ARBITRAGE_V3)

    assert len(log) == 72
    assert "net_profit_czk" in log.columns
    assert "cost_buy_czk" in log.columns
    assert "revenue_sell_czk" in log.columns

    kpis = compute_arbitrage_v3_kpis(log)
    assert kpis["total_load_kwh"] > 0.0
    assert kpis["total_pv_kwh"] > 0.0
    assert kpis["total_cycles"] > 0.0
