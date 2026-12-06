"""Optimizer Arbitrage V3 - ML Dynamic Load & Solar Forecasting with Adaptive Day/Night Arbitrage.

Key Innovations in V3:
1. True Machine Learning Forecasters (HistGradientBoostingRegressor):
   - Household load forecaster driven by external weather features (temperature, cloud cover, humidity, wind),
     calendar/cyclical signals (hour, weekday, weekend, month), and autoregressive historical lags
     (lag_24h, lag_48h, lag_168h, rolling_24h).
   - Solar PV forecaster driven by clear-sky solar irradiance, non-linear cloud cover attenuation,
     ambient temperature, and solar geometry.
2. Dynamic Solar Headroom Reservation:
   - Replaces the restrictive static headroom cap of V2 with an exact horizon-aware state-space formulation:
     For every future hour tau in the solar surplus window:
     soc[tau] - eta_ch * ch_pv[tau] <= max(SoC_min, SoC_max - rem_solar[tau])
   - Fully enables night pre-charging for morning peak (since pre-charged energy is discharged before solar arrives).
   - Fully enables daytime grid charging during cheap midday price valleys when solar is weak or insufficient.
   - Preserves 100% solar headroom on sunny days to eliminate displacement of free solar energy.
3. Multi-Hour Low-Price Plateau Tie-Breaking:
   - Injects a small temporal tie-breaker (+1e-4 * t * ch_grid[t]) into the LP objective function to ensure
     the solver executes grid purchases at the earliest opportunity (t=0) rather than deferring indefinitely.
4. Closed-Loop Rolling Horizon MPC with Czech 3-Phase Asymmetric Metering:
   - Realized physical dispatch, true battery degradation tracking, and per-phase financial accounting.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
import warnings
from typing import Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd
import pulp as pl

try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


@dataclass(frozen=True)
class OptimizerArbitrageV3Config:
    battery_capacity_kwh: float = 10.24  # Fox-ESS HV2600 HS10.4 nominal capacity (10.24 kWh)
    soc_min: float = 0.20  # 20% minimum discharge limit
    soc_max: float = 1.00  # 100% full capacity
    battery_power_max_kw: float = 5.0  # Inverter max charge/discharge power in kW
    charge_efficiency: float = 0.975  # Fox-ESS round-trip efficiency > 95% (sqrt(0.95) ≈ 0.975)
    discharge_efficiency: float = 0.975
    degradation_cost_czk_per_kwh: float = 0.20  # LFP cell warranty >=6000 cycles base cost
    grid_limit_kw: float = 10.0
    import_fee_czk_per_kwh: float = 1.80  # Czech distribution grid fee
    vat_rate: float = 0.21  # Czech VAT
    export_fee_czk_per_kwh: float = 0.45  # Trader export fee
    allow_curtailment: bool = True
    asymmetric_metering: bool = True
    mpc_horizon_hours: int = 24
    retrain_cadence_hours: int = 24


CONFIG_ARBITRAGE_V3 = OptimizerArbitrageV3Config()


def compute_effective_buy_price(spot_price: float | np.ndarray, cfg: OptimizerArbitrageV3Config) -> float | np.ndarray:
    """Effective import price from grid: (spot + distribution_fee) * (1 + VAT)."""
    return (spot_price + cfg.import_fee_czk_per_kwh) * (1.0 + cfg.vat_rate)


def compute_effective_sell_price(spot_price: float | np.ndarray, cfg: OptimizerArbitrageV3Config) -> float | np.ndarray:
    """Effective export price to grid: spot - trader_fee."""
    return spot_price - cfg.export_fee_czk_per_kwh


def prepare_v3_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer cyclic time, calendar, weather, and autoregressive lag features."""
    frame = df.copy()

    if "datetime" in frame.columns:
        dt = pd.to_datetime(frame["datetime"], errors="coerce")
        hour = dt.dt.hour.fillna(0.0).to_numpy(dtype=float)
        dayofweek = dt.dt.dayofweek.fillna(0.0).to_numpy(dtype=float)
        month = dt.dt.month.fillna(1.0).to_numpy(dtype=float)
        dayofyear = dt.dt.dayofyear.fillna(1.0).to_numpy(dtype=float)

        frame["hour"] = hour
        frame["dayofweek"] = dayofweek
        frame["month"] = month
        frame["is_weekend"] = (dayofweek >= 5).astype(float)
        frame["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        frame["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        frame["weekday_sin"] = np.sin(2.0 * np.pi * dayofweek / 7.0)
        frame["weekday_cos"] = np.cos(2.0 * np.pi * dayofweek / 7.0)
        frame["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
        frame["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
        frame["day_of_year_sin"] = np.sin(2.0 * np.pi * dayofyear / 365.25)
        frame["day_of_year_cos"] = np.cos(2.0 * np.pi * dayofyear / 365.25)
        frame["is_daytime"] = ((hour >= 5) & (hour <= 21)).astype(float)

    defaults = {
        "pv_forecast_kwh": 0.0,
        "temperature_c": 12.0,
        "cloud_cover_pct": 50.0,
        "humidity_pct": 75.0,
        "wind_speed_ms": 2.5,
        "is_weekend": 0.0,
        "hour_cos": 0.0,
        "hour_sin": 0.0,
        "weekday_sin": 0.0,
        "weekday_cos": 0.0,
        "month_sin": 0.0,
        "month_cos": 0.0,
        "is_daytime": 1.0,
    }
    for col, val in defaults.items():
        if col not in frame.columns:
            frame[col] = val

    # Autoregressive historical lags for consumption
    if "consumption_kwh" in frame.columns:
        c_clean = pd.to_numeric(frame["consumption_kwh"], errors="coerce").interpolate(limit=6).bfill().ffill()
        if "lag_24" not in frame.columns:
            frame["lag_24"] = c_clean.shift(24).bfill().fillna(0.0)
        else:
            frame["lag_24"] = pd.to_numeric(frame["lag_24"], errors="coerce").bfill().fillna(0.0)

        if "lag_48" not in frame.columns:
            frame["lag_48"] = c_clean.shift(48).bfill().fillna(0.0)
        else:
            frame["lag_48"] = pd.to_numeric(frame["lag_48"], errors="coerce").bfill().fillna(0.0)

        if "lag_168" not in frame.columns:
            frame["lag_168"] = c_clean.shift(168).bfill().fillna(0.0)
        else:
            frame["lag_168"] = pd.to_numeric(frame["lag_168"], errors="coerce").bfill().fillna(0.0)

        if "rolling_24" not in frame.columns:
            frame["rolling_24"] = c_clean.shift(1).rolling(24, min_periods=1).mean().bfill().fillna(0.0)
        else:
            frame["rolling_24"] = pd.to_numeric(frame["rolling_24"], errors="coerce").bfill().fillna(0.0)

    return frame


FEATURES_LOAD = [
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "is_weekend", "month_sin", "month_cos",
    "temperature_c", "cloud_cover_pct", "humidity_pct", "wind_speed_ms",
    "lag_24", "lag_48", "lag_168", "rolling_24"
]

FEATURES_PV = [
    "pv_forecast_kwh", "cloud_cover_pct", "temperature_c", "humidity_pct",
    "hour_sin", "hour_cos", "month_sin", "month_cos", "is_daytime"
]


class ForecasterEngineArbitrageV3:
    """High-speed ML Forecaster Engine using HistGradientBoostingRegressor with Ridge fallback."""

    def __init__(self, retrain_cadence_hours: int = 24):
        self.retrain_cadence_hours = retrain_cadence_hours
        self.last_retrain_step = -99999
        self.models: Dict[str, Any] = {}

    def maybe_retrain(self, history_df: Optional[pd.DataFrame], current_step: int) -> None:
        if history_df is None or len(history_df) < 48:
            return
        if (current_step - self.last_retrain_step) < self.retrain_cadence_hours and len(self.models) > 0:
            return

        prepared = prepare_v3_feature_frame(history_df)

        targets = [
            ("consumption_kwh", FEATURES_LOAD),
            ("consumption_l1_kwh", FEATURES_LOAD),
            ("consumption_l2_kwh", FEATURES_LOAD),
            ("consumption_l3_kwh", FEATURES_LOAD),
            ("production_kwh", FEATURES_PV),
        ]

        for target, features in targets:
            if target not in prepared.columns or not prepared[target].notna().any():
                continue

            valid_mask = prepared[target].notna()
            if "has_telemetry" in prepared.columns:
                valid_mask = valid_mask & (prepared["has_telemetry"] == True)
            if valid_mask.sum() < 24:
                continue

            sub_df = prepared[valid_mask].reset_index(drop=True)
            y = pd.to_numeric(sub_df[target], errors="coerce").fillna(0.0).to_numpy(dtype=float)

            # Available feature matrix
            X = np.zeros((len(sub_df), len(features)), dtype=float)
            for f_idx, f_name in enumerate(features):
                if f_name in sub_df.columns:
                    X[:, f_idx] = pd.to_numeric(sub_df[f_name], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                else:
                    X[:, f_idx] = 0.0

            X = np.nan_to_num(X, nan=0.0)

            if HAS_SKLEARN and len(sub_df) >= 36:
                m = HistGradientBoostingRegressor(
                    max_iter=35,
                    max_leaf_nodes=15,
                    min_samples_leaf=10,
                    learning_rate=0.08,
                    random_state=42,
                )
                m.fit(X, y)
                self.models[target] = {"type": "hgb", "features": features, "model": m}
            else:
                # Fast linear Ridge fallback
                means = np.nanmean(X, axis=0)
                stds = np.nanstd(X, axis=0) + 1e-6
                X_clean = np.nan_to_num(X, nan=means)
                X_norm = np.hstack([np.ones((len(sub_df), 1)), (X_clean - means) / stds])
                alpha = 1.0
                xtx = X_norm.T @ X_norm + alpha * np.eye(X_norm.shape[1])
                xty = X_norm.T @ y
                beta = np.linalg.solve(xtx, xty)
                self.models[target] = {
                    "type": "linear",
                    "features": features,
                    "means": means,
                    "stds": stds,
                    "coefficients": beta,
                }

        self.last_retrain_step = current_step

    def predict_target(self, target: str, window_df: pd.DataFrame) -> np.ndarray:
        t_steps = len(window_df)
        if t_steps == 0:
            return np.array([], dtype=float)

        prepared = prepare_v3_feature_frame(window_df)

        if target not in self.models:
            # Fallback to direct window column or sensible baseline
            if target in window_df.columns and window_df[target].notna().any():
                return pd.to_numeric(window_df[target], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if target == "production_kwh":
                return pd.to_numeric(window_df.get("pv_forecast_kwh", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
            return np.full(t_steps, 0.3 if "consumption" in target else 0.0)

        m_info = self.models[target]
        features = m_info["features"]
        X = np.zeros((t_steps, len(features)), dtype=float)
        for f_idx, f_name in enumerate(features):
            if f_name in prepared.columns:
                X[:, f_idx] = pd.to_numeric(prepared[f_name], errors="coerce").to_numpy(dtype=float)
            else:
                X[:, f_idx] = 0.0

        if m_info["type"] == "hgb":
            preds = m_info["model"].predict(X)
        else:
            means = m_info["means"]
            stds = m_info["stds"]
            beta = m_info["coefficients"]
            X_clean = np.nan_to_num(X, nan=means)
            X_norm = np.hstack([np.ones((t_steps, 1)), (X_clean - means) / stds])
            preds = X_norm @ beta

        return np.maximum(0.0, preds)

    def predict_load(self, window_df: pd.DataFrame) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        tot = self.predict_target("consumption_kwh", window_df)
        l1 = self.predict_target("consumption_l1_kwh", window_df)
        l2 = self.predict_target("consumption_l2_kwh", window_df)
        l3 = self.predict_target("consumption_l3_kwh", window_df)
        return tot, (l1, l2, l3)

    def predict_pv(self, window_df: pd.DataFrame) -> np.ndarray:
        return self.predict_target("production_kwh", window_df)


def solve_mpc_step_v3(
    current_soc_kwh: float,
    window_df: pd.DataFrame,
    cfg: OptimizerArbitrageV3Config,
    engine: ForecasterEngineArbitrageV3,
) -> Tuple[float, float, float, float, float]:
    """Solve 24h rolling horizon LP with dynamic solar headroom reservation and early tie-breaking.

    Returns:
        (planned_ch, planned_dis, planned_sell, planned_grid_charge, reserved_soc)
    """
    t_steps = len(window_df)
    if t_steps == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # Pricing
    spot_prices = pd.to_numeric(window_df["price_czk_per_kwh"], errors="coerce").fillna(2.0).to_numpy(dtype=float)
    p_buy_pred = compute_effective_buy_price(spot_prices, cfg)
    p_sell_pred = compute_effective_sell_price(spot_prices, cfg)

    # ML Forecasts
    pv_pred = engine.predict_pv(window_df)
    load_pred, _ = engine.predict_load(window_df)
    surplus_pv = np.maximum(0.0, pv_pred - load_pred)

    min_soc = cfg.soc_min * cfg.battery_capacity_kwh
    max_soc = cfg.soc_max * cfg.battery_capacity_kwh
    cur_soc = float(np.clip(current_soc_kwh, min_soc, max_soc))

    prob = pl.LpProblem("Microgrid_Arbitrage_MPC_V3", pl.LpMinimize)

    # Decision variables
    buy = [pl.LpVariable(f"b_{t}", lowBound=0.0, upBound=cfg.grid_limit_kw) for t in range(t_steps)]
    sell = [pl.LpVariable(f"s_{t}", lowBound=0.0, upBound=cfg.grid_limit_kw) for t in range(t_steps)]
    ch_pv = [pl.LpVariable(f"cpv_{t}", lowBound=0.0, upBound=cfg.battery_power_max_kw) for t in range(t_steps)]
    ch_grid = [pl.LpVariable(f"cgrid_{t}", lowBound=0.0, upBound=cfg.battery_power_max_kw) for t in range(t_steps)]
    ch = [pl.LpVariable(f"c_{t}", lowBound=0.0, upBound=cfg.battery_power_max_kw) for t in range(t_steps)]
    dis = [pl.LpVariable(f"d_{t}", lowBound=0.0, upBound=cfg.battery_power_max_kw) for t in range(t_steps)]
    soc = [pl.LpVariable(f"soc_{t}", lowBound=min_soc, upBound=max_soc) for t in range(t_steps)]
    curt = [pl.LpVariable(f"curt_{t}", lowBound=0.0, upBound=max(0.0, float(pv_pred[t]))) for t in range(t_steps)]

    # Terminal SoC valuation
    avoided_purchase_val = float(np.mean(p_buy_pred)) * cfg.discharge_efficiency - cfg.degradation_cost_czk_per_kwh
    export_val = float(np.mean(p_sell_pred)) + cfg.degradation_cost_czk_per_kwh
    terminal_val = max(0.5, min(avoided_purchase_val, export_val * 1.5))
    cost_terms = [-terminal_val * soc[t_steps - 1]]

    inv_dis_eff = 1.0 / max(1e-4, cfg.discharge_efficiency)

    dt_series = pd.to_datetime(window_df["datetime"], errors="coerce")
    hours = dt_series.dt.hour.fillna(12.0).to_numpy(dtype=int)

    for t in range(t_steps):
        # Tie-breaker (1e-4 * (t + 1) * ch_grid[t]): ensures CBC executes grid charging at earliest step
        # during identical low/zero-price intervals rather than deferring indefinitely,
        # and strictly prefers free solar surplus (ch_pv) over grid charging (ch_grid) even at t=0.
        cost_terms.append(buy[t] * float(p_buy_pred[t]))
        cost_terms.append(-sell[t] * float(p_sell_pred[t]))
        cost_terms.append(cfg.degradation_cost_czk_per_kwh * (ch[t] + dis[t]))
        cost_terms.append(1e-4 * (t + 1) * ch_grid[t])
        cost_terms.append(0.005 * curt[t])

        # Instantaneous energy balance
        prob += buy[t] + float(pv_pred[t]) + dis[t] == float(load_pred[t]) + sell[t] + ch[t] + curt[t]

        # Charging composition
        prob += ch[t] == ch_pv[t] + ch_grid[t]
        prob += ch_pv[t] <= float(surplus_pv[t])
        prob += ch_grid[t] <= buy[t]

        # Battery continuity
        prev = cur_soc if t == 0 else soc[t - 1]
        prob += soc[t] == prev + cfg.charge_efficiency * ch[t] - dis[t] * inv_dis_eff

        # Zero export restriction on negative sell price
        if p_sell_pred[t] < 0 and cfg.allow_curtailment:
            prob += sell[t] == 0.0

        # DYNAMIC SOLAR HEADROOM RESERVATION:
        # Headroom reservation operates within the current daytime solar block (until nightfall: hours 23..4).
        # This preserves 100% solar headroom for upcoming daytime solar while allowing evening B2G export
        # and night pre-charging for morning peaks.
        if surplus_pv[t] > 0.05:
            rem_solar_block = 0.0
            for k in range(t, t_steps):
                if k > t and (hours[k] in [23, 0, 1, 2, 3, 4] and pv_pred[k] < 0.15):
                    break
                rem_solar_block += float(surplus_pv[k])
            rem_solar = rem_solar_block * cfg.charge_efficiency
            allowed_soc_before_solar = max(min_soc, max_soc - rem_solar)
            prob += (soc[t] - cfg.charge_efficiency * ch_pv[t]) <= allowed_soc_before_solar

    prob += pl.lpSum(cost_terms)
    prob.solve(pl.PULP_CBC_CMD(msg=False))

    if pl.LpStatus[prob.status] not in ("Optimal", "Feasible"):
        return 0.0, 0.0, 0.0, 0.0, 0.0

    first_buy = max(0.0, float(pl.value(buy[0])) if pl.value(buy[0]) is not None else 0.0)
    first_ch = max(0.0, float(pl.value(ch[0])) if pl.value(ch[0]) is not None else 0.0)
    first_ch_grid = min(
        max(0.0, float(pl.value(ch_grid[0])) if pl.value(ch_grid[0]) is not None else 0.0),
        first_buy,
    )
    first_dis = max(0.0, float(pl.value(dis[0])) if pl.value(dis[0]) is not None else 0.0)
    first_sell = max(0.0, float(pl.value(sell[0])) if pl.value(sell[0]) is not None else 0.0)

    # Check future peak export reservation
    p_buy_now = float(p_buy_pred[0])
    reserved_soc = 0.0
    for t in range(1, t_steps):
        s_val = float(pl.value(sell[t])) if pl.value(sell[t]) is not None else 0.0
        pv_val = float(pv_pred[t])
        if s_val > pv_val + 0.1:
            net_peak_rev = float(p_sell_pred[t]) * cfg.discharge_efficiency - cfg.degradation_cost_czk_per_kwh
            if net_peak_rev > p_buy_now:
                export_from_bat = s_val - pv_val
                needed_soc = export_from_bat / max(1e-4, cfg.discharge_efficiency)
                reserved_soc = max(reserved_soc, needed_soc)

    return first_ch, first_dis, first_sell, first_ch_grid, reserved_soc


def run_arbitrage_backtest_v3(
    df: pd.DataFrame,
    cfg: OptimizerArbitrageV3Config = CONFIG_ARBITRAGE_V3,
    max_steps: Optional[int] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Execute closed-loop 24h rolling horizon MPC backtest with V3 ML load/PV forecasting and dynamic headroom."""
    df_sorted = df.sort_values("datetime").reset_index(drop=True)
    df_feat = prepare_v3_feature_frame(df_sorted)
    steps = len(df_feat) if max_steps is None else min(len(df_feat), max_steps)
    if steps == 0:
        return pd.DataFrame()

    engine = ForecasterEngineArbitrageV3(retrain_cadence_hours=cfg.retrain_cadence_hours)
    history_len = 168  # 1 week of history for fast adaptive training

    min_bat_soc = cfg.battery_capacity_kwh * cfg.soc_min
    max_bat_soc = cfg.battery_capacity_kwh * cfg.soc_max
    cur_bat_soc = cfg.battery_capacity_kwh * 0.5
    wacse = 2.5

    spot_prices = pd.to_numeric(df_feat["price_czk_per_kwh"], errors="coerce").fillna(2.0).to_numpy(dtype=float)
    p_buy_all = compute_effective_buy_price(spot_prices, cfg)
    p_sell_all = compute_effective_sell_price(spot_prices, cfg)

    loads_tot = pd.to_numeric(df_feat["consumption_kwh"], errors="coerce").fillna(0.3).to_numpy(dtype=float)
    has_phases = all(c in df_feat.columns for c in ("consumption_l1_kwh", "consumption_l2_kwh", "consumption_l3_kwh"))
    if has_phases:
        loads_l1 = pd.to_numeric(df_feat["consumption_l1_kwh"], errors="coerce").fillna(0.1).to_numpy(dtype=float)
        loads_l2 = pd.to_numeric(df_feat["consumption_l2_kwh"], errors="coerce").fillna(0.1).to_numpy(dtype=float)
        loads_l3 = pd.to_numeric(df_feat["consumption_l3_kwh"], errors="coerce").fillna(0.1).to_numpy(dtype=float)
    else:
        loads_l1 = loads_tot / 3.0
        loads_l2 = loads_tot / 3.0
        loads_l3 = loads_tot / 3.0

    pvs = pd.to_numeric(df_feat["production_kwh"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    has_telemetry_series = df_feat["has_telemetry"] if "has_telemetry" in df_feat.columns else pd.Series(True, index=df_feat.index)
    has_telemetry_all = has_telemetry_series.fillna(False).astype(bool).to_numpy()

    log_rows = []
    t_start = time.time()
    metering_str = "Asymmetric (3-phase)" if cfg.asymmetric_metering else "Symmetric"
    print(f"Starting Optimizer Arbitrage V3 backtest (ML Dynamic Forecasting, {metering_str}, SoC {cfg.soc_min*100:.0f}%-{cfg.soc_max*100:.0f}%)...")

    for idx in range(steps):
        has_tel = bool(has_telemetry_all[idx]) and pd.notna(df_feat["consumption_kwh"].iloc[idx] if "consumption_kwh" in df_feat.columns else 0.0)
        actual_spot = float(spot_prices[idx])
        p_buy_act = float(p_buy_all[idx])
        p_sell_act = float(p_sell_all[idx])

        if not has_tel:
            log_rows.append(
                {
                    "datetime": df_feat["datetime"].iloc[idx],
                    "has_telemetry": False,
                    "spot_price_czk": actual_spot,
                    "p_buy": p_buy_act,
                    "p_sell": p_sell_act,
                    "pv_kwh": np.nan,
                    "load_kwh": np.nan,
                    "load_l1_kwh": np.nan,
                    "load_l2_kwh": np.nan,
                    "load_l3_kwh": np.nan,
                    "charge_kwh": np.nan,
                    "discharge_kwh": np.nan,
                    "soc_kwh": cur_bat_soc,
                    "buy_kwh": np.nan,
                    "sell_kwh": np.nan,
                    "curtailment_kwh": np.nan,
                    "cost_buy_czk": np.nan,
                    "revenue_sell_czk": np.nan,
                    "degradation_cost_czk": np.nan,
                    "net_profit_czk": np.nan,
                }
            )
            continue

        actual_l1 = float(loads_l1[idx])
        actual_l2 = float(loads_l2[idx])
        actual_l3 = float(loads_l3[idx])
        actual_load = actual_l1 + actual_l2 + actual_l3
        actual_pv = float(pvs[idx])

        # 1. Update ML Forecasters daily on rolling history
        hist_start = max(0, idx - history_len)
        hist_df = df_feat.iloc[hist_start:idx] if idx >= 24 else None
        engine.maybe_retrain(hist_df, idx)

        # 2. Window for MPC
        h_len = min(cfg.mpc_horizon_hours, steps - idx)
        window_df = df_feat.iloc[idx : idx + h_len].copy()

        # 3. Solve 24h Rolling Horizon LP with V3 Engine
        planned_ch, planned_dis, planned_sell, planned_grid_charge, reserved_soc = solve_mpc_step_v3(
            cur_bat_soc, window_df, cfg, engine
        )

        # 4. Closed-loop physical dispatch execution
        max_possible_ch = max(0.0, (max_bat_soc - cur_bat_soc) / cfg.charge_efficiency)
        max_possible_dis = max(0.0, (cur_bat_soc - min_bat_soc) * cfg.discharge_efficiency)

        actual_solar_surplus = max(0.0, actual_pv - actual_load)
        net_needed = max(0.0, actual_load - actual_pv)

        if planned_grid_charge > 1e-4:
            # Regime 1: DELIBERATE GRID CHARGE
            actual_dis = 0.0
            # Target total charge planned by LP; solar surplus covers it first, grid only covers remainder
            target_ch = max(planned_ch, actual_solar_surplus)
            actual_ch = min(target_ch, max_possible_ch, cfg.battery_power_max_kw)

        elif planned_sell > 1e-4 and planned_dis > 1e-4:
            # Regime 2: COMMERCIAL B2G EXPORT (Battery discharging directly into grid)
            actual_ch = 0.0
            hurdle_rate = (wacse / max(1e-4, cfg.discharge_efficiency)) + cfg.degradation_cost_czk_per_kwh
            if p_sell_act < hurdle_rate:
                actual_dis = min(net_needed, max_possible_dis, cfg.battery_power_max_kw)
            else:
                actual_dis = min(planned_dis, max_possible_dis, cfg.battery_power_max_kw)

        else:
            # Regime 3: AUTONOMOUS BATTERY FIRST
            if actual_solar_surplus > 0:
                actual_dis = 0.0
                actual_ch = min(actual_solar_surplus, max_possible_ch, cfg.battery_power_max_kw)
            else:
                actual_ch = 0.0
                if reserved_soc > 1e-4:
                    safe_avail_soc = max(0.0, cur_bat_soc - (min_bat_soc + reserved_soc))
                    max_dis_allowed = safe_avail_soc * cfg.discharge_efficiency
                    actual_dis = min(net_needed, max_dis_allowed, cfg.battery_power_max_kw)
                else:
                    actual_dis = min(net_needed, max_possible_dis, cfg.battery_power_max_kw)

        # Update battery state of charge & WACSE
        delta_soc = actual_ch * cfg.charge_efficiency - actual_dis / max(1e-4, cfg.discharge_efficiency)
        new_soc = float(np.clip(cur_bat_soc + delta_soc, min_bat_soc, max_bat_soc))

        if actual_ch > 1e-4:
            pv_to_ch = min(actual_ch, max(0.0, actual_pv - actual_load))
            grid_to_ch = max(0.0, actual_ch - pv_to_ch)
            cost_of_new = pv_to_ch * 0.0 + grid_to_ch * p_buy_act
            wacse = (cur_bat_soc * wacse + cost_of_new) / max(0.1, cur_bat_soc + actual_ch * cfg.charge_efficiency)

        cur_bat_soc = new_soc

        # 5. Grid Exchange & Metering (Asymmetric inverter phase matching vs Symmetric division)
        curt_act = 0.0

        if cfg.asymmetric_metering:
            # Asymmetric inverter (Fox-ESS H3): dynamic phase balancing, net exchange
            net_imbalance = actual_load + actual_ch - actual_pv - actual_dis
            buy_act = max(0.0, net_imbalance)
            sell_act = max(0.0, -net_imbalance)

            if sell_act > cfg.grid_limit_kw and cfg.allow_curtailment:
                curt_act += (sell_act - cfg.grid_limit_kw)
                sell_act = cfg.grid_limit_kw

            if p_sell_act < 0 and cfg.allow_curtailment:
                curt_act += sell_act
                sell_act = 0.0
        else:
            # Symmetric inverter: power divided strictly by 3 across phases
            p_inv_ac = actual_pv + actual_dis - actual_ch
            p_inv_phase = p_inv_ac / 3.0
            phase_loads = [actual_l1, actual_l2, actual_l3]

            phase_buys = [max(0.0, lp - p_inv_phase) for lp in phase_loads]
            phase_sells = [max(0.0, p_inv_phase - lp) for lp in phase_loads]

            sell_tot = sum(phase_sells)
            if sell_tot > cfg.grid_limit_kw and cfg.allow_curtailment:
                curt_act += (sell_tot - cfg.grid_limit_kw)
                sell_tot = cfg.grid_limit_kw

            if p_sell_act < 0 and cfg.allow_curtailment:
                curt_act += sell_tot
                sell_tot = 0.0

            buy_act = sum(phase_buys)
            sell_act = sell_tot

        cost_buy = buy_act * p_buy_act
        rev_sell = sell_act * p_sell_act
        deg_cost = cfg.degradation_cost_czk_per_kwh * (actual_ch + actual_dis)
        profit = rev_sell - cost_buy - deg_cost

        log_rows.append(
            {
                "datetime": df_feat["datetime"].iloc[idx],
                "has_telemetry": True,
                "spot_price_czk": actual_spot,
                "p_buy": p_buy_act,
                "p_sell": p_sell_act,
                "pv_kwh": actual_pv,
                "load_kwh": actual_load,
                "load_l1_kwh": actual_l1,
                "load_l2_kwh": actual_l2,
                "load_l3_kwh": actual_l3,
                "charge_kwh": actual_ch,
                "discharge_kwh": actual_dis,
                "soc_kwh": cur_bat_soc,
                "buy_kwh": buy_act,
                "sell_kwh": sell_act,
                "curtailment_kwh": curt_act,
                "cost_buy_czk": cost_buy,
                "revenue_sell_czk": rev_sell,
                "degradation_cost_czk": deg_cost,
                "net_profit_czk": profit,
            }
        )

    duration = time.time() - t_start
    ms_per_step = (duration / max(1, steps)) * 1000.0
    print(f"V3 Simulation completed in {duration:.2f} seconds ({ms_per_step:.1f} ms/step).")

    log_df = pd.DataFrame(log_rows)
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        log_df.to_csv(out_p, sep=";", index=False)
        print(f"Saved V3 trading log to {out_p}")

    return log_df


def compute_arbitrage_v3_kpis(log_df: pd.DataFrame) -> Dict[str, float]:
    """Compute financial and physical KPIs from V3 simulation log."""
    valid = log_df[log_df["has_telemetry"] == True].copy()
    if len(valid) == 0:
        return {
            "total_buy_czk": 0.0,
            "total_sell_czk": 0.0,
            "total_deg_czk": 0.0,
            "net_profit_czk": 0.0,
            "total_pv_kwh": 0.0,
            "total_load_kwh": 0.0,
            "total_buy_kwh": 0.0,
            "total_sell_kwh": 0.0,
            "total_curtailment_kwh": 0.0,
            "total_cycles": 0.0,
            "self_sufficiency_pct": 0.0,
        }

    tot_buy_czk = float(valid["cost_buy_czk"].sum())
    tot_sell_czk = float(valid["revenue_sell_czk"].sum())
    tot_deg_czk = float(valid["degradation_cost_czk"].sum())
    net_profit_czk = float(valid["net_profit_czk"].sum())

    tot_pv_kwh = float(valid["pv_kwh"].sum())
    tot_load_kwh = float(valid["load_kwh"].sum())
    tot_buy_kwh = float(valid["buy_kwh"].sum())
    tot_sell_kwh = float(valid["sell_kwh"].sum())
    tot_curt_kwh = float(valid["curtailment_kwh"].sum()) if "curtailment_kwh" in valid.columns else 0.0

    tot_dis_kwh = float(valid["discharge_kwh"].sum())
    usable_cap = CONFIG_ARBITRAGE_V3.battery_capacity_kwh * (CONFIG_ARBITRAGE_V3.soc_max - CONFIG_ARBITRAGE_V3.soc_min)
    cycles = tot_dis_kwh / max(1e-4, usable_cap)

    self_suff = 100.0 * (1.0 - (tot_buy_kwh / max(1e-4, tot_load_kwh)))
    self_suff = max(0.0, min(100.0, self_suff))

    return {
        "total_buy_czk": tot_buy_czk,
        "total_sell_czk": tot_sell_czk,
        "total_deg_czk": tot_deg_czk,
        "net_profit_czk": net_profit_czk,
        "total_pv_kwh": tot_pv_kwh,
        "total_load_kwh": tot_load_kwh,
        "total_buy_kwh": tot_buy_kwh,
        "total_sell_kwh": tot_sell_kwh,
        "total_curtailment_kwh": tot_curt_kwh,
        "total_cycles": cycles,
        "self_sufficiency_pct": self_suff,
    }
