"""Real-Time Linear Programming (LP) Microgrid Arbitrage Optimizer V3.

Ports the exact mathematical optimization formulation, constraints, and ML forecasting
from OptimizerArbitrageV3 into the real-time operational pipeline:
- PuLP Linear Programming with CBC solver
- Czech distribution fees (+1.80 CZK/kWh) and 21% VAT on grid imports
- Trader export fee (-0.45 CZK/kWh) on grid exports
- True Battery-to-Grid (B2G) commercial arbitrage with WACSE hurdle rate
- Horizon-aware Dynamic Solar Headroom Reservation
- Terminal SoC valuation to protect stored energy
- Earliest-hour plateau tie-breaking (1e-4 * (t + 1) * ch_grid[t])
- Zero-Export curtailment enforcement on negative export prices
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pulp as pl

try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    from real_time.config import (
        ALLOW_CURTAILMENT,
        BATTERY_CAPACITY_KWH,
        BATTERY_POWER_MAX_KW,
        CzechCommand,
        CzechReason,
        DEGRADATION_COST_CZK_PER_KWH,
        EFFICIENCY_CHARGE,
        EFFICIENCY_DISCHARGE,
        EXPORT_FEE_CZK_PER_KWH,
        GRID_LIMIT_KW,
        IMPORT_FEE_CZK_PER_KWH,
        MPC_HORIZON_HOURS,
        SOC_MAX,
        SOC_MIN,
        VAT_RATE,
    )
except ImportError:
    from config import (
        ALLOW_CURTAILMENT,
        BATTERY_CAPACITY_KWH,
        BATTERY_POWER_MAX_KW,
        CzechCommand,
        CzechReason,
        DEGRADATION_COST_CZK_PER_KWH,
        EFFICIENCY_CHARGE,
        EFFICIENCY_DISCHARGE,
        EXPORT_FEE_CZK_PER_KWH,
        GRID_LIMIT_KW,
        IMPORT_FEE_CZK_PER_KWH,
        MPC_HORIZON_HOURS,
        SOC_MAX,
        SOC_MIN,
        VAT_RATE,
    )

logger = logging.getLogger("LpOptimizerRT")


def compute_effective_buy_price(spot_price: float | np.ndarray) -> float | np.ndarray:
    """Effective import price from grid: (spot + 1.80 CZK) * (1 + 0.21 VAT)."""
    return (spot_price + IMPORT_FEE_CZK_PER_KWH) * (1.0 + VAT_RATE)


def compute_effective_sell_price(spot_price: float | np.ndarray) -> float | np.ndarray:
    """Effective export price to grid: spot - 0.45 CZK (trader fee deducted)."""
    return spot_price - EXPORT_FEE_CZK_PER_KWH


class ScheduleDict(dict):
    """Dictionary supporting lookup by (hour, minute_slot) tuple or by integer hour."""

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return super().__getitem__((key, 0))
        return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        if isinstance(key, int):
            return super().get((key, 0), default)
        return super().get(key, default)

    def __contains__(self, key: Any) -> bool:
        if isinstance(key, int):
            return super().__contains__((key, 0))
        return super().__contains__(key)


@dataclass
class PlannedHourAction:
    """Optimal directive for a specific slot of the MPC planning horizon."""

    hour: int
    command: str
    target_power_w: float
    reason: str
    planned_buy_kw: float
    planned_sell_kw: float
    planned_ch_kw: float
    planned_dis_kw: float
    planned_end_soc_kwh: float
    planned_end_soc_pct: float
    effective_buy_czk: float
    effective_sell_czk: float
    minute_slot: int = 0
    time_str: str = ""
    planned_ch_grid_kw: float = 0.0
    reserved_soc_kwh: float = 0.0
    block_target_soc_kwh: float = 0.0
    boost_max: bool = False
    charge_mode: str = ""  # "MAX" (as much as possible) or "TARGET" (exact planned amount)


def prepare_v3_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer cyclic time, calendar, weather, and autoregressive lag features."""
    frame = df.copy()

    if "datetime" in frame.columns:
        dt_col = pd.to_datetime(frame["datetime"], errors="coerce")
        hour = dt_col.dt.hour.fillna(0.0).to_numpy(dtype=float)
        dayofweek = dt_col.dt.dayofweek.fillna(0.0).to_numpy(dtype=float)
        month = dt_col.dt.month.fillna(1.0).to_numpy(dtype=float)
        dayofyear = dt_col.dt.dayofyear.fillna(1.0).to_numpy(dtype=float)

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
        self._history_load_map: Dict[pd.Timestamp, float] = {}
        self._recent_rolling_24: float = 0.0

    def update_history_context(self, history_df: Optional[pd.DataFrame]) -> None:
        """Cache latest hourly consumption lags and rolling mean for inference."""
        if history_df is None or history_df.empty:
            return
        if "datetime" not in history_df.columns or "consumption_kwh" not in history_df.columns:
            return

        dt_col = pd.to_datetime(history_df["datetime"], errors="coerce")
        if dt_col.dt.tz is not None:
            dt_col = dt_col.dt.tz_localize(None)
        cons = pd.to_numeric(history_df["consumption_kwh"], errors="coerce")
        valid = dt_col.notna() & cons.notna()
        if not valid.any():
            return

        tmp = pd.DataFrame({"hr": dt_col[valid].dt.floor("h"), "cons": cons[valid].astype(float)})
        tmp = tmp.sort_values("hr").drop_duplicates(subset=["hr"], keep="last")
        self._history_load_map = dict(zip(tmp["hr"], tmp["cons"]))
        self._recent_rolling_24 = float(tmp["cons"].tail(24).mean())

    def _populate_missing_load_lags(
        self,
        prepared: pd.DataFrame,
        history_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Populate autoregressive lag features on forecast windows from historical telemetry."""
        if history_df is not None:
            self.update_history_context(history_df)

        if not self._history_load_map or "datetime" not in prepared.columns:
            return prepared

        lag_cols = ("lag_24", "lag_48", "lag_168", "rolling_24")
        if all(col in prepared.columns for col in lag_cols):
            return prepared

        dt_col = pd.to_datetime(prepared["datetime"], errors="coerce")
        if dt_col.dt.tz is not None:
            dt_col = dt_col.dt.tz_localize(None)

        lmap = self._history_load_map
        roll24 = self._recent_rolling_24
        l24_list: list[float] = []
        l48_list: list[float] = []
        l168_list: list[float] = []

        for ts in dt_col:
            if pd.isna(ts):
                l24_list.append(roll24)
                l48_list.append(roll24)
                l168_list.append(roll24)
                continue
            t_hr = ts.floor("h")
            v24 = lmap.get(t_hr - pd.Timedelta(hours=24))
            if v24 is None:
                v24 = lmap.get(t_hr - pd.Timedelta(hours=48))
            if v24 is None:
                v24 = lmap.get(t_hr - pd.Timedelta(hours=168), roll24)
            v48 = lmap.get(t_hr - pd.Timedelta(hours=48), v24)
            v168 = lmap.get(t_hr - pd.Timedelta(hours=168), v48)
            l24_list.append(float(v24))
            l48_list.append(float(v48))
            l168_list.append(float(v168))

        out = prepared.copy()
        if "lag_24" not in out.columns:
            out["lag_24"] = l24_list
        if "lag_48" not in out.columns:
            out["lag_48"] = l48_list
        if "lag_168" not in out.columns:
            out["lag_168"] = l168_list
        if "rolling_24" not in out.columns:
            out["rolling_24"] = roll24
        return out

    def maybe_retrain(self, history_df: Optional[pd.DataFrame], current_step: int) -> None:
        self.update_history_context(history_df)
        if history_df is None or len(history_df) < 24:
            return
        if (current_step - self.last_retrain_step) < self.retrain_cadence_hours and len(self.models) > 0:
            return

        prepared = prepare_v3_feature_frame(history_df)

        targets = [
            ("consumption_kwh", FEATURES_LOAD),
            ("production_kwh", FEATURES_PV),
        ]

        for target, features in targets:
            if target not in prepared.columns or not prepared[target].notna().any():
                continue

            valid_mask = prepared[target].notna()
            if "has_telemetry" in prepared.columns:
                valid_mask = valid_mask & (prepared["has_telemetry"] == True)
            if valid_mask.sum() < 12:
                continue

            sub_df = prepared[valid_mask].reset_index(drop=True)
            y = pd.to_numeric(sub_df[target], errors="coerce").fillna(0.0).to_numpy(dtype=float)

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

    def predict_target(
        self,
        target: str,
        window_df: pd.DataFrame,
        history_df: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        t_steps = len(window_df)
        if t_steps == 0:
            return np.array([], dtype=float)

        prepared = prepare_v3_feature_frame(window_df)
        if target == "consumption_kwh":
            prepared = self._populate_missing_load_lags(prepared, history_df=history_df)

        if target not in self.models:
            if target in window_df.columns and window_df[target].notna().any():
                return pd.to_numeric(window_df[target], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if target == "production_kwh":
                return pd.to_numeric(window_df.get("pv_forecast_kwh", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
            return np.full(t_steps, 0.45 if "consumption" in target else 0.0)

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

    def predict_load(
        self,
        window_df: pd.DataFrame,
        history_df: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        return self.predict_target("consumption_kwh", window_df, history_df=history_df)

    def predict_pv(self, window_df: pd.DataFrame) -> np.ndarray:
        return self.predict_target("production_kwh", window_df)


class LpArbitrageOptimizerRT:
    """Real-Time Linear Programming Arbitrage Optimizer V3 (puLP / CBC).

    Executes 24h rolling horizon MPC with:
    - Horizon-aware Dynamic Solar Headroom Reservation
    - Terminal SoC valuation
    - Low-price plateau tie-breaking
    - Zero export on negative price curtailment
    """

    def __init__(self) -> None:
        self.capacity_kwh = BATTERY_CAPACITY_KWH
        self.soc_min_kwh = SOC_MIN * BATTERY_CAPACITY_KWH
        self.soc_max_kwh = SOC_MAX * BATTERY_CAPACITY_KWH
        self.power_max_kw = BATTERY_POWER_MAX_KW
        self.charge_eff = EFFICIENCY_CHARGE
        self.discharge_eff = EFFICIENCY_DISCHARGE
        self.inv_discharge_eff = 1.0 / max(1e-4, EFFICIENCY_DISCHARGE)
        self.degradation_cost = DEGRADATION_COST_CZK_PER_KWH
        self.grid_limit = GRID_LIMIT_KW

    def solve_horizon(
        self,
        current_soc_kwh: float,
        spot_prices: list[float] | np.ndarray,
        pv_forecast_kw: list[float] | np.ndarray,
        load_forecast_kw: list[float] | np.ndarray,
        hours_of_day: list[int] | np.ndarray,
        cloud_cover_pct: list[float] | np.ndarray | None = None,
        dt_hours: float = 1.0,
        minute_slots: list[int] | None = None,
        window_df: Optional[pd.DataFrame] = None,
    ) -> ScheduleDict:
        """Solve rolling horizon LP with V3 formulation and return optimal schedule (15-min or 1-hour)."""
        max_steps = int(MPC_HORIZON_HOURS / dt_hours) if dt_hours > 0 else 24
        t_steps = min(len(spot_prices), len(pv_forecast_kw), len(load_forecast_kw), max_steps)
        if t_steps == 0:
            return ScheduleDict()

        spots = np.asarray(spot_prices[:t_steps], dtype=float)
        pvs = np.maximum(0.0, np.asarray(pv_forecast_kw[:t_steps], dtype=float))
        loads = np.maximum(0.0, np.asarray(load_forecast_kw[:t_steps], dtype=float))
        hours = np.asarray(hours_of_day[:t_steps], dtype=int)
        m_slots = np.asarray(minute_slots[:t_steps], dtype=int) if minute_slots is not None else np.zeros(t_steps, dtype=int)

        surplus_pv = np.maximum(0.0, pvs - loads)
        p_buy_pred = compute_effective_buy_price(spots)
        p_sell_pred = compute_effective_sell_price(spots)

        cur_soc = float(np.clip(current_soc_kwh, self.soc_min_kwh, self.soc_max_kwh))

        prob = pl.LpProblem("Microgrid_Arbitrage_RT_MPC_V3", pl.LpMinimize)

        # Decision variables
        buy = [pl.LpVariable(f"b_{t}", lowBound=0.0, upBound=self.grid_limit) for t in range(t_steps)]
        sell = [pl.LpVariable(f"s_{t}", lowBound=0.0, upBound=self.grid_limit) for t in range(t_steps)]
        ch_pv = [pl.LpVariable(f"cpv_{t}", lowBound=0.0, upBound=self.power_max_kw) for t in range(t_steps)]
        ch_grid = [pl.LpVariable(f"cgrid_{t}", lowBound=0.0, upBound=self.power_max_kw) for t in range(t_steps)]
        ch = [pl.LpVariable(f"c_{t}", lowBound=0.0, upBound=self.power_max_kw) for t in range(t_steps)]
        dis = [pl.LpVariable(f"d_{t}", lowBound=0.0, upBound=self.power_max_kw) for t in range(t_steps)]
        soc = [pl.LpVariable(f"soc_{t}", lowBound=self.soc_min_kwh, upBound=self.soc_max_kwh) for t in range(t_steps)]
        curt = [pl.LpVariable(f"curt_{t}", lowBound=0.0, upBound=max(0.0, float(pvs[t]))) for t in range(t_steps)]

        # Terminal SoC valuation
        avoided_purchase_val = float(np.mean(p_buy_pred)) * self.discharge_eff - self.degradation_cost
        export_val = float(np.mean(p_sell_pred)) + self.degradation_cost
        terminal_val = max(0.5, min(avoided_purchase_val, export_val * 1.5))
        cost_terms = [-terminal_val * soc[t_steps - 1]]

        for t in range(t_steps):
            # Costs with early tie-breaker
            cost_terms.append(buy[t] * float(p_buy_pred[t]) * dt_hours)
            cost_terms.append(-sell[t] * float(p_sell_pred[t]) * dt_hours)
            cost_terms.append(self.degradation_cost * (ch[t] + dis[t]) * dt_hours)
            if spots[t] < 0:
                cost_terms.append(1e-4 * (t + 1) * ch_grid[t])
            cost_terms.append(0.005 * curt[t] * dt_hours)

            # Energy balance
            prob += buy[t] + float(pvs[t]) + dis[t] == float(loads[t]) + sell[t] + ch[t] + curt[t]

            # Charging composition
            prob += ch[t] == ch_pv[t] + ch_grid[t]
            prob += ch_pv[t] <= float(surplus_pv[t])
            prob += ch_grid[t] <= buy[t]

            # Battery continuity
            prev = cur_soc if t == 0 else soc[t - 1]
            prob += soc[t] == prev + (self.charge_eff * ch[t] - dis[t] * self.inv_discharge_eff) * dt_hours

            # Zero export restriction on negative sell price
            if p_sell_pred[t] < 0 and ALLOW_CURTAILMENT:
                prob += sell[t] == 0.0

            # DYNAMIC SOLAR HEADROOM RESERVATION
            # Preserves solar headroom for upcoming daytime solar while allowing evening B2G export and night pre-charge
            if surplus_pv[t] > 0.05:
                rem_solar_block = 0.0
                for k in range(t, t_steps):
                    if k > t and (hours[k] in [23, 0, 1, 2, 3, 4] and pvs[k] < 0.15):
                        break
                    rem_solar_block += float(surplus_pv[k])
                rem_solar = rem_solar_block * self.charge_eff * dt_hours
                allowed_soc_before_solar = max(self.soc_min_kwh, self.soc_max_kwh - rem_solar)
                prob += (soc[t] - self.charge_eff * ch_pv[t] * dt_hours) <= max(cur_soc, allowed_soc_before_solar)

        prob += pl.lpSum(cost_terms)
        prob.solve(pl.PULP_CBC_CMD(msg=False))

        schedule = ScheduleDict()
        if pl.LpStatus[prob.status] not in ("Optimal", "Feasible"):
            logger.warning("PuLP LP solver did not find optimal solution (status %s).", pl.LpStatus[prob.status])
            return schedule

        vals_ch = [max(0.0, float(pl.value(ch[t])) if pl.value(ch[t]) is not None else 0.0) for t in range(t_steps)]
        vals_ch_pv = [max(0.0, float(pl.value(ch_pv[t])) if pl.value(ch_pv[t]) is not None else 0.0) for t in range(t_steps)]
        vals_ch_grid = [max(0.0, float(pl.value(ch_grid[t])) if pl.value(ch_grid[t]) is not None else 0.0) for t in range(t_steps)]
        vals_dis = [max(0.0, float(pl.value(dis[t])) if pl.value(dis[t]) is not None else 0.0) for t in range(t_steps)]
        vals_buy = [max(0.0, float(pl.value(buy[t])) if pl.value(buy[t]) is not None else 0.0) for t in range(t_steps)]
        vals_sell = [max(0.0, float(pl.value(sell[t])) if pl.value(sell[t]) is not None else 0.0) for t in range(t_steps)]
        vals_soc = [max(self.soc_min_kwh, float(pl.value(soc[t])) if pl.value(soc[t]) is not None else cur_soc) for t in range(t_steps)]

        # Compute per-slot reserved_soc_kwh across the full MPC horizon:
        # 1) Protect energy reserved for upcoming profitable B2G exports.
        # 2) When LP intentionally plans STANDBY at slot t, protect energy reserved
        #    for strictly more expensive upcoming self-consumption (COVER_HOME) peaks
        #    before the next grid-charging wave.
        reserved_by_slot = [0.0] * t_steps
        for t in range(t_steps):
            p_buy_t = float(p_buy_pred[t])
            res_t = 0.0
            for k in range(t + 1, t_steps):
                pv_k = float(pvs[k])
                if vals_sell[k] > pv_k + 0.1:
                    net_peak_rev = float(p_sell_pred[k]) * self.discharge_eff - self.degradation_cost
                    if net_peak_rev > p_buy_t:
                        export_from_bat = (vals_sell[k] - pv_k) * dt_hours
                        res_t = max(res_t, export_from_bat * self.inv_discharge_eff)

            if vals_ch_grid[t] <= 0.05 and vals_ch[t] <= 0.05 and vals_dis[t] <= 0.05:
                future_peak_need = 0.0
                for k in range(t + 1, t_steps):
                    if vals_ch_grid[k] > 0.05:
                        break
                    if vals_dis[k] > 0.05 and float(p_buy_pred[k]) > p_buy_t + 0.50:
                        future_peak_need += vals_dis[k] * dt_hours * self.inv_discharge_eff
                res_t = max(res_t, min(future_peak_need, max(0.0, vals_soc[t] - self.soc_min_kwh)))

            reserved_by_slot[t] = res_t

        for t in range(t_steps):
            h = int(hours[t])
            m = int(m_slots[t]) if minute_slots is not None else 0

            val_ch = vals_ch[t]
            val_ch_grid = vals_ch_grid[t]
            val_dis = vals_dis[t]
            val_buy = vals_buy[t]
            val_sell = vals_sell[t]
            val_soc = vals_soc[t]
            soc_pct = (val_soc / self.capacity_kwh) * 100.0

            # Per-slot charging mode flag:
            # - "MAX" (boost_max=True): slot hit grid/inverter limit or negative price -> charge as much as possible
            # - "TARGET" (boost_max=False): LP intentionally left spare capacity -> stick to planned amount
            boost_max = False
            charge_mode = ""
            block_target_soc = val_soc
            if val_ch_grid > 0.05:
                boost_max = bool(
                    (val_buy >= self.grid_limit - 0.15)
                    or (val_ch >= self.power_max_kw - 0.15)
                    or (spots[t] < 0)
                )
                charge_mode = "MAX" if boost_max else "TARGET"

                # Inspect the full grid-charging wave before discharge or solar charging starts
                all_wave_max = True
                stopped_by_solar = False
                for k in range(t, t_steps):
                    if k > t and vals_ch_pv[k] > 0.05:
                        stopped_by_solar = True
                        break
                    if k > t and vals_dis[k] > 0.05:
                        break
                    if vals_soc[k] > block_target_soc:
                        block_target_soc = vals_soc[k]
                    if vals_ch_grid[k] > 0.05:
                        k_max = bool(
                            (vals_buy[k] >= self.grid_limit - 0.15)
                            or (vals_ch[k] >= self.power_max_kw - 0.15)
                            or (spots[k] < 0)
                        )
                        if not k_max:
                            all_wave_max = False

                # If every slot in the wave hit the physical bottleneck and no solar charging follows,
                # LP wanted 100% SoC but ran out of grid/inverter capacity under the load forecast.
                if all_wave_max and not stopped_by_solar:
                    block_target_soc = self.soc_max_kwh

            cmd = CzechCommand.STANDBY
            reason = CzechReason.STANDBY_SCHEDULE
            target_power_w = 0.0

            if val_ch_grid > 0.05:
                cmd = CzechCommand.CHARGE_GRID
                target_power_w = round(val_ch * 1000.0, 0)
                reason = CzechReason.LOW_PRICE if spots[t] < 0 else CzechReason.CHARGE_GRID_NORMAL
            elif val_ch > 0.05:
                cmd = CzechCommand.CHARGE_PV
                target_power_w = round(val_ch * 1000.0, 0)
                reason = CzechReason.PV_SURPLUS
            elif val_dis > 0.05:
                target_power_w = round(val_dis * 1000.0, 0)
                if val_sell > float(pvs[t]) + 0.1:
                    cmd = CzechCommand.DISCHARGE_GRID
                    reason = CzechReason.HIGH_PRICE
                else:
                    cmd = CzechCommand.COVER_HOME
                    reason = CzechReason.HOME_SAVING

            start_min = m * 15 if dt_hours == 0.25 else 0
            end_min = start_min + 15 if dt_hours == 0.25 else 0
            slot_str = f"{h:02d}:{start_min:02d} - {h:02d}:{end_min:02d}" if dt_hours == 0.25 else f"{h:02d}:00"

            action = PlannedHourAction(
                hour=h,
                command=cmd,
                target_power_w=target_power_w,
                reason=reason,
                planned_buy_kw=round(val_buy, 2),
                planned_sell_kw=round(val_sell, 2),
                planned_ch_kw=round(val_ch, 2),
                planned_dis_kw=round(val_dis, 2),
                planned_end_soc_kwh=round(val_soc, 3),
                planned_end_soc_pct=round(soc_pct, 1),
                effective_buy_czk=round(float(p_buy_pred[t]), 3),
                effective_sell_czk=round(float(p_sell_pred[t]), 3),
                minute_slot=m,
                time_str=slot_str,
                planned_ch_grid_kw=round(val_ch_grid, 2),
                reserved_soc_kwh=round(reserved_by_slot[t], 3),
                block_target_soc_kwh=round(block_target_soc, 3),
                boost_max=boost_max,
                charge_mode=charge_mode,
            )

            if dt_hours < 0.5:
                if (h, m) not in schedule:
                    schedule[(h, m)] = action
            else:
                if h not in schedule:
                    schedule[h] = action

        return schedule
