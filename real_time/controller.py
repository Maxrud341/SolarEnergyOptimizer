"""Real-Time Microgrid Arbitrage Controller and Dispatcher V3.

Combines Day-Ahead spot price forecasts, solar radiation forecasts,
machine learning load forecasting (ForecasterEngineArbitrageV3),
and real-time telemetry to determine optimal inverter dispatch
using the mathematical Linear Programming (LP) optimization model
(identical to OptimizerArbitrageV3) solved via PuLP and CBC.
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import Any

import numpy as np
import pandas as pd

try:
    from real_time.battery_sim import BatteryStepResult, FoxEssBatterySimulator
    from real_time.config import (
        BATTERY_CAPACITY_KWH,
        BATTERY_POWER_MAX_W,
        CzechCommand,
        CzechReason,
        DEGRADATION_COST_CZK_PER_KWH,
        EFFICIENCY_CHARGE,
        EFFICIENCY_DISCHARGE,
        EXPORT_FEE_CZK_PER_KWH,
        FORECAST_LOAD_SAFETY_FACTOR,
        FORECAST_PV_SAFETY_FACTOR,
        GRID_LIMIT_KW,
        IMPORT_FEE_CZK_PER_KWH,
        SOC_MAX,
        SOC_MIN,
        VAT_RATE,
    )
    from real_time.database import get_hourly_telemetry_history
    from real_time.lp_optimizer import (
        ForecasterEngineArbitrageV3,
        LpArbitrageOptimizerRT,
        PlannedHourAction,
        prepare_v3_feature_frame,
    )
    from real_time.price_fetcher import SpotPriceFetcher
    from real_time.weather_fetcher import SolarWeatherFetcher
except ImportError:
    from battery_sim import BatteryStepResult, FoxEssBatterySimulator
    from config import (
        BATTERY_CAPACITY_KWH,
        BATTERY_POWER_MAX_W,
        CzechCommand,
        CzechReason,
        DEGRADATION_COST_CZK_PER_KWH,
        EFFICIENCY_CHARGE,
        EFFICIENCY_DISCHARGE,
        EXPORT_FEE_CZK_PER_KWH,
        FORECAST_LOAD_SAFETY_FACTOR,
        FORECAST_PV_SAFETY_FACTOR,
        GRID_LIMIT_KW,
        IMPORT_FEE_CZK_PER_KWH,
        SOC_MAX,
        SOC_MIN,
        VAT_RATE,
    )
    from database import get_hourly_telemetry_history
    from lp_optimizer import (
        ForecasterEngineArbitrageV3,
        LpArbitrageOptimizerRT,
        PlannedHourAction,
        prepare_v3_feature_frame,
    )
    from price_fetcher import SpotPriceFetcher
    from weather_fetcher import SolarWeatherFetcher

logger = logging.getLogger("RealTimeController")


class RealTimeController:
    """Core decision engine executing real-time V3 LP arbitrage dispatch."""

    def __init__(self, initial_soc: float = 50.0) -> None:
        self.price_fetcher = SpotPriceFetcher()
        self.weather_fetcher = SolarWeatherFetcher()
        self.lp_optimizer = LpArbitrageOptimizerRT()
        self.battery_sim = FoxEssBatterySimulator(initial_soc_pct=initial_soc)
        self.engine = ForecasterEngineArbitrageV3(retrain_cadence_hours=24)

        self._lp_schedule: dict[Any, PlannedHourAction] = {}
        self._last_schedule_key: str = ""
        self._replan_needed: bool = False
        self._boosted_slot_key: str = ""
        self.wacse: float = 2.5  # Weighted Average Cost of Stored Energy (CZK/kWh)

    def sync_sim_soc_with_hardware(self, real_soc: float) -> None:
        """Align simulated SoC with physical hardware (used upon cold start or after long outage)."""
        self.battery_sim.set_soc(real_soc)

    def update_daily_schedule_if_needed(self, current_dt: dt.datetime | None = None) -> None:
        """Execute PuLP 24-hour Linear Programming MPC optimization using V3 ML forecasting.

        Recalculates hourly, immediately if a boosted charge ended/hit target SoC,
        or at the 15-minute boundary following a boosted interval so planned and real SoC converge.
        """
        ref_dt = current_dt or dt.datetime.now()
        hour_start = ref_dt.replace(minute=0, second=0, microsecond=0)
        slot_start = ref_dt.replace(minute=(ref_dt.minute // 15) * 15, second=0, microsecond=0)
        schedule_key = hour_start.strftime("%Y-%m-%d-%H")
        current_slot_key = slot_start.strftime("%Y-%m-%d-%H-%M")

        boost_finished = bool(self._boosted_slot_key and self._boosted_slot_key != current_slot_key)
        need_mid_hour_replan = self._replan_needed or boost_finished

        if schedule_key == self._last_schedule_key and self._lp_schedule and not need_mid_hour_replan:
            return

        fetch_start = slot_start if need_mid_hour_replan else hour_start
        prices_df = self.price_fetcher.get_price_vector_15min(start_dt=fetch_start, hours=24)
        if prices_df.empty:
            return

        pv_df = self.weather_fetcher.get_pv_forecast_vector_15min(start_dt=fetch_start, hours=24)
        if not pv_df.empty and "start" in pv_df.columns:
            aligned_df = pd.merge(prices_df, pv_df, on="start", how="inner")
            if aligned_df.empty:
                aligned_df = prices_df.copy()
                aligned_df["pv_forecast_kw"] = 0.0
                aligned_df["cloud_pct"] = 50.0
                aligned_df["temp_c"] = 12.0
        else:
            aligned_df = prices_df.copy()
            aligned_df["pv_forecast_kw"] = 0.0
            aligned_df["cloud_pct"] = 50.0
            aligned_df["temp_c"] = 12.0

        pv_forecast = aligned_df["pv_forecast_kw"].tolist()
        spot_prices = aligned_df["price_czk_kwh"].tolist()
        hours_of_day = [row["start"].hour for _, row in aligned_df.iterrows()]
        minute_slots = [row["start"].minute // 15 for _, row in aligned_df.iterrows()]
        cloud_forecast = aligned_df["cloud_pct"].tolist() if "cloud_pct" in aligned_df.columns else None

        # 1. Update ML Forecasters with recent rolling historical telemetry from SQLite
        hist_df = get_hourly_telemetry_history(hours=168)
        current_step_idx = int(hour_start.timestamp() // 3600)
        self.engine.maybe_retrain(hist_df, current_step_idx)

        # 2. Build horizon window for ML Load & PV Prediction
        window_dict = {
            "datetime": aligned_df["start"],
            "price_czk_per_kwh": spot_prices,
            "pv_forecast_kwh": pv_forecast,
            "production_kwh": pv_forecast,
        }
        if "cloud_pct" in aligned_df.columns:
            window_dict["cloud_cover_pct"] = aligned_df["cloud_pct"].tolist()
        if "temp_c" in aligned_df.columns:
            window_dict["temperature_c"] = aligned_df["temp_c"].tolist()

        window_df = pd.DataFrame(window_dict)

        # Predict dynamic household consumption via V3 ML engine (with historical lags)
        load_pred_array = self.engine.predict_load(window_df, history_df=hist_df)
        if len(load_pred_array) == len(aligned_df):
            load_forecast = [float(x) for x in load_pred_array]
        else:
            # Fallback baseline
            load_forecast = []
            for _, row in aligned_df.iterrows():
                h = row["start"].hour
                if 17 <= h <= 22:
                    load_forecast.append(0.80)
                elif 7 <= h <= 16:
                    load_forecast.append(0.45)
                else:
                    load_forecast.append(0.25)

        # Apply asymmetric risk safety margins from config to prevent mid-peak depletion
        pv_forecast_lp = [max(0.0, float(x) * FORECAST_PV_SAFETY_FACTOR) for x in pv_forecast]
        load_forecast_lp = [max(0.0, float(x) * FORECAST_LOAD_SAFETY_FACTOR) for x in load_forecast]

        cur_soc_kwh = (self.battery_sim.soc / 100.0) * BATTERY_CAPACITY_KWH

        # Solve Linear Programming Horizon (V3 Dynamic Solar Headroom MPC) with 15-min intervals
        schedule = self.lp_optimizer.solve_horizon(
            current_soc_kwh=cur_soc_kwh,
            spot_prices=spot_prices,
            pv_forecast_kw=pv_forecast_lp,
            load_forecast_kw=load_forecast_lp,
            hours_of_day=hours_of_day,
            cloud_cover_pct=cloud_forecast,
            dt_hours=0.25,
            minute_slots=minute_slots,
            window_df=window_df,
        )

        if schedule:
            self._lp_schedule = schedule
            self._last_schedule_key = schedule_key
            self._replan_needed = False
            self._boosted_slot_key = ""
            logger.info("LP Arbitrage V3 15-min schedule refreshed for %d slots ahead via PuLP.", len(schedule))

    def decide_tick_action(
        self,
        current_time_dt: dt.datetime,
        price_czk: float,
        p_home_w: float,
        p_pv_w: float,
        real_soc: float,
        dt_seconds: float,
    ) -> tuple[dict[str, Any], BatteryStepResult]:
        """Compute the optimal action for the current 2-minute tick using V3 closed-loop dispatch.

        Returns:
            (command_json_payload, step_result)
        """
        self.update_daily_schedule_if_needed(current_time_dt)

        current_hour = current_time_dt.hour
        current_slot = current_time_dt.minute // 15
        current_slot_key = current_time_dt.replace(
            minute=current_slot * 15, second=0, microsecond=0
        ).strftime("%Y-%m-%d-%H-%M")
        planned_action = self._lp_schedule.get((current_hour, current_slot)) or self._lp_schedule.get(current_hour)

        # Dynamic physical capabilities for this tick
        dt_h = max(1.0, dt_seconds) / 3600.0
        cur_soc_kwh = (self.battery_sim.soc / 100.0) * BATTERY_CAPACITY_KWH
        min_soc_kwh = SOC_MIN * BATTERY_CAPACITY_KWH
        max_soc_kwh = SOC_MAX * BATTERY_CAPACITY_KWH

        headroom_ch_kwh = max(0.0, max_soc_kwh - cur_soc_kwh)
        headroom_dis_kwh = max(0.0, cur_soc_kwh - min_soc_kwh)

        max_ch_power_w = min(BATTERY_POWER_MAX_W, (headroom_ch_kwh / (dt_h * EFFICIENCY_CHARGE)) * 1000.0)
        max_dis_power_w = min(BATTERY_POWER_MAX_W, (headroom_dis_kwh * EFFICIENCY_DISCHARGE / dt_h) * 1000.0)

        solar_surplus_w = max(0.0, p_pv_w - p_home_w)
        load_deficit_w = max(0.0, p_home_w - p_pv_w)

        p_buy_eff = (price_czk + IMPORT_FEE_CZK_PER_KWH) * (1.0 + VAT_RATE)
        p_sell_eff = price_czk - EXPORT_FEE_CZK_PER_KWH

        planned_ch_grid_kw = planned_action.planned_ch_grid_kw if planned_action else 0.0
        planned_sell_kw = planned_action.planned_sell_kw if planned_action else 0.0
        planned_dis_kw = planned_action.planned_dis_kw if planned_action else 0.0
        planned_ch_kw = planned_action.planned_ch_kw if planned_action else 0.0
        reserved_soc_kwh = planned_action.reserved_soc_kwh if planned_action else 0.0

        # =========================================================================
        # V3 THREE-REGIME CLOSED-LOOP DISPATCH LOGIC
        # =========================================================================

        # REGIME 1: DELIBERATE GRID CHARGE
        # Triggered when LP explicitly planned grid charging in this slot.
        # Dynamically boosts up to remaining grid headroom (GRID_LIMIT - P_home + P_pv)
        # while strictly halting before 100% SoC or the LP block's target SoC.
        if planned_ch_grid_kw > 0.05 or (planned_action and planned_action.command == CzechCommand.CHARGE_GRID):
            if self.battery_sim.soc >= (SOC_MAX * 100.0 - 0.2) or headroom_ch_kwh <= 0.02:
                self._replan_needed = True
                if solar_surplus_w > 0 and p_sell_eff >= 0:
                    command = CzechCommand.SELL_PV
                    target_power_w = solar_surplus_w
                    reason = CzechReason.SELL_SURPLUS
                else:
                    command = CzechCommand.STANDBY
                    target_power_w = 0.0
                    reason = CzechReason.BATTERY_PROTECT_MAX
            else:
                block_target_kwh = (
                    planned_action.block_target_soc_kwh
                    if (planned_action and planned_action.block_target_soc_kwh > min_soc_kwh)
                    else max_soc_kwh
                )
                effective_target_kwh = min(max_soc_kwh, block_target_kwh)

                if cur_soc_kwh >= (effective_target_kwh - 0.02):
                    self._replan_needed = True
                    command = CzechCommand.STANDBY
                    target_power_w = 0.0
                    reason = (
                        CzechReason.BATTERY_PROTECT_MAX
                        if effective_target_kwh >= (max_soc_kwh - 0.05)
                        else CzechReason.TARGET_SOC_REACHED
                    )
                else:
                    planned_buy_kw = planned_action.planned_buy_kw if planned_action else 0.0
                    grid_limit_w = GRID_LIMIT_KW * 1000.0
                    grid_available_ch_w = max(0.0, grid_limit_w - p_home_w + p_pv_w)

                    # Use explicit per-slot charge_mode/boost_max flag when set; fallback to grid-limit check for legacy test fixtures
                    if planned_action and planned_action.charge_mode:
                        allow_boost = bool(planned_action.boost_max)
                    else:
                        allow_boost = bool((planned_action and planned_action.boost_max) or planned_buy_kw >= (GRID_LIMIT_KW - 0.15) or price_czk < 0)

                    if allow_boost:
                        target_ch_w = max(planned_ch_kw * 1000.0, solar_surplus_w, grid_available_ch_w)
                    else:
                        target_ch_w = max(planned_ch_kw * 1000.0, solar_surplus_w)

                    target_headroom_kwh = max(0.0, effective_target_kwh - cur_soc_kwh)
                    max_target_power_w = (target_headroom_kwh / (dt_h * EFFICIENCY_CHARGE)) * 1000.0
                    desired_ch_w = min(BATTERY_POWER_MAX_W, target_ch_w, grid_available_ch_w)
                    target_power_w = min(desired_ch_w, max_ch_power_w, max_target_power_w)

                    if target_power_w > 10.0:
                        command = CzechCommand.CHARGE_GRID
                        is_tapered = (target_power_w < desired_ch_w - 50.0)
                        is_boosted = (target_power_w > (planned_ch_kw * 1000.0 + 50.0))
                        if price_czk < 0:
                            reason = CzechReason.LOW_PRICE
                        elif is_tapered:
                            reason = CzechReason.CHARGE_GRID_TAPER
                        elif is_boosted:
                            reason = CzechReason.CHARGE_GRID_BOOST
                        else:
                            reason = CzechReason.CHARGE_GRID_NORMAL
                        if is_boosted:
                            self._boosted_slot_key = current_slot_key
                    else:
                        self._replan_needed = True
                        command = CzechCommand.STANDBY
                        target_power_w = 0.0
                        reason = (
                            CzechReason.BATTERY_PROTECT_MAX
                            if effective_target_kwh >= (max_soc_kwh - 0.05)
                            else CzechReason.TARGET_SOC_REACHED
                        )

        # REGIME 2: COMMERCIAL B2G EXPORT
        # Triggered when LP planned simultaneous discharge and grid export
        elif (planned_sell_kw > 0.05 and planned_dis_kw > 0.05) or (planned_action and planned_action.command == CzechCommand.DISCHARGE_GRID):
            hurdle_rate = (self.wacse / EFFICIENCY_DISCHARGE) + DEGRADATION_COST_CZK_PER_KWH
            if p_sell_eff >= hurdle_rate:
                # Hurdle rate satisfied: execute commercial B2G discharge
                target_power_w = min(BATTERY_POWER_MAX_W, planned_dis_kw * 1000.0, max_dis_power_w)
                if target_power_w > 10.0:
                    command = CzechCommand.DISCHARGE_GRID
                    reason = CzechReason.HIGH_PRICE
                else:
                    command = CzechCommand.STANDBY
                    target_power_w = 0.0
                    reason = CzechReason.BATTERY_PROTECT_MIN
            else:
                # Below hurdle rate: protect battery, only cover home load
                target_power_w = min(BATTERY_POWER_MAX_W, load_deficit_w, max_dis_power_w)
                if target_power_w > 10.0:
                    command = CzechCommand.COVER_HOME
                    reason = CzechReason.B2G_BELOW_HURDLE
                else:
                    command = CzechCommand.STANDBY
                    target_power_w = 0.0
                    reason = CzechReason.BATTERY_PROTECT_MIN

        # REGIME 3: AUTONOMOUS SELF-CONSUMPTION (Battery First)
        else:
            if solar_surplus_w > 0:
                # Surplus solar available: charge battery first
                if self.battery_sim.soc < (SOC_MAX * 100.0 - 0.2):
                    command = CzechCommand.CHARGE_PV
                    target_power_w = min(BATTERY_POWER_MAX_W, solar_surplus_w, max_ch_power_w)
                    reason = CzechReason.PV_SURPLUS
                elif p_sell_eff >= 0:
                    # Battery full (100%): sell solar surplus to grid
                    command = CzechCommand.SELL_PV
                    target_power_w = solar_surplus_w
                    reason = CzechReason.SELL_SURPLUS
                else:
                    # Curtail surplus solar on negative export price
                    command = CzechCommand.STANDBY
                    target_power_w = 0.0
                    reason = CzechReason.NEG_PRICE_CURTAIL
            else:
                # Deficit condition: house load exceeds solar generation
                if self.battery_sim.soc > (SOC_MIN * 100.0 + 0.1):
                    is_peak_reserved = False
                    if reserved_soc_kwh > 0.05:
                        safe_soc_kwh = max(0.0, cur_soc_kwh - (min_soc_kwh + reserved_soc_kwh))
                        safe_dis_w = (safe_soc_kwh * EFFICIENCY_DISCHARGE / dt_h) * 1000.0
                        target_power_w = min(BATTERY_POWER_MAX_W, load_deficit_w, safe_dis_w, max_dis_power_w)
                        if safe_dis_w <= 10.0:
                            is_peak_reserved = True
                    else:
                        target_power_w = min(BATTERY_POWER_MAX_W, load_deficit_w, max_dis_power_w)

                    if target_power_w > 10.0:
                        command = CzechCommand.COVER_HOME
                        reason = CzechReason.HOME_SAVING
                    else:
                        command = CzechCommand.STANDBY
                        target_power_w = 0.0
                        reason = CzechReason.PEAK_RESERVATION if is_peak_reserved else CzechReason.BATTERY_PROTECT_MIN
                else:
                    command = CzechCommand.STANDBY
                    target_power_w = 0.0
                    reason = CzechReason.BATTERY_PROTECT_MIN

        # Hardware safety guards
        if command in (CzechCommand.DISCHARGE_GRID, CzechCommand.COVER_HOME):
            if self.battery_sim.soc <= (SOC_MIN * 100.0 + 0.1):
                command = CzechCommand.STANDBY
                target_power_w = 0.0
                reason = CzechReason.BATTERY_PROTECT_MIN

        if command in (CzechCommand.CHARGE_GRID, CzechCommand.CHARGE_PV):
            if self.battery_sim.soc >= (SOC_MAX * 100.0 - 0.2):
                if solar_surplus_w > 0 and p_sell_eff >= 0:
                    command = CzechCommand.SELL_PV
                    target_power_w = solar_surplus_w
                    reason = CzechReason.SELL_SURPLUS
                else:
                    command = CzechCommand.STANDBY
                    target_power_w = 0.0
                    reason = CzechReason.BATTERY_PROTECT_MAX

        # Execute simulation step
        step_result = self.battery_sim.step(
            command=command,
            target_power_w=target_power_w,
            p_home_w=p_home_w,
            p_pv_w=p_pv_w,
            dt_seconds=dt_seconds,
            price_czk_kwh=price_czk,
            reason=reason,
        )

        # Dynamic WACSE tracking & post-boost ceiling replan trigger
        if step_result.p_bat_w < -10.0:
            actual_ch_kwh = (abs(step_result.p_bat_w) / 1000.0) * dt_h
            pv_ch_kwh = min(actual_ch_kwh, (solar_surplus_w / 1000.0) * dt_h)
            grid_ch_kwh = max(0.0, actual_ch_kwh - pv_ch_kwh)
            cost_new = grid_ch_kwh * p_buy_eff
            self.wacse = (cur_soc_kwh * self.wacse + cost_new) / max(0.1, cur_soc_kwh + actual_ch_kwh * EFFICIENCY_CHARGE)

        if step_result.effective_command == CzechCommand.CHARGE_GRID:
            new_soc_kwh = (step_result.new_sim_soc / 100.0) * BATTERY_CAPACITY_KWH
            target_check_kwh = (
                min(max_soc_kwh, planned_action.block_target_soc_kwh)
                if (planned_action and planned_action.block_target_soc_kwh > min_soc_kwh)
                else max_soc_kwh
            )
            if step_result.new_sim_soc >= (SOC_MAX * 100.0 - 0.1) or new_soc_kwh >= (target_check_kwh - 0.02):
                self._replan_needed = True

        time_str = current_time_dt.strftime("%d.%m.%Y %H:%M:%S")
        if step_result.effective_command == CzechCommand.SELL_PV:
            cmd_power_w = int(max(0.0, step_result.p_grid_w))
        else:
            cmd_power_w = abs(int(step_result.p_bat_w))

        command_payload = {
            "prikaz": step_result.effective_command,
            "vykon_w": cmd_power_w,
            "duvod": step_result.effective_reason or reason,
            "sim_soc": step_result.new_sim_soc,
            "omezeno_w": round(step_result.omezeno_w, 1),
            "cas": time_str,
        }

        return command_payload, step_result

    def build_failsafe_command(self, current_time_dt: dt.datetime) -> dict[str, Any]:
        """Generate safe fallback command when telemetry stream is lost."""
        time_str = current_time_dt.strftime("%d.%m.%Y %H:%M:%S")
        return {
            "prikaz": CzechCommand.COVER_HOME,
            "vykon_w": 0,
            "duvod": CzechReason.FAILSAFE_TIMEOUT,
            "sim_soc": self.battery_sim.soc,
            "cas": time_str,
        }
