"""Simulated Battery State Machine for Fox-ESS HV2600 HS 10.4.

Maintains internal energy state, executes 2-minute dynamic steps,
enforces depth-of-discharge (SoC 20%-100%) and continuous power limits (5.0 kW),
and calculates physical energy conservation and financial throughput.
"""

from __future__ import annotations

from dataclasses import dataclass

try:
    from real_time.config import (
        ALLOW_CURTAILMENT,
        BATTERY_CAPACITY_KWH,
        BATTERY_POWER_MAX_W,
        CzechCommand,
        CzechReason,
        DEGRADATION_COST_CZK_PER_KWH,
        EFFICIENCY_CHARGE,
        EFFICIENCY_DISCHARGE,
        EXPORT_FEE_CZK_PER_KWH,
        GRID_LIMIT_KW,
        IMPORT_FEE_CZK_PER_KWH,
        SOC_MAX,
        SOC_MIN,
        VAT_RATE,
    )
except ImportError:
    from config import (
        ALLOW_CURTAILMENT,
        BATTERY_CAPACITY_KWH,
        BATTERY_POWER_MAX_W,
        CzechCommand,
        CzechReason,
        DEGRADATION_COST_CZK_PER_KWH,
        EFFICIENCY_CHARGE,
        EFFICIENCY_DISCHARGE,
        EXPORT_FEE_CZK_PER_KWH,
        GRID_LIMIT_KW,
        IMPORT_FEE_CZK_PER_KWH,
        SOC_MAX,
        SOC_MIN,
        VAT_RATE,
    )


@dataclass
class BatteryStepResult:
    """Outcome of a single dynamic simulation step."""

    new_sim_soc: float         # In percent [SOC_MIN*100, SOC_MAX*100]
    p_bat_w: float             # Actual battery power (positive = discharging, negative = charging)
    p_grid_w: float            # Actual grid exchange (positive = export/sell, negative = import/buy)
    effective_command: str     # Command actually executed (or downgraded by protection)
    effective_reason: str      # Explanation
    profit_step_czk: float     # Step net profit or financial balance (CZK)
    omezeno_w: float = 0.0     # Solar surplus overflow sold due to full battery or curtailed (W)


class FoxEssBatterySimulator:
    """State machine modeling the Fox-ESS HV2600 HS 10.4 (10.24 kWh) system."""

    def __init__(self, initial_soc_pct: float = 50.0) -> None:
        self.capacity_kwh: float = BATTERY_CAPACITY_KWH
        self.soc_min: float = SOC_MIN * 100.0  # 20.0%
        self.soc_max: float = SOC_MAX * 100.0  # 100.0%
        self.max_power_w: float = BATTERY_POWER_MAX_W
        self.soc: float = max(self.soc_min, min(self.soc_max, initial_soc_pct))

    def set_soc(self, soc_pct: float) -> None:
        """Manually align or reset the simulated State of Charge."""
        self.soc = max(self.soc_min, min(self.soc_max, soc_pct))

    def step(
        self,
        command: str,
        target_power_w: float,
        p_home_w: float,
        p_pv_w: float,
        dt_seconds: float,
        price_czk_kwh: float,
        reason: str = "",
    ) -> BatteryStepResult:
        """Execute one dynamic step of duration dt_seconds.

        Conventions:
        - p_home_w: positive electrical load of house (W)
        - p_pv_w: positive solar generation (W)
        - p_bat_w: positive = discharging (power out of battery), negative = charging (power into battery)
        - p_grid_w: positive = export to grid (selling), negative = import from grid (buying)
        """
        dt_hours = max(1.0, dt_seconds) / 3600.0
        # Energy headroom
        current_energy_kwh = (self.soc / 100.0) * self.capacity_kwh
        max_energy_kwh = (self.soc_max / 100.0) * self.capacity_kwh
        min_energy_kwh = (self.soc_min / 100.0) * self.capacity_kwh

        headroom_charge_kwh = max(0.0, max_energy_kwh - current_energy_kwh)
        headroom_discharge_kwh = max(0.0, current_energy_kwh - min_energy_kwh)

        effective_command = command
        effective_reason = ""
        p_bat_w = 0.0

        # -------------------------------------------------------------
        # 1. Evaluate Inverter Commands
        # -------------------------------------------------------------
        if command == CzechCommand.CHARGE_GRID:
            # Force grid charge (never exceed GRID_LIMIT_KW at meter)
            requested_w = min(self.max_power_w, target_power_w if target_power_w > 0 else self.max_power_w)
            max_absorbable_w = (headroom_charge_kwh / (dt_hours * EFFICIENCY_CHARGE)) * 1000.0
            max_grid_ch_w = max(0.0, GRID_LIMIT_KW * 1000.0 - p_home_w + p_pv_w)
            actual_w = min(requested_w, max_absorbable_w, max_grid_ch_w)

            if actual_w <= 10.0:
                effective_command = CzechCommand.STANDBY
                effective_reason = CzechReason.BATTERY_PROTECT_MAX if max_absorbable_w <= 10.0 else CzechReason.STANDBY_SCHEDULE
                p_bat_w = 0.0
            else:
                p_bat_w = -actual_w  # Negative = charging
                if reason:
                    effective_reason = reason
                elif price_czk_kwh < 0:
                    effective_reason = CzechReason.LOW_PRICE
                else:
                    effective_reason = CzechReason.CHARGE_GRID_NORMAL

        elif command == CzechCommand.DISCHARGE_GRID:
            # Arbitrage export to grid
            requested_w = min(self.max_power_w, target_power_w if target_power_w > 0 else self.max_power_w)
            # Max electrical power that can be delivered before hitting 20% SoC
            max_deliverable_w = (headroom_discharge_kwh * EFFICIENCY_DISCHARGE / dt_hours) * 1000.0
            actual_w = min(requested_w, max_deliverable_w)

            if actual_w <= 10.0:
                effective_command = CzechCommand.STANDBY
                effective_reason = CzechReason.BATTERY_PROTECT_MIN
                p_bat_w = 0.0
            else:
                p_bat_w = actual_w  # Positive = discharging
                effective_reason = reason if reason else CzechReason.HIGH_PRICE

        elif command == CzechCommand.COVER_HOME:
            # Self-consumption: cover house load
            net_home_demand = max(0.0, p_home_w - p_pv_w)
            requested_w = min(self.max_power_w, net_home_demand)
            max_deliverable_w = (headroom_discharge_kwh * EFFICIENCY_DISCHARGE / dt_hours) * 1000.0
            actual_w = min(requested_w, max_deliverable_w)

            if actual_w > 10.0:
                p_bat_w = actual_w
                effective_reason = reason if reason else CzechReason.HOME_SAVING
            elif p_pv_w > p_home_w:
                surplus_w = p_pv_w - p_home_w
                if headroom_charge_kwh > 0.01:
                    # Surplus solar automatically goes to battery
                    max_absorbable_w = (headroom_charge_kwh / (dt_hours * EFFICIENCY_CHARGE)) * 1000.0
                    charge_w = min(self.max_power_w, surplus_w, max_absorbable_w)
                    p_bat_w = -charge_w
                    effective_command = CzechCommand.CHARGE_PV
                    effective_reason = CzechReason.PV_SURPLUS
                else:
                    # Battery is full (100%) - sell solar surplus to grid if price is positive
                    p_bat_w = 0.0
                    if price_czk_kwh >= 0:
                        effective_command = CzechCommand.SELL_PV
                        effective_reason = CzechReason.SELL_SURPLUS
                    else:
                        effective_command = CzechCommand.STANDBY
                        effective_reason = CzechReason.NEG_PRICE_CURTAIL
            else:
                effective_command = CzechCommand.STANDBY
                effective_reason = (
                    CzechReason.BATTERY_PROTECT_MIN
                    if headroom_discharge_kwh <= 0.01
                    else "Nulová čistá spotřeba"
                )
                p_bat_w = 0.0

        elif command == CzechCommand.CHARGE_PV:
            # Solar charging only
            surplus_w = max(0.0, p_pv_w - p_home_w)
            max_absorbable_w = (headroom_charge_kwh / (dt_hours * EFFICIENCY_CHARGE)) * 1000.0
            actual_w = min(self.max_power_w, surplus_w, max_absorbable_w)

            if actual_w > 10.0:
                p_bat_w = -actual_w
                effective_reason = reason if reason else CzechReason.PV_SURPLUS
            else:
                # Battery full (100%) - if price >= 0, sell solar surplus to grid!
                p_bat_w = 0.0
                if headroom_charge_kwh <= 0.01 and price_czk_kwh >= 0:
                    effective_command = CzechCommand.SELL_PV
                    effective_reason = CzechReason.SELL_SURPLUS
                else:
                    effective_command = CzechCommand.STANDBY
                    effective_reason = (
                        CzechReason.BATTERY_PROTECT_MAX
                        if headroom_charge_kwh <= 0.01
                        else "Nedostatek sluneční výroby"
                    )

        elif command == CzechCommand.SELL_PV:
            # Direct solar export to grid when battery is already full
            p_bat_w = 0.0
            if price_czk_kwh >= 0:
                effective_command = CzechCommand.SELL_PV
                effective_reason = CzechReason.SELL_SURPLUS
            else:
                effective_command = CzechCommand.STANDBY
                effective_reason = CzechReason.NEG_PRICE_CURTAIL

        else:  # STANDBY or idle
            effective_command = CzechCommand.STANDBY
            effective_reason = reason if reason else CzechReason.STANDBY_SCHEDULE
            p_bat_w = 0.0

        # -------------------------------------------------------------
        # 2. Update Battery SoC
        # -------------------------------------------------------------
        if p_bat_w < 0:
            # Charging
            delta_kwh = abs(p_bat_w) / 1000.0 * dt_hours * EFFICIENCY_CHARGE
            current_energy_kwh += delta_kwh
            throughput_kwh = abs(p_bat_w) / 1000.0 * dt_hours
        elif p_bat_w > 0:
            # Discharging
            delta_kwh = (p_bat_w / 1000.0 * dt_hours) / EFFICIENCY_DISCHARGE
            current_energy_kwh -= delta_kwh
            throughput_kwh = p_bat_w / 1000.0 * dt_hours
        else:
            throughput_kwh = 0.0

        self.soc = round((current_energy_kwh / self.capacity_kwh) * 100.0, 2)
        self.soc = max(self.soc_min, min(self.soc_max, self.soc))

        # -------------------------------------------------------------
        # 3. Electrical Power Balance at Grid Meter
        # P_grid = P_pv + P_bat - P_home (positive = export/sell, negative = import/buy)
        # -------------------------------------------------------------
        p_grid_raw_w = p_pv_w + p_bat_w - p_home_w

        # Curtailment & full-battery overflow tracking (omezeno_w)
        p_sell_eff = price_czk_kwh - EXPORT_FEE_CZK_PER_KWH
        p_buy_eff = (price_czk_kwh + IMPORT_FEE_CZK_PER_KWH) * (1.0 + VAT_RATE)
        grid_limit_w = GRID_LIMIT_KW * 1000.0
        omezeno_w = 0.0

        if p_grid_raw_w > 0:
            if p_sell_eff < 0 and ALLOW_CURTAILMENT:
                p_grid_w = 0.0
                omezeno_w = p_grid_raw_w
            else:
                if p_grid_raw_w > grid_limit_w and ALLOW_CURTAILMENT:
                    omezeno_w += p_grid_raw_w - grid_limit_w
                    p_grid_w = grid_limit_w
                else:
                    p_grid_w = p_grid_raw_w

                # Record solar surplus sold to grid because the battery is full in omezeno
                if (
                    effective_command == CzechCommand.SELL_PV
                    or effective_reason == CzechReason.SELL_SURPLUS
                    or (p_pv_w > p_home_w and p_bat_w <= 0.0 and self.soc >= (self.soc_max - 0.25))
                ):
                    omezeno_w += p_grid_w
        else:
            p_grid_w = p_grid_raw_w

        # -------------------------------------------------------------
        # 4. Financial Step Calculation with Exact Czech Tariffs
        # -------------------------------------------------------------
        grid_kwh = (p_grid_w / 1000.0) * dt_hours
        degradation_cost = throughput_kwh * DEGRADATION_COST_CZK_PER_KWH

        if grid_kwh > 0:
            # Selling to grid: spot minus export fee
            revenue_sell = grid_kwh * p_sell_eff
            cost_buy = 0.0
        else:
            # Buying from grid: (spot + 1.80) * 1.21 VAT
            revenue_sell = 0.0
            cost_buy = abs(grid_kwh) * p_buy_eff

        step_net_profit = revenue_sell - cost_buy - degradation_cost

        return BatteryStepResult(
            new_sim_soc=self.soc,
            p_bat_w=round(p_bat_w, 1),
            p_grid_w=round(p_grid_w, 1),
            effective_command=effective_command,
            effective_reason=effective_reason,
            profit_step_czk=round(step_net_profit, 4),
            omezeno_w=round(omezeno_w, 1),
        )
