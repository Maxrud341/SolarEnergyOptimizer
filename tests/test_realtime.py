"""Unit Tests for Real-Time MQTT, Battery Simulation, and Storage Subsystem."""

from __future__ import annotations

import datetime as dt
import pytest

from real_time.battery_sim import FoxEssBatterySimulator
from real_time.config import (
    BATTERY_CAPACITY_KWH,
    BATTERY_POWER_MAX_W,
    CzechCommand,
    CzechReason,
    SOC_MAX,
    SOC_MIN,
)
from real_time.controller import RealTimeController
from real_time.database import (
    get_recent_ticks,
    init_db,
    load_sim_soc,
    save_sim_soc,
    save_telemetry_tick,
)


def test_battery_simulator_discharge_protection():
    """Verify that Fox-ESS simulator protects against discharging below 20% SoC."""
    # Start at 20.5% (very close to 20.0% floor)
    sim = FoxEssBatterySimulator(initial_soc_pct=20.5)

    # Request discharge to grid of 5000 W for 2 minutes
    res = sim.step(
        command=CzechCommand.DISCHARGE_GRID,
        target_power_w=5000.0,
        p_home_w=500.0,
        p_pv_w=0.0,
        dt_seconds=120.0,
        price_czk_kwh=6.50,
    )

    # Must not drop below 20.0% SoC
    assert res.new_sim_soc >= 20.0
    assert sim.soc >= 20.0

    # If already at 20.0%, requesting discharge must trigger STANDBY & protection reason
    sim.set_soc(20.0)
    res_empty = sim.step(
        command=CzechCommand.DISCHARGE_GRID,
        target_power_w=5000.0,
        p_home_w=500.0,
        p_pv_w=0.0,
        dt_seconds=120.0,
        price_czk_kwh=6.50,
    )
    assert res_empty.effective_command == CzechCommand.STANDBY
    assert res_empty.effective_reason == CzechReason.BATTERY_PROTECT_MIN
    assert res_empty.p_bat_w == 0.0


def test_battery_simulator_charge_protection():
    """Verify that Fox-ESS simulator protects against charging above 100% SoC."""
    sim = FoxEssBatterySimulator(initial_soc_pct=99.8)

    res = sim.step(
        command=CzechCommand.CHARGE_GRID,
        target_power_w=5000.0,
        p_home_w=200.0,
        p_pv_w=0.0,
        dt_seconds=120.0,
        price_czk_kwh=1.20,
    )

    # Must clamp at 100.0%
    assert res.new_sim_soc <= 100.0
    assert sim.soc <= 100.0

    # Full battery should switch command to STANDBY
    sim.set_soc(100.0)
    res_full = sim.step(
        command=CzechCommand.CHARGE_GRID,
        target_power_w=5000.0,
        p_home_w=200.0,
        p_pv_w=0.0,
        dt_seconds=120.0,
        price_czk_kwh=1.20,
    )
    assert res_full.effective_command == CzechCommand.STANDBY
    assert res_full.effective_reason == CzechReason.BATTERY_PROTECT_MAX
    assert res_full.p_bat_w == 0.0


def test_database_persistence_and_ticks():
    """Test SQLite initialization, tick insertion, and state persistence."""
    init_db()

    # Save and reload custom simulated SoC
    save_sim_soc(88.4)
    loaded_soc = load_sim_soc()
    assert abs(loaded_soc - 88.4) < 1e-4

    # Save a telemetry tick
    now_iso = dt.datetime.now().isoformat()
    save_telemetry_tick(
        timestamp=now_iso,
        date_str="26.10.2026",
        time_str="18:30:00",
        dt_seconds=120.0,
        price_czk=4.25,
        p_home_w=650.0,
        p_pv_w=1200.0,
        p_grid_w=550.0,
        p_bat_w=0.0,
        real_soc=75.0,
        sim_soc=88.4,
        command=CzechCommand.CHARGE_PV,
        power_w=550.0,
        reason=CzechReason.PV_SURPLUS,
        profit_step_czk=0.078,
    )

    df = get_recent_ticks(limit=10)
    assert not df.empty
    last_row = df.iloc[-1]
    assert last_row["command"] == CzechCommand.CHARGE_PV
    assert last_row["price_czk"] == 4.25


def test_realtime_controller_decision():
    """Verify controller decision logic and JSON payload output."""
    controller = RealTimeController(initial_soc=60.0)

    now_dt = dt.datetime(2026, 10, 26, 18, 0, 0)
    cmd_dict, step_res = controller.decide_tick_action(
        current_time_dt=now_dt,
        price_czk=6.80,  # Peak evening price
        p_home_w=800.0,
        p_pv_w=0.0,
        real_soc=60.0,
        dt_seconds=120.0,
    )

    # Validate Czech JSON payload fields
    assert "prikaz" in cmd_dict
    assert "vykon_w" in cmd_dict
    assert "duvod" in cmd_dict
    assert "sim_soc" in cmd_dict
    assert "cas" in cmd_dict
    assert isinstance(cmd_dict["vykon_w"], int)
    assert 20.0 <= cmd_dict["sim_soc"] <= 100.0


def test_battery_first_closed_loop_when_home_exceeds_pv():
    """Verify that if house load suddenly spikes above solar PV, the battery immediately discharges

    to cover the deficit (Battery First / Zero Grid Buy) even if the static plan had planned charging.
    """
    controller = RealTimeController(initial_soc=100.0)

    # 14:53 scenario: Home spikes to 5200W, Solar is 4500W (deficit 700W), battery is 100%
    now_dt = dt.datetime(2026, 10, 27, 14, 53, 0)
    cmd_dict, step_res = controller.decide_tick_action(
        current_time_dt=now_dt,
        price_czk=3.68,
        p_home_w=5200.0,
        p_pv_w=4500.0,
        real_soc=100.0,
        dt_seconds=30.0,
    )

    # Must prioritize COVER_HOME to protect against grid buy
    assert cmd_dict["prikaz"] == CzechCommand.COVER_HOME
    assert cmd_dict["duvod"] == CzechReason.HOME_SAVING
    assert abs(cmd_dict["vykon_w"] - 700) <= 2  # Discharges exactly the 700W deficit
    assert step_res.p_bat_w > 0.0  # Positive = battery discharge
    assert abs(step_res.p_grid_w) < 1.0  # Zero grid purchase!


def test_15min_slot_resolution_and_hourly_recalculation(monkeypatch):
    """Verify 15-minute planning granularity and hourly PuLP recalculation."""
    import pandas as pd
    from real_time.price_fetcher import SpotPriceFetcher
    from real_time.weather_fetcher import SolarWeatherFetcher

    t_ref = dt.datetime(2026, 11, 11, 6, 8, 0)
    start_base = dt.datetime(2026, 11, 11, 6, 0, 0)
    slots = 96
    mock_times = [start_base + dt.timedelta(minutes=15 * i) for i in range(slots)]
    mock_prices = [5.60] * slots
    mock_prices[0] = 4.54  # Dip at 06:00 - 06:15
    for i in range(40, 60):  # Peak in evening (16:00 - 21:00)
        mock_prices[i] = 10.50
    mock_prices_df = pd.DataFrame({"start": mock_times, "price_czk_kwh": mock_prices})
    mock_pv_df = pd.DataFrame({"start": mock_times, "pv_forecast_kw": [0.0] * slots})

    controller = RealTimeController(initial_soc=20.0)
    monkeypatch.setattr(controller.price_fetcher, "get_price_vector_15min", lambda *args, **kwargs: mock_prices_df)
    monkeypatch.setattr(controller.weather_fetcher, "get_pv_forecast_vector_15min", lambda *args, **kwargs: mock_pv_df)

    # Slot 0 at 06:05: should charge at 4.54 Kč valley
    cmd_0, res_0 = controller.decide_tick_action(
        current_time_dt=dt.datetime(2026, 11, 11, 6, 5, 0),
        price_czk=4.54,
        p_home_w=250.0,
        p_pv_w=0.0,
        real_soc=20.0,
        dt_seconds=30.0,
    )
    assert cmd_0["prikaz"] == CzechCommand.CHARGE_GRID
    assert cmd_0["vykon_w"] > 3000
    schedule_key_hour6 = controller._last_schedule_key
    assert schedule_key_hour6 == "2026-11-11-06"

    # Slot 1 at 06:20: controller looks up (6, 1) slot without recalculating PuLP
    # Slot 1 is not a cheap dip (5.60 Kč), and LP preserves stored energy for the 10.50 Kč evening peak
    cmd_1, res_1 = controller.decide_tick_action(
        current_time_dt=dt.datetime(2026, 11, 11, 6, 20, 0),
        price_czk=5.63,
        p_home_w=250.0,
        p_pv_w=0.0,
        real_soc=50.0,
        dt_seconds=30.0,
    )
    # PuLP was NOT recalculated (schedule key unchanged!)
    assert controller._last_schedule_key == schedule_key_hour6
    assert cmd_1["prikaz"] == CzechCommand.STANDBY
    assert cmd_1["duvod"] == CzechReason.PEAK_RESERVATION

    # Hardware protection ceiling engages at 99.8% to prevent overcharging even if CHARGE_GRID was planned
    controller.battery_sim.set_soc(99.8)
    cmd_full, res_full = controller.decide_tick_action(
        current_time_dt=dt.datetime(2026, 11, 11, 6, 5, 0),
        price_czk=4.54,
        p_home_w=250.0,
        p_pv_w=0.0,
        real_soc=99.8,
        dt_seconds=30.0,
    )
    assert cmd_full["prikaz"] == CzechCommand.STANDBY
    assert cmd_full["duvod"] == CzechReason.BATTERY_PROTECT_MAX
    assert cmd_full["vykon_w"] == 0


def test_charge_pv_switches_to_cover_home_on_load_deficit():
    """Verify that when LP scheduled CHARGE_PV but actual load exceeds solar (deficit),

    the controller automatically switches to COVER_HOME to power the house from battery.
    """
    from real_time.lp_optimizer import PlannedHourAction

    controller = RealTimeController(initial_soc=75.0)
    controller._lp_schedule[(11, 0)] = PlannedHourAction(
        hour=11,
        command=CzechCommand.CHARGE_PV,
        target_power_w=3000.0,
        reason=CzechReason.PV_SURPLUS,
        planned_buy_kw=0.0,
        planned_sell_kw=0.0,
        planned_ch_kw=3.0,
        planned_dis_kw=0.0,
        planned_end_soc_kwh=8.0,
        planned_end_soc_pct=80.0,
        effective_buy_czk=7.26,
        effective_sell_czk=3.75,
        minute_slot=0,
        time_str="11:00 - 11:15",
    )
    controller._last_schedule_key = "2026-11-15-11"

    # Load = 4500W, PV = 2000W -> Deficit = 2500W. Battery at 75% SoC must cover it!
    cmd, res = controller.decide_tick_action(
        current_time_dt=dt.datetime(2026, 11, 15, 11, 5, 0),
        price_czk=4.20,
        p_home_w=4500.0,
        p_pv_w=2000.0,
        real_soc=75.0,
        dt_seconds=30.0,
    )

    assert cmd["prikaz"] == CzechCommand.COVER_HOME
    assert cmd["duvod"] == CzechReason.HOME_SAVING
    assert cmd["vykon_w"] == 2500
    assert res.p_bat_w == 2500.0
    assert res.p_grid_w == 0.0


def test_full_battery_solar_surplus_recorded_in_omezeno():
    """Verify solar surplus sold due to full battery is recorded in omezeno_w and visualizer KPIs."""
    import pandas as pd
    from real_time.visualizer_realtime import build_day_payload

    sim = FoxEssBatterySimulator(initial_soc_pct=100.0)
    res = sim.step(
        command=CzechCommand.CHARGE_PV,
        target_power_w=3000.0,
        p_home_w=500.0,
        p_pv_w=3500.0,
        dt_seconds=120.0,
        price_czk_kwh=3.20,
    )
    assert res.effective_command == CzechCommand.SELL_PV
    assert res.p_grid_w == 3000.0
    assert res.omezeno_w == 3000.0

    # Intentional B2G discharge arbitrage must NOT be counted as omezeno
    sim_b2g = FoxEssBatterySimulator(initial_soc_pct=80.0)
    res_b2g = sim_b2g.step(
        command=CzechCommand.DISCHARGE_GRID,
        target_power_w=4000.0,
        p_home_w=500.0,
        p_pv_w=0.0,
        dt_seconds=120.0,
        price_czk_kwh=9.50,
    )
    assert res_b2g.effective_command == CzechCommand.DISCHARGE_GRID
    assert res_b2g.p_grid_w == 3500.0
    assert res_b2g.omezeno_w == 0.0

    # Persistence + visualizer aggregation check (including backfill without omezeno_w column)
    df_hist = pd.DataFrame([
        {
            "timestamp": "2026-11-15T12:00:00",
            "date_str": "15.11.2026",
            "time_str": "12:00:00",
            "dt_seconds": 3600.0,
            "price_czk": 3.0,
            "p_home_w": 500.0,
            "p_pv_w": 3500.0,
            "p_grid_w": 3000.0,
            "p_bat_w": 0.0,
            "real_soc": 100.0,
            "sim_soc": 100.0,
            "command": CzechCommand.SELL_PV,
            "power_w": 3000.0,
            "reason": CzechReason.SELL_SURPLUS,
            "profit_step_czk": 7.65,
        }
    ])
    payload = build_day_payload(df_hist, "2026-11-15")
    assert payload["empty"] is False
    assert abs(payload["kpis"]["omezeno_kwh"] - 3.0) < 1e-3
    assert abs(payload["kpis"]["overflow_sell_kwh"] - 3.0) < 1e-3
    assert abs(payload["kpis"]["b2g_sell_kwh"] - 0.0) < 1e-3


def test_dynamic_grid_boost_stops_at_100_and_triggers_replan(monkeypatch):
    """Verify full grid-headroom charge boost when home load is below forecast,

    strict auto-stop before exceeding 100% SoC, and automatic MPC replanning after boost.
    """
    import pandas as pd
    from real_time.config import GRID_LIMIT_KW
    from real_time.lp_optimizer import PlannedHourAction

    controller = RealTimeController(initial_soc=57.7)
    replan_calls = []

    slots = 96
    start_base = dt.datetime(2026, 12, 4, 18, 0, 0)
    mock_times = [start_base + dt.timedelta(minutes=15 * i) for i in range(slots)]
    mock_prices_df = pd.DataFrame({"start": mock_times, "price_czk_kwh": [2.0] * 12 + [9.0] * (slots - 12)})
    mock_pv_df = pd.DataFrame({"start": mock_times, "pv_forecast_kw": [0.0] * slots})
    monkeypatch.setattr(controller.price_fetcher, "get_price_vector_15min", lambda *a, **kw: mock_prices_df)
    monkeypatch.setattr(controller.weather_fetcher, "get_pv_forecast_vector_15min", lambda *a, **kw: mock_pv_df)

    orig_solve = controller.lp_optimizer.solve_horizon
    def tracked_solve(*a, **kw):
        replan_calls.append(True)
        return orig_solve(*a, **kw)
    monkeypatch.setattr(controller.lp_optimizer, "solve_horizon", tracked_solve)

    # Simulate LP having planned grid-limited charge (6.42 kW battery + 3.58 kW predicted load = 10.0 kW)
    controller._last_schedule_key = "2026-12-04-18"
    controller._lp_schedule[(18, 3)] = PlannedHourAction(
        hour=18,
        command=CzechCommand.CHARGE_GRID,
        target_power_w=6420.0,
        reason="Arbitrážní přednabití (výhodný nákup)",
        planned_buy_kw=GRID_LIMIT_KW,
        planned_sell_kw=0.0,
        planned_ch_kw=6.42,
        planned_dis_kw=0.0,
        planned_end_soc_kwh=BATTERY_CAPACITY_KWH * 0.65,
        planned_end_soc_pct=65.0,
        effective_buy_czk=4.60,
        effective_sell_czk=1.55,
        minute_slot=3,
        time_str="18:45 - 19:00",
        planned_ch_grid_kw=6.42,
        block_target_soc_kwh=BATTERY_CAPACITY_KWH,
    )

    # 1. Actual load is only 1270 W (like screenshot!) -> boost to GRID_LIMIT - 1270 = 8730 W
    cmd, res = controller.decide_tick_action(
        current_time_dt=dt.datetime(2026, 12, 4, 18, 59, 12),
        price_czk=2.0,
        p_home_w=1270.0,
        p_pv_w=0.0,
        real_soc=57.7,
        dt_seconds=30.0,
    )
    expected_boost_w = min(int(BATTERY_POWER_MAX_W), int(GRID_LIMIT_KW * 1000.0 - 1270.0))
    assert cmd["prikaz"] == CzechCommand.CHARGE_GRID
    assert cmd["duvod"] == CzechReason.CHARGE_GRID_BOOST
    assert abs(cmd["vykon_w"] - expected_boost_w) <= 5
    assert abs(res.p_grid_w) <= GRID_LIMIT_KW * 1000.0 + 1.0

    # 2. Moving into next 15-min slot (19:00) after boosted charge MUST trigger MPC replan
    assert len(replan_calls) == 0
    controller.decide_tick_action(
        current_time_dt=dt.datetime(2026, 12, 4, 19, 0, 12),
        price_czk=2.0,
        p_home_w=1270.0,
        p_pv_w=0.0,
        real_soc=controller.battery_sim.soc,
        dt_seconds=30.0,
    )
    assert len(replan_calls) >= 1

    # 3. Approaching 100% SoC during boost: must taper power and hard-stop before exceeding 100%
    controller.battery_sim.set_soc(99.9)
    controller._last_schedule_key = "2026-12-04-18"
    controller._replan_needed = False
    controller._boosted_slot_key = ""
    controller._lp_schedule[(18, 3)] = PlannedHourAction(
        hour=18,
        command=CzechCommand.CHARGE_GRID,
        target_power_w=6420.0,
        reason="Arbitrážní přednabití (výhodný nákup)",
        planned_buy_kw=GRID_LIMIT_KW,
        planned_sell_kw=0.0,
        planned_ch_kw=6.42,
        planned_dis_kw=0.0,
        planned_end_soc_kwh=BATTERY_CAPACITY_KWH,
        planned_end_soc_pct=100.0,
        effective_buy_czk=4.60,
        effective_sell_czk=1.55,
        minute_slot=3,
        time_str="18:45 - 19:00",
        planned_ch_grid_kw=6.42,
        block_target_soc_kwh=BATTERY_CAPACITY_KWH,
    )
    cmd_stop, res_stop = controller.decide_tick_action(
        current_time_dt=dt.datetime(2026, 12, 4, 18, 59, 42),
        price_czk=2.0,
        p_home_w=1270.0,
        p_pv_w=0.0,
        real_soc=99.9,
        dt_seconds=30.0,
    )
    assert cmd_stop["prikaz"] == CzechCommand.STANDBY
    assert cmd_stop["vykon_w"] == 0
    assert res_stop.new_sim_soc <= 100.0
    assert controller._replan_needed is True

    # 4. Near 100% (e.g. 99.5% with 120s step): must taper power so single step does not exceed 100%
    controller.battery_sim.set_soc(99.5)
    controller._replan_needed = False
    cmd_taper, res_taper = controller.decide_tick_action(
        current_time_dt=dt.datetime(2026, 12, 4, 18, 59, 50),
        price_czk=2.0,
        p_home_w=1270.0,
        p_pv_w=0.0,
        real_soc=99.5,
        dt_seconds=120.0,
    )
    assert cmd_taper["prikaz"] == CzechCommand.CHARGE_GRID
    assert cmd_taper["duvod"] == CzechReason.CHARGE_GRID_TAPER
    assert cmd_taper["vykon_w"] < 6000  # Tapered well below 8730W so 30kWh battery stays <= 100%
    assert res_taper.new_sim_soc <= 100.0
    assert controller._replan_needed is True


def test_charge_mode_max_vs_target_differentiation():
    """Verify LP sets charge_mode='MAX' vs 'TARGET' and distinguishes bottlenecked vs solar-capped waves."""
    from real_time.config import GRID_LIMIT_KW
    from real_time.lp_optimizer import LpArbitrageOptimizerRT, PlannedHourAction

    opt = LpArbitrageOptimizerRT()
    # Scenario A: 2 cheap night slots bottlenecked by grid limit (no solar, huge peak afterward)
    # High forecasted load (4 kW) prevents reaching 100% in 2 slots -> wave should unlock 100% target!
    slots = 24
    spots_a = [2.0, 2.0] + [18.0] * 22
    loads_a = [4.0] * 2 + [3.0] * 22
    pvs_a = [0.0] * slots
    sched_a = opt.solve_horizon(
        current_soc_kwh=BATTERY_CAPACITY_KWH * 0.25,
        spot_prices=spots_a,
        pv_forecast_kw=pvs_a,
        load_forecast_kw=loads_a,
        hours_of_day=list(range(slots)),
        dt_hours=0.25,
        minute_slots=[0, 1, 2, 3] * 6,
    )
    act_a0 = sched_a[(0, 0)]
    assert act_a0.command == CzechCommand.CHARGE_GRID
    assert act_a0.charge_mode == "MAX"
    assert act_a0.boost_max is True
    # Because every slot hit the bottleneck with no solar ahead, target unlocks full 100%
    assert abs(act_a0.block_target_soc_kwh - BATTERY_CAPACITY_KWH) < 0.05

    # Scenario B: Explicitly tagged TARGET slot must NOT boost even if real-time home load drops
    controller = RealTimeController(initial_soc=50.0)
    controller._last_schedule_key = "2026-12-04-05"
    controller._lp_schedule[(5, 0)] = PlannedHourAction(
        hour=5,
        command=CzechCommand.CHARGE_GRID,
        target_power_w=4420.0,
        reason=CzechReason.CHARGE_GRID_NORMAL,
        planned_buy_kw=7.80,
        planned_sell_kw=0.0,
        planned_ch_kw=4.42,
        planned_dis_kw=0.0,
        planned_end_soc_kwh=BATTERY_CAPACITY_KWH * 0.946,
        planned_end_soc_pct=94.6,
        effective_buy_czk=10.45,
        effective_sell_czk=6.39,
        minute_slot=0,
        time_str="05:00 - 05:15",
        planned_ch_grid_kw=4.42,
        block_target_soc_kwh=BATTERY_CAPACITY_KWH,
        boost_max=False,
        charge_mode="TARGET",
    )
    cmd_tgt, _ = controller.decide_tick_action(
        current_time_dt=dt.datetime(2026, 12, 4, 5, 5, 0),
        price_czk=6.84,
        p_home_w=1000.0,  # Plenty of spare grid headroom, yet TARGET must keep planned 4420W!
        p_pv_w=0.0,
        real_soc=50.0,
        dt_seconds=30.0,
    )
    assert cmd_tgt["prikaz"] == CzechCommand.CHARGE_GRID
    assert cmd_tgt["vykon_w"] == 4420
    assert cmd_tgt["duvod"] == CzechReason.CHARGE_GRID_NORMAL

    # Scenario C: Real-time load spikes above forecast (e.g. 3320W when LP planned 7580W charge)
    # Charging MUST clamp down to GRID_LIMIT - 3320 = 6680W so grid import stays <= 10.0 kW!
    controller._lp_schedule[(5, 1)] = PlannedHourAction(
        hour=5,
        command=CzechCommand.CHARGE_GRID,
        target_power_w=7580.0,
        reason=CzechReason.CHARGE_GRID_NORMAL,
        planned_buy_kw=GRID_LIMIT_KW,
        planned_sell_kw=0.0,
        planned_ch_kw=7.58,
        planned_dis_kw=0.0,
        planned_end_soc_kwh=BATTERY_CAPACITY_KWH * 0.70,
        planned_end_soc_pct=70.0,
        effective_buy_czk=10.22,
        effective_sell_czk=6.20,
        minute_slot=1,
        time_str="05:15 - 05:30",
        planned_ch_grid_kw=7.58,
        block_target_soc_kwh=BATTERY_CAPACITY_KWH,
        boost_max=True,
        charge_mode="MAX",
    )
    cmd_clamp, res_clamp = controller.decide_tick_action(
        current_time_dt=dt.datetime(2026, 12, 4, 5, 20, 0),
        price_czk=6.65,
        p_home_w=3320.0,
        p_pv_w=0.0,
        real_soc=66.6,
        dt_seconds=30.0,
    )
    assert cmd_clamp["prikaz"] == CzechCommand.CHARGE_GRID
    assert cmd_clamp["vykon_w"] == int(GRID_LIMIT_KW * 1000.0 - 3320.0)
    assert abs(res_clamp.p_grid_w) <= GRID_LIMIT_KW * 1000.0 + 1.0


def test_visualizer_timestamps_match_wall_clock_and_us_unit():
    """Verify build_day_payload outputs exact UTC wall-clock ms independent of datetime64 unit."""
    import pandas as pd
    from real_time.visualizer_realtime import build_day_payload

    df = pd.DataFrame([
        {
            "timestamp": "2026-12-04T00:00:01",
            "date_str": "04.12.2026",
            "time_str": "00:00:01",
            "dt_seconds": 30.0,
            "price_czk": 7.0,
            "p_home_w": 2000.0,
            "p_pv_w": 0.0,
            "p_grid_w": -2000.0,
            "p_bat_w": 0.0,
            "real_soc": 30.0,
            "sim_soc": 30.0,
            "command": CzechCommand.STANDBY,
            "power_w": 0.0,
            "reason": CzechReason.STANDBY_SCHEDULE,
            "profit_step_czk": -0.1,
            "omezeno_w": 0.0,
        },
        {
            "timestamp": "2026-12-04T23:59:31",
            "date_str": "04.12.2026",
            "time_str": "23:59:31",
            "dt_seconds": 30.0,
            "price_czk": 6.5,
            "p_home_w": 1500.0,
            "p_pv_w": 0.0,
            "p_grid_w": -1500.0,
            "p_bat_w": 0.0,
            "real_soc": 30.0,
            "sim_soc": 30.0,
            "command": CzechCommand.STANDBY,
            "power_w": 0.0,
            "reason": CzechReason.STANDBY_SCHEDULE,
            "profit_step_czk": -0.1,
            "omezeno_w": 0.0,
        },
    ])
    payload = build_day_payload(df, "2026-12-04")
    t_series = payload["series"]["t"]
    assert dt.datetime.fromtimestamp(t_series[0] / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S") == "2026-12-04 00:00:01"
    assert dt.datetime.fromtimestamp(t_series[-1] / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S") == "2026-12-04 23:59:31"


def test_forecaster_populates_lags_and_controller_applies_safety_factors(monkeypatch):
    """Verify ML forecaster uses real lag history instead of zeros and controller applies safety buffers."""
    import pandas as pd
    from real_time.config import FORECAST_LOAD_SAFETY_FACTOR, FORECAST_PV_SAFETY_FACTOR
    from real_time.lp_optimizer import ForecasterEngineArbitrageV3

    # Build 72 hours of ~3.0 kW hourly history
    base = dt.datetime(2026, 12, 1, 0, 0, 0)
    hist_rows = []
    for i in range(72):
        t = base + dt.timedelta(hours=i)
        hist_rows.append({
            "datetime": t,
            "consumption_kwh": 3.0 + (0.5 if 17 <= t.hour <= 20 else 0.0),
            "production_kwh": 0.2 if 9 <= t.hour <= 15 else 0.0,
            "price_czk_per_kwh": 7.0,
            "has_telemetry": True,
        })
    hist_df = pd.DataFrame(hist_rows)

    engine = ForecasterEngineArbitrageV3(retrain_cadence_hours=24)
    engine.maybe_retrain(hist_df, 100)

    future_times = [base + dt.timedelta(hours=72, minutes=15 * i) for i in range(16)]
    win_df = pd.DataFrame({
        "datetime": future_times,
        "price_czk_per_kwh": [10.0] * 16,
        "pv_forecast_kwh": [0.0] * 16,
        "production_kwh": [0.0] * 16,
    })
    preds = engine.predict_load(win_df, history_df=hist_df)
    assert len(preds) == 16
    assert preds.mean() > 2.5

    # Verify controller passes scaled PV/load forecasts to LP
    captured = {}
    controller = RealTimeController(initial_soc=50.0)
    mock_prices_df = pd.DataFrame({"start": future_times, "price_czk_kwh": [6.0] * 8 + [15.0] * 8})
    mock_pv_df = pd.DataFrame({"start": future_times, "pv_forecast_kw": [2.0] * 16, "cloud_pct": [20.0] * 16, "temp_c": [10.0] * 16})
    monkeypatch.setattr(controller.price_fetcher, "get_price_vector_15min", lambda *a, **kw: mock_prices_df)
    monkeypatch.setattr(controller.weather_fetcher, "get_pv_forecast_vector_15min", lambda *a, **kw: mock_pv_df)
    monkeypatch.setattr("real_time.controller.get_hourly_telemetry_history", lambda hours=168: hist_df)

    orig_solve = controller.lp_optimizer.solve_horizon
    def spy_solve(**kwargs):
        captured["pv"] = kwargs["pv_forecast_kw"]
        captured["load"] = kwargs["load_forecast_kw"]
        return orig_solve(**kwargs)
    monkeypatch.setattr(controller.lp_optimizer, "solve_horizon", spy_solve)

    controller.update_daily_schedule_if_needed(future_times[0])
    assert abs(captured["pv"][0] - 2.0 * FORECAST_PV_SAFETY_FACTOR) < 1e-6
    assert abs(captured["load"][0] - float(preds[0]) * FORECAST_LOAD_SAFETY_FACTOR) < 1e-3


def test_standby_reserves_soc_across_slots_for_higher_price_cover_home_peak():
    """Verify LP reserves SoC across STANDBY slots when saving energy for an upcoming expensive COVER_HOME peak."""
    from real_time.lp_optimizer import LpArbitrageOptimizerRT

    opt = LpArbitrageOptimizerRT()
    # 4 mid-price slots (13.0 CZK) followed by 12 higher-price peak slots (14.0 CZK), then 4 cheap slots (7.0 CZK).
    # Spread 13->14 CZK does not justify grid charging, so LP must hold STANDBY at 13.0 and save SoC for 14.0!
    slots = 20
    spots = [13.0] * 4 + [14.0] * 12 + [7.0] * 4
    loads = [3.0] * slots
    pvs = [0.0] * slots
    hours = [12] * 4 + [17] * 4 + [18] * 4 + [19] * 4 + [22] * 4
    mslots = [0, 1, 2, 3] * 5
    sched = opt.solve_horizon(
        current_soc_kwh=BATTERY_CAPACITY_KWH * 0.40,
        spot_prices=spots,
        pv_forecast_kw=pvs,
        load_forecast_kw=loads,
        hours_of_day=hours,
        dt_hours=0.25,
        minute_slots=mslots,
    )
    # Slot (12, 1) (t=1, not just t=0!) should be STANDBY with non-zero reserved_soc_kwh protecting the 17-19h peak
    act_12_1 = sched[(12, 1)]
    assert act_12_1.command == CzechCommand.STANDBY
    assert act_12_1.reserved_soc_kwh > 5.0
    # Peak slots at 17h should actively discharge for COVER_HOME
    assert sched[(17, 0)].command == CzechCommand.COVER_HOME


def test_visualizer_plan_starts_at_current_hour_with_chart_data(monkeypatch):
    """Verify /api/tomorrow plan starts from the current hour (HH:00) and exposes chart series fields."""
    import pandas as pd
    import real_time.visualizer_realtime as vis

    now = dt.datetime.now()
    cur_hour = now.replace(minute=0, second=0, microsecond=0)
    slots = [cur_hour + dt.timedelta(minutes=15 * i) for i in range(16)]

    mock_prices = pd.DataFrame({"start": slots, "price_czk_kwh": [2.0] * 8 + [9.0] * 8})
    mock_pv = pd.DataFrame({
        "start": slots,
        "pv_forecast_kw": [1.5] * 16,
        "cloud_pct": [25.0] * 16,
        "temp_c": [12.0] * 16,
    })

    monkeypatch.setattr("real_time.price_fetcher.SpotPriceFetcher.get_price_vector_15min", lambda self, start_dt=None, hours=24: mock_prices)
    monkeypatch.setattr("real_time.weather_fetcher.SolarWeatherFetcher.get_pv_forecast_vector_15min", lambda self, start_dt=None, hours=24: mock_pv)
    monkeypatch.setattr("real_time.database.load_sim_soc", lambda default=20.0: 55.0)
    monkeypatch.setattr(vis, "get_hourly_telemetry_history", lambda hours=168: pd.DataFrame())

    payload = vis.compute_tomorrow_plan_payload(force=True)
    assert payload["available"] is True
    assert payload["hour_key"] == cur_hour.strftime("%Y-%m-%d-%H")
    assert payload["start_soc_pct"] == 55.0
    assert len(payload["rows"]) == 16
    assert payload["rows"][0]["time"] == cur_hour.strftime("%H:%M")
    assert "planned_ch_kw" in payload["rows"][0]
    assert "planned_dis_kw" in payload["rows"][0]
    assert "soc_pct" in payload["rows"][0]
    assert "id=\"cv-plan\"" in vis.DASHBOARD_HTML
    assert "drawPlanChart" in vis.DASHBOARD_HTML






