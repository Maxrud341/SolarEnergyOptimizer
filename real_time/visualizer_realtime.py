"""High-Performance Real-Time Microgrid Web Dashboard (HTTP + HTML5 Canvas).

Replaces the heavy Streamlit + Plotly SVG frontend with a zero-dependency,
ultra-lightweight ThreadingHTTPServer + vectorized NumPy API + 60 FPS Canvas UI:
- Sub-15ms day/month switching with zero page reloads
- Smooth background auto-refresh preserving zoom, pan, and series toggles
- Full `omezeno` tracking (solar surplus exported when battery full or curtailed)
- Dynamic hardware parameters read from config/.env (supports Fox-ESS, Deye, etc.)
- On-demand V3 ML tomorrow arbitrage forecast

Run directly via:
    python real_time/visualizer_realtime.py --host 0.0.0.0 --port 8501
"""

from __future__ import annotations

import argparse
import datetime as dt
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

# Add this directory and parent to sys.path
this_dir = Path(__file__).resolve().parent
if str(this_dir) not in sys.path:
    sys.path.insert(0, str(this_dir))
project_root = this_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

try:
    from real_time.config import (
        BATTERY_CAPACITY_KWH,
        BATTERY_POWER_MAX_KW,
        CzechCommand,
        CzechReason,
        DB_PATH,
        EXPORT_FEE_CZK_PER_KWH,
        FORECAST_LOAD_SAFETY_FACTOR,
        FORECAST_PV_SAFETY_FACTOR,
        GRID_LIMIT_KW,
        IMPORT_FEE_CZK_PER_KWH,
        MAX_DB_SIZE_BYTES,
        MQTT_BROKER_HOST,
        MQTT_BROKER_PORT,
        MQTT_TOPIC_RX,
        MQTT_TOPIC_TX,
        PV_CAPACITY_KWP,
        SOC_MAX,
        SOC_MIN,
        SYSTEM_NAME,
        VAT_RATE,
        WATCHDOG_TIMEOUT_SEC,
    )
    from real_time.database import (
        get_all_recorded_dates,
        get_hourly_telemetry_history,
        get_latest_tick,
        get_ticks_for_date,
        init_db,
    )
except ImportError:
    from config import (
        BATTERY_CAPACITY_KWH,
        BATTERY_POWER_MAX_KW,
        CzechCommand,
        CzechReason,
        DB_PATH,
        EXPORT_FEE_CZK_PER_KWH,
        FORECAST_LOAD_SAFETY_FACTOR,
        FORECAST_PV_SAFETY_FACTOR,
        GRID_LIMIT_KW,
        IMPORT_FEE_CZK_PER_KWH,
        MAX_DB_SIZE_BYTES,
        MQTT_BROKER_HOST,
        MQTT_BROKER_PORT,
        MQTT_TOPIC_RX,
        MQTT_TOPIC_TX,
        PV_CAPACITY_KWP,
        SOC_MAX,
        SOC_MIN,
        SYSTEM_NAME,
        VAT_RATE,
        WATCHDOG_TIMEOUT_SEC,
    )
    from database import (
        get_all_recorded_dates,
        get_hourly_telemetry_history,
        get_latest_tick,
        get_ticks_for_date,
        init_db,
    )

logger = logging.getLogger("VisualizerRT")

GAP_THRESHOLD_SEC = 600.0  # 10 minutes
_TOMORROW_CACHE: dict[str, Any] = {"ts": 0.0, "hour_key": "", "payload": None}
_TOMORROW_LOCK = threading.Lock()


def build_day_payload(day_ticks: pd.DataFrame, iso_date: str) -> dict[str, Any]:
    """Vectorized calculation of KPIs, gap-aware Canvas series, and recent commands."""
    usable_cap_kwh = max(1e-3, BATTERY_CAPACITY_KWH * (SOC_MAX - SOC_MIN))

    if day_ticks is None or day_ticks.empty:
        return {
            "date": iso_date,
            "empty": True,
            "kpis": {
                "profit_czk": 0.0,
                "load_kwh": 0.0,
                "buy_kwh": 0.0,
                "pv_kwh": 0.0,
                "omezeno_kwh": 0.0,
                "sell_kwh": 0.0,
                "b2g_sell_kwh": 0.0,
                "overflow_sell_kwh": 0.0,
                "dis_kwh": 0.0,
                "cycles": 0.0,
            },
            "series": {
                "t": [],
                "pv": [],
                "load": [],
                "ch": [],
                "dis": [],
                "buy": [],
                "sell": [],
                "om": [],
                "soc_kwh": [],
                "soc_pct": [],
                "spot": [],
                "p_buy": [],
                "p_sell": [],
                "profit": [],
            },
            "gaps": [],
            "recent": [],
        }

    df = day_ticks.copy()
    df["dt"] = pd.to_datetime(df["timestamp"], format="mixed", errors="coerce")
    df = df.dropna(subset=["dt"]).sort_values("dt").reset_index(drop=True)
    if df.empty:
        return build_day_payload(pd.DataFrame(), iso_date)

    p_pv_w = pd.to_numeric(df["p_pv_w"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    p_home_w = pd.to_numeric(df["p_home_w"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    p_bat_w = pd.to_numeric(df["p_bat_w"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    p_grid_w = pd.to_numeric(df["p_grid_w"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    dt_sec = np.maximum(1.0, pd.to_numeric(df["dt_seconds"], errors="coerce").fillna(30.0).to_numpy(dtype=float))
    sim_soc = pd.to_numeric(df["sim_soc"], errors="coerce").fillna(50.0).to_numpy(dtype=float)
    spot = pd.to_numeric(df["price_czk"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    profit = pd.to_numeric(df["profit_step_czk"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    commands = df["command"].astype(str).to_numpy()
    reasons = df["reason"].astype(str).to_numpy()

    if "omezeno_w" in df.columns:
        omezeno_w = pd.to_numeric(df["omezeno_w"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        omezeno_w = np.zeros(len(df), dtype=float)

    # Historical backfill inference + strict alignment for full-battery solar overflow & curtailment
    is_full_bat_overflow = (commands == CzechCommand.SELL_PV) | np.array(
        ["Baterie je plná" in r for r in reasons], dtype=bool
    )
    is_neg_curtail = np.array(["Omezení přetoků" in r for r in reasons], dtype=bool)

    inferred_overflow_w = np.where(is_full_bat_overflow, np.maximum(0.0, p_grid_w), 0.0)
    inferred_curtail_w = np.where(
        is_neg_curtail & (p_pv_w > p_home_w),
        np.maximum(0.0, p_pv_w - p_home_w - np.maximum(0.0, -p_bat_w)),
        0.0,
    )
    omezeno_w = np.where(omezeno_w > 0.0, omezeno_w, np.maximum(inferred_overflow_w, inferred_curtail_w))

    pv_kw = p_pv_w / 1000.0
    load_kw = p_home_w / 1000.0
    ch_kw = np.where(p_bat_w < 0.0, -p_bat_w, 0.0) / 1000.0
    dis_kw = np.where(p_bat_w > 0.0, p_bat_w, 0.0) / 1000.0
    buy_kw = np.where(p_grid_w < 0.0, -p_grid_w, 0.0) / 1000.0
    sell_kw = np.where(p_grid_w > 0.0, p_grid_w, 0.0) / 1000.0
    om_kw = omezeno_w / 1000.0
    soc_kwh = (sim_soc / 100.0) * BATTERY_CAPACITY_KWH
    p_buy = (spot + IMPORT_FEE_CZK_PER_KWH) * (1.0 + VAT_RATE)
    p_sell = spot - EXPORT_FEE_CZK_PER_KWH

    dt_h = dt_sec / 3600.0
    load_sum = float(np.sum(load_kw * dt_h))
    pv_sum = float(np.sum(pv_kw * dt_h))
    buy_sum = float(np.sum(buy_kw * dt_h))
    sell_sum = float(np.sum(sell_kw * dt_h))
    om_sum = float(np.sum(om_kw * dt_h))
    overflow_sell_sum = float(np.sum(np.minimum(sell_kw, om_kw) * dt_h))
    b2g_sell_sum = max(0.0, sell_sum - overflow_sell_sum)
    dis_sum = float(np.sum(dis_kw * dt_h))
    cycles = dis_sum / usable_cap_kwh
    profit_sum = float(np.sum(profit))

    # Timestamps in epoch ms (local wall-clock as naive ms so JS UTC display matches DB timestamps identically)
    dt_naive = df["dt"].dt.tz_localize(None) if df["dt"].dt.tz is not None else df["dt"]
    ts_ms = ((dt_naive - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype="int64")

    # Vectorized gap detection (> 10 min)
    gaps: list[list[int]] = []
    if len(ts_ms) > 1:
        diffs_sec = np.diff(ts_ms) / 1000.0
        gap_indices = np.where(diffs_sec > GAP_THRESHOLD_SEC)[0]
        for idx in gap_indices:
            gaps.append([int(ts_ms[idx]), int(ts_ms[idx + 1])])
    else:
        gap_indices = np.array([], dtype=int)

    # Insert null gap breaks in O(N) using numpy index insertion if gaps exist
    def _to_list_with_gaps(arr: np.ndarray, decimals: int = 3) -> list[float | None]:
        rounded = np.round(arr, decimals)
        if len(gap_indices) == 0:
            return rounded.tolist()
        out: list[float | None] = []
        prev = 0
        for g in gap_indices:
            out.extend(rounded[prev : g + 1].tolist())
            out.append(None)
            prev = g + 1
        out.extend(rounded[prev:].tolist())
        return out

    if len(gap_indices) == 0:
        t_out = ts_ms.tolist()
    else:
        t_out = []
        prev = 0
        for g in gap_indices:
            t_out.extend(ts_ms[prev : g + 1].tolist())
            t_out.append(int((ts_ms[g] + ts_ms[g + 1]) // 2))
            prev = g + 1
        t_out.extend(ts_ms[prev:].tolist())

    # Recent 20 commands (reverse chronological)
    recent_rows = []
    tail_idx = range(len(df) - 1, max(-1, len(df) - 21), -1)
    for i in tail_idx:
        recent_rows.append(
            {
                "time": str(df["time_str"].iloc[i]),
                "price": round(float(spot[i]), 2),
                "home_w": int(round(float(p_home_w[i]))),
                "pv_w": int(round(float(p_pv_w[i]))),
                "soc_pct": round(float(sim_soc[i]), 1),
                "cmd": str(commands[i]),
                "power_w": int(round(float(df["power_w"].iloc[i]))),
                "omezeno_w": int(round(float(omezeno_w[i]))),
                "reason": str(reasons[i]),
                "profit": round(float(profit[i]), 3),
            }
        )

    return {
        "date": iso_date,
        "empty": False,
        "kpis": {
            "profit_czk": round(profit_sum, 2),
            "load_kwh": round(load_sum, 2),
            "buy_kwh": round(buy_sum, 2),
            "pv_kwh": round(pv_sum, 2),
            "omezeno_kwh": round(om_sum, 2),
            "sell_kwh": round(sell_sum, 2),
            "b2g_sell_kwh": round(b2g_sell_sum, 2),
            "overflow_sell_kwh": round(overflow_sell_sum, 2),
            "dis_kwh": round(dis_sum, 2),
            "cycles": round(cycles, 2),
        },
        "series": {
            "t": t_out,
            "pv": _to_list_with_gaps(pv_kw, 3),
            "load": _to_list_with_gaps(load_kw, 3),
            "ch": _to_list_with_gaps(ch_kw, 3),
            "dis": _to_list_with_gaps(dis_kw, 3),
            "buy": _to_list_with_gaps(buy_kw, 3),
            "sell": _to_list_with_gaps(sell_kw, 3),
            "om": _to_list_with_gaps(om_kw, 3),
            "soc_kwh": _to_list_with_gaps(soc_kwh, 3),
            "soc_pct": _to_list_with_gaps(sim_soc, 1),
            "spot": _to_list_with_gaps(spot, 2),
            "p_buy": _to_list_with_gaps(p_buy, 2),
            "p_sell": _to_list_with_gaps(p_sell, 2),
            "profit": _to_list_with_gaps(profit, 4),
        },
        "gaps": gaps,
        "recent": recent_rows,
    }


def build_live_status() -> dict[str, Any]:
    """Compute live telemetry status pill and latest snapshot."""
    latest = get_latest_tick()
    now = dt.datetime.now()

    status = "offline"
    status_text = "🔴 OFFLINE (Žádná data)"
    age_sec = None

    if latest:
        try:
            last_dt = dt.datetime.fromisoformat(latest["timestamp"])
            age_sec = max(0, int((now - last_dt).total_seconds()))
            if age_sec < 150:
                status = "online"
                status_text = f"🟢 ONLINE ({age_sec}s | {latest['time_str']})"
            elif age_sec < WATCHDOG_TIMEOUT_SEC:
                status = "warning"
                status_text = f"🟡 ZPOŽDĚNÍ ({age_sec}s | {latest['time_str']})"
            else:
                status = "offline"
                status_text = f"🔴 OFFLINE (> 5.5 min | Failsafe)"
        except Exception:
            pass

    db_mb = 0.0
    db_pct = 0.0
    if DB_PATH.exists():
        size_bytes = DB_PATH.stat().st_size
        db_mb = round(size_bytes / (1024 * 1024), 2)
        db_pct = round((size_bytes / MAX_DB_SIZE_BYTES) * 100.0, 2)

    return {
        "status": status,
        "status_text": status_text,
        "age_seconds": age_sec,
        "latest": latest,
        "db_mb": db_mb,
        "db_pct": db_pct,
    }


def get_dates_mapping() -> tuple[list[str], dict[str, str]]:
    """Return sorted ISO dates and YYYY-MM-DD -> DD.MM.YYYY map."""
    raw_dates = get_all_recorded_dates()
    today_dt = dt.datetime.now()
    today_raw = today_dt.strftime("%d.%m.%Y")
    today_iso = today_dt.strftime("%Y-%m-%d")

    iso_to_raw: dict[str, str] = {}
    for rd in raw_dates:
        try:
            iso_str = dt.datetime.strptime(rd, "%d.%m.%Y").strftime("%Y-%m-%d")
            iso_to_raw[iso_str] = rd
        except Exception:
            pass

    if today_iso not in iso_to_raw:
        iso_to_raw[today_iso] = today_raw

    return sorted(iso_to_raw.keys()), iso_to_raw


def compute_tomorrow_plan_payload(force: bool = False) -> dict[str, Any]:
    """Compute rolling 24h LP optimization schedule starting from the current hour."""
    now = dt.datetime.now()
    start_dt = now.replace(minute=0, second=0, microsecond=0)
    hour_key = start_dt.strftime("%Y-%m-%d-%H")
    now_wall = time.time()

    with _TOMORROW_LOCK:
        if (
            not force
            and _TOMORROW_CACHE["payload"] is not None
            and _TOMORROW_CACHE.get("hour_key") == hour_key
            and (now_wall - _TOMORROW_CACHE["ts"]) < 300.0
        ):
            return _TOMORROW_CACHE["payload"]

    try:
        from real_time.database import load_sim_soc
        from real_time.lp_optimizer import ForecasterEngineArbitrageV3, LpArbitrageOptimizerRT
        from real_time.price_fetcher import SpotPriceFetcher
        from real_time.weather_fetcher import SolarWeatherFetcher
    except ImportError:
        from database import load_sim_soc
        from lp_optimizer import ForecasterEngineArbitrageV3, LpArbitrageOptimizerRT
        from price_fetcher import SpotPriceFetcher
        from weather_fetcher import SolarWeatherFetcher

    pf = SpotPriceFetcher()
    prices_df = pf.get_price_vector_15min(start_dt=start_dt, hours=24)
    if prices_df.empty:
        return {"available": False, "message": "Ceny OTE ČR momentálně nejsou k dispozici."}

    cur_soc_pct = load_sim_soc(default=SOC_MIN * 100.0)

    wf = SolarWeatherFetcher()
    pv_df = wf.get_pv_forecast_vector_15min(start_dt=start_dt, hours=24)

    aligned = pd.merge(prices_df, pv_df, on="start", how="inner") if not pv_df.empty else prices_df.copy()
    if aligned.empty:
        aligned = prices_df.copy()
        aligned["pv_forecast_kw"] = 0.0
        aligned["cloud_pct"] = 50.0
        aligned["temp_c"] = 12.0

    first_ts = aligned["start"].iloc[0]
    last_ts = aligned["start"].iloc[-1]
    if first_ts.date() == last_ts.date():
        date_label = f"{first_ts.strftime('%d.%m.%Y')} ({first_ts.strftime('%H:%M')}–{last_ts.strftime('%H:%M')})"
    else:
        date_label = f"{first_ts.strftime('%d.%m. %H:%M')} → {last_ts.strftime('%d.%m. %H:%M')}"

    pv_forecast = aligned["pv_forecast_kw"].tolist() if "pv_forecast_kw" in aligned.columns else [0.0] * len(aligned)
    spot_prices = aligned["price_czk_kwh"].tolist()
    hours_of_day = [r["start"].hour for _, r in aligned.iterrows()]
    minute_slots = [r["start"].minute // 15 for _, r in aligned.iterrows()]

    # Use V3 ML Load Forecaster trained on recent rolling DB history
    engine = ForecasterEngineArbitrageV3(retrain_cadence_hours=24)
    hist_df = get_hourly_telemetry_history(hours=168)
    engine.maybe_retrain(hist_df, int(start_dt.timestamp() // 3600))
    win_df = pd.DataFrame({
        "datetime": aligned["start"],
        "price_czk_per_kwh": spot_prices,
        "pv_forecast_kwh": pv_forecast,
        "production_kwh": pv_forecast,
        "cloud_cover_pct": aligned["cloud_pct"].tolist() if "cloud_pct" in aligned.columns else [50.0] * len(aligned),
        "temperature_c": aligned["temp_c"].tolist() if "temp_c" in aligned.columns else [12.0] * len(aligned),
    })
    load_pred = engine.predict_load(win_df, history_df=hist_df)
    load_forecast = [float(x) for x in load_pred] if len(load_pred) == len(aligned) else [0.45] * len(aligned)
    pv_forecast_lp = [max(0.0, float(x) * FORECAST_PV_SAFETY_FACTOR) for x in pv_forecast]
    load_forecast_lp = [max(0.0, float(x) * FORECAST_LOAD_SAFETY_FACTOR) for x in load_forecast]

    opt = LpArbitrageOptimizerRT()
    cloud_forecast = aligned["cloud_pct"].tolist() if "cloud_pct" in aligned.columns else None
    schedule = opt.solve_horizon(
        current_soc_kwh=BATTERY_CAPACITY_KWH * (cur_soc_pct / 100.0),
        spot_prices=spot_prices,
        pv_forecast_kw=pv_forecast_lp,
        load_forecast_kw=load_forecast_lp,
        hours_of_day=hours_of_day,
        cloud_cover_pct=cloud_forecast,
        dt_hours=0.25,
        minute_slots=minute_slots,
        window_df=win_df,
    )

    rows = []
    for t_idx in range(len(aligned)):
        h = hours_of_day[t_idx]
        m = minute_slots[t_idx]
        a = schedule.get((h, m)) or schedule.get(h)
        if not a:
            continue
        ts_val = aligned["start"].iloc[t_idx]
        rows.append({
            "time": ts_val.strftime("%H:%M"),
            "date_time": ts_val.strftime("%d.%m. %H:%M"),
            "spot": round(float(spot_prices[t_idx]), 2),
            "pv_kw": round(float(pv_forecast[t_idx]), 2),
            "load_kw": round(float(load_forecast[t_idx]), 2),
            "planned_ch_kw": round(float(a.planned_ch_kw), 2),
            "planned_dis_kw": round(float(a.planned_dis_kw), 2),
            "command": a.command,
            "mode": a.charge_mode,
            "power_w": int(a.target_power_w),
            "soc_pct": round(float(a.planned_end_soc_pct), 1),
            "soc_kwh": round(float(a.planned_end_soc_kwh), 2),
            "reason": a.reason,
        })

    min_idx = int(np.argmin(spot_prices))
    max_idx = int(np.argmax(spot_prices))
    payload = {
        "available": True,
        "date_str": date_label,
        "hour_key": hour_key,
        "start_soc_pct": round(float(cur_soc_pct), 1),
        "total_pv_kwh": round(float(sum(pv_forecast) * 0.25), 2),
        "total_load_kwh": round(float(sum(load_forecast) * 0.25), 2),
        "min_price": round(float(spot_prices[min_idx]), 2),
        "min_hour": aligned["start"].iloc[min_idx].strftime("%H:%M"),
        "max_price": round(float(spot_prices[max_idx]), 2),
        "max_hour": aligned["start"].iloc[max_idx].strftime("%H:%M"),
        "spread": round(float(max(spot_prices) - min(spot_prices)), 2),
        "rows": rows,
    }
    with _TOMORROW_LOCK:
        _TOMORROW_CACHE["ts"] = now_wall
        _TOMORROW_CACHE["hour_key"] = hour_key
        _TOMORROW_CACHE["payload"] = payload
    return payload


# =====================================================================
# Self-Contained 60 FPS Canvas Web Dashboard HTML
# =====================================================================

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="cs">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>⚡ Optimalizátor FVE &amp; Baterie | Real-Time V3</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #0f172a;
    --card: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --dim: #64748b;
    --accent: #38bdf8;
    --green: #10b981;
    --red: #ef4444;
    --amber: #f59e0b;
    --orange: #fb923c;
    --pink: #ec4899;
    --violet: #8b5cf6;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    line-height: 1.4;
    overflow-x: hidden;
  }
  .layout {
    display: grid;
    grid-template-columns: 270px 1fr;
    min-height: 100vh;
  }
  @media (max-width: 980px) {
    .layout { grid-template-columns: 1fr; }
    .sidebar { border-right: none !important; border-bottom: 1px solid var(--border); }
  }
  .sidebar {
    background: var(--panel);
    border-right: 1px solid var(--border);
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    font-size: 0.87rem;
  }
  .side-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
  }
  .side-title {
    font-weight: 700;
    font-size: 0.92rem;
    margin-bottom: 8px;
    color: #f8fafc;
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .kv-row {
    display: flex;
    justify-content: space-between;
    padding: 3px 0;
    color: var(--muted);
    font-size: 0.82rem;
  }
  .kv-row code {
    color: var(--accent);
    background: rgba(56,189,248,0.08);
    padding: 1px 5px;
    border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .progress-wrap {
    width: 100%;
    height: 7px;
    background: #0b1120;
    border-radius: 99px;
    overflow: hidden;
    margin-top: 6px;
  }
  .progress-bar {
    height: 100%;
    background: linear-gradient(90deg, #38bdf8, #10b981);
    width: 0%;
    transition: width 0.3s ease;
  }
  .main {
    padding: 16px 22px 32px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-width: 0;
  }
  .topbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }
  .topbar h1 {
    font-size: 1.45rem;
    font-weight: 800;
    letter-spacing: -0.02em;
  }
  .topbar-right {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .status-pill {
    padding: 5px 13px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.84rem;
    letter-spacing: 0.3px;
  }
  .status-online { background: rgba(16,185,129,0.18); color: #10b981; border: 1px solid #059669; }
  .status-warning { background: rgba(245,158,11,0.18); color: #f59e0b; border: 1px solid #d97706; }
  .status-offline { background: rgba(239,68,68,0.18); color: #ef4444; border: 1px solid #dc2626; }

  .live-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 12px;
    font-size: 0.84rem;
    align-items: center;
  }
  .live-chip {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 3px 9px;
    display: flex;
    gap: 6px;
    align-items: center;
  }
  .live-chip span.lbl { color: var(--muted); }
  .live-chip strong { color: #f8fafc; font-variant-numeric: tabular-nums; }

  .nav-row {
    display: grid;
    grid-template-columns: 145px 250px 155px 1fr;
    gap: 8px;
    align-items: center;
  }
  @media (max-width: 900px) {
    .nav-row { grid-template-columns: 1fr 1fr; }
  }
  .btn {
    background: var(--card);
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 8px;
    padding: 7px 12px;
    font-weight: 600;
    font-size: 0.85rem;
    cursor: pointer;
    transition: all 0.15s ease;
    white-space: nowrap;
  }
  .btn:hover:not(:disabled) { background: #334155; border-color: var(--accent); color: var(--accent); }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; }
  .btn-accent { border-color: #0284c7; background: rgba(2,132,199,0.18); color: #7dd3fc; }
  select, input[type="date"] {
    background: var(--card);
    color: var(--text);
    border: 1px solid #475569;
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 0.86rem;
    width: 100%;
    color-scheme: dark;
  }
  .nav-info { color: var(--muted); font-size: 0.87rem; padding-left: 6px; }

  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
  }
  @media (max-width: 1100px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  @media (max-width: 560px) { .kpi-grid { grid-template-columns: 1fr; } }
  .kpi-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 14px;
    box-shadow: 0 3px 8px rgba(0,0,0,0.22);
  }
  .kpi-lbl { color: var(--muted); font-size: 0.8rem; font-weight: 600; }
  .kpi-val { font-size: 1.38rem; font-weight: 800; color: #f8fafc; margin: 4px 0 3px; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 0.78rem; font-weight: 600; }
  .sub-good { color: #34d399; }
  .sub-bad { color: #f87171; }
  .sub-warn { color: #fb923c; }
  .sub-info { color: #94a3b8; }

  .chart-panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
    position: relative;
  }
  .legend-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
  }
  .legend-items {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .leg-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 9px;
    border-radius: 999px;
    background: var(--card);
    border: 1px solid var(--border);
    font-size: 0.77rem;
    cursor: pointer;
    user-select: none;
    transition: opacity 0.15s;
  }
  .leg-pill.off { opacity: 0.35; }
  .leg-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  .chart-title { font-size: 0.9rem; font-weight: 700; color: #e2e8f0; margin: 4px 0; }
  .canvas-wrap { position: relative; width: 100%; }
  canvas { display: block; width: 100%; cursor: crosshair; touch-action: pan-y; }

  #tooltip {
    position: fixed;
    pointer-events: none;
    background: rgba(15, 23, 42, 0.95);
    border: 1px solid #475569;
    border-radius: 8px;
    padding: 8px 11px;
    font-size: 0.78rem;
    color: #f8fafc;
    box-shadow: 0 8px 24px rgba(0,0,0,0.5);
    z-index: 999;
    display: none;
    min-width: 215px;
    backdrop-filter: blur(6px);
  }
  .tt-row { display: flex; justify-content: space-between; gap: 14px; padding: 1px 0; font-variant-numeric: tabular-nums; }
  .tt-head { font-weight: 800; color: var(--accent); border-bottom: 1px solid #334155; padding-bottom: 4px; margin-bottom: 4px; }

  .empty-banner {
    background: rgba(245,158,11,0.12);
    border: 1px solid #d97706;
    color: #fde68a;
    padding: 12px 14px;
    border-radius: 10px;
    font-size: 0.9rem;
    display: none;
  }

  .table-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
    overflow-x: auto;
  }
  table { width: 100%; border-collapse: collapse; font-size: 0.81rem; }
  th { text-align: left; color: var(--muted); font-weight: 700; padding: 7px 8px; border-bottom: 1px solid var(--border); white-space: nowrap; }
  td { padding: 6px 8px; border-bottom: 1px solid rgba(51,65,85,0.45); white-space: nowrap; font-variant-numeric: tabular-nums; }
  tr:hover td { background: rgba(56,189,248,0.05); }
  .badge-om { background: rgba(251,146,60,0.2); color: #fb923c; padding: 1px 6px; border-radius: 4px; font-weight: 700; }
  .check-row { display: flex; align-items: center; gap: 8px; cursor: pointer; font-size: 0.84rem; padding: 3px 0; }
  details.tomorrow-box {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
  }
  details.tomorrow-box summary { cursor: pointer; font-weight: 700; font-size: 0.95rem; }
</style>
</head>
<body>
<div class="layout">
  <aside class="sidebar">
    <div class="side-box">
      <div class="side-title">⚡ Parametry Systému</div>
      <div id="sys-params">Načítání...</div>
    </div>

    <div class="side-box">
      <div class="side-title">🎛️ Křivky a zobrazení</div>
      <label class="check-row"><input type="checkbox" id="chk-soc" checked /> Stav nabití (SoC)</label>
      <label class="check-row"><input type="checkbox" id="chk-om" checked /> Omezeno (přebytek / přetok)</label>
      <label class="check-row"><input type="checkbox" id="chk-costs" /> Rozpad nákup/výkup cen</label>
    </div>

    <div class="side-box">
      <div class="side-title">💾 Úložiště SQLite</div>
      <div class="kv-row"><span>Velikost DB</span><strong id="db-size">-</strong></div>
      <div class="progress-wrap"><div class="progress-bar" id="db-bar"></div></div>
    </div>

    <div class="side-box">
      <div class="side-title">🔄 Živé obnovování</div>
      <label class="check-row"><input type="checkbox" id="chk-auto" checked /> Automatická aktualizace</label>
      <div style="margin-top:8px;">
        <div class="kv-row"><span>Interval</span><strong id="lbl-interval">10 s</strong></div>
        <select id="sel-interval">
          <option value="5">5 sekund</option>
          <option value="10" selected>10 sekund</option>
          <option value="30">30 sekund</option>
          <option value="60">60 sekund</option>
        </select>
      </div>
    </div>
  </aside>

  <main class="main">
    <div class="topbar">
      <h1>⚡ Vizualizátor komerční arbitráže FVE &amp; Baterie</h1>
      <div class="topbar-right">
        <span id="status-pill" class="status-pill status-offline">🔴 Načítání...</span>
        <button class="btn" id="btn-refresh">🔄 Obnovit</button>
      </div>
    </div>

    <div class="live-strip" id="live-strip">
      <div class="live-chip"><span class="lbl">Čas:</span><strong id="lv-time">-</strong></div>
      <div class="live-chip"><span class="lbl">Spot:</span><strong id="lv-spot">-</strong></div>
      <div class="live-chip"><span class="lbl">Dům:</span><strong id="lv-home">-</strong></div>
      <div class="live-chip"><span class="lbl">FVE:</span><strong id="lv-pv">-</strong></div>
      <div class="live-chip"><span class="lbl">Baterie:</span><strong id="lv-bat">-</strong></div>
      <div class="live-chip"><span class="lbl">Síť:</span><strong id="lv-grid">-</strong></div>
      <div class="live-chip"><span class="lbl">SoC:</span><strong id="lv-soc">-</strong></div>
      <div class="live-chip"><span class="lbl">Omezeno:</span><strong id="lv-om">-</strong></div>
      <div class="live-chip"><span class="lbl">Příkaz:</span><strong id="lv-cmd">-</strong></div>
    </div>

    <!-- Month navigation -->
    <div class="nav-row">
      <button class="btn" id="btn-prev-m">⏮️ Předchozí měsíc</button>
      <select id="sel-month"></select>
      <button class="btn" id="btn-next-m">Následující měsíc ⏭️</button>
      <div class="nav-info" id="month-info"></div>
    </div>

    <!-- Day navigation -->
    <div class="nav-row">
      <button class="btn" id="btn-prev-d">⬅️ Předchozí den</button>
      <input type="date" id="inp-date" />
      <div style="display:flex; gap:6px;">
        <button class="btn" id="btn-next-d" style="flex:1;">Další den ➡️</button>
        <button class="btn btn-accent" id="btn-today">Dnes ⚡</button>
      </div>
      <div class="nav-info" id="day-info"></div>
    </div>

    <div class="empty-banner" id="empty-banner">
      ⚠️ <strong>Tento den neobsahuje žádná telemetrická data</strong> (bez záznamu z invertoru).
    </div>

    <!-- 5 KPI Cards -->
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-lbl">💰 Čistý denní výsledek</div>
        <div class="kpi-val" id="kpi-profit">0.00 CZK</div>
        <div class="kpi-sub sub-info" id="kpi-profit-sub">-</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-lbl">🏠 Spotřeba domu</div>
        <div class="kpi-val" id="kpi-load">0.00 kWh</div>
        <div class="kpi-sub sub-bad" id="kpi-load-sub">Nákup ze sítě: 0.00 kWh</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-lbl">☀️ Výroba FVE</div>
        <div class="kpi-val" id="kpi-pv">0.00 kWh</div>
        <div class="kpi-sub sub-good" id="kpi-pv-sub">100% využito bez omezení</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-lbl">⚡ Prodej do sítě</div>
        <div class="kpi-val" id="kpi-sell">0.00 kWh</div>
        <div class="kpi-sub sub-info" id="kpi-sell-sub">B2G: 0.00 | Plná AKU: 0.00 kWh</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-lbl">🔋 Využití baterie</div>
        <div class="kpi-val" id="kpi-cycles">0.00 cyklu</div>
        <div class="kpi-sub sub-info" id="kpi-cycles-sub">Vybito: 0.00 kWh</div>
      </div>
    </div>

    <!-- High-FPS Dual Canvas Charts -->
    <div class="chart-panel">
      <div class="legend-bar">
        <div class="legend-items" id="legend-items"></div>
        <button class="btn" id="btn-reset-zoom" style="padding:3px 10px; font-size:0.77rem;">🔍 Celý den</button>
      </div>
      <div class="chart-title">⚡ Výkon energetických toků (kW) a kapacita baterie (kWh) — tažením myší přiblížíte, dvojklik vrátí celý den</div>
      <div class="canvas-wrap"><canvas id="cv-power" height="330"></canvas></div>
      <div class="chart-title" style="margin-top:10px;">💰 Tržní spotové ceny OTE a finanční bilance kroku (CZK)</div>
      <div class="canvas-wrap"><canvas id="cv-price" height="225"></canvas></div>
    </div>

    <!-- Recent Commands Table -->
    <div class="table-card">
      <div class="side-title" style="margin-bottom:8px;">📋 Poslední odeslané příkazy střídači (vybraný den)</div>
      <table>
        <thead>
          <tr>
            <th>Čas</th><th>Spot (CZK)</th><th>Dům (W)</th><th>FVE (W)</th>
            <th>SoC (%)</th><th>Příkaz</th><th>Výkon (W)</th><th>Omezeno (W)</th>
            <th>Důvod</th><th>Krok (CZK)</th>
          </tr>
        </thead>
        <tbody id="recent-tbody"></tbody>
      </table>
    </div>

    <!-- Rolling Plan from Current Hour (Loaded on Demand) -->
    <details class="tomorrow-box" id="tomorrow-details">
      <summary>🔮 Zobrazit plán a předpověď arbitráže od aktuální hodiny (Spot &amp; FVE + ML)</summary>
      <div id="tomorrow-content" style="margin-top:10px; color:var(--muted); font-size:0.86rem;">
        Klikněte pro načtení plánu...
      </div>
    </details>
  </main>
</div>

<div id="tooltip"></div>

<script>
(() => {
  const CZ_MONTHS = {
    1:"Leden",2:"Únor",3:"Březen",4:"Duben",5:"Květen",6:"Červen",
    7:"Červenec",8:"Srpen",9:"Září",10:"Říjen",11:"Listopad",12:"Prosinec"
  };

  const SERIES_DEF = [
    { key: "pv",   label: "Výroba FVE",        color: "#eab308", visible: true,  fill: "rgba(234,179,8,0.14)", width: 2.0 },
    { key: "load", label: "Spotřeba domu",     color: "#0284c7", visible: true,  width: 2.0 },
    { key: "ch",   label: "Nabíjení AKU",      color: "#10b981", visible: true,  width: 1.8 },
    { key: "dis",  label: "Vybíjení AKU",      color: "#8b5cf6", visible: true,  width: 1.9 },
    { key: "buy",  label: "Nákup ze sítě",     color: "#ef4444", visible: true,  width: 1.6 },
    { key: "sell", label: "Prodej do sítě",    color: "#ec4899", visible: true,  width: 2.0 },
    { key: "om",   label: "Omezeno (přebytek)",color: "#fb923c", visible: true,  fill: "rgba(251,146,60,0.16)", width: 2.0, dash: [5,4] },
    { key: "soc",  label: "SoC baterie",       color: "#cbd5e1", visible: true,  width: 2.0, dash: [6,3] },
  ];

  let meta = null;
  let availableDates = [];
  let availableMonths = [];
  let monthToDates = {};
  let activeDate = "";
  let dayData = null;
  let zoomRange = null; // [tMin, tMax] in epoch ms
  let hoverIdx = -1;
  let dragStartPx = null;
  let dragCurPx = null;
  let autoTimer = null;
  let tomorrowLoaded = false;
  let planData = null;
  let planHoverIdx = -1;

  const cvPower = document.getElementById("cv-power");
  const cvPrice = document.getElementById("cv-price");
  const tooltip = document.getElementById("tooltip");

  function fmtMonth(ym) {
    const [y, m] = ym.split("-");
    return `${CZ_MONTHS[parseInt(m, 10)] || m} ${y} (${ym})`;
  }

  function fmtTime(ms) {
    const d = new Date(ms);
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const mm = String(d.getUTCMinutes()).padStart(2, "0");
    return `${hh}:${mm}`;
  }

  function fmtTimeSec(ms) {
    const d = new Date(ms);
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const mm = String(d.getUTCMinutes()).padStart(2, "0");
    const ss = String(d.getUTCSeconds()).padStart(2, "0");
    return `${hh}:${mm}:${ss}`;
  }

  function buildLegend() {
    const wrap = document.getElementById("legend-items");
    wrap.innerHTML = "";
    for (const s of SERIES_DEF) {
      const pill = document.createElement("span");
      pill.className = "leg-pill" + (s.visible ? "" : " off");
      pill.innerHTML = `<span class="leg-dot" style="background:${s.color}"></span>${s.label}`;
      pill.onclick = () => {
        s.visible = !s.visible;
        if (s.key === "soc") document.getElementById("chk-soc").checked = s.visible;
        if (s.key === "om") document.getElementById("chk-om").checked = s.visible;
        buildLegend();
        drawCharts();
      };
      wrap.appendChild(pill);
    }
  }

  async function fetchMeta() {
    const r = await fetch("/api/meta");
    meta = await r.json();
    availableDates = meta.available_dates || [];
    monthToDates = {};
    for (const d of availableDates) {
      const ym = d.slice(0, 7);
      if (!monthToDates[ym]) monthToDates[ym] = [];
      monthToDates[ym].push(d);
    }
    availableMonths = Object.keys(monthToDates).sort();

    if (!activeDate || !availableDates.includes(activeDate)) {
      activeDate = availableDates[availableDates.length - 1] || meta.today_iso;
    }

    document.getElementById("sys-params").innerHTML = `
      <div class="kv-row"><span>Systém</span><code>${meta.system_name}</code></div>
      <div class="kv-row"><span>Kapacita AKU</span><code>${meta.battery_kwh} kWh</code></div>
      <div class="kv-row"><span>Limity SoC</span><code>${Math.round(meta.soc_min*100)}% – ${Math.round(meta.soc_max*100)}%</code></div>
      <div class="kv-row"><span>Max. střídač</span><code>${meta.battery_kw} kW</code></div>
      <div class="kv-row"><span>FVE pole</span><code>${meta.pv_kwp} kWp</code></div>
      <div class="kv-row"><span>Limit sítě</span><code>${meta.grid_limit_kw} kW</code></div>
      <div class="kv-row"><span>Broker</span><code>${meta.mqtt_host}:${meta.mqtt_port}</code></div>
      <div class="kv-row"><span>Inbound</span><code>${meta.topic_tx}</code></div>
      <div class="kv-row"><span>Outbound</span><code>${meta.topic_rx}</code></div>
    `;
    updateNavUI();
  }

  function updateNavUI() {
    if (!availableDates.length) return;
    const dIdx = availableDates.indexOf(activeDate);
    const curMonth = activeDate.slice(0, 7);
    const mIdx = availableMonths.indexOf(curMonth);

    const selM = document.getElementById("sel-month");
    selM.innerHTML = availableMonths.map(m => `<option value="${m}" ${m===curMonth?"selected":""}>${fmtMonth(m)}</option>`).join("");

    document.getElementById("btn-prev-m").disabled = mIdx <= 0;
    document.getElementById("btn-next-m").disabled = mIdx >= availableMonths.length - 1;
    document.getElementById("btn-prev-d").disabled = dIdx <= 0;
    document.getElementById("btn-next-d").disabled = dIdx >= availableDates.length - 1;

    const inp = document.getElementById("inp-date");
    inp.min = availableDates[0];
    inp.max = availableDates[availableDates.length - 1];
    inp.value = activeDate;

    const daysInM = (monthToDates[curMonth] || []).length;
    const dayInMIdx = (monthToDates[curMonth] || []).indexOf(activeDate) + 1;
    document.getElementById("month-info").innerHTML = `🗓️ Měsíc <b>${mIdx+1}</b> z <b>${availableMonths.length}</b> • <b style="color:#a78bfa">${fmtMonth(curMonth)}</b> (${daysInM} dní)`;
    const liveBadge = activeDate === meta.today_iso ? " <b style='color:#10b981'>(Dnes - Živý přenos ⚡)</b>" : "";
    document.getElementById("day-info").innerHTML = `📅 Den <b>${dIdx+1}</b> z <b>${availableDates.length}</b> • <b style="color:#38bdf8">${activeDate}</b> (${dayInMIdx}. v měsíci)${liveBadge}`;
  }

  function pickDateInMonth(ym) {
    const prefDay = parseInt(activeDate.slice(8, 10), 10) || 1;
    const list = monthToDates[ym] || [];
    if (!list.length) return;
    const exact = `${ym}-${String(prefDay).padStart(2, "0")}`;
    if (list.includes(exact)) { selectDate(exact); return; }
    let best = list[0], bestDiff = 999;
    for (const cand of list) {
      const diff = Math.abs(parseInt(cand.slice(8,10), 10) - prefDay);
      if (diff < bestDiff) { bestDiff = diff; best = cand; }
    }
    selectDate(best);
  }

  async function selectDate(newDate) {
    activeDate = newDate;
    zoomRange = null;
    hoverIdx = -1;
    updateNavUI();
    await loadDayAndLive();
  }

  async function loadDayAndLive() {
    const [dayRes, liveRes] = await Promise.all([
      fetch(`/api/day?date=${encodeURIComponent(activeDate)}`),
      fetch("/api/live"),
    ]);
    dayData = await dayRes.json();
    const live = await liveRes.json();

    // Update live status
    const pill = document.getElementById("status-pill");
    pill.className = `status-pill status-${live.status}`;
    pill.textContent = live.status_text;

    document.getElementById("db-size").textContent = `${live.db_mb.toFixed(2)} MB (${live.db_pct.toFixed(1)}%)`;
    document.getElementById("db-bar").style.width = `${Math.min(100, live.db_pct)}%`;

    if (live.latest) {
      const l = live.latest;
      document.getElementById("lv-time").textContent = l.time_str || "-";
      document.getElementById("lv-spot").textContent = `${Number(l.price_czk).toFixed(2)} CZK`;
      document.getElementById("lv-home").textContent = `${Math.round(l.p_home_w)} W`;
      document.getElementById("lv-pv").textContent = `${Math.round(l.p_pv_w)} W`;
      document.getElementById("lv-bat").textContent = `${Math.round(l.p_bat_w)} W`;
      document.getElementById("lv-grid").textContent = `${Math.round(l.p_grid_w)} W`;
      document.getElementById("lv-soc").textContent = `${Number(l.sim_soc).toFixed(1)}%`;
      document.getElementById("lv-om").textContent = `${Math.round(l.omezeno_w || 0)} W`;
      document.getElementById("lv-cmd").textContent = `${l.command} (${Math.round(l.power_w)} W)`;
    }

    // Update KPIs
    const k = dayData.kpis;
    document.getElementById("empty-banner").style.display = dayData.empty ? "block" : "none";
    document.getElementById("kpi-profit").textContent = `${k.profit_czk >= 0 ? "+" : ""}${k.profit_czk.toFixed(2)} CZK`;
    const pSub = document.getElementById("kpi-profit-sub");
    pSub.textContent = k.profit_czk >= 0 ? "Čistý zisk" : "Čistý náklad";
    pSub.className = "kpi-sub " + (k.profit_czk >= 0 ? "sub-good" : "sub-bad");

    document.getElementById("kpi-load").textContent = `${k.load_kwh.toFixed(2)} kWh`;
    document.getElementById("kpi-load-sub").textContent = `Nákup ze sítě: ${k.buy_kwh.toFixed(2)} kWh`;

    document.getElementById("kpi-pv").textContent = `${k.pv_kwh.toFixed(2)} kWh`;
    const pvSub = document.getElementById("kpi-pv-sub");
    if (k.omezeno_kwh > 0.01) {
      pvSub.textContent = `⚠️ Omezeno (plná AKU / přetok): ${k.omezeno_kwh.toFixed(2)} kWh`;
      pvSub.className = "kpi-sub sub-warn";
    } else {
      pvSub.textContent = "100% využito bez omezení";
      pvSub.className = "kpi-sub sub-good";
    }

    document.getElementById("kpi-sell").textContent = `${k.sell_kwh.toFixed(2)} kWh`;
    document.getElementById("kpi-sell-sub").textContent = `B2G: ${k.b2g_sell_kwh.toFixed(2)} | Plná AKU: ${k.overflow_sell_kwh.toFixed(2)} kWh`;

    document.getElementById("kpi-cycles").textContent = `${k.cycles.toFixed(2)} cyklu`;
    document.getElementById("kpi-cycles-sub").textContent = `Vybito: ${k.dis_kwh.toFixed(2)} kWh`;

    // Table
    const tbody = document.getElementById("recent-tbody");
    tbody.innerHTML = (dayData.recent || []).map(r => `
      <tr>
        <td>${r.time}</td>
        <td>${r.price.toFixed(2)}</td>
        <td>${r.home_w}</td>
        <td>${r.pv_w}</td>
        <td>${r.soc_pct.toFixed(1)}%</td>
        <td>${r.cmd}</td>
        <td>${r.power_w}</td>
        <td>${r.omezeno_w > 0 ? `<span class="badge-om">${r.omezeno_w}</span>` : "0"}</td>
        <td style="color:var(--muted)">${r.reason}</td>
        <td style="color:${r.profit>=0?"#34d399":"#f87171"}">${r.profit>=0?"+":""}${r.profit.toFixed(3)}</td>
      </tr>
    `).join("");

    drawCharts();
  }

  function prepCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width));
    const h = parseInt(canvas.getAttribute("height"), 10);
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function drawLineSeries(ctx, tArr, valArr, tMin, tMax, padL, plotW, padT, plotH, yMin, yMax, opts) {
    const yRange = Math.max(1e-6, yMax - yMin);
    const tRange = Math.max(1, tMax - tMin);
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    ctx.strokeStyle = opts.color;
    ctx.lineWidth = opts.width || 1.8;
    ctx.setLineDash(opts.dash || []);

    let seg = [];
    const flushSeg = () => {
      if (seg.length < 2) { seg = []; return; }
      if (opts.fill) {
        ctx.beginPath();
        ctx.moveTo(seg[0][0], padT + plotH);
        for (const pt of seg) ctx.lineTo(pt[0], pt[1]);
        ctx.lineTo(seg[seg.length - 1][0], padT + plotH);
        ctx.closePath();
        ctx.fillStyle = opts.fill;
        ctx.fill();
      }
      ctx.beginPath();
      ctx.moveTo(seg[0][0], seg[0][1]);
      for (let i = 1; i < seg.length; i++) ctx.lineTo(seg[i][0], seg[i][1]);
      ctx.stroke();
      seg = [];
    };

    for (let i = 0; i < tArr.length; i++) {
      const v = valArr[i];
      if (v === null || v === undefined || Number.isNaN(v)) {
        flushSeg();
        continue;
      }
      const x = padL + ((tArr[i] - tMin) / tRange) * plotW;
      const y = padT + plotH - ((v - yMin) / yRange) * plotH;
      seg.push([x, y]);
    }
    flushSeg();
    ctx.restore();
  }

  function drawCharts() {
    const s = dayData ? dayData.series : null;
    const hasPts = s && s.t && s.t.length > 0;

    const p1 = prepCanvas(cvPower);
    const p2 = prepCanvas(cvPrice);
    const padL = 56, padR = 56, padT = 14, padB = 26;

    for (const p of [p1, p2]) {
      p.ctx.fillStyle = "#0f172a";
      p.ctx.fillRect(0, 0, p.w, p.h);
    }

    if (!hasPts) {
      for (const p of [p1, p2]) {
        p.ctx.fillStyle = "#64748b";
        p.ctx.font = "14px Segoe UI, sans-serif";
        p.ctx.textAlign = "center";
        p.ctx.fillText("Žádná data pro vybraný den", p.w / 2, p.h / 2);
      }
      return;
    }

    const tArr = s.t;
    const tFullMin = tArr[0];
    const tFullMax = tArr[tArr.length - 1] > tArr[0] ? tArr[tArr.length - 1] : tArr[0] + 3600000;
    const tMin = zoomRange ? zoomRange[0] : tFullMin;
    const tMax = zoomRange ? zoomRange[1] : tFullMax;
    const tRange = Math.max(1, tMax - tMin);

    const drawGridAndTime = (p, yMin, yMax, yLabel, secMax) => {
      const { ctx, w, h } = p;
      const plotW = w - padL - padR;
      const plotH = h - padT - padB;

      // Y gridlines
      ctx.strokeStyle = "#1e293b";
      ctx.lineWidth = 1;
      ctx.font = "11px Segoe UI, sans-serif";
      const ticksY = 5;
      for (let i = 0; i <= ticksY; i++) {
        const y = padT + (plotH * i) / ticksY;
        const val = yMax - ((yMax - yMin) * i) / ticksY;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
        ctx.fillStyle = "#94a3b8";
        ctx.textAlign = "right";
        ctx.fillText(val.toFixed(1), padL - 6, y + 4);
        if (secMax !== null) {
          const sVal = secMax - (secMax * i) / ticksY;
          ctx.fillStyle = "#cbd5e1";
          ctx.textAlign = "left";
          ctx.fillText(sVal.toFixed(1), padL + plotW + 6, y + 4);
        }
      }

      // X gridlines (aligned to clean round wall-clock intervals)
      const niceStepsMs = [
        60000, 120000, 300000, 600000, 900000, 1800000,
        3600000, 7200000, 10800000, 14400000, 21600000
      ];
      let stepMs = niceStepsMs[niceStepsMs.length - 1];
      for (const cand of niceStepsMs) {
        if (tRange / cand <= 9) { stepMs = cand; break; }
      }
      const xTicks = [];
      if (tRange < 60000) {
        for (let i = 0; i <= 6; i++) xTicks.push(tMin + (tRange * i) / 6);
      } else {
        const firstTick = Math.ceil(tMin / stepMs) * stepMs;
        for (let tv = firstTick; tv <= tMax; tv += stepMs) xTicks.push(tv);
        if (xTicks.length < 2) {
          xTicks.length = 0;
          for (let i = 0; i <= 6; i++) xTicks.push(tMin + (tRange * i) / 6);
        }
      }
      ctx.textAlign = "center";
      for (const tVal of xTicks) {
        const x = padL + ((tVal - tMin) / tRange) * plotW;
        if (x < padL - 1 || x > padL + plotW + 1) continue;
        ctx.strokeStyle = "#1e293b";
        ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
        ctx.fillStyle = "#94a3b8";
        ctx.fillText(fmtTime(tVal), x, h - 7);
      }

      // Shaded gaps
      for (const g of (dayData.gaps || [])) {
        const gx0 = Math.max(padL, padL + ((g[0] - tMin) / tRange) * plotW);
        const gx1 = Math.min(padL + plotW, padL + ((g[1] - tMin) / tRange) * plotW);
        if (gx1 > gx0) {
          ctx.fillStyle = "rgba(100, 116, 139, 0.16)";
          ctx.fillRect(gx0, padT, gx1 - gx0, plotH);
          if (gx1 - gx0 > 65) {
            ctx.fillStyle = "#94a3b8";
            ctx.fillText("⚠️ Žádná data", (gx0 + gx1) / 2, padT + 16);
          }
        }
      }
      return { plotW, plotH };
    };

    // --- CHART 1: POWER & SOC ---
    let y1Max = 1.0;
    const powerKeys = ["pv", "load", "ch", "dis", "buy", "sell", "om"];
    for (const def of SERIES_DEF) {
      if (!def.visible || !powerKeys.includes(def.key)) continue;
      const arr = s[def.key];
      for (let i = 0; i < arr.length; i++) {
        if (tArr[i] >= tMin && tArr[i] <= tMax && arr[i] !== null && arr[i] > y1Max) {
          y1Max = arr[i];
        }
      }
    }
    y1Max = Math.ceil(y1Max * 1.15 * 2) / 2;
    const capMax = meta ? meta.battery_kwh * 1.05 : 10.5;
    const showSoc = SERIES_DEF.find(x => x.key === "soc").visible;
    const g1 = drawGridAndTime(p1, 0, y1Max, "kW", showSoc ? capMax : null);

    for (const def of SERIES_DEF) {
      if (!def.visible) continue;
      if (def.key === "soc") {
        drawLineSeries(p1.ctx, tArr, s.soc_kwh, tMin, tMax, padL, g1.plotW, padT, g1.plotH, 0, capMax, def);
      } else {
        drawLineSeries(p1.ctx, tArr, s[def.key], tMin, tMax, padL, g1.plotW, padT, g1.plotH, 0, y1Max, def);
      }
    }

    // --- CHART 2: SPOT & PROFIT ---
    const showCosts = document.getElementById("chk-costs").checked;
    let y2Min = 0, y2Max = 1.0;
    const checkMinMax = (arr) => {
      for (let i = 0; i < arr.length; i++) {
        if (tArr[i] >= tMin && tArr[i] <= tMax && arr[i] !== null) {
          if (arr[i] < y2Min) y2Min = arr[i];
          if (arr[i] > y2Max) y2Max = arr[i];
        }
      }
    };
    checkMinMax(s.spot);
    checkMinMax(s.profit);
    if (showCosts) { checkMinMax(s.p_buy); checkMinMax(s.p_sell); }
    const y2Pad = Math.max(0.5, (y2Max - y2Min) * 0.12);
    y2Min = Math.floor((y2Min - y2Pad) * 2) / 2;
    y2Max = Math.ceil((y2Max + y2Pad) * 2) / 2;

    const g2 = drawGridAndTime(p2, y2Min, y2Max, "CZK", null);

    // Zero line on Chart 2
    const y2Range = Math.max(1e-6, y2Max - y2Min);
    const yZero = padT + g2.plotH - ((0 - y2Min) / y2Range) * g2.plotH;
    if (yZero >= padT && yZero <= padT + g2.plotH) {
      p2.ctx.strokeStyle = "#475569";
      p2.ctx.setLineDash([4, 4]);
      p2.ctx.beginPath(); p2.ctx.moveTo(padL, yZero); p2.ctx.lineTo(padL + g2.plotW, yZero); p2.ctx.stroke();
      p2.ctx.setLineDash([]);
    }

    // Fast Canvas profit bars
    p2.ctx.save();
    p2.ctx.beginPath();
    p2.ctx.rect(padL, padT, g2.plotW, g2.plotH);
    p2.ctx.clip();
    const visiblePts = Math.max(1, tArr.filter(t => t >= tMin && t <= tMax).length);
    const barW = Math.max(1.5, Math.min(8, g2.plotW / visiblePts * 0.72));
    for (let i = 0; i < tArr.length; i++) {
      const pr = s.profit[i];
      if (pr === null || tArr[i] < tMin || tArr[i] > tMax) continue;
      const x = padL + ((tArr[i] - tMin) / tRange) * g2.plotW;
      const y = padT + g2.plotH - ((pr - y2Min) / y2Range) * g2.plotH;
      p2.ctx.fillStyle = pr >= 0 ? "rgba(34,197,94,0.85)" : "rgba(239,68,68,0.85)";
      const top = Math.min(y, yZero);
      const bh = Math.max(1, Math.abs(yZero - y));
      p2.ctx.fillRect(x - barW / 2, top, barW, bh);
    }
    p2.ctx.restore();

    drawLineSeries(p2.ctx, tArr, s.spot, tMin, tMax, padL, g2.plotW, padT, g2.plotH, y2Min, y2Max, { color: "#fbbf24", width: 2.0 });
    if (showCosts) {
      drawLineSeries(p2.ctx, tArr, s.p_buy, tMin, tMax, padL, g2.plotW, padT, g2.plotH, y2Min, y2Max, { color: "#f87171", width: 1.4, dash: [3,3] });
      drawLineSeries(p2.ctx, tArr, s.p_sell, tMin, tMax, padL, g2.plotW, padT, g2.plotH, y2Min, y2Max, { color: "#34d399", width: 1.4, dash: [3,3] });
    }

    // Drag selection rectangle
    if (dragStartPx !== null && dragCurPx !== null && Math.abs(dragCurPx - dragStartPx) > 4) {
      const rx = Math.min(dragStartPx, dragCurPx);
      const rw = Math.abs(dragCurPx - dragStartPx);
      for (const p of [p1, p2]) {
        p.ctx.fillStyle = "rgba(56, 189, 248, 0.16)";
        p.ctx.fillRect(rx, padT, rw, p.h - padT - padB);
        p.ctx.strokeStyle = "#38bdf8";
        p.ctx.strokeRect(rx, padT, rw, p.h - padT - padB);
      }
    }

    // Crosshair on hoverIdx
    if (hoverIdx >= 0 && hoverIdx < tArr.length) {
      const cx = padL + ((tArr[hoverIdx] - tMin) / tRange) * g1.plotW;
      if (cx >= padL && cx <= padL + g1.plotW) {
        for (const p of [p1, p2]) {
          p.ctx.strokeStyle = "#38bdf8";
          p.ctx.lineWidth = 1;
          p.ctx.setLineDash([4, 3]);
          p.ctx.beginPath(); p.ctx.moveTo(cx, padT); p.ctx.lineTo(cx, p.h - padB); p.ctx.stroke();
          p.ctx.setLineDash([]);
        }
      }
    }
  }

  function findNearestIdx(clientX, canvas) {
    if (!dayData || !dayData.series || !dayData.series.t.length) return -1;
    const tArr = dayData.series.t;
    const rect = canvas.getBoundingClientRect();
    const padL = 56, padR = 56;
    const plotW = Math.max(1, rect.width - padL - padR);
    const tFullMin = tArr[0];
    const tFullMax = tArr[tArr.length - 1] > tArr[0] ? tArr[tArr.length - 1] : tArr[0] + 3600000;
    const tMin = zoomRange ? zoomRange[0] : tFullMin;
    const tMax = zoomRange ? zoomRange[1] : tFullMax;
    const rel = Math.max(0, Math.min(1, (clientX - rect.left - padL) / plotW));
    const targetT = tMin + rel * (tMax - tMin);

    // Binary search O(log N)
    let lo = 0, hi = tArr.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (tArr[mid] < targetT) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && Math.abs(tArr[lo - 1] - targetT) < Math.abs(tArr[lo] - targetT)) return lo - 1;
    return lo;
  }

  function showTooltipAt(e, idx) {
    if (idx < 0 || !dayData || !dayData.series) { tooltip.style.display = "none"; return; }
    const s = dayData.series;
    if (s.pv[idx] === null) { tooltip.style.display = "none"; return; }

    const f2 = v => (v === null || v === undefined ? "-" : Number(v).toFixed(2));
    tooltip.innerHTML = `
      <div class="tt-head">🕒 ${fmtTimeSec(s.t[idx])}</div>
      <div class="tt-row"><span style="color:#eab308">☀️ Výroba FVE:</span><b>${f2(s.pv[idx])} kW</b></div>
      <div class="tt-row"><span style="color:#38bdf8">🏠 Spotřeba:</span><b>${f2(s.load[idx])} kW</b></div>
      <div class="tt-row"><span style="color:#10b981">🔋 Nabíjení:</span><b>${f2(s.ch[idx])} kW</b></div>
      <div class="tt-row"><span style="color:#8b5cf6">🔋 Vybíjení:</span><b>${f2(s.dis[idx])} kW</b></div>
      <div class="tt-row"><span style="color:#ef4444">⬇️ Nákup síť:</span><b>${f2(s.buy[idx])} kW</b></div>
      <div class="tt-row"><span style="color:#ec4899">⬆️ Prodej síť:</span><b>${f2(s.sell[idx])} kW</b></div>
      <div class="tt-row"><span style="color:#fb923c">⚠️ Omezeno:</span><b>${f2(s.om[idx])} kW</b></div>
      <div class="tt-row"><span style="color:#cbd5e1">📊 SoC:</span><b>${f2(s.soc_kwh[idx])} kWh (${s.soc_pct[idx]}%)</b></div>
      <div class="tt-row" style="margin-top:4px;border-top:1px solid #334155;padding-top:3px;">
        <span style="color:#fbbf24">💰 Spot OTE:</span><b>${f2(s.spot[idx])} CZK</b>
      </div>
      <div class="tt-row">
        <span>Krok zisk:</span><b style="color:${s.profit[idx]>=0?"#34d399":"#f87171"}">${s.profit[idx]>=0?"+":""}${Number(s.profit[idx]).toFixed(3)} CZK</b>
      </div>
    `;
    tooltip.style.display = "block";
    const tx = Math.min(window.innerWidth - 245, e.clientX + 16);
    const ty = Math.min(window.innerHeight - 250, e.clientY + 12);
    tooltip.style.left = `${Math.max(8, tx)}px`;
    tooltip.style.top = `${Math.max(8, ty)}px`;
  }

  for (const cv of [cvPower, cvPrice]) {
    cv.addEventListener("mousemove", e => {
      const rect = cv.getBoundingClientRect();
      if (dragStartPx !== null) dragCurPx = e.clientX - rect.left;
      hoverIdx = findNearestIdx(e.clientX, cv);
      showTooltipAt(e, hoverIdx);
      drawCharts();
    });
    cv.addEventListener("mouseleave", () => {
      hoverIdx = -1;
      dragStartPx = null;
      dragCurPx = null;
      tooltip.style.display = "none";
      drawCharts();
    });
    cv.addEventListener("mousedown", e => {
      const rect = cv.getBoundingClientRect();
      dragStartPx = e.clientX - rect.left;
      dragCurPx = dragStartPx;
    });
    cv.addEventListener("mouseup", e => {
      if (dragStartPx === null || !dayData || !dayData.series || !dayData.series.t.length) {
        dragStartPx = null; dragCurPx = null; return;
      }
      const rect = cv.getBoundingClientRect();
      const endPx = e.clientX - rect.left;
      const padL = 56, padR = 56;
      const plotW = Math.max(1, rect.width - padL - padR);
      if (Math.abs(endPx - dragStartPx) > 15) {
        const tArr = dayData.series.t;
        const curMin = zoomRange ? zoomRange[0] : tArr[0];
        const curMax = zoomRange ? zoomRange[1] : tArr[tArr.length - 1];
        const r0 = Math.max(0, Math.min(1, (Math.min(dragStartPx, endPx) - padL) / plotW));
        const r1 = Math.max(0, Math.min(1, (Math.max(dragStartPx, endPx) - padL) / plotW));
        if (r1 > r0) zoomRange = [curMin + r0 * (curMax - curMin), curMin + r1 * (curMax - curMin)];
      }
      dragStartPx = null; dragCurPx = null;
      drawCharts();
    });
    cv.addEventListener("dblclick", () => { zoomRange = null; drawCharts(); });
  }

  // UI Event wiring
  document.getElementById("btn-reset-zoom").onclick = () => { zoomRange = null; drawCharts(); };
  document.getElementById("btn-refresh").onclick = () => loadDayAndLive();
  document.getElementById("btn-today").onclick = () => { if (meta) selectDate(meta.today_iso); };
  document.getElementById("btn-prev-d").onclick = () => {
    const i = availableDates.indexOf(activeDate);
    if (i > 0) selectDate(availableDates[i - 1]);
  };
  document.getElementById("btn-next-d").onclick = () => {
    const i = availableDates.indexOf(activeDate);
    if (i >= 0 && i < availableDates.length - 1) selectDate(availableDates[i + 1]);
  };
  document.getElementById("btn-prev-m").onclick = () => {
    const i = availableMonths.indexOf(activeDate.slice(0, 7));
    if (i > 0) pickDateInMonth(availableMonths[i - 1]);
  };
  document.getElementById("btn-next-m").onclick = () => {
    const i = availableMonths.indexOf(activeDate.slice(0, 7));
    if (i >= 0 && i < availableMonths.length - 1) pickDateInMonth(availableMonths[i + 1]);
  };
  document.getElementById("sel-month").onchange = e => pickDateInMonth(e.target.value);
  document.getElementById("inp-date").onchange = e => {
    const val = e.target.value;
    if (availableDates.includes(val)) { selectDate(val); return; }
    if (availableDates.length) {
      let best = availableDates[0], bestDiff = 9e15;
      const tgt = new Date(val).getTime();
      for (const d of availableDates) {
        const diff = Math.abs(new Date(d).getTime() - tgt);
        if (diff < bestDiff) { bestDiff = diff; best = d; }
      }
      selectDate(best);
    }
  };
  document.getElementById("chk-soc").onchange = e => {
    SERIES_DEF.find(x => x.key === "soc").visible = e.target.checked;
    buildLegend(); drawCharts();
  };
  document.getElementById("chk-om").onchange = e => {
    SERIES_DEF.find(x => x.key === "om").visible = e.target.checked;
    buildLegend(); drawCharts();
  };
  document.getElementById("chk-costs").onchange = () => drawCharts();

  function setupTimer() {
    if (autoTimer) { clearInterval(autoTimer); autoTimer = null; }
    const enabled = document.getElementById("chk-auto").checked;
    const sec = parseInt(document.getElementById("sel-interval").value, 10) || 10;
    document.getElementById("lbl-interval").textContent = `${sec} s`;
    if (enabled) {
      autoTimer = setInterval(() => {
        if (!document.hidden) loadDayAndLive();
      }, sec * 1000);
    }
  }
  document.getElementById("chk-auto").onchange = setupTimer;
  document.getElementById("sel-interval").onchange = setupTimer;

  function drawPlanChart() {
    const cvPlan = document.getElementById("cv-plan");
    const cvPlanPrice = document.getElementById("cv-plan-price");
    if (!cvPlan || !cvPlanPrice || !planData || !planData.rows || !planData.rows.length) return;

    const p1 = prepCanvas(cvPlan);
    const p2 = prepCanvas(cvPlanPrice);
    const padL = 56, padR = 56, padT = 12, padB = 24;
    const rows = planData.rows;
    const n = rows.length;

    const drawPlanAxis = (p, yMin, yMax, secMax, secIsPct) => {
      const { ctx, w, h } = p;
      const plotW = w - padL - padR;
      const plotH = h - padT - padB;
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, w, h);

      ctx.font = "11px Segoe UI, sans-serif";
      const ticksY = 5;
      for (let i = 0; i <= ticksY; i++) {
        const y = padT + (plotH * i) / ticksY;
        const val = yMax - ((yMax - yMin) * i) / ticksY;
        ctx.strokeStyle = "#1e293b";
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
        ctx.fillStyle = "#94a3b8";
        ctx.textAlign = "right";
        ctx.fillText(val.toFixed(1), padL - 6, y + 4);
        if (secMax !== null) {
          const sVal = secMax - (secMax * i) / ticksY;
          ctx.fillStyle = "#cbd5e1";
          ctx.textAlign = "left";
          ctx.fillText(secIsPct ? `${sVal.toFixed(0)}%` : sVal.toFixed(1), padL + plotW + 6, y + 4);
        }
      }

      const stepSlots = Math.max(4, Math.ceil(n / Math.max(4, Math.floor(plotW / 70)) / 4) * 4);
      ctx.textAlign = "center";
      for (let i = 0; i < n; i += stepSlots) {
        const x = padL + ((i + 0.5) / n) * plotW;
        ctx.strokeStyle = "#1e293b";
        ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
        ctx.fillStyle = "#94a3b8";
        ctx.fillText(rows[i].time, x, h - 7);
      }
      return { plotW, plotH };
    };

    // --- PLAN CHART 1: POWER (0..y1Max kW) & SOC (0..capMax kWh, matching main chart) ---
    let y1Max = 1.0;
    for (const r of rows) {
      y1Max = Math.max(y1Max, r.pv_kw, r.load_kw, r.planned_ch_kw, r.planned_dis_kw);
    }
    y1Max = Math.ceil(y1Max * 1.15 * 2) / 2;
    const capMax = meta ? meta.battery_kwh * 1.05 : 10.5;
    const g1 = drawPlanAxis(p1, 0, y1Max, capMax, false);

    const xFor = (i, plotW) => padL + ((i + 0.5) / n) * plotW;
    const yFor = (v, yMin, yMax, plotH) => padT + plotH - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

    const drawPlanLine = (ctx, vals, yMin, yMax, plotW, plotH, opts) => {
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, padT, plotW, plotH);
      ctx.clip();
      if (opts.fill) {
        ctx.beginPath();
        ctx.moveTo(xFor(0, plotW), padT + plotH);
        for (let i = 0; i < n; i++) ctx.lineTo(xFor(i, plotW), yFor(vals[i], yMin, yMax, plotH));
        ctx.lineTo(xFor(n - 1, plotW), padT + plotH);
        ctx.closePath();
        ctx.fillStyle = opts.fill;
        ctx.fill();
      }
      ctx.beginPath();
      ctx.strokeStyle = opts.color;
      ctx.lineWidth = opts.width || 1.8;
      ctx.setLineDash(opts.dash || []);
      for (let i = 0; i < n; i++) {
        const x = xFor(i, plotW);
        const y = yFor(vals[i], yMin, yMax, plotH);
        if (i === 0) ctx.moveTo(x, y);
        else if (opts.step) {
          ctx.lineTo(x, yFor(vals[i - 1], yMin, yMax, plotH));
          ctx.lineTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      ctx.restore();
    };

    drawPlanLine(p1.ctx, rows.map(r => r.pv_kw), 0, y1Max, g1.plotW, g1.plotH, { color: "#eab308", fill: "rgba(234,179,8,0.14)", width: 2.0 });
    drawPlanLine(p1.ctx, rows.map(r => r.load_kw), 0, y1Max, g1.plotW, g1.plotH, { color: "#0284c7", width: 2.0 });
    drawPlanLine(p1.ctx, rows.map(r => r.planned_ch_kw), 0, y1Max, g1.plotW, g1.plotH, { color: "#10b981", width: 1.8 });
    drawPlanLine(p1.ctx, rows.map(r => r.planned_dis_kw), 0, y1Max, g1.plotW, g1.plotH, { color: "#8b5cf6", width: 1.9 });
    drawPlanLine(p1.ctx, rows.map(r => r.soc_kwh !== undefined ? r.soc_kwh : (r.soc_pct / 100) * (meta ? meta.battery_kwh : 10)), 0, capMax, g1.plotW, g1.plotH, { color: "#cbd5e1", width: 2.0, dash: [6, 3] });

    // --- PLAN CHART 2: SPOT PRICE (CZK/kWh, matching main price chart) ---
    let y2Min = 0, y2Max = 1.0;
    for (const r of rows) {
      if (r.spot < y2Min) y2Min = r.spot;
      if (r.spot > y2Max) y2Max = r.spot;
    }
    const y2Pad = Math.max(0.5, (y2Max - y2Min) * 0.12);
    y2Min = Math.floor((y2Min - y2Pad) * 2) / 2;
    y2Max = Math.ceil((y2Max + y2Pad) * 2) / 2;
    const g2 = drawPlanAxis(p2, y2Min, y2Max, null, false);

    const yZero2 = yFor(0, y2Min, y2Max, g2.plotH);
    if (yZero2 >= padT && yZero2 <= padT + g2.plotH) {
      p2.ctx.strokeStyle = "#475569";
      p2.ctx.setLineDash([4, 4]);
      p2.ctx.beginPath(); p2.ctx.moveTo(padL, yZero2); p2.ctx.lineTo(padL + g2.plotW, yZero2); p2.ctx.stroke();
      p2.ctx.setLineDash([]);
    }
    drawPlanLine(p2.ctx, rows.map(r => r.spot), y2Min, y2Max, g2.plotW, g2.plotH, { color: "#f59e0b", width: 2.0, step: true });

    // Hover crosshair synced on both plan canvases
    if (planHoverIdx >= 0 && planHoverIdx < n) {
      for (const item of [{ ctx: p1.ctx, g: g1 }, { ctx: p2.ctx, g: g2 }]) {
        const hx = xFor(planHoverIdx, item.g.plotW);
        item.ctx.strokeStyle = "rgba(148,163,184,0.45)";
        item.ctx.lineWidth = 1;
        item.ctx.beginPath(); item.ctx.moveTo(hx, padT); item.ctx.lineTo(hx, padT + item.g.plotH); item.ctx.stroke();
      }
    }
  }

  function bindPlanChartEvents() {
    const cvPlan = document.getElementById("cv-plan");
    const cvPlanPrice = document.getElementById("cv-plan-price");
    for (const cv of [cvPlan, cvPlanPrice]) {
      if (!cv) continue;
      cv.onmousemove = e => {
        if (!planData || !planData.rows || !planData.rows.length) return;
        const rect = cv.getBoundingClientRect();
        const padL = 56, padR = 56;
        const plotW = Math.max(1, rect.width - padL - padR);
        const frac = Math.max(0, Math.min(0.9999, (e.clientX - rect.left - padL) / plotW));
        const idx = Math.floor(frac * planData.rows.length);
        if (idx !== planHoverIdx) {
          planHoverIdx = idx;
          drawPlanChart();
        }
        const r = planData.rows[idx];
        if (!r) return;
        tooltip.style.display = "block";
        tooltip.innerHTML = `
          <div style="font-weight:700; color:#38bdf8; margin-bottom:4px;">🕒 ${r.date_time || r.time}</div>
          <div>💰 Spot: <b style="color:#f59e0b">${r.spot} CZK/kWh</b></div>
          <div>☀️ FVE: <b style="color:#eab308">${r.pv_kw} kW</b> • 🏠 Dům: <b style="color:#0284c7">${r.load_kw} kW</b></div>
          <div>🔋 Nabíjení: <b style="color:#10b981">${r.planned_ch_kw} kW</b> • Vybíjení: <b style="color:#8b5cf6">${r.planned_dis_kw} kW</b></div>
          <div>📊 SoC: <b style="color:#e2e8f0">${r.soc_pct}%</b> (${r.soc_kwh ?? "—"} kWh)</div>
          <div style="color:#cbd5e1; margin-top:2px;">⚙️ ${r.command} (${r.power_w} W)</div>
        `;
        const tx = Math.min(window.innerWidth - 270, e.clientX + 14);
        const ty = Math.min(window.innerHeight - 160, e.clientY + 14);
        tooltip.style.left = tx + "px";
        tooltip.style.top = ty + "px";
      };
      cv.onmouseleave = () => {
        planHoverIdx = -1;
        tooltip.style.display = "none";
        drawPlanChart();
      };
    }
  }

  async function loadTomorrowPlan(force = false) {
    const box = document.getElementById("tomorrow-content");
    if (!planData) {
      box.textContent = "⏳ Načítám ceny OTE ČR, počasí a optimalizuji plán od aktuální hodiny...";
    }
    try {
      const r = await fetch(force ? "/api/tomorrow?force=1" : "/api/tomorrow");
      const p = await r.json();
      tomorrowLoaded = true;
      planData = p;
      if (!p.available) {
        box.innerHTML = `ℹ️ ${p.message}`;
        return;
      }
      box.innerHTML = `
        <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; margin-bottom:8px;">
          <div>
            <b>📅 ${p.date_str}</b> • 🔋 Start SoC: <b>${p.start_soc_pct ?? "—"}%</b> • ☀️ FVE: <b>${p.total_pv_kwh} kWh</b> • 🏠 Dům: <b>${p.total_load_kwh} kWh</b> •
            📉 Min: <b>${p.min_price} CZK</b> (${p.min_hour}) • 📈 Max: <b>${p.max_price} CZK</b> (${p.max_hour}) •
            ⚡ Rozpětí: <b>${p.spread} CZK</b>
          </div>
          <button class="btn" id="btn-refresh-plan" style="padding:3px 10px; font-size:0.77rem;">↻ Obnovit plán</button>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:12px; font-size:0.78rem; color:var(--muted); margin-bottom:6px;">
          <span><span style="display:inline-block;width:10px;height:3px;background:#eab308;vertical-align:middle;margin-right:4px;"></span>Výroba FVE (kW)</span>
          <span><span style="display:inline-block;width:10px;height:3px;background:#0284c7;vertical-align:middle;margin-right:4px;"></span>Spotřeba domu (kW)</span>
          <span><span style="display:inline-block;width:10px;height:3px;background:#10b981;vertical-align:middle;margin-right:4px;"></span>Nabíjení AKU (kW)</span>
          <span><span style="display:inline-block;width:10px;height:3px;background:#8b5cf6;vertical-align:middle;margin-right:4px;"></span>Vybíjení AKU (kW)</span>
          <span><span style="display:inline-block;width:12px;height:0;border-top:2px dashed #cbd5e1;vertical-align:middle;margin-right:4px;"></span>SoC baterie (kWh)</span>
          <span><span style="display:inline-block;width:10px;height:3px;background:#f59e0b;vertical-align:middle;margin-right:4px;"></span>Spotová cena (CZK)</span>
        </div>
        <div class="chart-title">⚡ Plánované toky výkonu (kW) a kapacita baterie (kWh)</div>
        <div class="canvas-wrap"><canvas id="cv-plan" height="210"></canvas></div>
        <div class="chart-title" style="margin-top:8px;">💰 Spotové ceny OTE (CZK/kWh)</div>
        <div class="canvas-wrap" style="margin-bottom:10px;"><canvas id="cv-plan-price" height="125"></canvas></div>
        <div style="overflow:auto; max-height:290px;">
          <table>
            <thead><tr><th>Čas</th><th>Spot</th><th>FVE kW</th><th>Dům kW</th><th>Příkaz</th><th>Režim</th><th>Výkon W</th><th>SoC %</th><th>Důvod</th></tr></thead>
            <tbody>${p.rows.map(r => `<tr><td>${r.time}</td><td>${r.spot}</td><td>${r.pv_kw}</td><td>${r.load_kw}</td><td>${r.command}</td><td>${r.mode==="MAX"?"⚡ MAX":(r.mode==="TARGET"?"🎯 CÍL":"—")}</td><td>${r.power_w}</td><td>${r.soc_pct}%</td><td>${r.reason}</td></tr>`).join("")}</tbody>
          </table>
        </div>
      `;
      document.getElementById("btn-refresh-plan").onclick = () => loadTomorrowPlan(true);
      bindPlanChartEvents();
      drawPlanChart();
    } catch (err) {
      box.textContent = "⚠️ Nepodařilo se načíst plán od aktuální hodiny.";
    }
  }

  document.getElementById("tomorrow-details").ontoggle = e => {
    if (!e.target.open) return;
    const now = new Date();
    const curHourKey = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}-${String(now.getHours()).padStart(2, "0")}`;
    if (!tomorrowLoaded || (planData && planData.hour_key && planData.hour_key !== curHourKey)) {
      loadTomorrowPlan(false);
    } else {
      drawPlanChart();
    }
  };

  window.addEventListener("resize", () => { drawCharts(); drawPlanChart(); });

  (async () => {
    buildLegend();
    await fetchMeta();
    await loadDayAndLive();
    setupTimer();
  })();
})();
</script>
</body>
</html>
"""


class VisualizerRequestHandler(BaseHTTPRequestHandler):
    """Lightweight HTTP request handler serving HTML dashboard and JSON APIs."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress verbose per-request stdout spam
        pass

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html: str) -> None:
        raw = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._send_html(DASHBOARD_HTML)
            return

        if path == "/api/meta":
            available_dates, _ = get_dates_mapping()
            self._send_json(
                {
                    "system_name": SYSTEM_NAME,
                    "battery_kwh": BATTERY_CAPACITY_KWH,
                    "battery_kw": BATTERY_POWER_MAX_KW,
                    "pv_kwp": PV_CAPACITY_KWP,
                    "grid_limit_kw": GRID_LIMIT_KW,
                    "soc_min": SOC_MIN,
                    "soc_max": SOC_MAX,
                    "mqtt_host": MQTT_BROKER_HOST,
                    "mqtt_port": MQTT_BROKER_PORT,
                    "topic_tx": MQTT_TOPIC_TX,
                    "topic_rx": MQTT_TOPIC_RX,
                    "available_dates": available_dates,
                    "today_iso": dt.datetime.now().strftime("%Y-%m-%d"),
                }
            )
            return

        if path == "/api/live":
            self._send_json(build_live_status())
            return

        if path == "/api/day":
            qs = parse_qs(parsed.query)
            available_dates, iso_to_raw = get_dates_mapping()
            today_iso = dt.datetime.now().strftime("%Y-%m-%d")
            req_iso = qs.get("date", [today_iso])[0]
            if req_iso not in iso_to_raw and available_dates:
                req_iso = available_dates[-1]
            raw_date = iso_to_raw.get(req_iso, dt.datetime.now().strftime("%d.%m.%Y"))
            df_ticks = get_ticks_for_date(raw_date)
            self._send_json(build_day_payload(df_ticks, req_iso))
            return

        if path == "/api/tomorrow":
            qs = parse_qs(parsed.query)
            force = qs.get("force", ["0"])[0] == "1"
            self._send_json(compute_tomorrow_plan_payload(force=force))
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def run_server(host: str = "0.0.0.0", port: int = 8501) -> None:
    """Start multi-threaded HTTP dashboard server."""
    init_db()

    class _ReuseThreadingServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = _ReuseThreadingServer((host, port), VisualizerRequestHandler)
    print(f"⚡ Real-Time FVE Visualizer running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Real-Time FVE Visualizer...")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-Time Microgrid High-FPS Web Visualizer")
    parser.add_argument("--host", "--server.address", dest="host", default="0.0.0.0")
    parser.add_argument("--port", "--server.port", dest="port", type=int, default=8501)
    args, _ = parser.parse_known_args()
    run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
