"""Benchmark runner for Arbitrage V4 vs V3, V1, and Naive Baselines.

Evaluates performance across:
1. 4 Representative Seasonal Months (data/combined_market_data.csv: 2025-11, 2026-01, 2026-04, 2026-06)
2. Real Hardware Telemetry (rp_db/telemetry.db: Nov 8-17, 2026, 202 hours)

Outputs:
- benchmarks/monthly_arbitrage_v4_benchmark.csv
- benchmarks/monthly_arbitrage_v4_benchmark.xlsx
- benchmarks/rp_telemetry_v4_benchmark.csv
- benchmarks/rp_telemetry_v4_benchmark.xlsx
"""

import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

sys.path.insert(0, str(Path.cwd()))

from src.optimizer_arbitrage import (
    CONFIG_ARBITRAGE,
    compute_arbitrage_kpis,
    run_arbitrage_backtest,
)
from src.optimizer_arbitrage_v3 import (
    CONFIG_ARBITRAGE_V3,
    compute_arbitrage_v3_kpis,
    run_arbitrage_backtest_v3,
)
from src.optimizer_arbitrage_v4 import (
    CONFIG_ARBITRAGE_V4,
    compute_arbitrage_v4_kpis,
    run_arbitrage_backtest_v4,
)
from src.optimizer_v3 import (
    CONFIG_V3,
    compute_financial_kpis_v3,
    run_naive_baseline_v3,
)


def save_styled_excel(
    res_df: pd.DataFrame,
    output_path: Path,
    title_text: str,
    highlight_col_name: str,
    total_label: str = "ИТОГО",
):
    """Saves a corporate styled Excel workbook."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Benchmark Summary"

    num_cols = len(res_df.columns)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=num_cols)
    ws.cell(row=1, column=1, value=title_text)
    ws.cell(row=1, column=1).font = Font(name="Segoe UI", size=13, bold=True, color="1F497D")
    ws.cell(row=1, column=1).alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 30

    header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
    header_font = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
    ws.row_dimensions[3].height = 28

    headers = list(res_df.columns)
    for col_idx, h in enumerate(headers, 1):
        cell = ws.cell(row=3, column=col_idx, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    thin_border = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9"),
    )
    data_font = Font(name="Segoe UI", size=10)
    green_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    dark_green_font = Font(name="Segoe UI", size=10, bold=True, color="276A3C")
    blue_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    dark_blue_font = Font(name="Segoe UI", size=10, bold=True, color="1F497D")

    for r_idx, row in res_df.iterrows():
        excel_row = r_idx + 4
        ws.row_dimensions[excel_row].height = 20
        for col_idx, val in enumerate(row, 1):
            cell = ws.cell(row=excel_row, column=col_idx, value=val)
            cell.font = data_font
            cell.border = thin_border

            if col_idx == 1:
                cell.alignment = Alignment(horizontal="center", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="right", vertical="center")
                if isinstance(val, (int, float)):
                    cell.number_format = "#,##0.00"

            h_name = headers[col_idx - 1]
            if h_name == highlight_col_name:
                cell.fill = green_fill
                cell.font = dark_green_font
            elif "V4" in h_name:
                cell.fill = blue_fill
                cell.font = dark_blue_font

    total_row = len(res_df) + 4
    ws.row_dimensions[total_row].height = 24
    double_top_thick_bottom = Border(
        top=Side(style="double", color="1F497D"),
        bottom=Side(style="medium", color="1F497D"),
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
    )

    for col_idx, h in enumerate(headers, 1):
        cell = ws.cell(row=total_row, column=col_idx)
        cell.font = Font(name="Segoe UI", size=10, bold=True)
        cell.border = double_top_thick_bottom

        if col_idx == 1:
            cell.value = total_label
            cell.alignment = Alignment(horizontal="center", vertical="center")
        elif "Cycles" in h or "Цыкл" in h or "Hours" in h or "Час" in h:
            vals = [res_df.iloc[r][h] for r in range(len(res_df)) if pd.notna(res_df.iloc[r][h])]
            cell.value = sum(vals)
            cell.number_format = "#,##0.0"
            cell.alignment = Alignment(horizontal="right", vertical="center")
        elif "CZK" in h or "kWh" in h:
            vals = [res_df.iloc[r][h] for r in range(len(res_df)) if pd.notna(res_df.iloc[r][h])]
            cell.value = sum(vals)
            cell.number_format = "#,##0.00"
            cell.alignment = Alignment(horizontal="right", vertical="center")

        if h == highlight_col_name:
            cell.fill = green_fill
            cell.font = Font(name="Segoe UI", size=10, bold=True, color="276A3C")
        elif "V4" in h:
            cell.fill = blue_fill
            cell.font = Font(name="Segoe UI", size=10, bold=True, color="1F497D")

    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val_str = str(cell.value or "")
            max_len = max(max_len, len(val_str))
        ws.column_dimensions[col_letter].width = max(max_len + 3, 12)

    try:
        wb.save(output_path)
        print(f"Successfully saved: {output_path}")
    except PermissionError:
        alt_path = output_path.with_name(f"{output_path.stem}_latest{output_path.suffix}")
        wb.save(alt_path)
        print(f"File locked, saved to alternate path: {alt_path}")


def run_benchmark(all_months: bool = False, skip_rp: bool = False):
    benchmarks_dir = Path("benchmarks")
    benchmarks_dir.mkdir(exist_ok=True)

    print("=" * 80)
    print("STARTING OPTIMIZER ARBITRAGE V4 (REAL-TIME LOGIC) BENCHMARK")
    print("=" * 80)

    # ---------------------------------------------------------
    # PART 1: HISTORICAL DATASET BENCHMARK (data/combined_market_data.csv)
    # ---------------------------------------------------------
    print("\n--- Part 1: Historical Fox-ESS Dataset Benchmark (Naive vs V3 vs V4) ---")
    df_market = pd.read_csv("data/combined_market_data.csv", sep=";")
    df_market["datetime"] = pd.to_datetime(df_market["datetime"])

    if all_months:
        months = sorted(df_market["datetime"].dt.strftime("%Y-%m").unique())
    else:
        months = ["2025-11", "2026-01", "2026-04", "2026-06"]
    seasonal_rows = []

    v1_csv = pd.read_csv("benchmarks/monthly_arbitrage_benchmark.csv")
    v1_map = dict(zip(v1_csv["Month"], v1_csv["Net_Arbitrage_CZK"]))

    for m in months:
        print(f"\nProcessing month {m}...")
        m_start = pd.to_datetime(f"{m}-01") - pd.Timedelta(days=7)
        m_end = pd.to_datetime(f"{m}-01") + pd.offsets.MonthEnd(1) + pd.Timedelta(days=1)
        sub = df_market[(df_market["datetime"] >= m_start) & (df_market["datetime"] < m_end)].copy().reset_index(drop=True)

        # 0. Naive Baseline (exact monthly slice)
        log_naive = run_naive_baseline_v3(sub, cfg=CONFIG_V3)
        log_naive["dt"] = pd.to_datetime(sub["datetime"].values)
        log_naive_m = log_naive[log_naive["dt"].dt.strftime("%Y-%m") == m].reset_index(drop=True)
        kpi_naive = compute_financial_kpis_v3(log_naive_m)

        # 1. Arbitrage V3
        log_v3 = run_arbitrage_backtest_v3(sub, CONFIG_ARBITRAGE_V3)
        log_v3["dt"] = pd.to_datetime(log_v3["datetime"])
        log_v3_m = log_v3[log_v3["dt"].dt.strftime("%Y-%m") == m].reset_index(drop=True)
        kpi_v3 = compute_arbitrage_v3_kpis(log_v3_m)

        # 2. Arbitrage V4 (Real-Time V3 logic on old hardware)
        log_v4 = run_arbitrage_backtest_v4(sub, CONFIG_ARBITRAGE_V4)
        log_v4["dt"] = pd.to_datetime(log_v4["datetime"])
        log_v4_m = log_v4[log_v4["dt"].dt.strftime("%Y-%m") == m].reset_index(drop=True)
        kpi_v4 = compute_arbitrage_v4_kpis(log_v4_m, CONFIG_ARBITRAGE_V4)

        p_naive = float(kpi_naive["net_profit_czk"])
        p_v1 = float(v1_map.get(m, 0.0))
        p_v3 = float(kpi_v3["net_profit_czk"])
        p_v4 = float(kpi_v4["net_profit_czk"])

        seasonal_rows.append({
            "Месяц": m,
            "Часов": kpi_v4["hours"],
            "Генерация СЭС (кВт⋅ч)": round(kpi_v4["total_pv_kwh"], 1),
            "Потребление (кВт⋅ч)": round(kpi_v4["total_load_kwh"], 1),
            "Итог Naive (CZK)": round(p_naive, 2),
            "Итог Arbitrage V1 (CZK)": round(p_v1, 2),
            "Итог Arbitrage V3 (CZK)": round(p_v3, 2),
            "Итог Arbitrage V4 (CZK)": round(p_v4, 2),
            "Выгода V4 vs Naive (CZK)": round(p_v4 - p_naive, 2),
            "Прирост V4 vs V3 (CZK)": round(p_v4 - p_v3, 2),
            "Закупка из сети (кВт⋅ч)": round(kpi_v4["total_buy_kwh"], 1),
            "Продажа в сеть (кВт⋅ч)": round(kpi_v4["total_sell_kwh"], 1),
            "Циклов АКБ": round(kpi_v4["battery_cycles"], 1),
        })

    df_seasonal = pd.DataFrame(seasonal_rows)
    df_seasonal.to_csv("benchmarks/monthly_arbitrage_v4_benchmark.csv", index=False, encoding="utf-8-sig")
    save_styled_excel(
        df_seasonal,
        Path("benchmarks/monthly_arbitrage_v4_benchmark.xlsx"),
        title_text="Биржевой арбитраж СЭС V4 (Real-Time V3 Logic на Fox-ESS 10.24 кВт⋅ч) vs Naive & V3",
        highlight_col_name="Прирост V4 vs V3 (CZK)",
    )

    if skip_rp:
        print("\n" + "=" * 80)
        print("BENCHMARK SUMMARY (Naive vs V3 vs V4):")
        print(df_seasonal[["Месяц", "Итог Naive (CZK)", "Итог Arbitrage V3 (CZK)", "Итог Arbitrage V4 (CZK)", "Выгода V4 vs Naive (CZK)", "Прирост V4 vs V3 (CZK)", "Циклов АКБ"]].to_string(index=False))
        print(
            f"TOTAL: Naive = {df_seasonal['Итог Naive (CZK)'].sum():.2f} CZK | "
            f"V3 = {df_seasonal['Итог Arbitrage V3 (CZK)'].sum():.2f} CZK | "
            f"V4 = {df_seasonal['Итог Arbitrage V4 (CZK)'].sum():.2f} CZK | "
            f"V4 vs Naive = {df_seasonal['Выгода V4 vs Naive (CZK)'].sum():+.2f} CZK | "
            f"V4 vs V3 = {df_seasonal['Прирост V4 vs V3 (CZK)'].sum():+.2f} CZK"
        )
        return

    # ---------------------------------------------------------
    # PART 2: REAL RASPBERRY PI TELEMETRY BENCHMARK (rp_db/telemetry.db)
    # ---------------------------------------------------------
    print("\n--- Part 2: Real Hardware Telemetry Benchmark (rp_db/telemetry.db) ---")
    conn = sqlite3.connect("rp_db/telemetry.db")
    df_rp = pd.read_sql("SELECT * FROM telemetry_ticks ORDER BY id ASC", conn)
    conn.close()

    df_rp["ts"] = pd.to_datetime(df_rp["timestamp"])
    df_rp["dt_h"] = df_rp["dt_seconds"] / 3600.0

    df_rp["buy_kwh_step"] = (-df_rp["p_grid_w"]).clip(lower=0) * df_rp["dt_h"] / 1000.0
    df_rp["sell_kwh_step"] = df_rp["p_grid_w"].clip(lower=0) * df_rp["dt_h"] / 1000.0
    df_rp["pv_kwh_step"] = df_rp["p_pv_w"] * df_rp["dt_h"] / 1000.0
    df_rp["load_kwh_step"] = df_rp["p_home_w"] * df_rp["dt_h"] / 1000.0
    df_rp["throughput_kwh"] = df_rp["p_bat_w"].abs() * df_rp["dt_h"] / 1000.0
    df_rp["degradation_czk"] = df_rp["throughput_kwh"] * 0.20

    p_buy_eff = (df_rp["price_czk"] + 1.80) * 1.21
    p_sell_eff = df_rp["price_czk"] - 0.45
    df_rp["rp_cost_tariff_czk"] = df_rp["buy_kwh_step"] * p_buy_eff
    df_rp["rp_rev_tariff_czk"] = df_rp["sell_kwh_step"] * p_sell_eff
    df_rp["rp_net_tariff_czk"] = df_rp["rp_rev_tariff_czk"] - df_rp["rp_cost_tariff_czk"] - df_rp["degradation_czk"]

    df_rp["hour_dt"] = df_rp["ts"].dt.floor("h")
    hourly_rp = df_rp.groupby("hour_dt").agg({
        "pv_kwh_step": "sum",
        "load_kwh_step": "sum",
        "buy_kwh_step": "sum",
        "sell_kwh_step": "sum",
        "price_czk": "mean",
        "profit_step_czk": "sum",
        "rp_cost_tariff_czk": "sum",
        "rp_rev_tariff_czk": "sum",
        "rp_net_tariff_czk": "sum",
        "degradation_czk": "sum",
        "throughput_kwh": "sum",
        "real_soc": "last",
        "sim_soc": "last",
        "dt_seconds": "sum"
    }).reset_index()

    hourly_rp.rename(columns={
        "hour_dt": "datetime",
        "pv_kwh_step": "pv_kwh",
        "load_kwh_step": "consumption_kwh",
        "price_czk": "price_czk_per_kwh",
    }, inplace=True)

    opt_rp_df = hourly_rp[["datetime", "pv_kwh", "consumption_kwh", "price_czk_per_kwh"]].copy()
    opt_rp_df["production_kwh"] = opt_rp_df["pv_kwh"]
    opt_rp_df["has_telemetry"] = True

    # 1. Naive
    log_rp_naive = run_naive_baseline_v3(opt_rp_df, cfg=CONFIG_V3)
    kpi_rp_naive = compute_financial_kpis_v3(log_rp_naive)

    # 2. Arbitrage V1
    log_rp_v1 = run_arbitrage_backtest(opt_rp_df, cfg=CONFIG_ARBITRAGE)
    kpi_rp_v1 = compute_arbitrage_kpis(log_rp_v1)

    # 3. Arbitrage V3
    log_rp_v3 = run_arbitrage_backtest_v3(opt_rp_df, cfg=CONFIG_ARBITRAGE_V3)
    kpi_rp_v3 = compute_arbitrage_v3_kpis(log_rp_v3)

    # 4. Arbitrage V4
    log_rp_v4 = run_arbitrage_backtest_v4(opt_rp_df, cfg=CONFIG_ARBITRAGE_V4)
    kpi_rp_v4 = compute_arbitrage_v4_kpis(log_rp_v4, CONFIG_ARBITRAGE_V4)

    actual_net_czk = float(hourly_rp["rp_net_tariff_czk"].sum())
    actual_buy_kwh = float(hourly_rp["buy_kwh_step"].sum())
    actual_sell_kwh = float(hourly_rp["sell_kwh_step"].sum())
    actual_cycles = float(hourly_rp["throughput_kwh"].sum() / (2.0 * 10.24))

    rp_rows = [
        {
            "Стратегия": "RP Фактический Инвертор (On-site)",
            "Период": "08.11 - 17.11 (202 ч)",
            "Закупка (кВт⋅ч)": round(actual_buy_kwh, 1),
            "Продажа (кВт⋅ч)": round(actual_sell_kwh, 1),
            "Цыклов АКБ": round(actual_cycles, 1),
            "Итог (CZK)": round(actual_net_czk, 2),
            "Прирост к RP Факту (CZK)": 0.0,
        },
        {
            "Стратегия": "Naive Baseline (Самопотребление)",
            "Период": "08.11 - 17.11 (202 ч)",
            "Закупка (кВт⋅ч)": round(kpi_rp_naive["total_buy_kwh"], 1),
            "Продажа (кВт⋅ч)": round(kpi_rp_naive["total_sell_kwh"], 1),
            "Цыклов АКБ": round((kpi_rp_naive["total_ch_kwh"] + kpi_rp_naive["total_dis_kwh"]) / (2.0 * 10.24), 1),
            "Итог (CZK)": round(kpi_rp_naive["net_profit_czk"], 2),
            "Прирост к RP Факту (CZK)": round(kpi_rp_naive["net_profit_czk"] - actual_net_czk, 2),
        },
        {
            "Стратегия": "Arbitrage V1 (Эвристические правила)",
            "Период": "08.11 - 17.11 (202 ч)",
            "Закупка (кВт⋅ч)": round(kpi_rp_v1["total_buy_kwh"], 1),
            "Продажа (кВт⋅ч)": round(kpi_rp_v1["total_sell_kwh"], 1),
            "Цыклов АКБ": round(kpi_rp_v1.get("total_cycles", 0.0), 1),
            "Итог (CZK)": round(kpi_rp_v1["net_profit_czk"], 2),
            "Прирост к RP Факту (CZK)": round(kpi_rp_v1["net_profit_czk"] - actual_net_czk, 2),
        },
        {
            "Стратегия": "Arbitrage V3 (Rolling MPC + Dynamic Headroom)",
            "Период": "08.11 - 17.11 (202 ч)",
            "Закупка (кВт⋅ч)": round(kpi_rp_v3["total_buy_kwh"], 1),
            "Продажа (кВт⋅ч)": round(kpi_rp_v3["total_sell_kwh"], 1),
            "Цыклов АКБ": round(kpi_rp_v3.get("total_cycles", 0.0), 1),
            "Итог (CZK)": round(kpi_rp_v3["net_profit_czk"], 2),
            "Прирост к RP Факту (CZK)": round(kpi_rp_v3["net_profit_czk"] - actual_net_czk, 2),
        },
        {
            "Стратегия": "Arbitrage V4 (ML Forecasters + Asymmetric MPC)",
            "Период": "08.11 - 17.11 (202 ч)",
            "Закупка (кВт⋅ч)": round(kpi_rp_v4["total_buy_kwh"], 1),
            "Продажа (кВт⋅ч)": round(kpi_rp_v4["total_sell_kwh"], 1),
            "Цыклов АКБ": round(kpi_rp_v4["battery_cycles"], 1),
            "Итог (CZK)": round(kpi_rp_v4["net_profit_czk"], 2),
            "Прирост к RP Факту (CZK)": round(kpi_rp_v4["net_profit_czk"] - actual_net_czk, 2),
        },
    ]

    df_rp_out = pd.DataFrame(rp_rows)
    df_rp_out.to_csv("benchmarks/rp_telemetry_v4_benchmark.csv", index=False, encoding="utf-8-sig")
    save_styled_excel(
        df_rp_out,
        Path("benchmarks/rp_telemetry_v4_benchmark.xlsx"),
        title_text="Бенчмарк реальной телеметрии Raspberry Pi: Фактический инвертор vs V1, V3, V4",
        highlight_col_name="Прирост к RP Факту (CZK)",
        total_label="Сводка",
    )

    print("\n" + "=" * 80)
    print("BENCHMARK COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("\nPart 1: Four Seasons Benchmark Summary:")
    print(df_seasonal[["Месяц", "Итог Naive (CZK)", "Итог Arbitrage V1 (CZK)", "Итог Arbitrage V3 (CZK)", "Итог Arbitrage V4 (CZK)", "Выгода V4 vs Naive (CZK)"]].to_string(index=False))
    print(f"Total 4 Seasons: V1 = {df_seasonal['Итог Arbitrage V1 (CZK)'].sum():.2f} CZK | V3 = {df_seasonal['Итог Arbitrage V3 (CZK)'].sum():.2f} CZK | V4 = {df_seasonal['Итог Arbitrage V4 (CZK)'].sum():.2f} CZK")

    print("\nPart 2: Real Raspberry Pi Telemetry Summary:")
    print(df_rp_out[["Стратегия", "Закупка (кВт⋅ч)", "Продажа (кВт⋅ч)", "Итог (CZK)", "Прирост к RP Факту (CZK)"]].to_string(index=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run V4 (Real-Time V3 Logic) Benchmark vs Naive & V3")
    parser.add_argument("--all-months", action="store_true", help="Run across all 17 months instead of 4 representative seasons")
    parser.add_argument("--skip-rp", action="store_true", help="Skip Part 2 (rp_db/telemetry.db)")
    args = parser.parse_args()
    run_benchmark(all_months=args.all_months, skip_rp=args.skip_rp)
