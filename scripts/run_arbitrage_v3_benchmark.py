"""Benchmark runner for Arbitrage V3 vs Naive and V1/V2 Baselines.

Compares:
- Naive (pure self-consumption)
- Arbitrage V1 (original hardcoded rules)
- Arbitrage V3 (ML load/PV forecasters + Dynamic Solar Headroom + Daytime Arbitrage)

Outputs:
- benchmarks/monthly_arbitrage_v3_benchmark.csv
- benchmarks/monthly_arbitrage_v3_benchmark.xlsx
- benchmarks/monthly_arbitrage_v3_benchmark_cz.csv
- benchmarks/monthly_arbitrage_v3_benchmark_cz.xlsx
- trading_log_arbitrage_v3.csv
"""

import argparse
import os
import sys
from pathlib import Path
import time
from typing import Optional, List, Dict, Any
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path.cwd()))

from src.optimizer_arbitrage_v3 import (
    CONFIG_ARBITRAGE_V3,
    run_arbitrage_backtest_v3,
    compute_arbitrage_v3_kpis,
)
from src.optimizer_v3 import (
    CONFIG_V3,
    run_naive_baseline_v3,
    compute_financial_kpis_v3,
)


def save_styled_v3_excel(res_df: pd.DataFrame, output_file: Path, lang: str = "ru"):
    """Save beautifully styled corporate Excel workbook."""
    wb = openpyxl.Workbook()
    ws = wb.active

    if lang == "cz":
        ws.title = "Arbitráž V3 Souhrn"
        title_text = "FVE Arbitráž V3 (ML Předpověď & Dynamická Rezervace) vs Naive & V1"
        rename_dict = {
            "Month": "Měsíc",
            "Hours": "Hodin",
            "PV_kWh": "Výroba FVE (kWh)",
            "Load_kWh": "Spotřeba domu (kWh)",
            "Net_Naive_CZK": "Zisk Naive (CZK)",
            "Net_V1_CZK": "Zisk Arbitrage V1 (CZK)",
            "Net_V3_CZK": "Zisk Arbitrage V3 (CZK)",
            "V3_vs_Naive_CZK": "Přínos V3 vs Naive (CZK)",
            "V3_vs_V1_CZK": "Přínos V3 vs V1 (CZK)",
            "Grid_Import_kWh": "Nákup ze sítě (kWh)",
            "Export_Sold_kWh": "Prodej do sítě (kWh)",
            "Battery_Cycles": "Cykly baterie",
        }
        highlight_header = "Přínos V3 vs Naive (CZK)"
        v1_diff_header = "Přínos V3 vs V1 (CZK)"
        total_text = "CELKEM"
    else:
        ws.title = "Arbitrage V3 Сводка"
        title_text = "Биржевой арбитраж СЭС V3 (ML Прогнозирование & Динамический Headroom) vs Naive & V1"
        rename_dict = {
            "Month": "Месяц",
            "Hours": "Часов",
            "PV_kWh": "Генерация СЭС (кВт⋅ч)",
            "Load_kWh": "Потребление (кВт⋅ч)",
            "Net_Naive_CZK": "Итог Naive (CZK)",
            "Net_V1_CZK": "Итог Arbitrage V1 (CZK)",
            "Net_V3_CZK": "Итог Arbitrage V3 (CZK)",
            "V3_vs_Naive_CZK": "Выгода V3 vs Naive (CZK)",
            "V3_vs_V1_CZK": "Прирост V3 vs V1 (CZK)",
            "Grid_Import_kWh": "Закупка из сети (кВт⋅ч)",
            "Export_Sold_kWh": "Продажа в сеть (кВт⋅ч)",
            "Battery_Cycles": "Циклов АКБ",
        }
        highlight_header = "Выгода V3 vs Naive (CZK)"
        v1_diff_header = "Прирост V3 vs V1 (CZK)"
        total_text = "ИТОГО"

    ws.merge_cells("A1:L1")
    ws["A1"] = title_text
    ws["A1"].font = Font(name="Segoe UI", size=14, bold=True, color="1F497D")
    ws["A1"].alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 32

    df_export = res_df.rename(columns=rename_dict)
    headers = list(df_export.columns)

    header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
    header_font = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
    ws.row_dimensions[3].height = 28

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

    row_start = 4
    for r_idx, row in df_export.iterrows():
        curr_row = row_start + r_idx
        ws.row_dimensions[curr_row].height = 20
        for c_idx, val in enumerate(row, 1):
            cell = ws.cell(row=curr_row, column=c_idx, value=val)
            cell.font = data_font
            cell.border = thin_border
            if c_idx in [1, 2]:
                cell.alignment = Alignment(horizontal="center", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="right", vertical="center")

            if headers[c_idx - 1] == highlight_header:
                cell.fill = green_fill
                cell.font = dark_green_font
            elif headers[c_idx - 1] == v1_diff_header:
                cell.fill = blue_fill
                cell.font = dark_blue_font

    # Total Row
    tot_row = row_start + len(df_export)
    ws.row_dimensions[tot_row].height = 24
    tot_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    tot_font = Font(name="Segoe UI", size=10, bold=True)
    double_border = Border(
        top=Side(style="double", color="1F497D"),
        bottom=Side(style="double", color="1F497D"),
    )
    ws.cell(row=tot_row, column=1, value=total_text).alignment = Alignment(horizontal="center", vertical="center")
    ws.cell(row=tot_row, column=1).font = tot_font
    ws.cell(row=tot_row, column=1).fill = tot_fill

    for c in range(1, len(headers) + 1):
        col_let = get_column_letter(c)
        cell = ws.cell(row=tot_row, column=c)
        cell.font = tot_font
        cell.fill = tot_fill
        cell.border = double_border
        if c in range(2, len(headers) + 1):
            cell.value = f"=SUM({col_let}4:{col_let}{tot_row-1})"
            cell.alignment = Alignment(horizontal="right", vertical="center")

    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(cell.value or "")) for cell in col)
        ws.column_dimensions[col_letter].width = max(max_len + 4, 14)

    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["H"].width = 24
    ws.column_dimensions["I"].width = 24

    wb.save(output_file)
    print(f"Saved Excel ({lang.upper()}) to {output_file}")


def run_v3_benchmark(
    data_path: str = "data/combined_market_data.csv",
    v1_benchmark_path: str = "benchmarks/monthly_arbitrage_benchmark.csv",
    months_filter: Optional[list] = None,
    max_steps: Optional[int] = None,
    output_log_path: str = "trading_log_arbitrage_v3.csv",
) -> pd.DataFrame:
    df = pd.read_csv(data_path, sep=";")
    df["_dt"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("_dt").reset_index(drop=True)

    if max_steps is not None:
        df = df.iloc[:max_steps].copy()

    # Load V1 baseline benchmark if exists
    v1_monthly = {}
    if Path(v1_benchmark_path).exists():
        df_v1 = pd.read_csv(v1_benchmark_path)
        for _, row in df_v1.iterrows():
            m_str = str(row["Month"])
            v1_monthly[m_str] = float(row.get("Net_Arbitrage_CZK", 0.0))

    # Determine months to evaluate
    all_months = sorted(df["_dt"].dt.strftime("%Y-%m").unique())
    if months_filter:
        eval_months = [m for m in all_months if m in months_filter]
    else:
        eval_months = all_months

    print(f"Executing V3 Benchmark across {len(eval_months)} monthly periods: {eval_months}")

    out_log_p = Path(output_log_path)

    if months_filter:
        log_v3_list = []
        log_naive_list = []
        for m_str in eval_months:
            m_dt_start = pd.to_datetime(f"{m_str}-01 00:00:00")
            m_dt_end = pd.to_datetime(f"{m_str}-01") + pd.offsets.MonthEnd(1) + pd.Timedelta(days=1)
            hist_start = m_dt_start - pd.Timedelta(days=7)
            sub_df = df[(df["_dt"] >= hist_start) & (df["_dt"] < m_dt_end)].copy().reset_index(drop=True)

            print(f"\n--- Running Month {m_str} ({len(sub_df)} hours with buffer) ---")
            sub_log_v3 = run_arbitrage_backtest_v3(sub_df, CONFIG_ARBITRAGE_V3)
            sub_log_v3["_dt"] = pd.to_datetime(sub_log_v3["datetime"])
            sub_log_v3 = sub_log_v3[sub_log_v3["_dt"].dt.strftime("%Y-%m") == m_str]
            log_v3_list.append(sub_log_v3)

            sub_naive = run_naive_baseline_v3(sub_df, cfg=CONFIG_V3)
            sub_naive["_dt"] = sub_df["_dt"].values
            sub_naive = sub_naive[pd.to_datetime(sub_naive["_dt"]).dt.strftime("%Y-%m") == m_str]
            log_naive_list.append(sub_naive)

        log_v3 = pd.concat(log_v3_list, ignore_index=True)
        log_naive = pd.concat(log_naive_list, ignore_index=True)
        log_v3.to_csv(out_log_p, sep=";", index=False)
    else:
        if out_log_p.exists() and max_steps is None:
            print(f"Reading existing V3 trading log from {out_log_p}...")
            log_v3 = pd.read_csv(out_log_p, sep=";")
            log_v3["_dt"] = pd.to_datetime(log_v3["datetime"])
        else:
            print("Running closed-loop Optimizer Arbitrage V3 backtest...")
            log_v3 = run_arbitrage_backtest_v3(df, CONFIG_ARBITRAGE_V3, output_path=out_log_p)
            log_v3["_dt"] = pd.to_datetime(log_v3["datetime"])

        print("Running fast Naive baseline for comparison...")
        log_naive = run_naive_baseline_v3(df, cfg=CONFIG_V3)
        log_naive["_dt"] = df["_dt"].values

    results = []
    for m_str in eval_months:
        sub_v3 = log_v3[log_v3["_dt"].dt.strftime("%Y-%m") == m_str].reset_index(drop=True)
        sub_naive = log_naive[log_naive["_dt"].dt.strftime("%Y-%m") == m_str].reset_index(drop=True)
        if len(sub_v3) < 24:
            continue

        kpi_v3 = compute_arbitrage_v3_kpis(sub_v3)
        kpi_naive = compute_financial_kpis_v3(sub_naive)
        v1_net = v1_monthly.get(m_str, 0.0)

        results.append({
            "Month": m_str,
            "Hours": len(sub_v3),
            "PV_kWh": round(kpi_v3["total_pv_kwh"], 1),
            "Load_kWh": round(kpi_v3["total_load_kwh"], 1),
            "Net_Naive_CZK": round(kpi_naive["net_profit_czk"], 2),
            "Net_V1_CZK": round(v1_net, 2),
            "Net_V3_CZK": round(kpi_v3["net_profit_czk"], 2),
            "V3_vs_Naive_CZK": round(kpi_v3["net_profit_czk"] - kpi_naive["net_profit_czk"], 2),
            "V3_vs_V1_CZK": round(kpi_v3["net_profit_czk"] - v1_net, 2),
            "Grid_Import_kWh": round(kpi_v3["total_buy_kwh"], 1),
            "Export_Sold_kWh": round(kpi_v3["total_sell_kwh"], 1),
            "Battery_Cycles": round(kpi_v3["total_cycles"], 1),
        })

    res_df = pd.DataFrame(results)

    # Save summary files
    benchmarks_dir = Path("benchmarks")
    benchmarks_dir.mkdir(parents=True, exist_ok=True)

    csv_file = benchmarks_dir / "monthly_arbitrage_v3_benchmark.csv"
    res_df.to_csv(csv_file, index=False)
    print(f"\nSaved V3 Benchmark summary CSV to {csv_file}")

    try:
        excel_file = benchmarks_dir / "monthly_arbitrage_v3_benchmark.xlsx"
        excel_cz_file = benchmarks_dir / "monthly_arbitrage_v3_benchmark_cz.xlsx"
        try:
            save_styled_v3_excel(res_df, excel_file, lang="ru")
        except PermissionError:
            excel_file_alt = benchmarks_dir / "monthly_arbitrage_v3_benchmark_latest.xlsx"
            save_styled_v3_excel(res_df, excel_file_alt, lang="ru")
            print(f"Original Excel locked, saved to {excel_file_alt}")

        try:
            save_styled_v3_excel(res_df, excel_cz_file, lang="cz")
        except PermissionError:
            excel_cz_file_alt = benchmarks_dir / "monthly_arbitrage_v3_benchmark_cz_latest.xlsx"
            save_styled_v3_excel(res_df, excel_cz_file_alt, lang="cz")
            print(f"Original Czech Excel locked, saved to {excel_cz_file_alt}")

        csv_cz_file = benchmarks_dir / "monthly_arbitrage_v3_benchmark_cz.csv"
        rename_cz = {
            "Month": "Měsíc",
            "Hours": "Hodin",
            "PV_kWh": "Výroba FVE (kWh)",
            "Load_kWh": "Spotřeba domu (kWh)",
            "Net_Naive_CZK": "Zisk Naive (CZK)",
            "Net_V1_CZK": "Zisk Arbitrage V1 (CZK)",
            "Net_V3_CZK": "Zisk Arbitrage V3 (CZK)",
            "V3_vs_Naive_CZK": "Přínos V3 vs Naive (CZK)",
            "V3_vs_V1_CZK": "Přínos V3 vs V1 (CZK)",
            "Grid_Import_kWh": "Nákup ze sítě (kWh)",
            "Export_Sold_kWh": "Prodej do sítě (kWh)",
            "Battery_Cycles": "Cykly baterie",
        }
        res_df.rename(columns=rename_cz).to_csv(csv_cz_file, index=False)
        print(f"Saved Czech CSV to {csv_cz_file}")
    except Exception as e:
        print(f"Excel export error: {e}")

    return res_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run V3 Arbitrage Benchmark")
    parser.add_argument("--months", type=str, default=None, help="Comma-separated months, e.g. 2025-11,2026-04")
    parser.add_argument("--steps", type=int, default=None, help="Max simulation steps")
    args = parser.parse_args()

    m_list = [m.strip() for m in args.months.split(",")] if args.months else None
    run_v3_benchmark(months_filter=m_list, max_steps=args.steps)
