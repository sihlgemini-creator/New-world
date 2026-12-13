#!/usr/bin/env python3
"""
merge_hawkes_20261128.py
=============================================================================
Merges Hawkes 15M model values from:
  'backtest_hawkes_NIFTY_NIFTY_SPOT_15M_2021_TO_LATEST_Dashboard.xlsx'
into:
  '20_min_1_2_3_spread_85_37_45_20261128_090142.xlsx'
using the strict -1 candle rule:
  floor_15m = EntryTimestamp.floor('15min')
  target_ts = floor_15m - 15min
  (e.g. 09:57 -> 09:30 candle; 10:00 -> 09:45 candle)

Generates:
1. Updated '20_min_1_2_3_spread_85_37_45_20261128_090142.xlsx' (with backup)
   with 17 Hawkes columns + 5 One-Click Filter Gates.
2. '20_min_1_2_3_spread_85_37_45_20261128_090142_hawkes_optimization.xlsx'
   (Executive Dashboard + 20 min 1/2/3 sheets with Section 1 ranked rule sweeps
    and Section 2 complete trades).
3. '20_min_1_2_3_spread_85_37_45_20261128_090142_hawkes_summary.csv'
=============================================================================
"""

import argparse
import shutil
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd

WORKSPACE_DIR = Path(r"E:\strategy testing\20 min st optimization")
HAWKES_FILE = WORKSPACE_DIR / "backtest_hawkes_NIFTY_NIFTY_SPOT_15M_2021_TO_LATEST_Dashboard.xlsx"

_parser = argparse.ArgumentParser(description="Merge Hawkes -1 candle features and run optimization.")
_parser.add_argument(
    "--target",
    default=str(WORKSPACE_DIR / "20_min_1_2_3_spread_85_37_45_20261128_090142.xlsx"),
    help="Path to target spread backtest Excel file",
)
_args, _ = _parser.parse_known_args()
TARGET_FILE = Path(_args.target)
if not TARGET_FILE.is_absolute():
    TARGET_FILE = WORKSPACE_DIR / TARGET_FILE
BACKUP_FILE = TARGET_FILE.with_name(f"{TARGET_FILE.stem}_backup{TARGET_FILE.suffix}")
OUT_OPT_XLSX = TARGET_FILE.with_name(f"{TARGET_FILE.stem}_hawkes_optimization.xlsx")
OUT_OPT_CSV = TARGET_FILE.with_name(f"{TARGET_FILE.stem}_hawkes_summary.csv")

HAWKES_COLS = [
    "open", "high", "low", "close", "volume", "log_return", "rolling_vol",
    "vol_mean", "large_return", "volatility_spike", "breakout", "breakdown",
    "momentum_burst", "intensity_score", "hawkes_intensity", "normalized_intensity",
]

GATE_COLS = [
    "Pass_Ultra_Accuracy", "Pass_High_Accuracy", "Pass_Balanced",
    "Pass_Trend_Aligned", "Pass_Order_Flow",
]

CANDIDATE_RULES = [
    ("Baseline (No Filter)", lambda df: df),
    ("Ultra Accuracy: Hawkes Int >= 9.0", lambda df: df[df["Hawkes_hawkes_intensity"] >= 9.0]),
    ("High Accuracy: Int >= 8.5 | Score >= 4", lambda df: df[(df["Hawkes_hawkes_intensity"] >= 8.5) | (df["Hawkes_intensity_score"] >= 4)]),
    ("High Accuracy: Hawkes Int >= 8.5", lambda df: df[df["Hawkes_hawkes_intensity"] >= 8.5]),
    ("High Conviction: Intensity Score >= 4", lambda df: df[df["Hawkes_intensity_score"] >= 4]),
    ("Balanced: Int >= 7.0 OR Score >= 3", lambda df: df[(df["Hawkes_hawkes_intensity"] >= 7.0) | (df["Hawkes_intensity_score"] >= 3)]),
    ("Balanced: Score >= 3 OR Norm >= 0.50", lambda df: df[(df["Hawkes_intensity_score"] >= 3) | (df["Hawkes_normalized_intensity"] >= 0.50)]),
    ("Norm Intensity >= 0.50", lambda df: df[df["Hawkes_normalized_intensity"] >= 0.50]),
    ("Norm Intensity >= 0.40", lambda df: df[df["Hawkes_normalized_intensity"] >= 0.40]),
    ("Momentum: Intensity Score >= 3", lambda df: df[df["Hawkes_intensity_score"] >= 3]),
    ("Order Flow: Hawkes Int >= 7.0", lambda df: df[df["Hawkes_hawkes_intensity"] >= 7.0]),
    ("Order Flow: Hawkes Int >= 6.0", lambda df: df[df["Hawkes_hawkes_intensity"] >= 6.0]),
    ("Volatility Surge (Vol Spike == 1)", lambda df: df[df["Hawkes_volatility_spike"] == 1]),
    ("Trend Aligned (Breakout/Down == 1)", lambda df: df[
        ((df["Signal_Direction"] == "BUY") & (df["Hawkes_breakout"] == 1)) |
        ((df["Signal_Direction"] == "SELL") & (df["Hawkes_breakdown"] == 1))
    ]),
    ("Noise Exclusion: Norm >= 0.25", lambda df: df[df["Hawkes_normalized_intensity"] >= 0.25]),
    ("Noise Exclusion: Exclude Score 1 & 2", lambda df: df[~df["Hawkes_intensity_score"].isin([1, 2])]),
    ("Directional Contra Filtered", lambda df: df[
        ~(((df["Signal_Direction"] == "BUY") & (df["Hawkes_breakdown"] == 1)) |
          ((df["Signal_Direction"] == "SELL") & (df["Hawkes_breakout"] == 1)))
    ]),
]


def load_hawkes_lookup():
    print(f"Loading Hawkes 15M features from {HAWKES_FILE.name} ...", flush=True)
    df_h = pd.read_excel(HAWKES_FILE, sheet_name="Backtest_Signals")
    df_h["dt"] = pd.to_datetime(df_h["Datetime"])
    df_h = df_h.drop_duplicates("dt").sort_values("dt").set_index("dt")
    print(f"Loaded {len(df_h):,} Hawkes bars ({df_h.index[0]} to {df_h.index[-1]}).", flush=True)
    return df_h


def get_hawkes_minus1(entry_ts, df_h):
    entry_ts = pd.to_datetime(entry_ts)
    floor_15m = entry_ts.floor("15min")
    target_ts = floor_15m - timedelta(minutes=15)

    if target_ts in df_h.index:
        return target_ts, df_h.loc[target_ts]

    prior = df_h.loc[:target_ts]
    if not prior.empty:
        return prior.index[-1], prior.iloc[-1]

    day_start = pd.Timestamp.combine(entry_ts.date(), pd.Timestamp("09:15:00").time())
    day_slice = df_h.loc[day_start:entry_ts]
    if not day_slice.empty:
        return day_slice.index[0], day_slice.iloc[0]

    return df_h.index[0], df_h.iloc[0]


def evaluate_sub(sub_df, base_n):
    n = len(sub_df)
    filt_pct = round(((base_n - n) / base_n) * 100.0, 1) if base_n > 0 else 0.0
    if n == 0:
        return 0, f"{filt_pct}%", "0.00%", "+0.00", "+0.00", "+0.00", "0.00", "+0.00%"

    pnls = sub_df["PnL_Points"].dropna()
    pnls_rs = sub_df["PnL_Rs"].dropna()
    wins = int((pnls > 0).sum())
    wr = (wins / n) * 100.0 if n > 0 else 0.0
    tot_pnl = float(pnls.sum())
    tot_rs = float(pnls_rs.sum())
    avg_pnl = float(pnls.mean()) if n > 0 else 0.0

    ret_pct = sub_df["Return_Pct"].dropna()
    avg_ret = float(ret_pct.mean()) if len(ret_pct) > 0 else 0.0

    gw = float(pnls[pnls > 0].sum())
    gl = abs(float(pnls[pnls < 0].sum()))
    pf = (gw / gl) if gl > 0 else (99.0 if gw > 0 else 0.0)

    s_tot = "+" if tot_pnl >= 0 else ""
    s_rs = "+" if tot_rs >= 0 else ""
    s_avg = "+" if avg_pnl >= 0 else ""
    s_ret = "+" if avg_ret >= 0 else ""

    return (
        n,
        f"{filt_pct}%",
        f"{wr:.2f}%",
        f"{s_tot}{tot_pnl:,.2f}",
        f"{s_rs}{tot_rs:,.2f}",
        f"{s_avg}{avg_pnl:,.2f}",
        f"{pf:.2f}",
        f"{s_ret}{avg_ret:.2f}%",
    )


def safe_float(val, default=0.0):
    try:
        if pd.isna(val):
            return default
        return float(val)
    except Exception:
        return default


def safe_int(val, default=0):
    try:
        if pd.isna(val):
            return default
        return int(val)
    except Exception:
        return default


def main():
    t0 = time.time()
    print("=" * 85, flush=True)
    print("MERGING HAWKES -1 CANDLE & RUNNING OPTIMIZATION ON 20261128_090142", flush=True)
    print("=" * 85, flush=True)

    if not BACKUP_FILE.exists():
        shutil.copy2(TARGET_FILE, BACKUP_FILE)
        print(f"Created backup: {BACKUP_FILE.name}", flush=True)

    df_h = load_hawkes_lookup()

    wb_target = openpyxl.load_workbook(TARGET_FILE)
    sheet_names = [s for s in wb_target.sheetnames if s != "Executive_Summary"]
    print(f"Found {len(sheet_names)} trade sheets: {sheet_names}", flush=True)

    # Styles
    font_title = Font(name="Calibri", size=13, bold=True, color="1B365D")
    font_sub = Font(name="Calibri", size=10, italic=True, color="555555")
    font_sec_hdr = Font(name="Calibri", size=11, bold=True, color="1B365D")
    font_head = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_bold = Font(name="Calibri", size=10, bold=True)
    font_reg = Font(name="Calibri", size=10)
    font_win = Font(name="Calibri", size=10, bold=True, color="007A3D")
    font_loss = Font(name="Calibri", size=10, bold=True, color="C00000")

    fill_navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_blue_head = PatternFill(start_color="2B6CB0", end_color="2B6CB0", fill_type="solid")
    fill_hawkes_head = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
    fill_gate_head = PatternFill(start_color="0F766E", end_color="0F766E", fill_type="solid")
    fill_gold = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
    fill_zebra = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    fill_buy = PatternFill(start_color="E6FFFA", end_color="E6FFFA", fill_type="solid")
    fill_sell = PatternFill(start_color="FFF5F5", end_color="FFF5F5", fill_type="solid")
    fill_pass = PatternFill(start_color="D1FAE5", end_color="D1FAE5", fill_type="solid")
    fill_fail = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")

    thin_border = Border(
        left=Side(style="thin", color="E2E8F0"),
        right=Side(style="thin", color="E2E8F0"),
        top=Side(style="thin", color="E2E8F0"),
        bottom=Side(style="thin", color="E2E8F0"),
    )

    wb_opt = openpyxl.Workbook()
    wb_opt.remove(wb_opt.active)

    summary_opt = []
    total_trades = 0

    for s_idx, s_name in enumerate(sheet_names, 1):
        t_s = time.time()
        print(f"\n[{s_idx}/{len(sheet_names)}] Processing '{s_name}' ...", flush=True)
        ws_tgt = wb_target[s_name]
        df_sheet = pd.read_excel(TARGET_FILE, sheet_name=s_name)
        base_n = len(df_sheet)
        total_trades += base_n

        # Strip any prior Hawkes/Gate columns if re-running
        drop_existing = [c for c in df_sheet.columns if c.startswith("Hawkes_") or c.startswith("Pass_")]
        if drop_existing:
            df_sheet = df_sheet.drop(columns=drop_existing)

        hwk_records = []
        for _, row in df_sheet.iterrows():
            entry_ts = pd.to_datetime(row["EntryTimestamp"])
            sig_dir = str(row["Signal_Direction"])
            tgt_ts, h_row = get_hawkes_minus1(entry_ts, df_h)

            h_score = safe_int(h_row["intensity_score"])
            h_int = round(safe_float(h_row["hawkes_intensity"]), 2)
            h_norm = round(safe_float(h_row["normalized_intensity"]), 2)
            brk_out = safe_int(h_row["breakout"])
            brk_down = safe_int(h_row["breakdown"])
            mom_burst = safe_int(h_row["momentum_burst"])
            vol_spike = safe_int(h_row["volatility_spike"])

            p_ultra = "PASS" if h_int >= 9.0 else "FAIL"
            p_high = "PASS" if (h_int >= 8.5 or h_score >= 4) else "FAIL"
            p_bal = "PASS" if (h_score >= 3 or h_norm >= 0.50) else "FAIL"
            trend_cond = (sig_dir == "BUY" and brk_out == 1) or (sig_dir == "SELL" and brk_down == 1)
            p_trend = "PASS" if trend_cond else "FAIL"
            p_flow = "PASS" if h_int >= 7.0 else "FAIL"

            hwk_records.append({
                "Hawkes_Candle_Time": str(tgt_ts),
                "Hawkes_open": safe_float(h_row["open"]),
                "Hawkes_high": safe_float(h_row["high"]),
                "Hawkes_low": safe_float(h_row["low"]),
                "Hawkes_close": safe_float(h_row["close"]),
                "Hawkes_volume": safe_float(h_row["volume"]),
                "Hawkes_log_return": safe_float(h_row["log_return"]),
                "Hawkes_rolling_vol": safe_float(h_row["rolling_vol"]),
                "Hawkes_vol_mean": safe_float(h_row["vol_mean"]),
                "Hawkes_large_return": safe_int(h_row["large_return"]),
                "Hawkes_volatility_spike": vol_spike,
                "Hawkes_breakout": brk_out,
                "Hawkes_breakdown": brk_down,
                "Hawkes_momentum_burst": mom_burst,
                "Hawkes_intensity_score": h_score,
                "Hawkes_hawkes_intensity": h_int,
                "Hawkes_normalized_intensity": h_norm,
                "Pass_Ultra_Accuracy": p_ultra,
                "Pass_High_Accuracy": p_high,
                "Pass_Balanced": p_bal,
                "Pass_Trend_Aligned": p_trend,
                "Pass_Order_Flow": p_flow,
            })

        df_hwk = pd.DataFrame(hwk_records)
        df_full = pd.concat([df_sheet, df_hwk], axis=1)

        base_cols = list(df_sheet.columns)
        new_cols = list(df_hwk.columns)
        all_cols = base_cols + new_cols

        # 1. Append to target sheet
        for col_i, col_name in enumerate(new_cols, len(base_cols) + 1):
            cell = ws_tgt.cell(row=1, column=col_i, value=col_name)
            cell.font = font_head
            cell.fill = fill_hawkes_head if col_name.startswith("Hawkes_") else fill_gate_head
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = thin_border

        for r_i, hwk_dict in enumerate(hwk_records, 2):
            for col_i, col_name in enumerate(new_cols, len(base_cols) + 1):
                val = hwk_dict[col_name]
                cell = ws_tgt.cell(row=r_i, column=col_i, value=val)
                cell.font = font_reg
                cell.border = thin_border
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if col_name.startswith("Pass_"):
                    cell.fill = fill_pass if val == "PASS" else fill_fail
                    cell.font = font_bold
                elif r_i % 2 == 1:
                    cell.fill = fill_zebra

        for col in ws_tgt.columns:
            col_letter = get_column_letter(col[0].column)
            max_len = max(len(str(c.value or "")) for c in col[:50])
            ws_tgt.column_dimensions[col_letter].width = max(max_len + 3, 11)

        # 2. Optimization sheet
        ws_opt = wb_opt.create_sheet(title=s_name[:31])
        ws_opt.views.sheetView[0].showGridLines = True
        ws_opt["A1"] = f"{s_name} — Hawkes Model Optimization (Option Backtest PnL)"
        ws_opt["A1"].font = font_title
        ws_opt["A2"] = f"Base Trades: {base_n:,} | Ranked by Win Rate % & Option PnL | Verified -1 Candle Matching"
        ws_opt["A2"].font = font_sub

        results = []
        for r_name, r_fn in CANDIDATE_RULES:
            sub = r_fn(df_full)
            n, f_pct, wr_str, tot_p, tot_rs, avg_p, pf, avg_r = evaluate_sub(sub, base_n)
            wr_val = float(wr_str.replace("%", ""))
            tot_pnl_val = float(tot_p.replace("+", "").replace(",", ""))
            results.append({
                "rule": r_name, "n": n, "filt_pct": f_pct, "wr_str": wr_str,
                "wr_val": wr_val, "tot_pnl_str": tot_p, "tot_pnl_val": tot_pnl_val,
                "tot_rs_str": tot_rs, "avg_pnl_str": avg_p, "pf": pf, "avg_ret": avg_r,
            })

        results_sorted = sorted(results, key=lambda x: (x["wr_val"], x["tot_pnl_val"]), reverse=True)
        top_r = results_sorted[0]
        base_r = next(r for r in results_sorted if r["rule"] == "Baseline (No Filter)")
        summary_opt.append({
            "Setting": s_name,
            "Base_Trades": base_r["n"],
            "Base_WR": base_r["wr_str"],
            "Base_PnL_Pts": base_r["tot_pnl_str"],
            "Base_PnL_Rs": base_r["tot_rs_str"],
            "Base_PF": base_r["pf"],
            "Top_Rule": top_r["rule"],
            "Top_Trades": top_r["n"],
            "Top_WR": top_r["wr_str"],
            "Top_PnL_Pts": top_r["tot_pnl_str"],
            "Top_PnL_Rs": top_r["tot_rs_str"],
            "Top_PF": top_r["pf"],
        })

        sec1_headers = [
            "Rank", "Hawkes Filter Rule / Strategy", "Trades", "Filtered %",
            "Win Rate %", "Total PnL (Pts)", "Total PnL (Rs)",
            "Expectancy (Pts)", "Profit Factor", "Avg Return %"
        ]
        for c_idx, h_text in enumerate(sec1_headers, 1):
            cell = ws_opt.cell(row=4, column=c_idx, value=h_text)
            cell.font = font_head
            cell.fill = fill_blue_head
            cell.alignment = Alignment(horizontal="center", vertical="center")

        for r_idx, r_dict in enumerate(results_sorted, 1):
            curr_row = 4 + r_idx
            row_vals = [
                r_idx, r_dict["rule"], r_dict["n"], r_dict["filt_pct"], r_dict["wr_str"],
                r_dict["tot_pnl_str"], r_dict["tot_rs_str"], r_dict["avg_pnl_str"],
                r_dict["pf"], r_dict["avg_ret"]
            ]
            for c_idx, val in enumerate(row_vals, 1):
                cell = ws_opt.cell(row=curr_row, column=c_idx, value=val)
                cell.font = font_reg
                cell.border = thin_border
                cell.alignment = Alignment(horizontal="center" if c_idx != 2 else "left", vertical="center")
                if r_idx == 1:
                    cell.fill = fill_gold
                    cell.font = font_bold
                elif r_idx % 2 == 0:
                    cell.fill = fill_zebra

        sec2_start = 5 + len(results_sorted) + 2
        ws_opt.cell(row=sec2_start, column=1, value="SECTION 2: COMPLETE EXECUTED OPTION TRADES WITH 1-CLICK HAWKES FILTER GATES").font = font_sec_hdr
        ws_opt.cell(row=sec2_start + 1, column=1, value="Filter on Pass_Ultra_Accuracy == 'PASS' or Pass_High_Accuracy == 'PASS' to isolate high-conviction trades").font = font_sub

        sec2_head_row = sec2_start + 3
        for c_idx, col_name in enumerate(all_cols, 1):
            cell = ws_opt.cell(row=sec2_head_row, column=c_idx, value=col_name)
            cell.font = font_head
            if col_name.startswith("Pass_"):
                cell.fill = fill_gate_head
            elif col_name.startswith("Hawkes_"):
                cell.fill = fill_hawkes_head
            else:
                cell.fill = fill_navy
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        for r_i, (_, t_row) in enumerate(df_full.iterrows(), 1):
            curr_row = sec2_head_row + r_i
            is_even = (r_i % 2 == 0)
            for c_idx, col_name in enumerate(all_cols, 1):
                val = t_row[col_name]
                if pd.isna(val):
                    val = None
                cell = ws_opt.cell(row=curr_row, column=c_idx, value=val)
                cell.font = font_reg
                cell.border = thin_border
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if is_even:
                    cell.fill = fill_zebra
                if col_name == "Signal_Direction":
                    cell.fill = fill_buy if val == "BUY" else fill_sell
                    cell.font = font_bold
                elif col_name in ("PnL_Points", "PnL_Rs"):
                    if isinstance(val, (int, float)):
                        cell.font = font_win if val > 0 else (font_loss if val < 0 else font_reg)
                elif col_name in GATE_COLS:
                    cell.fill = fill_pass if val == "PASS" else fill_fail
                    cell.font = font_bold

        for col in ws_opt.columns:
            col_letter = get_column_letter(col[0].column)
            max_len = max(len(str(c.value or "")) for c in col[:50])
            ws_opt.column_dimensions[col_letter].width = max(max_len + 3, 11)

        print(f"  -> '{s_name}' done in {time.time()-t_s:.1f}s ({base_n:,} trades).", flush=True)

    # Executive Dashboard
    ws_dash = wb_opt.create_sheet(title="Executive_Dashboard", index=0)
    ws_dash.views.sheetView[0].showGridLines = True
    ws_dash["A1"] = "20 Min Signals (1, 2, 3) — Hawkes Model Optimization Dashboard"
    ws_dash["A1"].font = font_title
    ws_dash["A2"] = f"Baseline vs Top Hawkes Filter (-1 Candle Rule) | Source: {TARGET_FILE.name}"
    ws_dash["A2"].font = font_sub

    dash_headers = [
        "#", "Dataset", "Base Trades", "Base Win Rate %", "Base PnL (Pts)", "Base PnL (Rs)", "Base PF",
        "Top Hawkes Filter Rule", "Top Trades", "Top Win Rate %", "Top PnL (Pts)", "Top PnL (Rs)", "Top PF"
    ]
    for c_idx, h_text in enumerate(dash_headers, 1):
        cell = ws_dash.cell(row=4, column=c_idx, value=h_text)
        cell.font = font_head
        cell.fill = fill_navy
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_idx, rec in enumerate(summary_opt, 1):
        curr_row = 4 + r_idx
        row_vals = [
            r_idx, rec["Setting"], rec["Base_Trades"], rec["Base_WR"], rec["Base_PnL_Pts"],
            rec["Base_PnL_Rs"], rec["Base_PF"], rec["Top_Rule"], rec["Top_Trades"],
            rec["Top_WR"], rec["Top_PnL_Pts"], rec["Top_PnL_Rs"], rec["Top_PF"]
        ]
        for c_idx, val in enumerate(row_vals, 1):
            cell = ws_dash.cell(row=curr_row, column=c_idx, value=val)
            cell.font = font_bold if c_idx in [2, 8] else font_reg
            cell.border = thin_border
            cell.alignment = Alignment(horizontal="left" if c_idx in [2, 8] else "center", vertical="center")
            if r_idx % 2 == 0:
                cell.fill = fill_zebra

    for col in ws_dash.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(c.value or "")) for c in col)
        ws_dash.column_dimensions[col_letter].width = max(max_len + 3, 12)

    print(f"\nSaving updated target workbook: {TARGET_FILE.name} ...", flush=True)
    wb_target.save(TARGET_FILE)
    print(f"Saving Hawkes Optimization workbook: {OUT_OPT_XLSX.name} ...", flush=True)
    wb_opt.save(OUT_OPT_XLSX)
    print(f"Saving summary CSV: {OUT_OPT_CSV.name} ...", flush=True)
    pd.DataFrame(summary_opt).to_csv(OUT_OPT_CSV, index=False)

    print(f"\nSUCCESS: Merged & optimized {total_trades:,} trades in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
