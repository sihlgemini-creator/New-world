#!/usr/bin/env python3
"""
run_st10_individual_opposite_exit.py
=============================================================================
Treats EACH AND EVERY raw signal individually on 10M Supertrend (ATR=10,
Mult=3.0, Wait=4) using 100% TradingView-style candles (build_candles_tv):
  - Every raw signal (e.g. Bullish FVG #1 at 11:35 AND Bullish FVG #2 at 11:55)
    is evaluated independently for 10M ST(10, 3.0) confirmation.
  - Each confirmed signal closes at the first OPPOSITE raw signal strictly
    after ST_Confirm_Time (Opposite_Raw_Exit_Time):
      * BUY  -> first Entry short after ST_Confirm_Time
      * SELL -> first Entry long  after ST_Confirm_Time
  - If an opposite raw signal already occurred at or before ST_Confirm_Time,
    the signal is marked EXITED_BEFORE_CONFIRM.

Output:
  '20_min_1_2_3_st10_10_3_individual_opposite_exit.xlsx'
=============================================================================
"""

import time
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd

from nifty_resample_engine import load_stitched_1m
from tv_lastcandle_compare import build_candles_tv
from build_all_selected_settings_trades_excel import compute_supertrend_jit

WORKSPACE = Path(r"E:\strategy testing\20 min st optimization")
DATA_PARQUET = WORKSPACE / "NIFTY_1M_STITCHED_2021_2026.parquet"

TF = 10
ATR_LEN = 10
MULT = 3.0
WAIT_CANDLES = 4

DATASETS = [
    ("20 min 1", WORKSPACE / "20 Min 1 Signal Trades.xlsx"),
    ("20 min 2", WORKSPACE / "20 Min 2 Signal Trades.xlsx"),
    ("20 min 3", WORKSPACE / "20 Min 3 Signal Trades.xlsx"),
]

OUT_XLSX = WORKSPACE / "20_min_1_2_3_st10_10_3_individual_opposite_exit.xlsx"

# Styling
FONT_TITLE = Font(name="Calibri", size=13, bold=True, color="1B365D")
FONT_SUB = Font(name="Calibri", size=10, italic=True, color="555555")
FONT_HEAD = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
FONT_BOLD = Font(name="Calibri", size=10, bold=True)
FONT_REG = Font(name="Calibri", size=10)
FONT_WIN = Font(name="Calibri", size=10, bold=True, color="007A3D")
FONT_LOSS = Font(name="Calibri", size=10, bold=True, color="C00000")

FILL_NAVY = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
FILL_BLUE = PatternFill(start_color="2B5797", end_color="2B5797", fill_type="solid")
FILL_TEAL = PatternFill(start_color="0F766E", end_color="0F766E", fill_type="solid")
FILL_ZEBRA = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
FILL_BUY = PatternFill(start_color="E6FFFA", end_color="E6FFFA", fill_type="solid")
FILL_SELL = PatternFill(start_color="FFF5F5", end_color="FFF5F5", fill_type="solid")
FILL_PASS = PatternFill(start_color="D1FAE5", end_color="D1FAE5", fill_type="solid")
FILL_FAIL = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
FILL_WARN = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")

THIN_BORDER = Border(
    left=Side(style="thin", color="E2E8F0"),
    right=Side(style="thin", color="E2E8F0"),
    top=Side(style="thin", color="E2E8F0"),
    bottom=Side(style="thin", color="E2E8F0"),
)

HIGHLIGHT_COLS = {
    "ST_Status",
    "ST_Confirm_Time",
    "ST_Confirm_Spot_Price",
    "Opposite_Raw_Exit_Time",
    "Opposite_Raw_Exit_Signal",
    "Opposite_Raw_Exit_Price",
    "Spot_PnL",
    "Outcome",
}


def evaluate_individual_opposite_exit(full_file: Path, df1m: pd.DataFrame, c_end: np.ndarray, dirs: np.ndarray):
    df_raw = pd.read_excel(full_file, sheet_name="Trades")
    entries = df_raw[df_raw["Type"].str.startswith("Entry", na=False)].copy()
    entries["dt"] = pd.to_datetime(entries["Date and time"])
    entries = entries.sort_values(["dt", "Trade number"]).reset_index(drop=True)

    data_min = df1m.index.min()
    data_max = df1m.index.max()

    long_raw = entries[entries["Type"] == "Entry long"][["dt", "Signal", "Price"]].reset_index(drop=True)
    short_raw = entries[entries["Type"] == "Entry short"][["dt", "Signal", "Price"]].reset_index(drop=True)

    all_rows = []
    conf_rows = []

    for _, r in entries.iterrows():
        sig_dt = r["dt"]
        sig_type = str(r["Type"])
        side = 1 if sig_type == "Entry long" else -1
        direction = "BUY" if side == 1 else "SELL"

        # Find first opposite raw signal strictly after sig_dt (for pre-confirm check)
        opp_df = short_raw if side == 1 else long_raw
        opp_after_sig = opp_df[opp_df["dt"] > sig_dt]
        first_opp_after_sig = opp_after_sig.iloc[0] if not opp_after_sig.empty else None

        if sig_dt < data_min or sig_dt > data_max:
            opp_str = first_opp_after_sig["dt"].strftime("%Y-%m-%d %H:%M:%S") if first_opp_after_sig is not None else "Open"
            opp_sig = str(first_opp_after_sig["Signal"]) if first_opp_after_sig is not None else "Open"
            opp_px = float(first_opp_after_sig["Price"]) if first_opp_after_sig is not None else None
            all_rows.append({
                "Orig_Trade_Num": int(r["Trade number"]),
                "Type": sig_type,
                "Direction": direction,
                "Signal_Time": sig_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "Signal": str(r["Signal"]),
                "Signal_Spot_Price": float(r["Price"]),
                "ST_Settings": "10M ATR10 M3.0 W4",
                "ST_Status": "OUT_OF_DATA_RANGE",
                "ST_Confirm_Time": "",
                "ST_Wait_Candles": None,
                "ST_Delay_Minutes": None,
                "ST_Confirm_Spot_Price": None,
                "Opposite_Raw_Exit_Time": opp_str,
                "Opposite_Raw_Exit_Signal": opp_sig,
                "Opposite_Raw_Exit_Price": opp_px,
                "Spot_PnL": None,
                "Outcome": "OUT_OF_RANGE",
            })
            continue

        t_sig = np.datetime64(sig_dt)
        idx = int(np.searchsorted(c_end, t_sig, side="right") - 1)

        conf_dt = None
        wait_c = None
        if idx >= 0:
            if dirs[idx] == side:
                conf_dt = sig_dt
                wait_c = 0
            else:
                max_idx = min(idx + WAIT_CANDLES, len(dirs) - 1)
                for step in range(idx + 1, max_idx + 1):
                    if dirs[step] == side:
                        conf_dt = pd.Timestamp(c_end[step])
                        wait_c = step - idx
                        break

        if conf_dt is None:
            opp_str = first_opp_after_sig["dt"].strftime("%Y-%m-%d %H:%M:%S") if first_opp_after_sig is not None else "Open"
            opp_sig = str(first_opp_after_sig["Signal"]) if first_opp_after_sig is not None else "Open"
            opp_px = float(first_opp_after_sig["Price"]) if first_opp_after_sig is not None else None
            all_rows.append({
                "Orig_Trade_Num": int(r["Trade number"]),
                "Type": sig_type,
                "Direction": direction,
                "Signal_Time": sig_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "Signal": str(r["Signal"]),
                "Signal_Spot_Price": float(r["Price"]),
                "ST_Settings": "10M ATR10 M3.0 W4",
                "ST_Status": "NOT_CONFIRMED",
                "ST_Confirm_Time": "",
                "ST_Wait_Candles": None,
                "ST_Delay_Minutes": None,
                "ST_Confirm_Spot_Price": None,
                "Opposite_Raw_Exit_Time": opp_str,
                "Opposite_Raw_Exit_Signal": opp_sig,
                "Opposite_Raw_Exit_Price": opp_px,
                "Spot_PnL": None,
                "Outcome": "NOT_CONFIRMED",
            })
            continue

        # Check if opposite raw signal already happened at or before conf_dt
        if first_opp_after_sig is not None and conf_dt >= first_opp_after_sig["dt"]:
            delay_min = round((conf_dt - sig_dt).total_seconds() / 60.0, 1)
            all_rows.append({
                "Orig_Trade_Num": int(r["Trade number"]),
                "Type": sig_type,
                "Direction": direction,
                "Signal_Time": sig_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "Signal": str(r["Signal"]),
                "Signal_Spot_Price": float(r["Price"]),
                "ST_Settings": "10M ATR10 M3.0 W4",
                "ST_Status": "EXITED_BEFORE_CONFIRM",
                "ST_Confirm_Time": conf_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "ST_Wait_Candles": wait_c,
                "ST_Delay_Minutes": delay_min,
                "ST_Confirm_Spot_Price": None,
                "Opposite_Raw_Exit_Time": first_opp_after_sig["dt"].strftime("%Y-%m-%d %H:%M:%S"),
                "Opposite_Raw_Exit_Signal": str(first_opp_after_sig["Signal"]),
                "Opposite_Raw_Exit_Price": float(first_opp_after_sig["Price"]),
                "Spot_PnL": None,
                "Outcome": "EXITED_BEFORE_CONFIRM",
            })
            continue

        # Confirmed! Exit is first opposite raw signal strictly after conf_dt
        opp_after_conf = opp_df[opp_df["dt"] > conf_dt]
        if not opp_after_conf.empty:
            opp_row = opp_after_conf.iloc[0]
            opp_str = opp_row["dt"].strftime("%Y-%m-%d %H:%M:%S")
            opp_sig = str(opp_row["Signal"])
            opp_px = float(opp_row["Price"])
        else:
            opp_str = "Open"
            opp_sig = "Open"
            opp_px = None

        if conf_dt in df1m.index:
            conf_spot = float(df1m.loc[conf_dt, "close"])
        else:
            prior = df1m.loc[:conf_dt]
            conf_spot = float(prior.iloc[-1]["close"]) if not prior.empty else float(r["Price"])

        if opp_px is not None:
            pnl = round((opp_px - conf_spot) if side == 1 else (conf_spot - opp_px), 2)
            outcome = "WIN" if pnl > 0 else ("LOSS" if pnl < 0 else "EVEN")
        else:
            pnl = None
            outcome = "OPEN"

        delay_min = round((conf_dt - sig_dt).total_seconds() / 60.0, 1)

        rec = {
            "Orig_Trade_Num": int(r["Trade number"]),
            "Type": sig_type,
            "Direction": direction,
            "Signal_Time": sig_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "Signal": str(r["Signal"]),
            "Signal_Spot_Price": float(r["Price"]),
            "ST_Settings": "10M ATR10 M3.0 W4",
            "ST_Status": "CONFIRMED",
            "ST_Confirm_Time": conf_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "ST_Wait_Candles": wait_c,
            "ST_Delay_Minutes": delay_min,
            "ST_Confirm_Spot_Price": conf_spot,
            "Opposite_Raw_Exit_Time": opp_str,
            "Opposite_Raw_Exit_Signal": opp_sig,
            "Opposite_Raw_Exit_Price": opp_px,
            "Spot_PnL": pnl,
            "Outcome": outcome,
        }
        all_rows.append(rec)
        conf_rec = {"Confirmed_Trade #": len(conf_rows) + 1}
        conf_rec.update(rec)
        conf_rows.append(conf_rec)

    return pd.DataFrame(conf_rows), pd.DataFrame(all_rows)


def write_sheet(ws, df: pd.DataFrame, title: str, subtitle: str):
    ws.views.sheetView[0].showGridLines = True
    ws["A1"] = title
    ws["A1"].font = FONT_TITLE
    ws["A2"] = subtitle
    ws["A2"].font = FONT_SUB

    cols = list(df.columns)
    ws.row_dimensions[4].height = 28
    for c_i, c_name in enumerate(cols, 1):
        cell = ws.cell(row=4, column=c_i, value=c_name)
        cell.font = FONT_HEAD
        cell.fill = FILL_TEAL if c_name in HIGHLIGHT_COLS else FILL_BLUE
        cell.border = THIN_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_i, (_, row) in enumerate(df.iterrows(), 1):
        curr_r = 4 + r_i
        is_even = (r_i % 2 == 0)
        for c_i, c_name in enumerate(cols, 1):
            val = row[c_name]
            if pd.isna(val):
                val = None
            cell = ws.cell(row=curr_r, column=c_i, value=val)
            cell.font = FONT_REG
            cell.border = THIN_BORDER
            cell.alignment = Alignment(horizontal="center", vertical="center")
            if is_even:
                cell.fill = FILL_ZEBRA
            if c_name in ("Type", "Direction"):
                cell.fill = FILL_BUY if val in ("Entry long", "BUY") else FILL_SELL
                cell.font = FONT_BOLD
            elif c_name == "ST_Status":
                if val == "CONFIRMED":
                    cell.fill = FILL_PASS
                    cell.font = FONT_BOLD
                elif val in ("NOT_CONFIRMED", "EXITED_BEFORE_CONFIRM"):
                    cell.fill = FILL_FAIL
                    cell.font = FONT_BOLD
                else:
                    cell.fill = FILL_WARN
                    cell.font = FONT_BOLD
            elif c_name == "Outcome":
                if val == "WIN":
                    cell.font = FONT_WIN
                elif val == "LOSS":
                    cell.font = FONT_LOSS

    ws.freeze_panes = "E5"
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(c.value or "")) for c in col[:60])
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 11), 28)


def main():
    t0 = time.time()
    print("=" * 85, flush=True)
    print("RUNNING 10M ST(10, 3.0) INDIVIDUAL SIGNALS + OPPOSITE-SIGNAL EXIT", flush=True)
    print("=" * 85, flush=True)

    df1m = load_stitched_1m(DATA_PARQUET)
    c_tv = build_candles_tv(df1m, TF)
    dirs = compute_supertrend_jit(
        c_tv["high"].to_numpy(),
        c_tv["low"].to_numpy(),
        c_tv["close"].to_numpy(),
        ATR_LEN,
        MULT,
    )
    c_end = c_tv["bucket_end"].to_numpy()

    wb_out = openpyxl.Workbook()
    wb_out.remove(wb_out.active)
    summary_rows = []

    for label, full_file in DATASETS:
        print(f"\nProcessing {label} ({full_file.name}) ...", flush=True)
        df_conf, df_all = evaluate_individual_opposite_exit(full_file, df1m, c_end, dirs)

        n_total = len(df_all)
        n_in_range = int((df_all["ST_Status"] != "OUT_OF_DATA_RANGE").sum())
        n_conf = len(df_conf)
        n_not = int((df_all["ST_Status"] == "NOT_CONFIRMED").sum())
        n_exited = int((df_all["ST_Status"] == "EXITED_BEFORE_CONFIRM").sum())
        n_oor = int((df_all["ST_Status"] == "OUT_OF_DATA_RANGE").sum())

        closed = df_conf[df_conf["Spot_PnL"].notnull()]
        wins = int((closed["Spot_PnL"] > 0).sum())
        losses = int((closed["Spot_PnL"] < 0).sum())
        tot_pnl = round(float(closed["Spot_PnL"].sum()), 2) if len(closed) else 0.0
        wr = round(wins / len(closed) * 100.0, 2) if len(closed) else 0.0
        avg_delay = round(float(df_conf["ST_Delay_Minutes"].mean()), 1) if n_conf else 0.0

        print(
            f"  Total={n_total:,} | InRange={n_in_range:,} | Confirmed={n_conf:,} ({n_conf/n_in_range*100:.2f}%) "
            f"| NotConf={n_not:,} | ExitedBeforeConf={n_exited:,} | WR={wr:.2f}% | SpotPnL={tot_pnl:+,.2f}",
            flush=True,
        )

        summary_rows.append({
            "Dataset": label,
            "Total_Raw_Signals": n_total,
            "In_Data_Range": n_in_range,
            "Confirmed_Trades": n_conf,
            "Confirm_Pct": f"{n_conf/n_in_range*100:.2f}%",
            "Not_Confirmed": n_not,
            "Exited_Before_Confirm": n_exited,
            "Out_Of_Data_Range": n_oor,
            "Avg_Confirm_Delay_Min": avg_delay,
            "Closed_Trades": len(closed),
            "Wins": wins,
            "Losses": losses,
            "Win_Rate_Pct": f"{wr:.2f}%",
            "Total_Spot_PnL": tot_pnl,
        })

        ws_c = wb_out.create_sheet(title=f"{label} Confirmed")
        write_sheet(
            ws_c,
            df_conf,
            f"{label.upper()} — Individual Signals Confirmed by 10M ST(10, 3.0) + Opposite Exit",
            f"Each raw signal treated individually | Confirmed: {n_conf:,} / {n_in_range:,} | WR: {wr:.2f}% | Spot PnL: {tot_pnl:+,.2f} pts",
        )

        ws_a = wb_out.create_sheet(title=f"{label} All Signals")
        write_sheet(
            ws_a,
            df_all,
            f"{label.upper()} — All Raw Signals with 10M ST(10, 3.0) Status + Opposite Exit",
            f"100% TradingView-Style 10M Candles | Data Coverage: {df1m.index.min().date()} to {df1m.index.max().date()}",
        )

    # Summary sheet
    ws_sum = wb_out.create_sheet(title="Summary", index=0)
    ws_sum.views.sheetView[0].showGridLines = True
    ws_sum["A1"] = "10M Supertrend (10, 3.0) — Individual Signals + Opposite-Signal Exit"
    ws_sum["A1"].font = FONT_TITLE
    ws_sum["A2"] = "Every raw signal (#1, #2, #3) confirmed individually on 10M ST(10, 3.0) and closed at first opposite raw signal."
    ws_sum["A2"].font = FONT_SUB

    df_sum = pd.DataFrame(summary_rows)
    s_cols = list(df_sum.columns)
    ws_sum.row_dimensions[4].height = 28
    for c_i, c_name in enumerate(s_cols, 1):
        cell = ws_sum.cell(row=4, column=c_i, value=c_name)
        cell.font = FONT_HEAD
        cell.fill = FILL_NAVY
        cell.border = THIN_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_i, (_, row) in enumerate(df_sum.iterrows(), 1):
        curr_r = 4 + r_i
        for c_i, c_name in enumerate(s_cols, 1):
            val = row[c_name]
            cell = ws_sum.cell(row=curr_r, column=c_i, value=val)
            cell.font = FONT_BOLD if c_i == 1 else FONT_REG
            cell.border = THIN_BORDER
            cell.alignment = Alignment(horizontal="center", vertical="center")
            if r_i % 2 == 0:
                cell.fill = FILL_ZEBRA

    for col in ws_sum.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(c.value or "")) for c in col)
        ws_sum.column_dimensions[col_letter].width = max(max_len + 3, 13)

    wb_out.save(OUT_XLSX)
    print(f"\nSaved {OUT_XLSX.name} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
