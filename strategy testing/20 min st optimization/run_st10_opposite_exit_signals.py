#!/usr/bin/env python3
"""
run_st10_opposite_exit_signals.py
=============================================================================
Implements the exact user rule on 10M Supertrend (ATR=10, Mult=3.0, Wait=4)
using 100% TradingView-style candles (build_candles_tv):
  - Once a LONG signal is confirmed by ST(10, 3.0), stay in LONG.
  - Do NOT exit on a new LONG signal and do NOT take another LONG signal
    while already in LONG.
  - Wait for the first OPPOSITE raw signal (SHORT) strictly after ST_Confirm_Time
    to exit the LONG trade (Opposite_Raw_Exit_Time).
  - Same for SHORT: once confirmed, ignore subsequent SHORT signals and wait
    for the first OPPOSITE raw signal (LONG) to exit.
  - Once exited at the opposite raw signal, evaluate that opposite signal (and
    subsequent signals) for the next confirmed entry.

Outputs:
  1. '20_min_1_2_3_st10_10_3_opposite_exit_signals.xlsx'
     (Summary + 20 min 1 Confirmed + 20 min 2 Confirmed + 20 min 3 Confirmed)
  2. Updates '20 min new signal for super.xlsx' with the updated Confirmed
     sheets and Summary.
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

OUT_XLSX = WORKSPACE / "20_min_1_2_3_st10_10_3_opposite_exit_signals.xlsx"
NEW_SUPER_FILE = WORKSPACE / "20 min new signal for super.xlsx"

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

THIN_BORDER = Border(
    left=Side(style="thin", color="E2E8F0"),
    right=Side(style="thin", color="E2E8F0"),
    top=Side(style="thin", color="E2E8F0"),
    bottom=Side(style="thin", color="E2E8F0"),
)

HIGHLIGHT_COLS = {
    "ST_Confirm_Time",
    "ST_Confirm_Spot_Price",
    "Opposite_Raw_Exit_Time",
    "Opposite_Raw_Exit_Signal",
    "Opposite_Raw_Exit_Price",
    "Spot_PnL",
    "Outcome",
}


def process_opposite_exit(full_file: Path, df1m: pd.DataFrame, c_end: np.ndarray, dirs: np.ndarray):
    df_raw = pd.read_excel(full_file, sheet_name="Trades")
    entries = df_raw[df_raw["Type"].str.startswith("Entry", na=False)].copy()
    entries["dt"] = pd.to_datetime(entries["Date and time"])
    entries = entries.sort_values(["dt", "Trade number"]).reset_index(drop=True)

    data_min = df1m.index.min()
    data_max = df1m.index.max()

    # Pre-split opposite raw signal lookup arrays
    long_raw = entries[entries["Type"] == "Entry long"][["dt", "Signal", "Price"]].reset_index(drop=True)
    short_raw = entries[entries["Type"] == "Entry short"][["dt", "Signal", "Price"]].reset_index(drop=True)

    confirmed_trades = []
    busy_until_dt = None  # While in position, ignore all signals strictly before opposite raw exit

    n_ignored_in_pos = 0
    n_not_conf = 0
    n_oor = 0

    for _, r in entries.iterrows():
        sig_dt = r["dt"]
        sig_type = str(r["Type"])
        side = 1 if sig_type == "Entry long" else -1

        # If we are already in an open position and this signal arrives BEFORE the opposite exit,
        # ignore it (do not exit on same-side signal and do not stack).
        if busy_until_dt is not None and sig_dt < busy_until_dt:
            n_ignored_in_pos += 1
            continue

        if sig_dt < data_min or sig_dt > data_max:
            n_oor += 1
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
            n_not_conf += 1
            continue

        # Find first OPPOSITE raw signal strictly after conf_dt
        opp_df = short_raw if side == 1 else long_raw
        opp_match = opp_df[opp_df["dt"] > conf_dt]

        if not opp_match.empty:
            opp_row = opp_match.iloc[0]
            opp_exit_dt = opp_row["dt"]
            opp_exit_str = opp_exit_dt.strftime("%Y-%m-%d %H:%M:%S")
            opp_exit_sig = str(opp_row["Signal"])
            opp_exit_price = float(opp_row["Price"])
            # Position stays open until opposite raw signal arrives
            busy_until_dt = opp_exit_dt
        else:
            opp_exit_dt = None
            opp_exit_str = "Open"
            opp_exit_sig = "Open"
            opp_exit_price = None
            busy_until_dt = pd.Timestamp("2099-12-31")

        # Spot price at confirmation
        if conf_dt in df1m.index:
            conf_spot = float(df1m.loc[conf_dt, "close"])
        else:
            prior = df1m.loc[:conf_dt]
            conf_spot = float(prior.iloc[-1]["close"]) if not prior.empty else float(r["Price"])

        if opp_exit_price is not None:
            pnl = round((opp_exit_price - conf_spot) if side == 1 else (conf_spot - opp_exit_price), 2)
            outcome = "WIN" if pnl > 0 else ("LOSS" if pnl < 0 else "EVEN")
        else:
            pnl = None
            outcome = "OPEN"

        delay_min = round((conf_dt - sig_dt).total_seconds() / 60.0, 1)

        confirmed_trades.append({
            "Confirmed_Trade #": len(confirmed_trades) + 1,
            "Orig_Trade_Num": int(r["Trade number"]),
            "Type": sig_type,
            "Direction": "BUY" if side == 1 else "SELL",
            "Signal_Time": sig_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "Signal": str(r["Signal"]),
            "Signal_Spot_Price": float(r["Price"]),
            "ST_Settings": "10M ATR10 M3.0 W4",
            "ST_Confirm_Time": conf_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "ST_Wait_Candles": wait_c,
            "ST_Delay_Minutes": delay_min,
            "ST_Confirm_Spot_Price": conf_spot,
            "Opposite_Raw_Exit_Time": opp_exit_str,
            "Opposite_Raw_Exit_Signal": opp_exit_sig,
            "Opposite_Raw_Exit_Price": opp_exit_price,
            "Spot_PnL": pnl,
            "Outcome": outcome,
        })

    df_conf = pd.DataFrame(confirmed_trades)
    stats = {
        "total_raw": len(entries),
        "ignored_while_in_pos": n_ignored_in_pos,
        "not_confirmed": n_not_conf,
        "out_of_range": n_oor,
        "confirmed": len(df_conf),
    }
    return df_conf, stats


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
    print("RUNNING 10M ST(10, 3.0) WITH OPPOSITE-SIGNAL EXIT RULE (NO SAME-SIDE EXIT/STACK)", flush=True)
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

    wb_new = openpyxl.load_workbook(NEW_SUPER_FILE) if NEW_SUPER_FILE.exists() else None
    summary_rows = []

    for label, full_file in DATASETS:
        print(f"\nProcessing {label} ({full_file.name}) ...", flush=True)
        df_conf, st = process_opposite_exit(full_file, df1m, c_end, dirs)

        closed = df_conf[df_conf["Spot_PnL"].notnull()]
        wins = int((closed["Spot_PnL"] > 0).sum())
        losses = int((closed["Spot_PnL"] < 0).sum())
        tot_pnl = round(float(closed["Spot_PnL"].sum()), 2) if len(closed) else 0.0
        wr = round(wins / len(closed) * 100.0, 2) if len(closed) else 0.0
        avg_delay = round(float(df_conf["ST_Delay_Minutes"].mean()), 1) if len(df_conf) else 0.0

        # Check consecutive same-side count (should be 0 if alternating, or check)
        print(
            f"  Raw={st['total_raw']:,} | Confirmed={st['confirmed']:,} | IgnoredInPos={st['ignored_while_in_pos']:,} "
            f"| NotConf={st['not_confirmed']:,} | Closed={len(closed):,} | WR={wr:.2f}% | SpotPnL={tot_pnl:+,.2f}",
            flush=True,
        )

        summary_rows.append({
            "Dataset": label,
            "Total_Raw_Signals": st["total_raw"],
            "Confirmed_Trades": st["confirmed"],
            "Ignored_Same_Side_In_Pos": st["ignored_while_in_pos"],
            "Not_Confirmed": st["not_confirmed"],
            "Out_Of_Data_Range": st["out_of_range"],
            "Avg_Confirm_Delay_Min": avg_delay,
            "Closed_Trades": len(closed),
            "Wins": wins,
            "Losses": losses,
            "Win_Rate_Pct": f"{wr:.2f}%",
            "Total_Spot_PnL": tot_pnl,
        })

        title = f"{label.upper()} — 10M ST(10, 3.0) Confirmed Trades (Wait for Opposite Signal Exit)"
        sub = f"Confirmed: {st['confirmed']:,} | Ignored Same-Side While In Position: {st['ignored_while_in_pos']:,} | WR: {wr:.2f}% | Spot PnL: {tot_pnl:+,.2f} pts"

        ws = wb_out.create_sheet(title=f"{label} Confirmed")
        write_sheet(ws, df_conf, title, sub)

        if wb_new is not None:
            s_target = f"{label} Confirmed"
            if s_target in wb_new.sheetnames:
                del wb_new[s_target]
            ws_n = wb_new.create_sheet(title=s_target)
            write_sheet(ws_n, df_conf, title, sub)

    # Summary sheet
    ws_sum = wb_out.create_sheet(title="Summary", index=0)
    ws_sum.views.sheetView[0].showGridLines = True
    ws_sum["A1"] = "10M Supertrend (10, 3.0) Confirmed Signals — Opposite-Signal Exit Rule"
    ws_sum["A1"].font = FONT_TITLE
    ws_sum["A2"] = "Once LONG confirmed -> stay LONG until opposite SHORT signal (ignore intermediate LONGs). Same for SHORT."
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
    print(f"\nSaved {OUT_XLSX.name}", flush=True)

    if wb_new is not None:
        wb_new.save(NEW_SUPER_FILE)
        print(f"Updated {NEW_SUPER_FILE.name}", flush=True)

    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
