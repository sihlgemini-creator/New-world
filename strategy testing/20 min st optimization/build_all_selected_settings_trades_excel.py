#!/usr/bin/env python3
"""
build_all_selected_settings_trades_excel.py
=============================================================================
Builds a comprehensive multi-tab Excel workbook:
'fvg_trades_selected_supertrend_settings_2021_2026.xlsx'

Contains:
1. 'Summary' Sheet: Complete side-by-side performance comparison of all 21
   Supertrend configurations selected by the user.
2. 21 Dedicated Setting Sheets:
   Every confirmed 20M FVG trade for that specific setting, including:
   - Trade ID
   - Signal Direction (BUY / SELL)
   - Signal 20M Candle Start Time
   - Signal Available Time (20M Candle End)
   - Confirmation Time (Exact Supertrend confirmation timestamp)
   - Execution Type (IMMEDIATE vs DELAYED)
   - Wait Candles Waited (0 for immediate, 1..W for delayed)
   - Waiting Minutes (Actual elapsed minutes from signal availability)
   - 20M Signal Candle Open, High, Low, Close
   - Spot Confirmation Close
"""

import time
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from pathlib import Path
from numba import njit

from nifty_resample_engine import build_candles, load_stitched_1m
from backtester import detect_fvg_events

BASE = Path(r"E:\strategy testing\20 min st optimization")
DATA_PARQUET = BASE / "NIFTY_1M_STITCHED_2021_2026.parquet"
OUT_XLSX = BASE / "fvg_trades_selected_supertrend_settings_2021_2026.xlsx"

# The 21 exact configurations from the user's screenshot
SELECTED_SETTINGS = [
    {"tf": 3,  "atr": 5,  "mult": 5.50, "wait": 6, "sheet": "3M ATR5 M5.50 W6"},
    {"tf": 3,  "atr": 5,  "mult": 5.75, "wait": 0, "sheet": "3M ATR5 M5.75 W0"},
    {"tf": 3,  "atr": 5,  "mult": 6.00, "wait": 3, "sheet": "3M ATR5 M6.00 W3"},
    {"tf": 3,  "atr": 14, "mult": 5.75, "wait": 4, "sheet": "3M ATR14 M5.75 W4"},
    {"tf": 3,  "atr": 15, "mult": 4.75, "wait": 4, "sheet": "3M ATR15 M4.75 W4"},
    {"tf": 4,  "atr": 13, "mult": 4.50, "wait": 7, "sheet": "4M ATR13 M4.50 W7"},
    {"tf": 4,  "atr": 17, "mult": 5.00, "wait": 4, "sheet": "4M ATR17 M5.00 W4"},
    {"tf": 5,  "atr": 5,  "mult": 4.50, "wait": 5, "sheet": "5M ATR5 M4.50 W5"},
    {"tf": 7,  "atr": 5,  "mult": 3.00, "wait": 3, "sheet": "7M ATR5 M3.00 W3"},
    {"tf": 7,  "atr": 13, "mult": 3.50, "wait": 5, "sheet": "7M ATR13 M3.50 W5"},
    {"tf": 8,  "atr": 11, "mult": 3.00, "wait": 3, "sheet": "8M ATR11 M3.00 W3"},
    {"tf": 8,  "atr": 14, "mult": 3.25, "wait": 6, "sheet": "8M ATR14 M3.25 W6"},
    {"tf": 9,  "atr": 7,  "mult": 2.75, "wait": 8, "sheet": "9M ATR7 M2.75 W8"},
    {"tf": 9,  "atr": 11, "mult": 2.75, "wait": 4, "sheet": "9M ATR11 M2.75 W4"},
    {"tf": 10, "atr": 9,  "mult": 2.50, "wait": 4, "sheet": "10M ATR9 M2.50 W4"},
    {"tf": 11, "atr": 15, "mult": 2.50, "wait": 4, "sheet": "11M ATR15 M2.50 W4"},
    {"tf": 11, "atr": 25, "mult": 2.75, "wait": 4, "sheet": "11M ATR25 M2.75 W4"},
    {"tf": 13, "atr": 20, "mult": 2.00, "wait": 2, "sheet": "13M ATR20 M2.00 W2"},
    {"tf": 15, "atr": 10, "mult": 3.00, "wait": 5, "sheet": "15M ATR10 M3.00 W5"},
    {"tf": 15, "atr": 14, "mult": 2.50, "wait": 4, "sheet": "15M ATR14 M2.50 W4"},
    {"tf": 15, "atr": 30, "mult": 2.25, "wait": 5, "sheet": "15M ATR30 M2.25 W5"},
]


@njit(fastmath=True)
def compute_supertrend_jit(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                           length: int, multiplier: float) -> np.ndarray:
    n = len(high)
    atr = np.empty(n, dtype=np.float64)
    dirs = np.zeros(n, dtype=np.int8)
    if n < length:
        return dirs

    alpha = 1.0 / length
    tr_sum = 0.0
    for i in range(length):
        if i == 0:
            tr = high[0] - low[0]
        else:
            tr = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
        tr_sum += tr
    atr_val = tr_sum / length
    atr[length - 1] = atr_val

    direction = 1
    prev_close_val = close[length - 1]
    hl2 = (high[length - 1] + low[length - 1]) / 2.0
    fl = hl2 - multiplier * atr_val
    fu = hl2 + multiplier * atr_val
    dirs[length - 1] = 1

    for i in range(length, n):
        tr = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
        atr_val = (1.0 - alpha) * atr_val + alpha * tr
        atr[i] = atr_val
        hl2 = (high[i] + low[i]) / 2.0
        raw_upper = hl2 + multiplier * atr_val
        raw_lower = hl2 - multiplier * atr_val

        fl_i = raw_lower if (raw_lower > fl or prev_close_val < fl) else fl
        fu_i = raw_upper if (raw_upper < fu or prev_close_val > fu) else fu

        c = close[i]
        if direction == 1:
            if c < fl_i:
                direction = -1
        else:
            if c > fu_i:
                direction = 1

        fl = fl_i
        fu = fu_i
        prev_close_val = c
        dirs[i] = direction

    return dirs


def simulate_and_extract_trades(fvg_i20, fvg_dir, c20, c_tf, dirs, W):
    """Simulates strategy and returns full audit of confirmed trades."""
    fvg_end = c20["bucket_end"].to_numpy().astype(np.int64)[fvg_i20]
    c_tf_end = c_tf["bucket_end"].to_numpy().astype(np.int64)
    j0_arr = np.searchsorted(c_tf_end, fvg_end, side="left") - 1

    n_fvg = len(fvg_dir)
    n_tf = len(c_tf_end)
    last_kept = 0
    pending = None
    tf_ptr = 0

    confirmed_trades = []
    trade_id = 1

    for fp in range(n_fvg):
        side = int(fvg_dir[fp])
        T20 = int(fvg_end[fp])
        idx_20 = int(fvg_i20[fp])

        sig_start = c20.index[idx_20]
        sig_avail = c20.iloc[idx_20]["bucket_end"]
        open_20 = float(c20.iloc[idx_20]["open"])
        high_20 = float(c20.iloc[idx_20]["high"])
        low_20 = float(c20.iloc[idx_20]["low"])
        close_20 = float(c20.iloc[idx_20]["close"])

        # Step pending
        while tf_ptr < n_tf and c_tf_end[tf_ptr] < T20:
            if pending is not None and c_tf_end[tf_ptr] > pending["open_time"]:
                pending["wc"] += 1
                st_c = dirs[tf_ptr]
                if st_c == pending["side"]:
                    # DELAYED CONFIRMATION
                    conf_time = pd.Timestamp(c_tf_end[tf_ptr])
                    wait_min = (c_tf_end[tf_ptr] - pending["open_time"]) / 60000000000.0
                    conf_close = float(c_tf.iloc[tf_ptr]["close"])
                    confirmed_trades.append({
                        "Trade_ID": trade_id,
                        "Signal_Direction": "BUY" if pending["side"] == 1 else "SELL",
                        "Signal_Date": str(pd.Timestamp(pending["sig_start"]).date()),
                        "Signal_Start_Time": str(pd.Timestamp(pending["sig_start"]).time()),
                        "Signal_Available_Time": str(pd.Timestamp(pending["sig_avail"]).time()),
                        "Confirmation_Time": str(conf_time),
                        "Execution_Type": "DELAYED",
                        "Wait_Candles_Waited": pending["wc"],
                        "Waiting_Minutes": round(wait_min, 1),
                        "Signal_Open": pending["open_20"],
                        "Signal_High": pending["high_20"],
                        "Signal_Low": pending["low_20"],
                        "Signal_Close": pending["close_20"],
                        "Confirmation_Spot_Close": conf_close,
                        "Status": "CONFIRMED"
                    })
                    trade_id += 1
                    last_kept = pending["side"]
                    pending = None
                elif pending["wc"] >= W:
                    # Expired
                    pending = None
            tf_ptr += 1

        # Alternating filter
        if pending is not None and side == pending["side"]:
            pass  # refresh
        elif last_kept == side and pending is None:
            continue

        last_kept = side
        j0 = j0_arr[fp]
        st_now = dirs[j0] if j0 >= 0 else 0

        if pending is not None:
            # Superseded
            pending = None

        if st_now == side:
            # IMMEDIATE CONFIRMATION
            conf_time = pd.Timestamp(T20)
            conf_close = float(c_tf.iloc[j0]["close"]) if j0 >= 0 else close_20
            confirmed_trades.append({
                "Trade_ID": trade_id,
                "Signal_Direction": "BUY" if side == 1 else "SELL",
                "Signal_Date": str(pd.Timestamp(sig_start).date()),
                "Signal_Start_Time": str(pd.Timestamp(sig_start).time()),
                "Signal_Available_Time": str(pd.Timestamp(sig_avail).time()),
                "Confirmation_Time": str(conf_time),
                "Execution_Type": "IMMEDIATE",
                "Wait_Candles_Waited": 0,
                "Waiting_Minutes": 0.0,
                "Signal_Open": open_20,
                "Signal_High": high_20,
                "Signal_Low": low_20,
                "Signal_Close": close_20,
                "Confirmation_Spot_Close": conf_close,
                "Status": "CONFIRMED"
            })
            trade_id += 1
            last_kept = side
        elif W == 0:
            pass  # expired immediately
        else:
            pending = {
                "side": side,
                "open_time": T20,
                "wc": 0,
                "sig_start": sig_start,
                "sig_avail": sig_avail,
                "open_20": open_20,
                "high_20": high_20,
                "low_20": low_20,
                "close_20": close_20
            }

    # Resolve trailing pending
    while pending is not None and tf_ptr < n_tf:
        if c_tf_end[tf_ptr] > pending["open_time"]:
            pending["wc"] += 1
            st_c = dirs[tf_ptr]
            if st_c == pending["side"]:
                conf_time = pd.Timestamp(c_tf_end[tf_ptr])
                wait_min = (c_tf_end[tf_ptr] - pending["open_time"]) / 60000000000.0
                conf_close = float(c_tf.iloc[tf_ptr]["close"])
                confirmed_trades.append({
                    "Trade_ID": trade_id,
                    "Signal_Direction": "BUY" if pending["side"] == 1 else "SELL",
                    "Signal_Date": str(pd.Timestamp(pending["sig_start"]).date()),
                    "Signal_Start_Time": str(pd.Timestamp(pending["sig_start"]).time()),
                    "Signal_Available_Time": str(pd.Timestamp(pending["sig_avail"]).time()),
                    "Confirmation_Time": str(conf_time),
                    "Execution_Type": "DELAYED",
                    "Wait_Candles_Waited": pending["wc"],
                    "Waiting_Minutes": round(wait_min, 1),
                    "Signal_Open": pending["open_20"],
                    "Signal_High": pending["high_20"],
                    "Signal_Low": pending["low_20"],
                    "Signal_Close": pending["close_20"],
                    "Confirmation_Spot_Close": conf_close,
                    "Status": "CONFIRMED"
                })
                trade_id += 1
                last_kept = pending["side"]
                pending = None
            elif pending["wc"] >= W:
                pending = None
        tf_ptr += 1

    return pd.DataFrame(confirmed_trades)


def main():
    print("=" * 80)
    print("BUILDING MULTI-TAB EXCEL WORKBOOK FOR ALL 21 SELECTED SUPERTREND SETTINGS")
    print("=" * 80)

    t0 = time.time()
    print("Loading 1-minute stitched data ...")
    df1m = load_stitched_1m(DATA_PARQUET)
    c20 = build_candles(df1m, 20)
    fvg_i20, fvg_dir = detect_fvg_events(c20)
    print(f"Loaded 20M candles: {len(c20)} | Raw FVG events: {len(fvg_i20)}")

    wb = openpyxl.Workbook()
    wb.remove(wb.active)  # remove default sheet

    # Styling definitions
    font_title = Font(name="Calibri", size=14, bold=True, color="1B365D")
    font_subtitle = Font(name="Calibri", size=10, italic=True, color="555555")
    font_head = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_bold = Font(name="Calibri", size=11, bold=True)
    font_reg = Font(name="Calibri", size=11)

    fill_navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_blue_head = PatternFill(start_color="2B6CB0", end_color="2B6CB0", fill_type="solid")
    fill_zebra = PatternFill(start_color="F7FAFC", end_color="F7FAFC", fill_type="solid")
    fill_buy = PatternFill(start_color="E6FFFA", end_color="E6FFFA", fill_type="solid")
    fill_sell = PatternFill(start_color="FFF5F5", end_color="FFF5F5", fill_type="solid")

    align_center = Alignment(horizontal="center", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")
    align_right = Alignment(horizontal="right", vertical="center")

    thin_border = Border(
        left=Side(style="thin", color="E2E8F0"),
        right=Side(style="thin", color="E2E8F0"),
        top=Side(style="thin", color="E2E8F0"),
        bottom=Side(style="thin", color="E2E8F0")
    )

    # Pre-cache candles per timeframe
    tf_candles_cache = {}
    unique_tfs = sorted(list(set(s["tf"] for s in SELECTED_SETTINGS)))
    for tf in unique_tfs:
        print(f"Resampling {tf}M candles ...")
        tf_candles_cache[tf] = build_candles(df1m, tf)

    # 1. SUMMARY SHEET
    print("Building 'Summary' dashboard sheet ...")
    ws_sum = wb.create_sheet(title="Summary")
    ws_sum.views.sheetView[0].showGridLines = True

    ws_sum.cell(row=1, column=1, value="Multi-Timeframe Supertrend Strategy — Selected Settings Performance Summary").font = font_title
    ws_sum.cell(row=2, column=1, value="20-Minute FVG Trades with Supertrend Confirmation | Full History 2021–2026").font = font_subtitle

    sum_headers = [
        "Setting #", "Sheet Tab Name", "Timeframe", "ATR Length", "Multiplier", "Wait Window (Candles)",
        "Total Confirmed Trades", "Confirmed BUY", "Confirmed SELL", "Immediate Confirmed", "Delayed Confirmed",
        "Confirmation %", "Avg Waiting Delay (Min)", "Median Waiting Delay (Min)"
    ]
    for col_idx, h in enumerate(sum_headers, 1):
        cell = ws_sum.cell(row=4, column=col_idx, value=h)
        cell.font = font_head
        cell.fill = fill_navy
        cell.alignment = align_center
        cell.border = thin_border
    ws_sum.row_dimensions[4].height = 28

    summary_rows_data = []

    # 2. PROCESS EACH SETTING AND CREATE ITS SHEET
    for idx, cfg in enumerate(SELECTED_SETTINGS, 1):
        tf = cfg["tf"]
        ln = cfg["atr"]
        m = cfg["mult"]
        w = cfg["wait"]
        sheet_name = cfg["sheet"]

        print(f"Processing Setting {idx:2d}/21: {sheet_name} ...")
        c_tf = tf_candles_cache[tf]
        h = c_tf["high"].to_numpy()
        l = c_tf["low"].to_numpy()
        c = c_tf["close"].to_numpy()

        dirs = compute_supertrend_jit(h, l, c, ln, m)
        df_trades = simulate_and_extract_trades(fvg_i20, fvg_dir, c20, c_tf, dirs, w)

        c_tot = len(df_trades)
        cb = int((df_trades["Signal_Direction"] == "BUY").sum())
        cs = int((df_trades["Signal_Direction"] == "SELL").sum())
        imm = int((df_trades["Execution_Type"] == "IMMEDIATE").sum())
        del_c = c_tot - imm
        avg_del = float(df_trades["Waiting_Minutes"].mean()) if c_tot else 0.0
        med_del = float(df_trades["Waiting_Minutes"].median()) if c_tot else 0.0

        # Summary row
        sum_row = [
            idx, sheet_name, f"{tf}M", ln, m, w,
            c_tot, cb, cs, imm, del_c,
            f"{c_tot / 2262 * 100:.2f}%", round(avg_del, 1), round(med_del, 1)
        ]
        summary_rows_data.append(sum_row)

        # Create setting sheet
        ws = wb.create_sheet(title=sheet_name)
        ws.views.sheetView[0].showGridLines = True

        # Sheet Header Info
        ws.cell(row=1, column=1, value=f"20M FVG Trades — {sheet_name} (TF: {tf}M, ATR: {ln}, Mult: {m:.2f}, Wait: {w} candles)").font = font_title
        ws.cell(row=2, column=1, value=f"Total Confirmed Trades: {c_tot:,} | BUY: {cb:,} | SELL: {cs:,} | Immediate: {imm:,} | Delayed: {del_c:,} | Avg Delay: {avg_del:.1f} min").font = font_subtitle

        trade_headers = [
            "Trade ID", "Signal Date", "Signal Direction", "20M Signal Start Time", "20M Available Time",
            "Confirmation Time", "Execution Type", "Wait Candles Waited", "Waiting Minutes",
            "20M Open", "20M High", "20M Low", "20M Close", "Confirmation Spot Close", "Status"
        ]

        for c_idx, th in enumerate(trade_headers, 1):
            cell = ws.cell(row=4, column=c_idx, value=th)
            cell.font = font_head
            cell.fill = fill_blue_head
            cell.alignment = align_center
            cell.border = thin_border
        ws.row_dimensions[4].height = 26

        # Populate trades
        for r_idx, tr in df_trades.iterrows():
            row_num = r_idx + 5
            side = tr["Signal_Direction"]
            row_fill = fill_buy if side == "BUY" else fill_sell

            vals = [
                tr["Trade_ID"], tr["Signal_Date"], tr["Signal_Direction"], tr["Signal_Start_Time"], tr["Signal_Available_Time"],
                tr["Confirmation_Time"], tr["Execution_Type"], tr["Wait_Candles_Waited"], tr["Waiting_Minutes"],
                tr["Signal_Open"], tr["Signal_High"], tr["Signal_Low"], tr["Signal_Close"], tr["Confirmation_Spot_Close"], tr["Status"]
            ]
            for col_idx, val in enumerate(vals, 1):
                c = ws.cell(row=row_num, column=col_idx, value=val)
                c.font = font_reg
                c.border = thin_border
                if col_idx in [1, 2, 7, 8, 15]:
                    c.alignment = align_center
                elif col_idx in [3, 4, 5, 6]:
                    c.alignment = align_center
                    if col_idx == 3:
                        c.fill = row_fill
                        c.font = font_bold
                else:
                    c.alignment = align_right

            ws.row_dimensions[row_num].height = 19

        # Auto-fit columns and freeze panes
        ws.freeze_panes = "A5"
        for col in ws.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = max(max_len + 3, 11)

    # Populate Summary Sheet rows
    for r_idx, sdata in enumerate(summary_rows_data, 5):
        for c_idx, val in enumerate(sdata, 1):
            c = ws_sum.cell(row=r_idx, column=c_idx, value=val)
            c.font = font_reg
            c.border = thin_border
            if c_idx in [1, 3, 4, 5, 6]:
                c.alignment = align_center
            elif c_idx == 2:
                c.alignment = align_left
                c.font = font_bold
            else:
                c.alignment = align_right
        ws_sum.row_dimensions[r_idx].height = 20

    ws_sum.freeze_panes = "A5"
    for col in ws_sum.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_sum.column_dimensions[col_letter].width = max(max_len + 3, 12)

    print(f"\nSaving multi-tab workbook to {OUT_XLSX} ...")
    wb.save(OUT_XLSX)
    print(f"SUCCESS: Saved {len(SELECTED_SETTINGS)} setting sheets in {OUT_XLSX} ({time.time()-t0:.1f}s total)!")


if __name__ == "__main__":
    main()
