#!/usr/bin/env python3
"""
generate_fvg_signals_till_nov.py
--------------------------------
Generates the complete "Signals Only" workbook for all 10 best timeframe settings
available in fvg_best_timeframe_spread_backtest_with_hawkes_2021_2026.xlsx,
extended fully through November 2026.

Contains:
1. Summary Dashboard comparing all 10 settings through November 2026.
2. 10 Dedicated Sheets for each timeframe's confirmed signals (3M to 15M).
3. All 20M Raw Signals reference sheet.

For every signal:
- Trade # / Signal ID
- Signal Date
- Signal Direction (BUY / SELL)
- 20M Signal Start Time
- 20M Available Time (20M Candle End)
- Confirmation Time (Exact Supertrend confirmation timestamp)
- Execution Type (IMMEDIATE vs DELAYED)
- Wait Candles Waited & Waiting Minutes
- 20M Candle Open, High, Low, Close
- Confirmation Spot Close
- Raw Exit Time (reversal exit from 20 min raw signals.xlsx)
- Exit Signal Direction & Exit Raw Signal Name
- Raw Exit Spot Price
- Duration (Hours)
- Spot PnL Points & Outcome (WIN / LOSS)
- Hawkes 15M Model Features (-1 candle rule: intensity_score, hawkes_intensity,
  normalized_intensity, breakout, breakdown, momentum_burst)
"""

import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from nifty_resample_engine import build_candles, load_stitched_1m
from backtester import detect_fvg_events

BASE = Path(r"E:\strategy testing\20 min st optimization")
DATA_PARQUET = BASE / "NIFTY_1M_STITCHED_2021_2026.parquet"
RAW_SIGNALS_FILE = BASE / "20 min raw signals.xlsx"
HAWKES_CSV = Path(r"E:\strategy testing\backtest_hawkes_NIFTY_NIFTY_SPOT_15M_2021_TO_LATEST.csv")
OUT_XLSX = BASE / "fvg_signals_only_best_timeframes_till_nov_2026.xlsx"

# The 10 Best Timeframe Settings from fvg_best_timeframe_spread_backtest_with_hawkes_2021_2026.xlsx
BEST_SETTINGS = [
    {"tf": 3,  "atr": 15, "mult": 4.75, "wait": 4, "sheet": "3M ATR15 M4.75 W4", "name": "3M (ATR 15, Mult 4.75, Wait 4)"},
    {"tf": 4,  "atr": 13, "mult": 4.50, "wait": 7, "sheet": "4M ATR13 M4.50 W7", "name": "4M (ATR 13, Mult 4.50, Wait 7)"},
    {"tf": 5,  "atr": 5,  "mult": 4.50, "wait": 5, "sheet": "5M ATR5 M4.50 W5",  "name": "5M (ATR 5, Mult 4.50, Wait 5)"},
    {"tf": 7,  "atr": 13, "mult": 3.50, "wait": 5, "sheet": "7M ATR13 M3.50 W5", "name": "7M (ATR 13, Mult 3.50, Wait 5)"},
    {"tf": 8,  "atr": 11, "mult": 3.00, "wait": 3, "sheet": "8M ATR11 M3.00 W3", "name": "8M (ATR 11, Mult 3.00, Wait 3)"},
    {"tf": 9,  "atr": 7,  "mult": 2.75, "wait": 8, "sheet": "9M ATR7 M2.75 W8",  "name": "9M (ATR 7, Mult 2.75, Wait 8)"},
    {"tf": 10, "atr": 9,  "mult": 2.50, "wait": 4, "sheet": "10M ATR9 M2.50 W4", "name": "10M (ATR 9, Mult 2.50, Wait 4)"},
    {"tf": 11, "atr": 15, "mult": 2.50, "wait": 4, "sheet": "11M ATR15 M2.50 W4","name": "11M (ATR 15, Mult 2.50, Wait 4)"},
    {"tf": 13, "atr": 20, "mult": 2.00, "wait": 2, "sheet": "13M ATR20 M2.00 W2","name": "13M (ATR 20, Mult 2.00, Wait 2)"},
    {"tf": 15, "atr": 30, "mult": 2.25, "wait": 5, "sheet": "15M ATR30 M2.25 W5","name": "15M (ATR 30, Mult 2.25, Wait 5)"},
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

        while tf_ptr < n_tf and c_tf_end[tf_ptr] < T20:
            if pending is not None and c_tf_end[tf_ptr] > pending["open_time"]:
                pending["wc"] += 1
                st_c = dirs[tf_ptr]
                if st_c == pending["side"]:
                    conf_time = pd.Timestamp(c_tf_end[tf_ptr])
                    wait_min = (c_tf_end[tf_ptr] - pending["open_time"]) / 60000000000.0
                    conf_close = float(c_tf.iloc[tf_ptr]["close"])
                    confirmed_trades.append({
                        "Trade_ID": trade_id,
                        "Signal_Date": conf_time.strftime("%Y-%m-%d"),
                        "Signal_Direction": "BUY" if pending["side"] == 1 else "SELL",
                        "Signal_Start_Time": pending["sig_start"].strftime("%H:%M:%S"),
                        "Signal_Available_Time": pending["sig_avail"].strftime("%H:%M:%S"),
                        "Confirmation_Time": conf_time,
                        "Execution_Type": "DELAYED",
                        "Wait_Candles_Waited": pending["wc"],
                        "Waiting_Minutes": round(wait_min, 1),
                        "20M_Open": pending["open_20"],
                        "20M_High": pending["high_20"],
                        "20M_Low": pending["low_20"],
                        "20M_Close": pending["close_20"],
                        "Confirmation_Spot_Close": conf_close,
                        "Status": "CONFIRMED"
                    })
                    trade_id += 1
                    last_kept = pending["side"]
                    pending = None
                elif pending["wc"] >= W:
                    pending = None
            tf_ptr += 1

        j0 = int(j0_arr[fp])
        if j0 < 0:
            continue
        if c_tf_end[j0] > T20:
            j0 -= 1

        st_imm = int(dirs[j0]) if j0 >= 0 else 0

        if st_imm == side:
            conf_time = sig_avail
            conf_close = float(c_tf.iloc[j0]["close"]) if j0 >= 0 else close_20
            confirmed_trades.append({
                "Trade_ID": trade_id,
                "Signal_Date": conf_time.strftime("%Y-%m-%d"),
                "Signal_Direction": "BUY" if side == 1 else "SELL",
                "Signal_Start_Time": sig_start.strftime("%H:%M:%S"),
                "Signal_Available_Time": sig_avail.strftime("%H:%M:%S"),
                "Confirmation_Time": conf_time,
                "Execution_Type": "IMMEDIATE",
                "Wait_Candles_Waited": 0,
                "Waiting_Minutes": 0.0,
                "20M_Open": open_20,
                "20M_High": high_20,
                "20M_Low": low_20,
                "20M_Close": close_20,
                "Confirmation_Spot_Close": conf_close,
                "Status": "CONFIRMED"
            })
            trade_id += 1
            last_kept = side
            pending = None
        else:
            if W > 0:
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
            else:
                pending = None

    while tf_ptr < n_tf:
        if pending is not None and c_tf_end[tf_ptr] > pending["open_time"]:
            pending["wc"] += 1
            st_c = dirs[tf_ptr]
            if st_c == pending["side"]:
                conf_time = pd.Timestamp(c_tf_end[tf_ptr])
                wait_min = (c_tf_end[tf_ptr] - pending["open_time"]) / 60000000000.0
                conf_close = float(c_tf.iloc[tf_ptr]["close"])
                confirmed_trades.append({
                    "Trade_ID": trade_id,
                    "Signal_Date": conf_time.strftime("%Y-%m-%d"),
                    "Signal_Direction": "BUY" if pending["side"] == 1 else "SELL",
                    "Signal_Start_Time": pending["sig_start"].strftime("%H:%M:%S"),
                    "Signal_Available_Time": pending["sig_avail"].strftime("%H:%M:%S"),
                    "Confirmation_Time": conf_time,
                    "Execution_Type": "DELAYED",
                    "Wait_Candles_Waited": pending["wc"],
                    "Waiting_Minutes": round(wait_min, 1),
                    "20M_Open": pending["open_20"],
                    "20M_High": pending["high_20"],
                    "20M_Low": pending["low_20"],
                    "20M_Close": pending["close_20"],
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


def load_raw_signals():
    print(f"Loading raw exit signals from {RAW_SIGNALS_FILE.name} ...")
    raw_df = pd.read_excel(RAW_SIGNALS_FILE)
    raw_df['dt'] = pd.to_datetime(raw_df['Date and time'])
    raw_df['dir'] = raw_df['Type'].map({'Entry long': 'BUY', 'Entry short': 'SELL'})
    raw_df = raw_df.sort_values('dt').reset_index(drop=True)
    raw_sell = raw_df[raw_df['dir'] == 'SELL'][['dt', 'Signal', 'Price']].reset_index(drop=True)
    raw_buy = raw_df[raw_df['dir'] == 'BUY'][['dt', 'Signal', 'Price']].reset_index(drop=True)
    print(f"Loaded {len(raw_df):,} raw signals ({len(raw_sell)} SELL, {len(raw_buy)} BUY).")
    return raw_df, raw_sell, raw_buy


def get_raw_exit(sig_dir: str, conf_dt: datetime, raw_sell: pd.DataFrame, raw_buy: pd.DataFrame):
    src = raw_sell if sig_dir == 'BUY' else raw_buy
    m = src[src['dt'] > conf_dt]
    if not m.empty:
        r = m.iloc[0]
        return r['dt'], float(r['Price']), str(r['Signal'])
    return None, None, None


def load_hawkes_model():
    print(f"Loading Hawkes 15M features from {HAWKES_CSV.name} ...")
    df_h = pd.read_csv(HAWKES_CSV)
    df_h['dt'] = pd.to_datetime(df_h['datetime'])
    df_h = df_h.sort_values('dt').drop_duplicates('dt').set_index('dt')
    print(f"Loaded Hawkes 15M table: {len(df_h):,} bars ({df_h.index[0]} to {df_h.index[-1]}).")
    return df_h


def get_hawkes_features(conf_dt: pd.Timestamp, df_h: pd.DataFrame):
    m = conf_dt.minute - (conf_dt.minute % 15)
    candle_15m = conf_dt.replace(minute=m, second=0, microsecond=0)
    
    # -1 candle rule: model value is from previous 15M candle
    hawkes_time = candle_15m - timedelta(minutes=15)
    
    # Try exact match, otherwise latest available prior to or equal to hawkes_time
    if hawkes_time in df_h.index:
        row = df_h.loc[hawkes_time]
        return (hawkes_time,
                float(row.get('intensity_score', 0)),
                float(row.get('hawkes_intensity', 0)),
                float(row.get('normalized_intensity', 0)),
                int(row.get('breakout', 0)),
                int(row.get('breakdown', 0)),
                int(row.get('momentum_burst', 0)))
    
    prior = df_h.loc[:hawkes_time]
    if not prior.empty:
        row = prior.iloc[-1]
        return (prior.index[-1],
                float(row.get('intensity_score', 0)),
                float(row.get('hawkes_intensity', 0)),
                float(row.get('normalized_intensity', 0)),
                int(row.get('breakout', 0)),
                int(row.get('breakdown', 0)),
                int(row.get('momentum_burst', 0)))
    
    return None, None, None, None, None, None, None


def main():
    print("=" * 85)
    print("GENERATING FVG SIGNALS WORKBOOK FOR ALL 10 BEST TIMEFRAMES TILL NOV 2026")
    print("=" * 85)
    t0 = time.time()

    print("Loading 1-minute stitched data ...")
    df1m = load_stitched_1m(DATA_PARQUET)
    print(f"Stitched 1M dataset: {df1m.index[0]} to {df1m.index[-1]} ({len(df1m):,} rows)")

    c20 = build_candles(df1m, 20)
    fvg_i20, fvg_dir = detect_fvg_events(c20)
    print(f"Built 20M candles: {len(c20):,} | Total FVG events: {len(fvg_i20):,}")

    raw_df, raw_sell, raw_buy = load_raw_signals()
    df_hawkes = load_hawkes_model()

    # Pre-cache candles per timeframe
    tf_candles_cache = {}
    unique_tfs = sorted(list(set(s["tf"] for s in BEST_SETTINGS)))
    for tf in unique_tfs:
        print(f"Resampling {tf}M candles ...")
        tf_candles_cache[tf] = build_candles(df1m, tf)

    wb = openpyxl.Workbook()
    wb.remove(wb.active)  # Remove default sheet

    # Styles
    font_title = Font(name="Calibri", size=13, bold=True, color="1B365D")
    font_sub = Font(name="Calibri", size=10, italic=True, color="555555")
    font_head = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_bold = Font(name="Calibri", size=10, bold=True)
    font_reg = Font(name="Calibri", size=10)
    font_win = Font(name="Calibri", size=10, bold=True, color="007A3D")
    font_loss = Font(name="Calibri", size=10, bold=True, color="C00000")

    fill_navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_blue_head = PatternFill(start_color="2B6CB0", end_color="2B6CB0", fill_type="solid")
    fill_zebra = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    fill_buy = PatternFill(start_color="E6FFFA", end_color="E6FFFA", fill_type="solid")
    fill_sell = PatternFill(start_color="FFF5F5", end_color="FFF5F5", fill_type="solid")
    fill_summary_hdr = PatternFill(start_color="1A365D", end_color="1A365D", fill_type="solid")

    align_center = Alignment(horizontal="center", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")
    align_right = Alignment(horizontal="right", vertical="center")

    thin_border = Border(
        left=Side(style="thin", color="E2E8F0"),
        right=Side(style="thin", color="E2E8F0"),
        top=Side(style="thin", color="E2E8F0"),
        bottom=Side(style="thin", color="E2E8F0")
    )

    summary_records = []

    # Process each of the 10 best settings
    for idx, cfg in enumerate(BEST_SETTINGS, 1):
        tf = cfg["tf"]
        ln = cfg["atr"]
        m = cfg["mult"]
        w = cfg["wait"]
        sheet_name = cfg["sheet"]
        name_desc = cfg["name"]

        print(f"\n[{idx}/10] Processing {sheet_name} ...")
        c_tf = tf_candles_cache[tf]
        h = c_tf["high"].to_numpy()
        l = c_tf["low"].to_numpy()
        c = c_tf["close"].to_numpy()

        dirs = compute_supertrend_jit(h, l, c, ln, m)
        df_conf = simulate_and_extract_trades(fvg_i20, fvg_dir, c20, c_tf, dirs, w)
        print(f"  -> Confirmed Trades: {len(df_conf):,} (Latest: {df_conf['Confirmation_Time'].max()})")

        # Enrich with Raw Exit & Hawkes Features
        rows_data = []
        for _, row in df_conf.iterrows():
            t_id = row['Trade_ID']
            s_date = row['Signal_Date']
            s_dir = row['Signal_Direction']
            s_start = row['Signal_Start_Time']
            s_avail = row['Signal_Available_Time']
            conf_dt = pd.to_datetime(row['Confirmation_Time'])
            exec_type = row['Execution_Type']
            wc = row['Wait_Candles_Waited']
            w_min = row['Waiting_Minutes']
            c_open = row['20M_Open']
            c_high = row['20M_High']
            c_low = row['20M_Low']
            c_close = row['20M_Close']
            conf_close = row['Confirmation_Spot_Close']

            # Raw Exit
            exit_dt, exit_spot, exit_name = get_raw_exit(s_dir, conf_dt, raw_sell, raw_buy)
            exit_dir = "SELL" if s_dir == "BUY" else "BUY"
            
            if exit_dt is not None and pd.notna(exit_spot):
                duration_hrs = round((exit_dt - conf_dt).total_seconds() / 3600.0, 2)
                if s_dir == "BUY":
                    pnl_pts = round(exit_spot - conf_close, 2)
                else:
                    pnl_pts = round(conf_close - exit_spot, 2)
                outcome = "WIN" if pnl_pts > 0 else "LOSS"
                exit_dt_str = exit_dt.strftime("%Y-%m-%d %H:%M:%S")
            else:
                duration_hrs = None
                pnl_pts = None
                outcome = "OPEN"
                exit_dt_str = "PENDING_EXIT"
                exit_spot = None
                exit_name = None

            # Hawkes Features
            hk_dt, hk_score, hk_int, hk_norm, hk_bo, hk_bd, hk_mb = get_hawkes_features(conf_dt, df_hawkes)
            hk_dt_str = hk_dt.strftime("%Y-%m-%d %H:%M:%S") if hk_dt is not None else None

            rows_data.append([
                t_id, s_date, s_dir, s_start, s_avail, conf_dt.strftime("%Y-%m-%d %H:%M:%S"),
                exec_type, wc, w_min, c_open, c_high, c_low, c_close, conf_close,
                exit_dt_str, exit_dir if exit_dt else None, exit_name, exit_spot,
                duration_hrs, pnl_pts, outcome,
                hk_dt_str, hk_score, hk_int, hk_norm, hk_bo, hk_bd, hk_mb
            ])

        # Create setting sheet
        ws = wb.create_sheet(title=sheet_name)
        ws.views.sheetView[0].showGridLines = True

        ws.cell(row=1, column=1, value=f"{name_desc} — All Confirmed FVG Signals (2021 to Nov 2026)").font = font_title
        ws.cell(row=2, column=1, value=f"Total Confirmed Signals: {len(rows_data):,} | Supertrend Filtered Signals Only (Pure Signals for Option Backtesting)").font = font_sub

        headers = [
            "Trade #", "Signal Date", "Direction", "20M Start Time", "20M Avail Time", "ST Conf Time",
            "Exec Type", "Wait Candles", "Wait Mins", "20M Open", "20M High", "20M Low", "20M Close",
            "Conf Spot Close", "Raw Exit Time", "Exit Direction", "Exit Raw Signal", "Raw Exit Spot",
            "Duration (Hrs)", "Spot PnL Points", "Trade Outcome",
            "Hawkes 15M Time", "Hawkes Score", "Hawkes Intensity", "Hawkes Norm Intensity",
            "Breakout", "Breakdown", "Momentum Burst"
        ]

        for col_idx, h in enumerate(headers, 1):
            cell = ws.cell(row=4, column=col_idx, value=h)
            cell.font = font_head
            cell.fill = fill_blue_head
            cell.alignment = align_center
            cell.border = thin_border
        ws.row_dimensions[4].height = 25

        # Write data rows
        wins = 0
        losses = 0
        tot_pts = 0.0

        for r_idx, r_val in enumerate(rows_data, 5):
            ws.row_dimensions[r_idx].height = 19
            is_even = (r_idx % 2 == 0)
            s_dir = r_val[2]
            outcome = r_val[20]
            pnl = r_val[19]

            if outcome == "WIN":
                wins += 1
                if pnl: tot_pts += pnl
            elif outcome == "LOSS":
                losses += 1
                if pnl: tot_pts += pnl

            for c_idx, val in enumerate(r_val, 1):
                cell = ws.cell(row=r_idx, column=c_idx, value=val)
                cell.font = font_reg
                cell.border = thin_border

                if c_idx == 3:  # Direction
                    cell.alignment = align_center
                    cell.fill = fill_buy if val == "BUY" else fill_sell
                    cell.font = font_bold
                elif c_idx == 21:  # Outcome
                    cell.alignment = align_center
                    if val == "WIN":
                        cell.font = font_win
                    elif val == "LOSS":
                        cell.font = font_loss
                    else:
                        cell.font = font_bold
                elif c_idx in [1, 7, 8]:
                    cell.alignment = align_center
                elif c_idx in [2, 4, 5, 6, 15, 22]:
                    cell.alignment = align_center
                elif c_idx in [9, 10, 11, 12, 13, 14, 18, 19, 20, 23, 24, 25, 26, 27, 28]:
                    cell.alignment = align_right
                    if c_idx in [10, 11, 12, 13, 14, 18, 20]:
                        cell.number_format = "#,##0.00"
                    elif c_idx in [24, 25]:
                        cell.number_format = "0.0000"
                    elif c_idx in [9, 19]:
                        cell.number_format = "0.0"
                else:
                    cell.alignment = align_left

                if cell.fill.fill_type is None and is_even:
                    cell.fill = fill_zebra

        # Auto-fit columns
        for col in ws.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = max(max_len + 3, 11)

        # Record summary metrics
        tot_closed = wins + losses
        wr = (wins / tot_closed * 100.0) if tot_closed > 0 else 0.0
        exp = (tot_pts / tot_closed) if tot_closed > 0 else 0.0

        summary_records.append({
            "Setting #": idx,
            "Sheet Name": sheet_name,
            "Timeframe": f"{tf}M",
            "ATR Length": ln,
            "Multiplier": m,
            "Wait Candles": w,
            "Total Confirmed Signals": len(rows_data),
            "Closed Trades": tot_closed,
            "Spot Win Rate (%)": round(wr, 1),
            "Total Spot Points": round(tot_pts, 1),
            "Expectancy (Pts/Trade)": round(exp, 1),
            "BUY Signals": sum(1 for r in rows_data if r[2] == "BUY"),
            "SELL Signals": sum(1 for r in rows_data if r[2] == "SELL"),
            "Immediate Confirmed": sum(1 for r in rows_data if r[6] == "IMMEDIATE"),
            "Delayed Confirmed": sum(1 for r in rows_data if r[6] == "DELAYED"),
            "First Signal Date": rows_data[0][1] if rows_data else "",
            "Latest Signal Date": rows_data[-1][1] if rows_data else ""
        })

    # Summary Dashboard Sheet
    print("\nBuilding 'Summary_Dashboard' sheet ...")
    ws_sum = wb.create_sheet(title="Summary_Dashboard", index=0)
    ws_sum.views.sheetView[0].showGridLines = True

    ws_sum.cell(row=1, column=1, value="Multi-Timeframe Supertrend Strategy — Best 10 Timeframe Settings Signals Summary").font = font_title
    ws_sum.cell(row=2, column=1, value="Complete Confirmed Signals Log (2021 to November 2026) | Ready for Option Backtesting").font = font_sub

    sum_df = pd.DataFrame(summary_records)
    sum_headers = list(sum_df.columns)

    for col_idx, h in enumerate(sum_headers, 1):
        cell = ws_sum.cell(row=4, column=col_idx, value=h)
        cell.font = font_head
        cell.fill = fill_summary_hdr
        cell.alignment = align_center
        cell.border = thin_border
    ws_sum.row_dimensions[4].height = 28

    for r_idx, row_dict in enumerate(summary_records, 5):
        ws_sum.row_dimensions[r_idx].height = 20
        is_even = (r_idx % 2 == 0)
        for c_idx, h in enumerate(sum_headers, 1):
            val = row_dict[h]
            cell = ws_sum.cell(row=r_idx, column=c_idx, value=val)
            cell.font = font_reg
            cell.border = thin_border

            if c_idx in [1, 3, 4, 5, 6, 16, 17]:
                cell.alignment = align_center
            elif c_idx in [2]:
                cell.alignment = align_left
                cell.font = font_bold
            else:
                cell.alignment = align_right
                if c_idx in [9, 10, 11]:
                    cell.number_format = "#,##0.0"
                elif c_idx in [7, 8, 12, 13, 14, 15]:
                    cell.number_format = "#,##0"

            if is_even:
                cell.fill = fill_zebra

    for col in ws_sum.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_sum.column_dimensions[col_letter].width = max(max_len + 3, 12)

    # Sheet: All 20M Raw Signals Reference
    print("Building 'All_20M_Raw_Signals' sheet ...")
    ws_raw = wb.create_sheet(title="All_20M_Raw_Signals")
    ws_raw.views.sheetView[0].showGridLines = True

    ws_raw.cell(row=1, column=1, value="20-Minute Raw Signals (Unfiltered FVG Baseline — 2021 to Nov 2026)").font = font_title
    ws_raw.cell(row=2, column=1, value=f"Total Raw Signals: {len(raw_df):,} | Extracted from '20 min raw signals.xlsx'").font = font_sub

    raw_headers = ["Raw Trade #", "Date & Time", "Signal Type", "Direction", "Spot Price", "Return %", "Duration (Bars)"]
    for col_idx, h in enumerate(raw_headers, 1):
        cell = ws_raw.cell(row=4, column=col_idx, value=h)
        cell.font = font_head
        cell.fill = fill_navy
        cell.alignment = align_center
        cell.border = thin_border
    ws_raw.row_dimensions[4].height = 25

    for r_idx, (_, r) in enumerate(raw_df.iterrows(), 5):
        ws_raw.row_dimensions[r_idx].height = 18
        is_even = (r_idx % 2 == 0)
        vals = [
            int(r['Trade number']),
            pd.to_datetime(r['Date and time']).strftime("%Y-%m-%d %H:%M:%S"),
            str(r['Signal']),
            str(r['dir']),
            float(r['Price']),
            float(r.get('Return %', 0.0)),
            int(r.get('Duration (bars)', 0))
        ]
        for c_idx, val in enumerate(vals, 1):
            cell = ws_raw.cell(row=r_idx, column=c_idx, value=val)
            cell.font = font_reg
            cell.border = thin_border
            if c_idx == 4:
                cell.alignment = align_center
                cell.fill = fill_buy if val == "BUY" else fill_sell
                cell.font = font_bold
            elif c_idx in [1, 2]:
                cell.alignment = align_center
            elif c_idx in [5, 6]:
                cell.alignment = align_right
                cell.number_format = "#,##0.00"
            else:
                cell.alignment = align_right
            if cell.fill.fill_type is None and is_even:
                cell.fill = fill_zebra

    for col in ws_raw.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws_raw.column_dimensions[col_letter].width = max(max_len + 3, 12)

    # Save final workbook
    print(f"\nSaving finalized workbook to: {OUT_XLSX.name} ...")
    wb.save(OUT_XLSX)
    print(f"SUCCESS! Created '{OUT_XLSX.name}' in {round(time.time() - t0, 1)}s.")


if __name__ == "__main__":
    main()
