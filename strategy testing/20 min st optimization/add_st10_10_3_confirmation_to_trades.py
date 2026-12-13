#!/usr/bin/env python3
"""
add_st10_10_3_confirmation_to_trades.py
---------------------------------------
For each of the three TradingView-exported workbooks:
  - 20 Min 1 Signal Trades.xlsx
  - 20 Min 2 Signal Trades.xlsx
  - 20 Min 3 Signal Trades.xlsx

Computes 10M Supertrend (ATR=10, Mult=3.0, Max Wait=4 candles) confirmation
using TradingView-style 10M candles from NIFTY_1M_STITCHED_2021_2026.parquet,
and finds the Raw Exit Time (first opposite-direction raw signal from
20 Min 1 Signal Trades.xlsx strictly after Confirmation_Time).

Saves output workbooks as:
  - 20 Min 1 Signal Trades_ST10_10_3_Confirmed.xlsx
  - 20 Min 2 Signal Trades_ST10_10_3_Confirmed.xlsx
  - 20 Min 3 Signal Trades_ST10_10_3_Confirmed.xlsx
"""

from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from nifty_resample_engine import load_stitched_1m
from tv_lastcandle_compare import build_candles_tv
from supertrend import supertrend_vectorized

BASE = Path(r"E:\strategy testing\20 min st optimization")
PARQUET_PATH = BASE / "NIFTY_1M_STITCHED_2021_2026.parquet"

FILES = [
    "20 Min 1 Signal Trades.xlsx",
    "20 Min 2 Signal Trades.xlsx",
    "20 Min 3 Signal Trades.xlsx",
]

ST_TF = 10
ST_ATR = 10
ST_MULT = 3.0
MAX_WAIT = 4


def get_20m_avail_time(sig_start: pd.Timestamp) -> pd.Timestamp:
    """20M bar close time in TradingView (14:55 tail candle closes at 15:30)."""
    if sig_start.hour == 14 and sig_start.minute == 55:
        return sig_start.replace(hour=15, minute=30, second=0, microsecond=0)
    return sig_start + pd.Timedelta(minutes=20)


def load_raw_exit_lookup(file1: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load all alternating 20M raw signals from 20 Min 1 Signal Trades.xlsx."""
    df = pd.read_excel(file1, sheet_name="Trades")
    entries = df[df["Type"].astype(str).str.startswith("Entry")].copy()
    entries["dt"] = pd.to_datetime(entries["Date and time"])
    entries["dir"] = entries["Type"].map({"Entry long": "BUY", "Entry short": "SELL"})
    entries = entries.sort_values("dt").reset_index(drop=True)
    raw_sell = entries[entries["dir"] == "SELL"][["dt", "Signal", "Price"]].reset_index(drop=True)
    raw_buy = entries[entries["dir"] == "BUY"][["dt", "Signal", "Price"]].reset_index(drop=True)
    return raw_buy, raw_sell


def main() -> None:
    t0 = time.time()
    print(f"Loading 1M data from {PARQUET_PATH.name} ...")
    df1m = load_stitched_1m(PARQUET_PATH)
    data_min = df1m.index.min()
    data_max = df1m.index.max()
    print(f"1M range: {data_min} to {data_max} ({len(df1m):,} rows)")

    print(f"Building TradingView-style {ST_TF}M candles and computing ST({ST_ATR}, {ST_MULT}) ...")
    c10 = build_candles_tv(df1m, ST_TF)
    # Fix 15:15 merged tail candle's bucket_end to 15:30 for exact display
    c10_end = c10["bucket_end"].copy()
    is_tail = (c10.index.hour == 15) & (c10.index.minute == 15)
    c10_end[is_tail] = c10.index[is_tail] + pd.Timedelta(minutes=15)
    c10["bucket_end_actual"] = c10_end

    _, dirs = supertrend_vectorized(
        c10["high"].to_numpy(),
        c10["low"].to_numpy(),
        c10["close"].to_numpy(),
        ST_ATR,
        ST_MULT,
    )
    c10_end_np = c10["bucket_end_actual"].to_numpy()
    n_c10 = len(c10_end_np)
    print(f"Built {n_c10:,} {ST_TF}M candles.")

    raw_buy, raw_sell = load_raw_exit_lookup(BASE / "20 Min 1 Signal Trades.xlsx")
    raw_buy_dts = raw_buy["dt"].to_numpy()
    raw_sell_dts = raw_sell["dt"].to_numpy()
    print(f"Loaded raw exit lookup: {len(raw_buy):,} BUY, {len(raw_sell):,} SELL.")

    # Styling for new columns
    font_header = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_reg = Font(name="Calibri", size=11)
    fill_header = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    fill_conf = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    fill_unconf = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
    thin_side = Side(style="thin", color="D9D9D9")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    new_headers = [
        "Signal_Available_Time",
        "ST_10_10_3_Status",
        "Confirmation_Time",
        "Execution_Type",
        "Wait_Candles",
        "Raw_Exit_Time",
        "Raw_Exit_Signal",
        "Raw_Exit_Price",
    ]

    for fname in FILES:
        in_path = BASE / fname
        out_path = BASE / fname.replace(".xlsx", "_ST10_10_3_Confirmed.xlsx")
        print(f"\nProcessing {fname} -> {out_path.name} ...")

        wb = openpyxl.load_workbook(in_path)
        ws = wb["Trades"]

        header_row = [cell.value for cell in ws[1]]
        col_type = header_row.index("Type") + 1
        col_dt = header_row.index("Date and time") + 1

        start_col = ws.max_column + 1
        for offset, h_name in enumerate(new_headers):
            c = ws.cell(row=1, column=start_col + offset, value=h_name)
            c.font = font_header
            c.fill = fill_header
            c.alignment = Alignment(horizontal="center", vertical="center")
            c.border = border

        stats = {"CONFIRMED": 0, "IMMEDIATE": 0, "DELAYED": 0, "UNCONFIRMED": 0, "NO_1M_DATA": 0}

        for r in range(2, ws.max_row + 1):
            t_val = str(ws.cell(row=r, column=col_type).value or "").strip()
            if not t_val.startswith("Entry"):
                continue

            dt_raw = ws.cell(row=r, column=col_dt).value
            sig_start = pd.Timestamp(dt_raw)
            sig_avail = get_20m_avail_time(sig_start)
            side = 1 if "long" in t_val.lower() else -1

            if sig_avail < data_min or sig_avail > data_max + pd.Timedelta(minutes=1):
                vals = [sig_avail.to_pydatetime(), "NO_1M_DATA", None, None, None, None, None, None]
                stats["NO_1M_DATA"] += 1
            else:
                sig_avail_np = np.datetime64(sig_avail)
                j0 = int(np.searchsorted(c10_end_np, sig_avail_np, side="left")) - 1

                conf_time = None
                exec_type = None
                wait_c = None

                if j0 >= 0 and dirs[j0] == side:
                    conf_time = sig_avail
                    exec_type = "IMMEDIATE"
                    wait_c = 0
                else:
                    for step in range(1, MAX_WAIT + 1):
                        idx = j0 + step
                        if idx >= n_c10:
                            break
                        if dirs[idx] == side:
                            conf_time = pd.Timestamp(c10_end_np[idx])
                            exec_type = "DELAYED"
                            wait_c = step
                            break

                if conf_time is not None:
                    stats["CONFIRMED"] += 1
                    stats[exec_type] += 1
                    # Find first opposite raw signal strictly after conf_time
                    target_dts = raw_sell_dts if side == 1 else raw_buy_dts
                    target_df = raw_sell if side == 1 else raw_buy
                    ex_idx = int(np.searchsorted(target_dts, np.datetime64(conf_time), side="right"))
                    if ex_idx < len(target_df):
                        ex_row = target_df.iloc[ex_idx]
                        ex_time = pd.Timestamp(ex_row["dt"]).to_pydatetime()
                        ex_sig = str(ex_row["Signal"])
                        ex_price = float(ex_row["Price"])
                    else:
                        ex_time, ex_sig, ex_price = "Open", "Open", None

                    vals = [
                        sig_avail.to_pydatetime(),
                        "CONFIRMED",
                        conf_time.to_pydatetime(),
                        exec_type,
                        wait_c,
                        ex_time,
                        ex_sig,
                        ex_price,
                    ]
                else:
                    stats["UNCONFIRMED"] += 1
                    vals = [
                        sig_avail.to_pydatetime(),
                        "UNCONFIRMED",
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    ]

            row_fill = fill_conf if vals[1] == "CONFIRMED" else (fill_unconf if vals[1] == "UNCONFIRMED" else None)
            for offset, v in enumerate(vals):
                cell = ws.cell(row=r, column=start_col + offset, value=v)
                cell.font = font_reg
                cell.border = border
                if row_fill is not None:
                    cell.fill = row_fill
                if isinstance(v, (pd.Timestamp,)) or hasattr(v, "strftime"):
                    cell.number_format = "yyyy-mm-dd hh:mm:ss"

        for offset, h_name in enumerate(new_headers):
            col_letter = get_column_letter(start_col + offset)
            ws.column_dimensions[col_letter].width = max(18, len(h_name) + 4)

        wb.save(out_path)
        total_entries = stats["CONFIRMED"] + stats["UNCONFIRMED"] + stats["NO_1M_DATA"]
        pct = (100.0 * stats["CONFIRMED"] / total_entries) if total_entries else 0.0
        print(
            f"  Saved {out_path.name} | Entries={total_entries} | "
            f"Confirmed={stats['CONFIRMED']} ({pct:.1f}%) "
            f"[Imm={stats['IMMEDIATE']}, Dly={stats['DELAYED']}] | "
            f"Unconfirmed={stats['UNCONFIRMED']} | No1mData={stats['NO_1M_DATA']}"
        )

    print(f"\nDone in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
