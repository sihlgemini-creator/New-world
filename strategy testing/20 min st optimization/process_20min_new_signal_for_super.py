#!/usr/bin/env python3
"""
process_20min_new_signal_for_super.py
-------------------------------------
Processes all 3 sheets ('20 min 1', '20 min  2', '20 min3') in
'20 min new signal for super.xlsx', using 'Date and time' directly as the
signal timestamp (no +20m shift).

Computes 10M Supertrend (ATR=10, Mult=3.0, Max Wait=4 candles) confirmation
using TradingView-style 10M candles from NIFTY_1M_STITCHED_2021_2026.parquet,
and finds Raw_Exit_Time (first opposite-direction raw signal from '20 min 1'
strictly after Confirmation_Time).

Outputs:
  20 min new signal for super_ST10_10_3_Confirmed.xlsx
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
IN_XLSX = BASE / "20 min new signal for super.xlsx"
OUT_XLSX = BASE / "20 min new signal for super_ST10_10_3_Confirmed.xlsx"

SHEETS = ["20 min 1", "20 min  2", "20 min3"]

ST_TF = 10
ST_ATR = 10
ST_MULT = 3.0
MAX_WAIT = 4


def read_sheet_fast(path: Path, sheet_name: str) -> pd.DataFrame:
    """Read non-empty rows from an Excel sheet quickly (handles 1M-row trailing blanks)."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet_name]
    rows = []
    headers = None
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            headers = list(row)
            continue
        if row[0] is None and row[2] is None:
            break
        rows.append(row)
    wb.close()
    return pd.DataFrame(rows, columns=headers)


def main() -> None:
    t0 = time.time()
    print(f"Loading 1M data from {PARQUET_PATH.name} ...")
    df1m = load_stitched_1m(PARQUET_PATH)
    data_min = df1m.index.min()
    data_max = df1m.index.max()

    print(f"Building TradingView-style {ST_TF}M candles and computing ST({ST_ATR}, {ST_MULT}) ...")
    c10 = build_candles_tv(df1m, ST_TF)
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

    # Load all 3 sheets cleanly
    sheet_dfs = {}
    for s in SHEETS:
        df_s = read_sheet_fast(IN_XLSX, s)
        df_s = df_s.dropna(subset=["Date and time"]).reset_index(drop=True)
        sheet_dfs[s] = df_s
        print(f"Loaded sheet '{s}': {len(df_s):,} rows")

    # Build raw exit lookup from '20 min 1'
    df_raw = sheet_dfs["20 min 1"].copy()
    df_raw["dt"] = pd.to_datetime(df_raw["Date and time"])
    df_raw["dir"] = df_raw["Type"].map({"Entry long": "BUY", "Entry short": "SELL"})
    df_raw = df_raw.sort_values("dt").reset_index(drop=True)
    raw_buy = df_raw[df_raw["dir"] == "BUY"][["dt", "Signal", "Price"]].reset_index(drop=True)
    raw_sell = df_raw[df_raw["dir"] == "SELL"][["dt", "Signal", "Price"]].reset_index(drop=True)
    raw_buy_dts = raw_buy["dt"].to_numpy()
    raw_sell_dts = raw_sell["dt"].to_numpy()

    wb_out = openpyxl.Workbook()
    wb_out.remove(wb_out.active)

    font_header = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_reg = Font(name="Calibri", size=11)
    fill_orig_head = PatternFill(start_color="2F5597", end_color="2F5597", fill_type="solid")
    fill_new_head = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    fill_conf = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    fill_unconf = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
    thin_side = Side(style="thin", color="D9D9D9")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    new_headers = [
        "ST_10_10_3_Status",
        "Confirmation_Time",
        "Execution_Type",
        "Wait_Candles",
        "Raw_Exit_Time",
        "Raw_Exit_Signal",
        "Raw_Exit_Price",
    ]

    for s in SHEETS:
        df_s = sheet_dfs[s]
        ws = wb_out.create_sheet(title=s)
        orig_headers = list(df_s.columns)
        all_headers = orig_headers + new_headers

        for col_idx, h_name in enumerate(all_headers, start=1):
            c = ws.cell(row=1, column=col_idx, value=h_name)
            c.font = font_header
            c.fill = fill_orig_head if col_idx <= len(orig_headers) else fill_new_head
            c.alignment = Alignment(horizontal="center", vertical="center")
            c.border = border

        stats = {"CONFIRMED": 0, "IMMEDIATE": 0, "DELAYED": 0, "UNCONFIRMED": 0, "NO_1M_DATA": 0}

        for r_idx, row in df_s.iterrows():
            excel_r = r_idx + 2
            t_val = str(row["Type"] or "").strip()
            t_sig = pd.Timestamp(row["Date and time"])
            side = 1 if "long" in t_val.lower() else -1

            if t_sig < data_min or t_sig > data_max + pd.Timedelta(minutes=1):
                new_vals = ["NO_1M_DATA", None, None, None, None, None, None]
                stats["NO_1M_DATA"] += 1
            else:
                t_sig_np = np.datetime64(t_sig)
                # Latest completed 10M candle with bucket_end <= t_sig
                j0 = int(np.searchsorted(c10_end_np, t_sig_np, side="right")) - 1

                conf_time = None
                exec_type = None
                wait_c = None

                if j0 >= 0 and dirs[j0] == side:
                    conf_time = t_sig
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

                    new_vals = [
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
                    new_vals = [
                        "UNCONFIRMED",
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    ]

            row_fill = fill_conf if new_vals[0] == "CONFIRMED" else (fill_unconf if new_vals[0] == "UNCONFIRMED" else None)

            for c_idx, col_name in enumerate(orig_headers, start=1):
                val = row[col_name]
                if pd.isna(val):
                    val = None
                elif isinstance(val, pd.Timestamp):
                    val = val.to_pydatetime()
                cell = ws.cell(row=excel_r, column=c_idx, value=val)
                cell.font = font_reg
                cell.border = border
                if hasattr(val, "strftime"):
                    cell.number_format = "yyyy-mm-dd hh:mm:ss"

            for offset, v in enumerate(new_vals):
                cell = ws.cell(row=excel_r, column=len(orig_headers) + 1 + offset, value=v)
                cell.font = font_reg
                cell.border = border
                if row_fill is not None:
                    cell.fill = row_fill
                if hasattr(v, "strftime"):
                    cell.number_format = "yyyy-mm-dd hh:mm:ss"

        ws.freeze_panes = "A2"
        for col_idx, h_name in enumerate(all_headers, start=1):
            ws.column_dimensions[get_column_letter(col_idx)].width = max(15, len(str(h_name)) + 4)

        total = len(df_s)
        pct = (100.0 * stats["CONFIRMED"] / total) if total else 0.0
        print(
            f"  Sheet '{s}': Entries={total} | Confirmed={stats['CONFIRMED']} ({pct:.1f}%) "
            f"[Imm={stats['IMMEDIATE']}, Dly={stats['DELAYED']}] | "
            f"Unconfirmed={stats['UNCONFIRMED']} | No1mData={stats['NO_1M_DATA']}"
        )

    out_target = OUT_XLSX
    try:
        wb_out.save(out_target)
    except PermissionError:
        out_target = BASE / "20 min new signal for super_ST10_10_3_Confirmed_exact_time.xlsx"
        wb_out.save(out_target)
        print(f"Original output file was open/locked; saved to {out_target.name} instead.")
    else:
        print(f"Saved {out_target.name}")
    print(f"Done in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
