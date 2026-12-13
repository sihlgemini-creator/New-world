#!/usr/bin/env python3
"""
run_st10_10_3_confirmation.py
=============================================================================
Runs 10M Supertrend (ATR=10, Mult=3.0, Wait=4) confirmation using 100%
TradingView-style candles (build_candles_tv) across:
  1. 20 Min 1 Signal Trades.xlsx
  2. 20 Min 2 Signal Trades.xlsx
  3. 20 Min 3 Signal Trades.xlsx
  4. 20 min new signal for super.xlsx

For every entry signal, pairs it with its exact Raw Exit Time & Price from
the corresponding Signal Trades file, evaluates 10M ST(10, 3.0) confirmation,
and writes clean styled sheets with ST_Confirm_Time and Raw_Exit_Time on the right.
=============================================================================
"""

import shutil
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
    {
        "label": "20 min 1",
        "full_file": WORKSPACE / "20 Min 1 Signal Trades.xlsx",
        "new_sheet": "20 min 1",
        "conf_sheet": "20 min 1 Confirmed",
    },
    {
        "label": "20 min 2",
        "full_file": WORKSPACE / "20 Min 2 Signal Trades.xlsx",
        "new_sheet": "20 min  2",
        "conf_sheet": "20 min 2 Confirmed",
    },
    {
        "label": "20 min 3",
        "full_file": WORKSPACE / "20 Min 3 Signal Trades.xlsx",
        "new_sheet": "20 min3",
        "conf_sheet": "20 min 3 Confirmed",
    },
]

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
FILL_PASS = PatternFill(start_color="D1FAE5", end_color="D1FAE5", fill_type="solid")
FILL_FAIL = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
FILL_WARN = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")

THIN_BORDER = Border(
    left=Side(style="thin", color="E2E8F0"),
    right=Side(style="thin", color="E2E8F0"),
    top=Side(style="thin", color="E2E8F0"),
    bottom=Side(style="thin", color="E2E8F0"),
)

NEW_COLS = [
    "ST_Settings",
    "ST_Status",
    "ST_Confirm_Time",
    "ST_Wait_Candles",
    "ST_Delay_Minutes",
    "ST_Confirm_Spot_Price",
    "Raw_Exit_Time",
    "Raw_Exit_Signal",
    "Raw_Exit_Price",
    "Confirmed_Spot_PnL",
    "Confirmed_Outcome",
]


def backup_once(path: Path):
    bak = path.with_name(f"{path.stem}_backup{path.suffix}")
    if not bak.exists():
        shutil.copy2(path, bak)
        print(f"  Backed up {path.name} -> {bak.name}", flush=True)


def evaluate_dataset(full_file: Path, df1m: pd.DataFrame, c_end: np.ndarray, dirs: np.ndarray):
    df_raw = pd.read_excel(full_file, sheet_name="Trades")
    entries = df_raw[df_raw["Type"].str.startswith("Entry", na=False)].copy()
    exits = df_raw[df_raw["Type"].str.startswith("Exit", na=False)].copy()

    exit_map = {}
    for _, ex in exits.iterrows():
        exit_map[ex["Trade number"]] = ex

    entries = entries.sort_values("Trade number").reset_index(drop=True)

    data_min = df1m.index.min()
    data_max = df1m.index.max()

    rows_out = []
    for _, r in entries.iterrows():
        tn = r["Trade number"]
        sig_type = str(r["Type"])
        side = 1 if sig_type == "Entry long" else -1
        sig_dt = pd.to_datetime(r["Date and time"])

        ex = exit_map.get(tn)
        if ex is not None:
            raw_exit_dt_val = ex["Date and time"]
            raw_exit_sig = str(ex["Signal"]) if pd.notnull(ex["Signal"]) else ""
            try:
                raw_exit_price = float(ex["Price"]) if pd.notnull(ex["Price"]) and str(ex["Price"]) != "—" else None
            except Exception:
                raw_exit_price = None

            if str(raw_exit_dt_val).strip().lower() == "open" or pd.isnull(raw_exit_dt_val):
                raw_exit_dt = None
                raw_exit_str = "Open"
            else:
                raw_exit_dt = pd.to_datetime(raw_exit_dt_val)
                raw_exit_str = raw_exit_dt.strftime("%Y-%m-%d %H:%M:%S")
        else:
            raw_exit_dt = None
            raw_exit_str = ""
            raw_exit_sig = ""
            raw_exit_price = None

        # Check 1M data bounds
        if sig_dt < data_min or sig_dt > data_max:
            rec = r.to_dict()
            rec["Date and time"] = sig_dt.strftime("%Y-%m-%d %H:%M:%S")
            rec.update({
                "ST_Settings": "10M ATR10 M3.0 W4",
                "ST_Status": "OUT_OF_DATA_RANGE",
                "ST_Confirm_Time": "",
                "ST_Wait_Candles": None,
                "ST_Delay_Minutes": None,
                "ST_Confirm_Spot_Price": None,
                "Raw_Exit_Time": raw_exit_str,
                "Raw_Exit_Signal": raw_exit_sig,
                "Raw_Exit_Price": raw_exit_price,
                "Confirmed_Spot_PnL": None,
                "Confirmed_Outcome": "OUT_OF_RANGE",
            })
            rows_out.append(rec)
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
            status = "NOT_CONFIRMED"
            conf_str = ""
            delay_min = None
            conf_spot = None
            pnl = None
            outcome = "NOT_CONFIRMED"
        elif raw_exit_dt is not None and conf_dt >= raw_exit_dt:
            status = "EXITED_BEFORE_CONFIRM"
            conf_str = conf_dt.strftime("%Y-%m-%d %H:%M:%S")
            delay_min = round((conf_dt - sig_dt).total_seconds() / 60.0, 1)
            conf_spot = None
            pnl = None
            outcome = "EXITED_BEFORE_CONFIRM"
        else:
            status = "CONFIRMED"
            conf_str = conf_dt.strftime("%Y-%m-%d %H:%M:%S")
            delay_min = round((conf_dt - sig_dt).total_seconds() / 60.0, 1)
            if conf_dt in df1m.index:
                conf_spot = float(df1m.loc[conf_dt, "close"])
            else:
                prior = df1m.loc[:conf_dt]
                conf_spot = float(prior.iloc[-1]["close"]) if not prior.empty else float(r["Price"])

            if raw_exit_price is not None:
                pnl = round((raw_exit_price - conf_spot) if side == 1 else (conf_spot - raw_exit_price), 2)
                outcome = "WIN" if pnl > 0 else ("LOSS" if pnl < 0 else "EVEN")
            else:
                pnl = None
                outcome = "OPEN"

        rec = r.to_dict()
        rec["Date and time"] = sig_dt.strftime("%Y-%m-%d %H:%M:%S")
        rec.update({
            "ST_Settings": "10M ATR10 M3.0 W4",
            "ST_Status": status,
            "ST_Confirm_Time": conf_str,
            "ST_Wait_Candles": wait_c,
            "ST_Delay_Minutes": delay_min,
            "ST_Confirm_Spot_Price": conf_spot,
            "Raw_Exit_Time": raw_exit_str,
            "Raw_Exit_Signal": raw_exit_sig,
            "Raw_Exit_Price": raw_exit_price,
            "Confirmed_Spot_PnL": pnl,
            "Confirmed_Outcome": outcome,
        })
        rows_out.append(rec)

    return pd.DataFrame(rows_out)


def write_df_sheet(ws, df: pd.DataFrame, title: str, subtitle: str):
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
        cell.fill = FILL_TEAL if c_name in NEW_COLS else FILL_BLUE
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

            if c_name == "Type":
                cell.fill = FILL_BUY if val == "Entry long" else FILL_SELL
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
            elif c_name == "Confirmed_Outcome":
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
    print("=" * 80, flush=True)
    print("RUNNING 10M SUPERTREND (10, 3.0) CONFIRMATION ON ALL 4 EXCEL FILES", flush=True)
    print("=" * 80, flush=True)

    df1m = load_stitched_1m(DATA_PARQUET)
    print(f"Loaded 1M data: {df1m.index.min()} to {df1m.index.max()} ({len(df1m):,} bars)", flush=True)

    c_tv = build_candles_tv(df1m, TF)
    dirs = compute_supertrend_jit(
        c_tv["high"].to_numpy(),
        c_tv["low"].to_numpy(),
        c_tv["close"].to_numpy(),
        ATR_LEN,
        MULT,
    )
    c_end = c_tv["bucket_end"].to_numpy()
    print(f"Built {len(c_tv):,} TV-style 10M candles with ST({ATR_LEN}, {MULT}).", flush=True)

    backup_once(NEW_SUPER_FILE)
    wb_new = openpyxl.Workbook()
    wb_new.remove(wb_new.active)

    summary_rows = []

    for ds in DATASETS:
        label = ds["label"]
        full_file = ds["full_file"]
        print(f"\nProcessing {label} ({full_file.name}) ...", flush=True)

        df_all = evaluate_dataset(full_file, df1m, c_end, dirs)
        df_conf = df_all[df_all["ST_Status"] == "CONFIRMED"].copy().reset_index(drop=True)

        n_total = len(df_all)
        n_in_range = int((df_all["ST_Status"] != "OUT_OF_DATA_RANGE").sum())
        n_conf = len(df_conf)
        n_not = int((df_all["ST_Status"] == "NOT_CONFIRMED").sum())
        n_exited = int((df_all["ST_Status"] == "EXITED_BEFORE_CONFIRM").sum())
        n_oor = int((df_all["ST_Status"] == "OUT_OF_DATA_RANGE").sum())

        closed_conf = df_conf[df_conf["Confirmed_Spot_PnL"].notnull()]
        wins = int((closed_conf["Confirmed_Spot_PnL"] > 0).sum())
        losses = int((closed_conf["Confirmed_Spot_PnL"] < 0).sum())
        tot_pnl = round(float(closed_conf["Confirmed_Spot_PnL"].sum()), 2) if len(closed_conf) else 0.0
        wr = round(wins / len(closed_conf) * 100.0, 2) if len(closed_conf) else 0.0
        avg_delay = round(float(df_conf["ST_Delay_Minutes"].mean()), 1) if n_conf else 0.0

        print(
            f"  Total={n_total:,} | InRange={n_in_range:,} | Confirmed={n_conf:,} ({n_conf/n_in_range*100:.2f}%) "
            f"| NotConf={n_not:,} | ExitedBeforeConf={n_exited:,} | OutOfRange={n_oor:,} "
            f"| SpotPnL={tot_pnl:+,.2f} | WR={wr:.2f}%",
            flush=True,
        )

        summary_rows.append({
            "Dataset": label,
            "Total_Signals": n_total,
            "In_Data_Range": n_in_range,
            "Confirmed_Trades": n_conf,
            "Confirm_Pct": f"{n_conf/n_in_range*100:.2f}%",
            "Not_Confirmed": n_not,
            "Exited_Before_Confirm": n_exited,
            "Out_Of_Data_Range": n_oor,
            "Avg_Confirm_Delay_Min": avg_delay,
            "Closed_Confirmed_Trades": len(closed_conf),
            "Wins": wins,
            "Losses": losses,
            "Win_Rate_Pct": f"{wr:.2f}%",
            "Total_Spot_PnL": tot_pnl,
        })

        # 1. Update individual Signal Trades workbook (keeping original sheets intact)
        backup_once(full_file)
        wb_ind = openpyxl.load_workbook(full_file)
        for s_rem in ["ST_10_10_3_Confirmed", "ST_10_10_3_All_Signals"]:
            if s_rem in wb_ind.sheetnames:
                del wb_ind[s_rem]

        ws_c = wb_ind.create_sheet(title="ST_10_10_3_Confirmed", index=0)
        write_df_sheet(
            ws_c,
            df_conf,
            f"{label.upper()} — 10M Supertrend (10, 3.0) Confirmed Trades with Raw Exit Time",
            f"Confirmed: {n_conf:,} / {n_in_range:,} in-range signals | Win Rate: {wr:.2f}% | Total Spot PnL: {tot_pnl:+,.2f} pts",
        )

        ws_a = wb_ind.create_sheet(title="ST_10_10_3_All_Signals", index=1)
        write_df_sheet(
            ws_a,
            df_all,
            f"{label.upper()} — All Signals with 10M Supertrend (10, 3.0) Confirmation & Raw Exit Time",
            f"100% TradingView-Style 10M Candles | Data Coverage: {df1m.index.min().date()} to {df1m.index.max().date()}",
        )
        wb_ind.save(full_file)
        print(f"  Saved updated {full_file.name}", flush=True)

        # 2. Populate sheets in '20 min new signal for super.xlsx'
        ws_n_all = wb_new.create_sheet(title=ds["new_sheet"])
        write_df_sheet(
            ws_n_all,
            df_all,
            f"{label.upper()} — All Signals with 10M Supertrend (10, 3.0) Confirmation & Raw Exit Time",
            f"100% TradingView-Style 10M Candles | Data Coverage: {df1m.index.min().date()} to {df1m.index.max().date()}",
        )

        ws_n_conf = wb_new.create_sheet(title=ds["conf_sheet"])
        write_df_sheet(
            ws_n_conf,
            df_conf,
            f"{label.upper()} — Confirmed Trades Only (10M Supertrend 10, 3.0)",
            f"Confirmed: {n_conf:,} | Win Rate: {wr:.2f}% | Total Spot PnL: {tot_pnl:+,.2f} pts",
        )

    # Summary sheet in '20 min new signal for super.xlsx'
    ws_sum = wb_new.create_sheet(title="Summary", index=0)
    ws_sum.views.sheetView[0].showGridLines = True
    ws_sum["A1"] = "20 Min Signals — 10M Supertrend (ATR=10, Mult=3.0, Wait=4) Confirmation Summary"
    ws_sum["A1"].font = FONT_TITLE
    ws_sum["A2"] = f"100% TradingView-Style 10M Candles | 1M Data Coverage: {df1m.index.min()} to {df1m.index.max()}"
    ws_sum["A2"].font = FONT_SUB

    df_sum = pd.DataFrame(summary_rows)
    sum_cols = list(df_sum.columns)
    ws_sum.row_dimensions[4].height = 28
    for c_i, c_name in enumerate(sum_cols, 1):
        cell = ws_sum.cell(row=4, column=c_i, value=c_name)
        cell.font = FONT_HEAD
        cell.fill = FILL_NAVY
        cell.border = THIN_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_i, (_, row) in enumerate(df_sum.iterrows(), 1):
        curr_r = 4 + r_i
        for c_i, c_name in enumerate(sum_cols, 1):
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

    wb_new.save(NEW_SUPER_FILE)
    print(f"\nSaved {NEW_SUPER_FILE.name}", flush=True)
    print(f"DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
