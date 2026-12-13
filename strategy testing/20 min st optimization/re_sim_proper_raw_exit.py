#!/usr/bin/env python3
"""
re_sim_proper_raw_exit.py
=============================================================================
Re-simulates all trades in:
  '20_min_1_2_3_individual_opposite_spread_85_37_45_20261203_230848_backup.xlsx'
using the PROPER RawScheduledExit (instead of ScheduledExit_1m / 1M_PRIOR).

For each trade:
  - Uses exact EntryTimestamp, EntryPrice, SellLeg, BuyLeg, SL, TP
  - Monitors 1-min DuckDB bars up to min(RawScheduledExit, Expiry 15:20)
  - Exits on SL, TP, Morning Breakout TP, or SCHEDULED_EXIT at RawScheduledExit
  - Saves to '20_min_1_2_3_individual_opposite_proper_exit_20261204.xlsx'
=============================================================================
"""

import argparse
import re
import sys
import time
from datetime import datetime, time as dtime
from pathlib import Path

import duckdb
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
DUCKDB_DIR = SCRIPT_DIR / "duckdb_greeks"

_parser = argparse.ArgumentParser()
_parser.add_argument("--input", default="20_min_1_2_3_individual_opposite_spread_85_37_45_20261203_230848_backup.xlsx")
_parser.add_argument("--output", default="20_min_1_2_3_individual_opposite_proper_exit_20261204.xlsx")
_args, _ = _parser.parse_known_args()
IN_XLSX = Path(_args.input) if Path(_args.input).is_absolute() else (SCRIPT_DIR / _args.input)
OUT_XLSX = Path(_args.output) if Path(_args.output).is_absolute() else (SCRIPT_DIR / _args.output)

TICKER_RE = re.compile(r"^NIFTY(\d{2}[A-Z]{3}\d{2})(\d+)(CE|PE)\.NFO$")


def parse_ticker(ticker: str):
    m = TICKER_RE.match(str(ticker).strip())
    if not m:
        return None, None, None
    exp_dt = datetime.strptime(m.group(1), "%d%b%y").date()
    strike = int(m.group(2))
    opt_type = m.group(3)
    return exp_dt, strike, opt_type


def sim_proper_exit(con, entry_ts: pd.Timestamp, entry_price: float, sl: float, tp: float,
                    sell_k: int, buy_k: int, exp_dt, opt_type: str, raw_exit_dt: pd.Timestamp):
    exp_str = str(exp_dt)
    exp_close_dt = pd.Timestamp.combine(exp_dt, dtime(15, 20))
    sim_end_dt = min(raw_exit_dt, exp_close_dt) if raw_exit_dt is not None else exp_close_dt

    t_start = entry_ts.replace(second=0).strftime("%Y-%m-%d %H:%M:%S")
    t_end = sim_end_dt.replace(second=59).strftime("%Y-%m-%d %H:%M:%S")

    bars = con.execute(f"""
        SELECT timestamp, strike, open, close
        FROM nifty_options
        WHERE timestamp >= '{t_start}' AND timestamp <= '{t_end}'
          AND expiry = '{exp_str}' AND strike IN ({sell_k}, {buy_k}) AND option_type = '{opt_type}'
        ORDER BY timestamp, strike
    """).fetchdf()

    if bars.empty:
        return None

    piv = bars.pivot_table(index="timestamp", columns="strike", values=["open", "close"])
    piv.columns = [f"{c[0]}_{int(c[1])}" for c in piv.columns]
    if f"close_{sell_k}" not in piv.columns or f"close_{buy_k}" not in piv.columns:
        return None

    piv = piv.ffill()
    sp_close = piv[f"close_{sell_k}"] - piv[f"close_{buy_k}"]

    exit_ts = None
    exit_price = None
    exit_type = None

    for bar_ts, sc in sp_close.items():
        if pd.isna(sc):
            continue
        if bar_ts.time() <= dtime(9, 25):
            if sc <= tp:
                exit_ts = bar_ts
                exit_price = round(float(sc), 2)
                exit_type = "TP_BREAKOUT_MORNING"
                break
        if sc >= sl:
            exit_ts = bar_ts
            exit_price = round(float(sc), 2)
            exit_type = "SL"
            break
        elif sc <= tp:
            exit_ts = bar_ts
            exit_price = round(float(sc), 2)
            exit_type = "TP"
            break

    if exit_type is None:
        exit_ts = sp_close.index[-1]
        exit_price = round(float(sp_close.iloc[-1]), 2)
        exit_type = "SCHEDULED_EXIT"

    pnl = round(entry_price - exit_price, 2)
    pnl_rs = round(pnl * 50.0, 2)
    ret_pct = round((pnl / entry_price) * 100.0, 2) if entry_price > 0 else 0.0

    return {
        "ExitTimestamp": exit_ts.strftime("%Y-%m-%d %H:%M:%S"),
        "ExitTime": exit_ts.strftime("%H:%M:%S"),
        "ExitDate": exit_ts.strftime("%Y-%m-%d"),
        "ExitPrice": exit_price,
        "ExitType": exit_type,
        "PnL_Points": pnl,
        "PnL_Rs": pnl_rs,
        "Return_Pct": ret_pct,
    }


def main():
    t0 = time.time()
    print("=" * 85, flush=True)
    print("RE-SIMULATING PROPER EXIT AT RawScheduledExit (NO 1-MIN PRIOR)", flush=True)
    print("=" * 85, flush=True)

    cons = {}
    for yr in ["2021", "2022", "2023", "2024", "2025", "2026"]:
        p = DUCKDB_DIR / f"nifty_options_greeks_{yr}.duckdb"
        if p.exists():
            cons[yr] = duckdb.connect(str(p), read_only=True)

    wb_out = openpyxl.Workbook()
    wb_out.remove(wb_out.active)

    font_head = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_reg = Font(name="Calibri", size=10)
    font_bold = Font(name="Calibri", size=10, bold=True)
    fill_navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_zebra = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    thin_border = Border(
        left=Side(style="thin", color="E2E8F0"),
        right=Side(style="thin", color="E2E8F0"),
        top=Side(style="thin", color="E2E8F0"),
        bottom=Side(style="thin", color="E2E8F0"),
    )

    sim_cache = {}
    summary_rows = []

    for s_name in ["20 min 1", "20 min 2", "20 min 3"]:
        t_s = time.time()
        df = pd.read_excel(IN_XLSX, sheet_name=s_name)
        drop_cols = [c for c in df.columns if c.startswith("Hawkes_") or c.startswith("Pass_")]
        if drop_cols:
            df = df.drop(columns=drop_cols)

        out_rows = []
        for _, r in df.iterrows():
            row_d = r.to_dict()
            entry_ts = pd.to_datetime(r["EntryTimestamp"])
            raw_exit_val = r["RawScheduledExit"]
            raw_exit_dt = pd.to_datetime(raw_exit_val) if pd.notnull(raw_exit_val) else None

            exp_dt, sell_k, opt_type = parse_ticker(r["SellLeg"])
            _, buy_k, _ = parse_ticker(r["BuyLeg"])
            yr_str = str(entry_ts.year)
            con = cons.get(yr_str)

            res = None
            if con and exp_dt and sell_k and buy_k:
                ck = (str(entry_ts), float(r["EntryPrice"]), float(r["SL"]), float(r["TP"]), sell_k, buy_k, str(exp_dt), opt_type, str(raw_exit_dt))
                if ck not in sim_cache:
                    sim_cache[ck] = sim_proper_exit(
                        con, entry_ts, float(r["EntryPrice"]), float(r["SL"]), float(r["TP"]),
                        sell_k, buy_k, exp_dt, opt_type, raw_exit_dt
                    )
                res = sim_cache[ck]

            if res is not None:
                row_d.update(res)
            out_rows.append(row_d)

        df_out = pd.DataFrame(out_rows)
        n = len(df_out)
        wins = int((df_out["PnL_Points"] > 0).sum())
        losses = int((df_out["PnL_Points"] < 0).sum())
        tot_pts = round(float(df_out["PnL_Points"].sum()), 2)
        tot_rs = round(float(df_out["PnL_Rs"].sum()), 2)
        wr = round(wins / n * 100.0, 2) if n else 0.0

        cum = df_out["PnL_Points"].cumsum()
        dd = round(float((cum.cummax() - cum).max()), 2) if n else 0.0

        print(f"  {s_name}: Trades={n:,} | Wins={wins} | Losses={losses} | WR={wr:.2f}% | PnL={tot_pts:+,.2f} pts ({tot_rs:+,.0f} Rs) | ExitTypes={df_out['ExitType'].value_counts().to_dict()} ({time.time()-t_s:.1f}s)", flush=True)

        summary_rows.append({
            "Sheet_Name": s_name,
            "Total_Executed_Trades": n,
            "Win_Trades": wins,
            "Loss_Trades": losses,
            "Win_Rate_%": wr,
            "Total_Net_PnL_Pts": tot_pts,
            "Total_Net_PnL_Rs": tot_rs,
            "Avg_PnL_Per_Trade_Pts": round(tot_pts / n, 2) if n else 0.0,
            "Max_Drawdown_Pts": dd,
            "Max_Drawdown_Rs": round(dd * 50.0, 2),
        })

        ws = wb_out.create_sheet(title=s_name)
        cols = list(df_out.columns)
        for c_i, c_name in enumerate(cols, 1):
            c = ws.cell(row=1, column=c_i, value=c_name)
            c.font = font_head; c.fill = fill_navy; c.border = thin_border
            c.alignment = Alignment(horizontal="center", vertical="center")
        for r_i, (_, r_data) in enumerate(df_out.iterrows(), 2):
            for c_i, c_name in enumerate(cols, 1):
                val = r_data[c_name]
                if pd.isna(val):
                    val = None
                c = ws.cell(row=r_i, column=c_i, value=val)
                c.font = font_reg; c.border = thin_border
                c.alignment = Alignment(horizontal="center", vertical="center")
                if r_i % 2 == 1:
                    c.fill = fill_zebra
        for col in ws.columns:
            col_letter = get_column_letter(col[0].column)
            max_len = max(len(str(c.value or "")) for c in col[:50])
            ws.column_dimensions[col_letter].width = max(max_len + 3, 11)

    # Executive Summary
    ws_sum = wb_out.create_sheet(title="Executive_Summary", index=0)
    df_sum = pd.DataFrame(summary_rows)
    for c_i, c_name in enumerate(df_sum.columns, 1):
        c = ws_sum.cell(row=1, column=c_i, value=c_name)
        c.font = font_head; c.fill = fill_navy; c.border = thin_border
        c.alignment = Alignment(horizontal="center", vertical="center")
    for r_i, (_, r_data) in enumerate(df_sum.iterrows(), 2):
        for c_i, c_name in enumerate(df_sum.columns, 1):
            c = ws_sum.cell(row=r_i, column=c_i, value=r_data[c_name])
            c.font = font_bold if c_i == 1 else font_reg
            c.border = thin_border
            c.alignment = Alignment(horizontal="center", vertical="center")
    for col in ws_sum.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max(len(str(c.value or "")) for c in col)
        ws_sum.column_dimensions[col_letter].width = max(max_len + 3, 13)

    wb_out.save(OUT_XLSX)
    print(f"\nSaved {OUT_XLSX.name} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
