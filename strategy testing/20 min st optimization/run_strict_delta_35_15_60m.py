#!/usr/bin/env python3
"""
run_strict_delta_35_15_60m.py
=============================================================================
Runs on '20_min_1_2_3_st10_10_3_opposite_exit_signals.xlsx' with STRICT delta
selection:
  - Sell leg: |delta| <= 0.35 (highest |delta| <= 0.35)
  - Buy leg:  |delta| <= 0.15 (highest |delta| <= 0.15)
  - BUY -> PE side, SELL -> CE side
  - At ST_Confirm_Time: record Initial_Spread_S0 = sell_open - buy_open
  - Wait up to 60 minutes for 1-minute candle CLOSE <= S0 - 3.0
  - Entry at NEXT 1-minute candle OPEN (New_Entry_Time)
  - Proper exit at Opposite_Raw_Exit_Time (no 1-min prior), SL 1.25x, TP 0.60x

Output:
  '20_min_1_2_3_strict_delta_35_15_60m_3pt_trades.xlsx'
=============================================================================
"""

import sys
import time
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

import duckdb
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from algotest_delta_selector.expiry_utils import get_expiry_date
from build_all_three_proper_workbooks import format_ticker, simulate_trade

DUCKDB_DIR = SCRIPT_DIR / "duckdb_greeks"
IN_XLSX = SCRIPT_DIR / "20_min_1_2_3_st10_10_3_opposite_exit_signals.xlsx"
OUT_XLSX = SCRIPT_DIR / "20_min_1_2_3_strict_delta_35_15_60m_3pt_trades.xlsx"

DECAY_POINTS = 3.0
WAIT_WINDOW_MINS = 60

SHEETS = [
    ("20 min 1", "20 min 1 Confirmed"),
    ("20 min 2", "20 min 2 Confirmed"),
    ("20 min 3", "20 min 3 Confirmed"),
]

# Styles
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
    "Sell_Delta",
    "Buy_Delta",
    "New_Entry_Time",
    "Entry_Spread_Price",
    "Opposite_Raw_Exit_Time",
    "Option_PnL",
}


def compute_strict_delta_decay(con, conf_dt: pd.Timestamp, sig_dir: str):
    try:
        exp_res = get_expiry_date(conf_dt.date())
        exp_date = exp_res[0] if isinstance(exp_res, tuple) else exp_res
    except Exception:
        exp_date = conf_dt.date() + timedelta(days=(3 - conf_dt.weekday()) % 7)
    exp_str = str(exp_date)
    opt_type = "PE" if sig_dir == "BUY" else "CE"

    t_start = conf_dt.replace(second=0).strftime("%Y-%m-%d %H:%M:%S")
    t_sec59 = conf_dt.replace(second=59).strftime("%Y-%m-%d %H:%M:%S")

    df_s = con.execute(f"""
        SELECT strike, delta, open, close, Ticker
        FROM nifty_options
        WHERE timestamp >= '{t_start}' AND timestamp <= '{t_sec59}'
          AND expiry = '{exp_str}' AND option_type = '{opt_type}'
    """).fetchdf()

    if df_s.empty:
        try:
            res_exp = con.execute(f"""
                SELECT DISTINCT expiry FROM nifty_options
                WHERE timestamp >= '{t_start}' AND timestamp <= '{t_sec59}' AND expiry >= '{conf_dt.date()}'
                ORDER BY expiry LIMIT 1
            """).fetchall()
            if res_exp:
                exp_str = str(res_exp[0][0])
                df_s = con.execute(f"""
                    SELECT strike, delta, open, close, Ticker
                    FROM nifty_options
                    WHERE timestamp >= '{t_start}' AND timestamp <= '{t_sec59}'
                      AND expiry = '{exp_str}' AND option_type = '{opt_type}'
                """).fetchdf()
        except Exception:
            pass

    if df_s.empty:
        return None

    df_s = df_s.dropna(subset=["delta", "open", "close"]).copy()
    df_s["abs_d"] = df_s["delta"].abs()

    # Strict <= 0.35 for Sell leg and <= 0.15 for Buy leg
    sell_cands = df_s[df_s["abs_d"] <= 0.35].sort_values("abs_d", ascending=False)
    buy_cands = df_s[df_s["abs_d"] <= 0.15].sort_values("abs_d", ascending=False)

    if sell_cands.empty or buy_cands.empty:
        return None

    s_row = sell_cands.iloc[0]
    b_row = buy_cands.iloc[0]
    sell_k = int(s_row["strike"])
    buy_k = int(b_row["strike"])
    sell_delta = round(float(s_row["delta"]), 4)
    buy_delta = round(float(b_row["delta"]), 4)

    if sell_k == buy_k:
        return None

    s0 = float(s_row["open"]) - float(b_row["open"])
    target = s0 - DECAY_POINTS

    t_end = (conf_dt + pd.Timedelta(minutes=WAIT_WINDOW_MINS)).replace(second=59).strftime("%Y-%m-%d %H:%M:%S")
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
    sp_open = piv[f"open_{sell_k}"] - piv[f"open_{buy_k}"]

    cand_slice = sp_close.iloc[1:]
    trigs = cand_slice[cand_slice <= target]
    if not trigs.empty:
        trig_ts = trigs.index[0]
        trig_close_val = round(float(trigs.iloc[0]), 2)
        pos = piv.index.get_loc(trig_ts)
        if pos + 1 < len(piv):
            exec_ts = piv.index[pos + 1]
            exec_open = float(sp_open.loc[exec_ts])
        else:
            exec_ts = trig_ts + pd.Timedelta(minutes=1)
            exec_open = float(trigs.iloc[0])
        mins_to_trig = round((trig_ts - conf_dt).total_seconds() / 60.0, 1)
        decay_cap = round(s0 - exec_open, 2)
        return {
            "triggered": True,
            "sell_k": sell_k,
            "buy_k": buy_k,
            "sell_delta": sell_delta,
            "buy_delta": buy_delta,
            "s0": s0,
            "target": target,
            "trig_ts": trig_ts,
            "trig_close_spread": trig_close_val,
            "mins_to_trig": mins_to_trig,
            "exp_str": exp_str,
            "exec_ts": exec_ts,
            "exec_price": exec_open,
            "decay_captured": decay_cap,
        }
    return {"triggered": False}


def main():
    t0 = time.time()
    print("=" * 85, flush=True)
    print("RUNNING STRICT DELTA (|d| <= 0.35 / |d| <= 0.15) + 60M 3-PT DECAY", flush=True)
    print(f"Input: {IN_XLSX.name}", flush=True)
    print("=" * 85, flush=True)

    cons = {}
    for yr in ["2021", "2022", "2023", "2024", "2025", "2026"]:
        p = DUCKDB_DIR / f"nifty_options_greeks_{yr}.duckdb"
        if p.exists():
            cons[yr] = duckdb.connect(str(p), read_only=True)
            print(f"Connected DuckDB {yr}", flush=True)

    decay_cache = {}
    sim_cache = {}

    wb_out = openpyxl.Workbook()
    wb_out.remove(wb_out.active)
    summary_rows = []

    for label, sheet_name in SHEETS:
        t_s = time.time()
        print(f"\nProcessing {label} (sheet: '{sheet_name}') ...", flush=True)
        df_conf = pd.read_excel(IN_XLSX, sheet_name=sheet_name, skiprows=3)
        n_conf = len(df_conf)
        print(f"  Loaded {n_conf:,} ST-confirmed signals.", flush=True)

        trig_rows = []
        n_no_data = 0
        n_not_trig = 0

        for idx_r, (_, r) in enumerate(df_conf.iterrows(), 1):
            if idx_r % 500 == 0:
                print(f"    ... processed {idx_r}/{n_conf} ({len(trig_rows)} triggered)", flush=True)

            conf_dt = pd.to_datetime(r["ST_Confirm_Time"])
            sig_dt = pd.to_datetime(r["Signal_Time"])
            sig_dir = str(r["Direction"])

            raw_exit_str = str(r.get("Opposite_Raw_Exit_Time", ""))
            if raw_exit_str and raw_exit_str.lower() not in ("open", "nan", ""):
                raw_exit_dt = pd.to_datetime(raw_exit_str)
            else:
                raw_exit_dt = None

            yr_str = str(conf_dt.year)
            con = cons.get(yr_str)
            if not con:
                n_no_data += 1
                continue

            dk = (str(conf_dt), sig_dir)
            if dk not in decay_cache:
                decay_cache[dk] = compute_strict_delta_decay(con, conf_dt, sig_dir)
            d_res = decay_cache[dk]

            if not d_res:
                n_no_data += 1
                continue
            if not d_res.get("triggered"):
                n_not_trig += 1
                continue

            entry_ts = d_res["exec_ts"]
            if raw_exit_dt is not None and entry_ts >= raw_exit_dt:
                n_not_trig += 1
                continue

            entry_price = round(float(d_res["exec_price"]), 2)
            sell_k = d_res["sell_k"]
            buy_k = d_res["buy_k"]
            exp_str = d_res["exp_str"]

            sk = (str(entry_ts), sig_dir, sell_k, buy_k, exp_str, str(raw_exit_dt))
            if sk not in sim_cache:
                sim_cache[sk] = simulate_trade(con, entry_ts, entry_price, sig_dir, sell_k, buy_k, exp_str, raw_exit_dt)
            sim_res = sim_cache[sk]

            opt_pnl = sim_res["OptionPnL"]
            opt_outcome = "WIN" if opt_pnl > 0 else ("LOSS" if opt_pnl < 0 else "EVEN")

            trig_rows.append({
                "Trade #": len(trig_rows) + 1,
                "Orig_Trade_Num": int(r["Orig_Trade_Num"]),
                "Signal_Direction": sig_dir,
                "Option_Side": "PE" if sig_dir == "BUY" else "CE",
                "Signal_Time": sig_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "ST_Confirm_Time": conf_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "Sell_Leg (<=0.35d)": sim_res["SellLeg"],
                "Sell_Delta": d_res["sell_delta"],
                "Buy_Leg (<=0.15d)": sim_res["BuyLeg"],
                "Buy_Delta": d_res["buy_delta"],
                "Initial_Spread_S0": round(float(d_res["s0"]), 2),
                "Target_Spread (S0-3)": round(float(d_res["target"]), 2),
                "Trigger_Close_Time": d_res["trig_ts"].strftime("%Y-%m-%d %H:%M:%S"),
                "Trigger_Close_Spread": d_res["trig_close_spread"],
                "New_Entry_Time": entry_ts.strftime("%Y-%m-%d %H:%M:%S"),
                "Entry_Spread_Price": entry_price,
                "Decay_Captured (Rs)": d_res["decay_captured"],
                "Minutes_to_Trigger": d_res["mins_to_trig"],
                "SL (1.25x)": sim_res["SL"],
                "TP (0.60x)": sim_res["TP"],
                "Opposite_Raw_Exit_Time": raw_exit_str,
                "Opposite_Raw_Exit_Signal": str(r.get("Opposite_Raw_Exit_Signal", "")),
                "Opposite_Raw_Exit_Price": r.get("Opposite_Raw_Exit_Price"),
                "Option_Exit_Time": sim_res["ExitTimestamp"].strftime("%Y-%m-%d %H:%M:%S") if pd.notnull(sim_res["ExitTimestamp"]) else "",
                "Option_Exit_Price": sim_res["ExitPrice"],
                "Option_Exit_Type": sim_res["ExitType"],
                "Option_PnL": opt_pnl,
                "Return %": sim_res["Return_Pct"],
                "Trade_Outcome": opt_outcome,
            })

        df_trig = pd.DataFrame(trig_rows)
        n_trig = len(df_trig)
        wins = int((df_trig["Option_PnL"] > 0).sum()) if n_trig else 0
        losses = int((df_trig["Option_PnL"] < 0).sum()) if n_trig else 0
        tot_pnl = round(float(df_trig["Option_PnL"].sum()), 2) if n_trig else 0.0
        wr = round(wins / n_trig * 100.0, 2) if n_trig else 0.0
        avg_ret = round(float(df_trig["Return %"].mean()), 2) if n_trig else 0.0
        gw = float(df_trig[df_trig["Option_PnL"] > 0]["Option_PnL"].sum()) if n_trig else 0.0
        gl = abs(float(df_trig[df_trig["Option_PnL"] < 0]["Option_PnL"].sum())) if n_trig else 0.0
        pf = round(gw / gl, 2) if gl > 0 else 0.0

        print(
            f"  Done {label} in {time.time()-t_s:.1f}s: Confirmed={n_conf:,} | Triggered={n_trig:,} ({n_trig/n_conf*100:.1f}%) "
            f"| NotTrig={n_not_trig:,} | NoData={n_no_data:,} | WR={wr:.2f}% | OptionPnL={tot_pnl:+,.2f} | PF={pf:.2f}",
            flush=True,
        )

        summary_rows.append({
            "Dataset": label,
            "ST_Confirmed_Signals": n_conf,
            "Triggered_60m_3pt": n_trig,
            "Trigger_Rate_Pct": f"{n_trig/n_conf*100:.2f}%",
            "Not_Triggered_60m": n_not_trig,
            "No_Options_Data": n_no_data,
            "Wins": wins,
            "Losses": losses,
            "Win_Rate_Pct": f"{wr:.2f}%",
            "Total_Option_PnL": tot_pnl,
            "Avg_Return_Pct": f"{avg_ret:+.2f}%",
            "Profit_Factor": pf,
        })

        ws = wb_out.create_sheet(title=label)
        ws.views.sheetView[0].showGridLines = True
        ws["A1"] = f"{label.upper()} — Strict Delta (<=0.35 / <=0.15) + 60m 3-Pt Decay Spread"
        ws["A1"].font = FONT_TITLE
        ws["A2"] = f"Confirmed: {n_conf:,} | Triggered: {n_trig:,} | Win Rate: {wr:.2f}% | Option PnL: {tot_pnl:+,.2f} | PF: {pf:.2f}"
        ws["A2"].font = FONT_SUB

        cols = list(df_trig.columns)
        ws.row_dimensions[4].height = 28
        for c_i, c_name in enumerate(cols, 1):
            cell = ws.cell(row=4, column=c_i, value=c_name)
            cell.font = FONT_HEAD
            cell.fill = FILL_TEAL if c_name in HIGHLIGHT_COLS else FILL_BLUE
            cell.border = THIN_BORDER
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        for r_i, (_, row) in enumerate(df_trig.iterrows(), 1):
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
                if c_name == "Signal_Direction":
                    cell.fill = FILL_BUY if val == "BUY" else FILL_SELL
                    cell.font = FONT_BOLD
                elif c_name == "Trade_Outcome":
                    cell.font = FONT_WIN if val == "WIN" else FONT_LOSS

        ws.freeze_panes = "E5"
        for col in ws.columns:
            col_letter = get_column_letter(col[0].column)
            max_len = max(len(str(c.value or "")) for c in col[:60])
            ws.column_dimensions[col_letter].width = min(max(max_len + 3, 11), 28)

    # Summary sheet
    ws_sum = wb_out.create_sheet(title="Summary", index=0)
    ws_sum.views.sheetView[0].showGridLines = True
    ws_sum["A1"] = "20 Min Signals (1, 2, 3) — Strict Delta (<=0.35 / <=0.15) + 60m 3-Pt Decay"
    ws_sum["A1"].font = FONT_TITLE
    ws_sum["A2"] = "Source: 20_min_1_2_3_st10_10_3_opposite_exit_signals.xlsx | Entry at Next-Min Open after 1m Close <= S0 - 3.0"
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
