"""PERFECT TRADES v2: TP 60% decay + SL IV+3 (best combo from the grid).
09:20 | 0.15d wings | straddle>=130 | 15:00 | 195 qty.
Exports PERFECT_TRADES_V2.xlsx (Summary/Trades/Equity/By Year/By Weekday).
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("v2")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY
from tpsl_grid import atm_straddle
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

ENTRY = "09:20"
TP = 0.60
IV_SP = 3.0

trades = []
for year in YEARS:
    con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
    snap = ss.load_snap(con, ENTRY)
    strikes = ss.build_strikes(snap, targets=[0.15])
    strad = atm_straddle(snap)
    strikes = strikes.merge(strad, on="date", how="inner")
    strikes = strikes[strikes["straddle"] >= 130]
    intra = ss.load_intraday(con, strikes, ENTRY)
    con.close()
    for day, g in intra.groupby("date"):
        s = strikes[strikes["date"] == day]
        if not len(s):
            continue
        grid = ss.make_grid(g, s.iloc[0])
        if grid is None:
            continue
        e = grid.iloc[0]
        if e["prem"] <= 0:
            continue
        exit_prem, reason, exit_t = grid["prem"].iloc[-1], "TIME", "15:00"
        for t, r in grid.iterrows():
            if r["prem"] <= e["prem"] * (1 - TP):
                exit_prem, reason, exit_t = r["prem"], "TP", t
                break
            if r["iv"] >= e["iv"] + IV_SP:
                exit_prem, reason, exit_t = r["prem"], "SL_IV", t
                break
        row = dict(s.iloc[0])
        row.update({"exit": exit_prem, "reason": reason, "exit_t": exit_t,
                    "entry": e["prem"], "iv0": e["iv"], "minutes_held": len(grid)})
        row["pnl_rs"] = (row["entry"] - row["exit"]) * LOT_QTY
        trades.append(row)
    log.info("%d -> %d", year, len(trades))

m = pd.DataFrame(trades).sort_values("date").reset_index(drop=True)
m["weekday"] = m["date"].dt.day_name()
m["year"] = m["date"].dt.year
m["theta_rs"] = (-m["theta"] * LOT_QTY).round(0)
m["vega_rs"] = (-m["vega"] * LOT_QTY).round(0)
m["wing_put_pct"] = ((m["spot"] - m["put_strike"]) / m["spot"] * 100).round(2)
m["wing_call_pct"] = ((m["call_strike"] - m["spot"]) / m["spot"] * 100).round(2)

t = m.rename(columns={
    "date": "Date", "weekday": "Weekday", "year": "Year", "spot": "NIFTY @09:20",
    "dte": "DTE", "call_strike": "Short Call", "put_strike": "Short Put",
    "straddle": "ATM Straddle", "entry": "Entry Prem", "exit": "Exit Prem",
    "pnl_rs": "P&L (Rs)", "reason": "Exit Reason", "exit_t": "Exit Time",
    "minutes_held": "Mins Held", "iv0": "IV @Entry", "call_d": "Call Delta",
    "put_d": "Put Delta", "theta_rs": "Theta +Rs/day", "vega_rs": "Vega Rs/1%",
    "wing_put_pct": "Put Wing %", "wing_call_pct": "Call Wing %"})[
    ["Date", "Weekday", "Year", "NIFTY @09:20", "ATM Straddle", "DTE",
     "Short Put", "Put Delta", "Put Wing %", "Short Call", "Call Delta", "Call Wing %",
     "Entry Prem", "Exit Prem", "P&L (Rs)", "Exit Reason", "Exit Time", "Mins Held",
     "IV @Entry", "Theta +Rs/day", "Vega Rs/1%"]].round({"Entry Prem": 2, "Exit Prem": 2})
t.insert(15, "Entry Time", ENTRY)
t["P&L (Rs)"] = t["P&L (Rs)"].round(0)

cum = t["P&L (Rs)"].cumsum()
dd = (cum - cum.cummax()).min()
tp = (t["Exit Reason"] == "TP").mean() * 100
sl = (t["Exit Reason"].astype(str).str.startswith("SL")).mean() * 100
wins = (t["P&L (Rs)"] > 0).astype(int)
max_ls = int((wins.groupby((wins != wins.shift()).cumsum()).cumsum() * (wins == 0)).max())

summary = pd.DataFrame({"Metric": [
    "SYSTEM", "Entry", "Wings", "Filter", "TP", "SL", "Time Exit", "Qty",
    "Trades", "Win Rate %", "Total P&L (Rs)", "Avg/day (Rs)", "Median (Rs)",
    "Best Day (Rs)", "Worst Day (Rs)", "p5 (Rs)", "Max Drawdown (Rs)",
    "Return/DD (x)", "TP %", "SL %", "TIME %", "Max Consecutive Losses",
    "Avg Theta +Rs/day", "Avg Vega Rs/1%", "Avg Straddle (Rs)",
    "Est Annual % on 4L"],
    "Value": [
    "V2 - TP60/IV+3 (grid winner)", "09:20", "0.15 delta both sides",
    "ATM straddle >= Rs130", "60% premium decay", "IV >= entry+3.0",
    "15:00", LOT_QTY, len(t), round((t["P&L (Rs)"] > 0).mean() * 100, 1),
    round(t["P&L (Rs)"].sum(), 0), round(t["P&L (Rs)"].mean(), 0),
    round(t["P&L (Rs)"].median(), 0), round(t["P&L (Rs)"].max(), 0),
    round(t["P&L (Rs)"].min(), 0), round(t["P&L (Rs)"].quantile(.05), 0),
    round(dd, 0), round(t["P&L (Rs)"].sum() / abs(dd), 1),
    round(tp, 1), round(sl, 1), round(100 - tp - sl, 1), max_ls,
    round(t["Theta +Rs/day"].mean(), 0), round(t["Vega Rs/1%"].mean(), 0),
    round(t["ATM Straddle"].mean(), 0),
    round(t["P&L (Rs)"].mean() * 245 / 400000 * 100, 1)]})

curve = pd.DataFrame({"Date": t["Date"], "Daily P&L": t["P&L (Rs)"], "Equity": cum.round(0)})
by_year = t.groupby("Year").agg(
    Trades=("P&L (Rs)", "count"),
    Win_Pct=("P&L (Rs)", lambda v: round((v > 0).mean() * 100, 1)),
    Total_Rs=("P&L (Rs)", "sum"), Avg_Rs=("P&L (Rs)", "mean"),
    Worst=("P&L (Rs)", "min"),
    SL_Pct=("Exit Reason", lambda v: round(v.astype(str).str.startswith("SL").mean() * 100, 1))).reset_index()
by_wd = t.groupby("Weekday").agg(
    Trades=("P&L (Rs)", "count"),
    Win_Pct=("P&L (Rs)", lambda v: round((v > 0).mean() * 100, 1)),
    Avg_Rs=("P&L (Rs)", "mean")).reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]).reset_index()

path = OUT / "PERFECT_TRADES_V2_TP60.xlsx"
with pd.ExcelWriter(path, engine="openpyxl") as xw:
    for name, df in [("Summary", summary), ("Trades", t), ("Equity Curve", curve),
                     ("By Year", by_year), ("By Weekday", by_wd)]:
        df.to_excel(xw, sheet_name=name, index=False)
        ws = xw.sheets[name]
        fill = PatternFill("solid", fgColor="1F4E78")
        for j, col in enumerate(df.columns, 1):
            c = ws.cell(row=1, column=j)
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = fill
            w = min(max(12, len(str(col)) + 3,
                        int(df[col].astype(str).str.len().quantile(0.95)) + 2 if len(df) else 12), 34)
            ws.column_dimensions[get_column_letter(j)].width = w
        ws.freeze_panes = "A2"
        if name == "Trades":
            ws.auto_filter.ref = ws.dimensions
print("written:", path)
print("TOTAL Rs", round(t["P&L (Rs)"].sum()), "| N", len(t),
      "| win%", round((t["P&L (Rs)"] > 0).mean() * 100, 1),
      "| DD", round(dd), "| worst", round(t["P&L (Rs)"].min()),
      "| TP%", round(tp, 1), "SL%", round(sl, 1))
