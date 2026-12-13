"""V3: V2 (09:20 | 0.15d | >=130 | TP60% | SL IV+3 | 15:00) + yesterday-RV filter.
Skip day if  IV@entry < yesterday's annualized realized vol  (gap < 0).
Yesterday RV from daily_summary.csv 'Realized Vol % (1m returns)' x sqrt(252).
Exports PERFECT_TRADES_V3_YVOL.xlsx and prints with/without comparison.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("v3")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY, DAILY_SUMMARY
from tpsl_grid import atm_straddle
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

ENTRY = "09:20"
TP = 0.60
IV_SP = 3.0

# yesterday's realized vol
d = pd.read_csv(DAILY_SUMMARY, parse_dates=["Date"]).sort_values("Date")
d["prev_rv_ann"] = d["Realized Vol % (1m returns)"] * np.sqrt(252)
rv = d.set_index("Date")["prev_rv_ann"]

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
        prv = rv.get(day, np.nan)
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
                    "entry": e["prem"], "iv0": e["iv"], "minutes_held": len(grid),
                    "prev_rv": prv, "gap": e["iv"] - prv if np.isfinite(prv) else np.nan})
        row["pnl_rs"] = (row["entry"] - row["exit"]) * LOT_QTY
        trades.append(row)
    log.info("%d -> %d", year, len(trades))

m = pd.DataFrame(trades).sort_values("date").reset_index(drop=True)

def stats(x, label):
    cum = x["pnl_rs"].cumsum()
    dd = (cum - cum.cummax()).min()
    tp = (x["reason"] == "TP").mean() * 100
    sl = (x["reason"].astype(str).str.startswith("SL")).mean() * 100
    print(f"\n### {label} (N={len(x)}) ###")
    print(f"  win: {(x['pnl_rs']>0).mean()*100:5.1f}% | avg Rs{x['pnl_rs'].mean():7.0f} | total Rs{x['pnl_rs'].sum():10.0f} | "
          f"DD Rs{dd:9.0f} | worst Rs{x['pnl_rs'].min():8.0f} | ret/DD {x['pnl_rs'].sum()/abs(dd):.2f}")
    print(f"  exits: TP {tp:.1f}% | SL {sl:.1f}% | TIME {100-tp-sl:.1f}%")
    return dd

print("=" * 100)
print("V4 = V3 + IV band filter (trade only if 10 <= IV @entry <= 40)")
print("=" * 100)
dd_v2 = stats(m, "V2 WITHOUT vol filter (all >=130 days)")
v3 = m[m["gap"] >= 0]
dd_v3 = stats(v3, "V3 WITH vol filter (gap >= 0)")
band_kept = m[(m["iv0"] >= 10) & (m["iv0"] <= 40)]
band_out = m[(m["iv0"] < 10) | (m["iv0"] > 40)]
v4 = band_kept[band_kept["gap"] >= 0]
dd_v4 = stats(v4, "V4 = gap>=0 AND 10<=IV<=40")
if len(band_out):
    stats(band_out, "IV-BAND OUT days (IV<10 or IV>40) <- what the band removes")
print(f"\nDays removed by IV band: {len(band_out)} ({len(band_out)/len(m)*100:.1f}%)")
skipped = m[m["gap"] < 0]
if len(skipped):
    stats(skipped, "SKIPPED DAYS (gap < 0) <- what the filter removes")
print(f"\nDays skipped by filter: {len(skipped)} ({len(skipped)/len(m)*100:.1f}%)")

# export V4 workbook
v4 = v4.copy()
v4["weekday"] = v4["date"].dt.day_name()
v4["year"] = v4["date"].dt.year
v4["theta_rs"] = (-v3["theta"] * LOT_QTY).round(0)
v4["vega_rs"] = (-v3["vega"] * LOT_QTY).round(0)
v4["wing_put_pct"] = ((v3["spot"] - v3["put_strike"]) / v3["spot"] * 100).round(2)
v4["wing_call_pct"] = ((v3["call_strike"] - v3["spot"]) / v3["spot"] * 100).round(2)
v4["prev_rv"] = v4["prev_rv"].round(1)
v4["gap"] = v4["gap"].round(1)

t = v4.rename(columns={
    "date": "Date", "weekday": "Weekday", "year": "Year", "spot": "NIFTY @09:20",
    "dte": "DTE", "call_strike": "Short Call", "put_strike": "Short Put",
    "straddle": "ATM Straddle", "entry": "Entry Prem", "exit": "Exit Prem",
    "pnl_rs": "P&L (Rs)", "reason": "Exit Reason", "exit_t": "Exit Time",
    "minutes_held": "Mins Held", "iv0": "IV @Entry", "call_d": "Call Delta",
    "put_d": "Put Delta", "theta_rs": "Theta +Rs/day", "vega_rs": "Vega Rs/1%",
    "wing_put_pct": "Put Wing %", "wing_call_pct": "Call Wing %",
    "prev_rv": "Yest RV ann %", "gap": "IV-RV Gap"})[
    ["Date", "Weekday", "Year", "NIFTY @09:20", "ATM Straddle", "DTE",
     "Short Put", "Put Delta", "Put Wing %", "Short Call", "Call Delta", "Call Wing %",
     "Entry Prem", "Exit Prem", "P&L (Rs)", "Exit Reason", "Exit Time",
     "Mins Held", "IV @Entry", "Yest RV ann %", "IV-RV Gap", "Theta +Rs/day", "Vega Rs/1%"]]
t.insert(15, "Entry Time", ENTRY)
t = t.round({"Entry Prem": 2, "Exit Prem": 2})
t["P&L (Rs)"] = t["P&L (Rs)"].round(0)

cum = t["P&L (Rs)"].cumsum()
dd = (cum - cum.cummax()).min()
tp = (t["Exit Reason"] == "TP").mean() * 100
sl = (t["Exit Reason"].astype(str).str.startswith("SL")).mean() * 100
summary = pd.DataFrame({"Metric": [
    "SYSTEM", "Entry", "Wings", "Filters", "TP", "SL", "Time Exit", "Qty",
    "Trades", "Days Skipped by Vol Filter", "Win Rate %", "Total P&L (Rs)",
    "Avg/day (Rs)", "Median (Rs)", "Worst Day (Rs)", "p5 (Rs)", "Max Drawdown (Rs)",
    "Return/DD (x)", "TP %", "SL %", "TIME %", "Avg Theta +Rs/day", "Avg Vega Rs/1%",
    "Est Annual % on 4L"],
    "Value": [
    "V4 - TP60/IV+3 + yvol + IV band 10-40", "09:20", "0.15 delta both sides",
    "straddle>=130 AND IV>=yest RV AND 10<=IV<=40", "60% premium decay", "IV >= entry+3.0",
    "15:00", LOT_QTY, len(t), len(skipped),
    round((t["P&L (Rs)"] > 0).mean() * 100, 1), round(t["P&L (Rs)"].sum(), 0),
    round(t["P&L (Rs)"].mean(), 0), round(t["P&L (Rs)"].median(), 0),
    round(t["P&L (Rs)"].min(), 0), round(t["P&L (Rs)"].quantile(.05), 0),
    round(dd, 0), round(t["P&L (Rs)"].sum() / abs(dd), 1),
    round(tp, 1), round(sl, 1), round(100 - tp - sl, 1),
    round(t["Theta +Rs/day"].mean(), 0), round(t["Vega Rs/1%"].mean(), 0),
    round(t["P&L (Rs)"].mean() * 245 / 400000 * 100, 1)]})
curve = pd.DataFrame({"Date": t["Date"], "Daily P&L": t["P&L (Rs)"], "Equity": cum.round(0)})

path = OUT / "PERFECT_TRADES_V4_IVBAND.xlsx"

# Daily vol log: every day (kept + skipped) with vol data and outcome
full = m.copy()
full["weekday"] = full["date"].dt.day_name()
full["Filter Decision"] = np.where((full["gap"] >= 0) & (full["iv0"] >= 10) & (full["iv0"] <= 40), "TRADE", "SKIP")
full["Yest RV ann %"] = full["prev_rv"].round(1)
full["IV-RV Gap"] = full["gap"].round(1)
full["P&L (Rs)"] = np.where(full["Filter Decision"] == "TRADE", full["pnl_rs"].round(0), 0)
vol_log = full.rename(columns={
    "date": "Date", "weekday": "Weekday", "spot": "NIFTY @09:20",
    "straddle": "ATM Straddle", "iv0": "IV @Entry",
    "reason": "Exit Reason"})[
    ["Date", "Weekday", "NIFTY @09:20", "ATM Straddle", "IV @Entry",
     "Yest RV ann %", "IV-RV Gap", "Filter Decision", "Exit Reason", "P&L (Rs)"]]
vol_log.insert(0, "Entry Time", ENTRY)

with pd.ExcelWriter(path, engine="openpyxl") as xw:
    for name, df in [("Summary", summary), ("Trades", t), ("Equity Curve", curve),
                     ("Daily Vol Log", vol_log)]:
        df.to_excel(xw, sheet_name=name, index=False)
        ws = xw.sheets[name]
        fill = PatternFill("solid", fgColor="1F4E78")
        for j, col in enumerate(df.columns, 1):
            c = ws.cell(row=1, column=j)
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = fill
            w = min(max(12, len(str(col)) + 3), 34)
            ws.column_dimensions[get_column_letter(j)].width = w
        ws.freeze_panes = "A2"
        if name == "Trades":
            ws.auto_filter.ref = ws.dimensions
print("\nwritten:", path)
