"""NO-FILTER trade log: every day, 09:20, 0.15d wings, TP60% | SL IV+3 | 15:00.
No entry filters whatsoever. Exports PERFECT_TRADES_V10_NOFILTER.xlsx.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("v10")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

ENTRY = "09:20"
TP = 0.60
IV_SP = 3.0

trades_by_sl = {sp: [] for sp in [1.0, 1.5, 2.0, 3.0]}
for year in YEARS:
    con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
    snap = ss.load_snap(con, ENTRY)
    strikes = []
    for day, g in snap.groupby("date"):
        e = g[(g["dte"] >= 0)]
        if not len(e):
            continue
        e = e[e["dte"] == e["dte"].min()]
        spot = e["spot"].median()
        if not np.isfinite(spot) or spot <= 0:
            continue
        atm = int(np.floor(spot / 50 + 0.5)) * 50
        ce = e[(e["option_type"] == "CE") & (e["strike"] == atm)].dropna(subset=["close", "iv"])
        pe = e[(e["option_type"] == "PE") & (e["strike"] == atm)].dropna(subset=["close", "iv"])
        if not len(ce) or not len(pe):
            continue
        straddle = ce["close"].iloc[0] + pe["close"].iloc[0]
        dte = int(e["dte"].iloc[0])
        T = max(dte, 0.1) / 365.0
        iv = np.nanmean([ce["iv"].iloc[0], pe["iv"].iloc[0]])
        if not np.isfinite(iv) or iv <= 0 or iv >= 150:
            continue
        th_c, vg_c = ss.bs_theta_vega(spot, atm, T, iv / 100)
        th_p, vg_p = ss.bs_theta_vega(spot, atm, T, iv / 100)
        strikes.append({"date": day, "expiry": e["expiry"].iloc[0], "tgt": 0.5, "spot": spot,
                        "dte": dte, "straddle": straddle, "call_strike": atm, "put_strike": atm,
                        "entry_prem": straddle, "iv0": iv, "theta": th_c + th_p, "vega": vg_c + vg_p,
                        "call_d": abs(ce["delta"].iloc[0]) if np.isfinite(ce["delta"].iloc[0]) else np.nan,
                        "put_d": abs(pe["delta"].iloc[0]) if np.isfinite(pe["delta"].iloc[0]) else np.nan})
    strikes = pd.DataFrame(strikes)
    strad = {}
    for day, g in snap.groupby("date"):
        e = g[g["dte"] >= 0]
        if not len(e):
            continue
        e = e[e["dte"] == e["dte"].min()]
        s0 = e["spot"].median()
        if not np.isfinite(s0) or s0 <= 0:
            continue
        atm = int(np.floor(s0 / 50 + 0.5)) * 50
        ce = e[(e["option_type"] == "CE") & (e["strike"] == atm)]
        pe = e[(e["option_type"] == "PE") & (e["strike"] == atm)]
        if len(ce) and len(pe):
            strad[day] = ce["close"].iloc[0] + pe["close"].iloc[0]
    strikes["straddle"] = strikes["date"].map(strad)
    strikes = strikes[strikes["straddle"] < 130]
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
        for sp in trades_by_sl:
            exit_prem, reason, exit_t = grid["prem"].iloc[-1], "TIME", "15:00"
            for t, r in grid.iterrows():
                if r["prem"] <= e["prem"] * (1 - TP):
                    exit_prem, reason, exit_t = r["prem"], "TP", t
                    break
                if r["iv"] >= e["iv"] + sp:
                    exit_prem, reason, exit_t = r["prem"], "SL_IV", t
                    break
            row = dict(s.iloc[0])
            row.update({"entry": e["prem"], "exit": exit_prem, "reason": reason, "exit_t": exit_t})
            row["pnl_rs"] = (row["entry"] - row["exit"]) * LOT_QTY
            trades_by_sl[sp].append(row)
        log.info("%d", year)

print("=" * 100)
print("CHEAP-DAY SELL-ATM-STRADDLE: IV SL grid | TP60 | 15:00")
print("=" * 100)
best = None
for sp, rows in trades_by_sl.items():
    m = pd.DataFrame(rows)
    cum = m["pnl_rs"].cumsum()
    dd = (cum - cum.cummax()).min()
    tp = (m["reason"] == "TP").mean() * 100
    sl = (m["reason"].astype(str).str.startswith("SL")).mean() * 100
    rdd = m["pnl_rs"].sum() / abs(dd)
    print(f"\n### SL = IV+{sp} (N={len(m)}) ###")
    print(f"  win: {(m['pnl_rs']>0).mean()*100:5.1f}% | avg Rs{m['pnl_rs'].mean():7.0f} | total Rs{m['pnl_rs'].sum():9.0f} | "
          f"DD Rs{dd:9.0f} | worst Rs{m['pnl_rs'].min():8.0f} | ret/DD {rdd:.2f}")
    print(f"  exits: TP {tp:.1f}% | SL {sl:.1f}% | TIME {100-tp-sl:.1f}%")
    if best is None or rdd > best[0]:
        best = (rdd, sp, m)

m = best[2].sort_values("date").reset_index(drop=True)
tp = (m["reason"] == "TP").mean() * 100
sl = (m["reason"].astype(str).str.startswith("SL")).mean() * 100
m["weekday"] = m["date"].dt.day_name()
m["year"] = m["date"].dt.year
m["theta_rs"] = (-m["theta"] * LOT_QTY).round(0)
m["vega_rs"] = (-m["vega"] * LOT_QTY).round(0)
t = m.rename(columns={
    "date": "Date", "weekday": "Weekday", "year": "Year", "spot": "NIFTY @09:20",
    "dte": "DTE", "call_strike": "Short Call", "put_strike": "Short Put",
    "straddle": "ATM Straddle", "entry": "Entry Prem", "exit": "Exit Prem",
    "pnl_rs": "P&L (Rs)", "reason": "Exit Reason", "exit_t": "Exit Time",
    "iv0": "IV @Entry", "call_d": "Call Delta", "put_d": "Put Delta",
    "theta_rs": "Theta +Rs/day", "vega_rs": "Vega Rs/1%"})[
    ["Date", "Weekday", "Year", "NIFTY @09:20", "ATM Straddle", "DTE",
     "Short Put", "Put Delta", "Short Call", "Call Delta",
     "Entry Prem", "Exit Prem", "P&L (Rs)", "Exit Reason", "Exit Time",
     "IV @Entry", "Theta +Rs/day", "Vega Rs/1%"]]
t.insert(3, "Entry Time", ENTRY)
t = t.round({"Entry Prem": 2, "Exit Prem": 2})
t["P&L (Rs)"] = t["P&L (Rs)"].round(0)

cum = t["P&L (Rs)"].cumsum()
dd = (cum - cum.cummax()).min()
tp = (t["Exit Reason"] == "TP").mean() * 100
sl = (t["Exit Reason"].astype(str).str.startswith("SL")).mean() * 100
summary = pd.DataFrame({"Metric": ["SYSTEM", "Entry Filters", "Trades", "Win %", "Total Rs",
                                   "Avg/day Rs", "Worst Rs", "Max DD Rs", "Return/DD", "TP %", "SL %", "TIME %"],
                        "Value": ["CHEAP-DAY-ONLY (no filters)", "straddle < 130 only", len(t),
                                  round((t["P&L (Rs)"] > 0).mean() * 100, 1),
                                  round(t["P&L (Rs)"].sum(), 0), round(t["P&L (Rs)"].mean(), 0),
                                  round(t["P&L (Rs)"].min(), 0), round(dd, 0),
                                  round(t["P&L (Rs)"].sum() / abs(dd), 1),
                                  round(tp, 1), round(sl, 1), round(100 - tp - sl, 1)]})
print("=" * 100)
print("CHEAP-DAY STRADDLE: straddle < 130 @09:20 -> SELL ATM STRADDLE | TP60 | SL IV+3 | 15:00")
print("=" * 100)
print(summary.to_string(index=False))
path = OUT / f"PERFECT_TRADES_STRADDLE_SL{best[1]}.xlsx"
with pd.ExcelWriter(path, engine="openpyxl") as xw:
    for name, df in [("Summary", summary), ("Trades", t),
                     ("Equity Curve", pd.DataFrame({"Date": t["Date"], "P&L": t["P&L (Rs)"], "Equity": cum.round(0)}))]:
        df.to_excel(xw, sheet_name=name, index=False)
        ws = xw.sheets[name]
        fill = PatternFill("solid", fgColor="1F4E78")
        for j, col in enumerate(df.columns, 1):
            c = ws.cell(row=1, column=j)
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = fill
            ws.column_dimensions[get_column_letter(j)].width = min(max(12, len(str(col)) + 3), 34)
        ws.freeze_panes = "A2"
        if name == "Trades":
            ws.auto_filter.ref = ws.dimensions
print("\nwritten:", path)
