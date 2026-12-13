"""Proper historical-vol from REAL NIFTY_50_1m_2021_2026.csv.
- Real session RV per day (1-min close returns, sqrt(375)) -> annualized x sqrt(252)
- hist RV = 20-session rolling mean (prior days only)
- V6 = V4 filters (with REAL yesterday-RV, not parity proxy) + IV - histRV > 3
Compares proxy-RV vs real-RV for 2021-2023, reports V4/V5/V6, exports trades.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("hv")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

ENTRY = "09:20"
TP = 0.60
IV_SP = 3.0
WIN = 20
GAP_MIN = 3.0
ROOT = Path(r"E:\option data\straddle_research")

# ---- 1. real realized vol from the NIFTY 1-min file ----
spot = pd.read_csv(ROOT / "NIFTY_50_1m_2021_2026.csv", parse_dates=["datetime"])
spot["date"] = spot["datetime"].dt.normalize()
MIN_PER_SESSION = 375

def session_rv(g):
    r = g["close"].pct_change().dropna()
    return float(r.std() * np.sqrt(MIN_PER_SESSION) * 100) if len(r) > 10 else np.nan

rv = spot.groupby("date").apply(session_rv).rename("rv_real").reset_index()
rv = rv.sort_values("date")
rv["rv_real_ann"] = rv["rv_real"] * np.sqrt(252)
rv["prev_rv_ann"] = rv["rv_real_ann"].shift(1)          # yesterday, known at entry
rv["hist_rv_ann"] = rv["rv_real_ann"].rolling(WIN, min_periods=10).mean().shift(1)
rv.to_csv(OUT / "realized_vol_history.csv", index=False)
log.info("real RV computed for %d days", len(rv))

# compare with proxy RV from daily_summary for 2021-2023
d = pd.read_csv(OUT / "daily_summary.csv", parse_dates=["Date"])
old = d[["Date", "Realized Vol % (1m returns)", "Spot Source"]].copy()
old["old_ann"] = old["Realized Vol % (1m returns)"] * np.sqrt(252)
cmp_ = old.merge(rv.rename(columns={"date": "Date"}), on="Date", how="inner")
old_proxy = cmp_[cmp_["Spot Source"] == "SYNTHETIC_PARITY_PROXY"]
if len(old_proxy):
    diff = (old_proxy["old_ann"] - old_proxy["rv_real_ann"])
    print(f"\nPROXY vs REAL RV (2021-2023, N={len(old_proxy)}):")
    print(f"  mean proxy {old_proxy['old_ann'].mean():.1f}% | real {old_proxy['rv_real_ann'].mean():.1f}% | "
          f"proxy under-reads by {diff.mean():.1f} pts (median {diff.median():.1f})")

RVMAP = rv.set_index("date")


def backtest(sel):
    trades = []
    for year in YEARS:
        sub = sel[sel["date"].dt.year == year]
        if not len(sub):
            continue
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        intra = ss.load_intraday(con, sub, ENTRY)
        con.close()
        for day, g in intra.groupby("date"):
            s = sub[sub["date"] == day]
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
            row.update({"entry": e["prem"], "exit": exit_prem, "reason": reason, "exit_t": exit_t})
            row["pnl_rs"] = (row["entry"] - row["exit"]) * LOT_QTY
            trades.append(row)
    return pd.DataFrame(trades)


def stats(x, label):
    cum = x["pnl_rs"].cumsum()
    dd = (cum - cum.cummax()).min()
    tp = (x["reason"] == "TP").mean() * 100
    sl = (x["reason"].astype(str).str.startswith("SL")).mean() * 100
    print(f"\n### {label} (N={len(x)}) ###")
    print(f"  win: {(x['pnl_rs']>0).mean()*100:5.1f}% | avg Rs{x['pnl_rs'].mean():7.0f} | total Rs{x['pnl_rs'].sum():10.0f} | "
          f"DD Rs{dd:9.0f} | worst Rs{x['pnl_rs'].min():8.0f} | ret/DD {x['pnl_rs'].sum()/abs(dd):.2f}")
    print(f"  exits: TP {tp:.1f}% | SL {sl:.1f}% | TIME {100-tp-sl:.1f}%")
    return x


# ---- 2. day universe with all filters ----
days = []
for year in YEARS:
    con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
    snap = ss.load_snap(con, ENTRY)
    strikes = ss.build_strikes(snap, targets=[0.15])
    con.close()
    for _, r in strikes.iterrows():
        days.append(r)
m = pd.DataFrame(days)
m["straddle"] = np.nan
# straddle per day
strad = {}
for year in YEARS:
    con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
    snap = ss.load_snap(con, ENTRY)
    for day, g in snap.groupby("date"):
        e = g[g["dte"] >= 0]
        if not len(e):
            continue
        e = e[e["dte"] == e["dte"].min()]
        spot0 = e["spot"].median()
        if not np.isfinite(spot0) or spot0 <= 0:
            continue
        atm = int(np.floor(spot0 / 50 + 0.5)) * 50
        ce = e[(e["option_type"] == "CE") & (e["strike"] == atm)]
        pe = e[(e["option_type"] == "PE") & (e["strike"] == atm)]
        if len(ce) and len(pe):
            strad[day] = ce["close"].iloc[0] + pe["close"].iloc[0]
    con.close()
m["straddle"] = m["date"].map(strad)
m["prev_rv"] = m["date"].map(RVMAP["prev_rv_ann"])
m["hist_rv"] = m["date"].map(RVMAP["hist_rv_ann"])
m["gap_rv"] = m["iv0"] - m["prev_rv"]
m["hgap_rv"] = m["iv0"] - m["hist_rv"]

base = m[(m["straddle"] >= 130) & (m["iv0"] >= 10) & (m["iv0"] <= 40) & (m["gap_rv"] >= 0)].copy()
base["theta_rs"] = -base["theta"] * LOT_QTY
v6 = base[(base["hgap_rv"] > GAP_MIN) & (base["theta_rs"] > 4000)].copy()
print("=" * 100)
print(f"V7 = V6 + theta > 4000 Rs/day  (hist={WIN}d real RV, gap>{GAP_MIN})")
print("=" * 100)
print("V4-pass days:", len(base), "| V7-pass days:", len(v6), f"({len(v6)/max(len(base),1)*100:.0f}%)")
bt4 = backtest(base)
stats(bt4, "V4 with REAL RV (reference)")
bt6 = backtest(v6)
stats(bt6, "V7 = gap>3 AND theta>4000")
stats(bt4[~bt4["date"].isin(v6["date"])], "V4 days removed by V7 filters")

# ---- export V6 ----
x = bt6.sort_values("date").reset_index(drop=True)
x["weekday"] = x["date"].dt.day_name()
x["theta_rs"] = (-x["theta"] * LOT_QTY).round(0)
x["vega_rs"] = (-x["vega"] * LOT_QTY).round(0)
t = x.rename(columns={
    "date": "Date", "weekday": "Weekday", "spot": "NIFTY @09:20", "dte": "DTE",
    "call_strike": "Short Call", "put_strike": "Short Put", "straddle": "ATM Straddle",
    "entry": "Entry Prem", "exit": "Exit Prem", "pnl_rs": "P&L (Rs)",
    "reason": "Exit Reason", "exit_t": "Exit Time", "iv0": "IV @Entry",
    "theta_rs": "Theta +Rs/day", "vega_rs": "Vega Rs/1%"})[
    ["Date", "Weekday", "NIFTY @09:20", "ATM Straddle", "DTE", "Short Put", "Short Call",
     "Entry Prem", "Exit Prem", "P&L (Rs)", "Exit Reason", "Exit Time",
     "IV @Entry", "Theta +Rs/day", "Vega Rs/1%"]]
t.insert(12, "Hist RV 20d", x["hist_rv"].round(1).values)
t.insert(13, "IV-HistRV Gap", x["hgap_rv"].round(1).values)
t.insert(3, "Entry Time", ENTRY)
t = t.round({"Entry Prem": 2, "Exit Prem": 2})
t["P&L (Rs)"] = t["P&L (Rs)"].round(0)
cum = t["P&L (Rs)"].cumsum()
dd = (cum - cum.cummax()).min()
summary = pd.DataFrame({"Metric": ["SYSTEM", "Filters", "Trades", "Win %", "Total Rs",
                                   "Avg/day Rs", "Worst Rs", "Max DD Rs", "Return/DD"],
                        "Value": ["V6 histRV>3 (REAL spot)", "straddle>=130 | IV10-40 | IV>=yestRV | IV>histRV+3",
                                  len(t), round((t["P&L (Rs)"] > 0).mean() * 100, 1),
                                  round(t["P&L (Rs)"].sum(), 0), round(t["P&L (Rs)"].mean(), 0),
                                  round(t["P&L (Rs)"].min(), 0), round(dd, 0),
                                  round(t["P&L (Rs)"].sum() / abs(dd), 1)]})
curve = pd.DataFrame({"Date": t["Date"], "Daily P&L": t["P&L (Rs)"], "Equity": cum.round(0)})
vlog = base.copy()
vlog["Decision"] = np.where(vlog["hgap_rv"] > GAP_MIN, "TRADE", "SKIP (gap<=3)")
vlog = vlog.rename(columns={"date": "Date", "iv0": "IV @Entry", "hist_rv": "Hist RV 20d",
                            "hgap_rv": "IV-HistRV Gap"})
vlog = vlog[["Date", "straddle", "IV @Entry", "Hist RV 20d", "IV-HistRV Gap", "Decision"]]
path = OUT / "PERFECT_TRADES_V7_THETA4K.xlsx"
with pd.ExcelWriter(path, engine="openpyxl") as xw:
    for name, df in [("Summary", summary), ("Trades", t), ("Equity Curve", curve), ("Daily RV Log", vlog)]:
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
