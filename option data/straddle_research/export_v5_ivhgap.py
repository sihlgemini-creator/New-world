"""V5: V4 + IV-vs-historical-IV gap filter.
hist IV = 20-day rolling mean of 09:20 ATM IV (prior 20 sessions, no lookahead).
Trade only if  IV@09:20 - histIV > 3  (fear elevated vs its own history).
Exports PERFECT_TRADES_V5_IVHGAP.xlsx (Summary/Trades/Equity/Daily Vol Log).
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("v5")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY, DAILY_SUMMARY
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

ENTRY = "09:20"
TP = 0.60
IV_SP = 3.0
HIST_WIN = 20
GAP_MIN = 3.0

d = pd.read_csv(DAILY_SUMMARY, parse_dates=["Date"]).sort_values("Date")
d["prev_rv_ann"] = d["Realized Vol % (1m returns)"] * np.sqrt(252)
RV = d.set_index("Date")["prev_rv_ann"]


def atm_iv_row(g):
    e = g[g["dte"] >= 0]
    if not len(e):
        return None
    e = e[e["dte"] == e["dte"].min()]
    spot = e["spot"].median()
    if not np.isfinite(spot) or spot <= 0:
        return None
    atm = int(np.floor(spot / 50 + 0.5)) * 50
    ce = e[(e["option_type"] == "CE") & (e["strike"] == atm)]
    pe = e[(e["option_type"] == "PE") & (e["strike"] == atm)]
    if not len(ce) or not len(pe):
        return None
    return {"straddle": ce["close"].iloc[0] + pe["close"].iloc[0],
            "iv": (ce["iv"].iloc[0] + pe["iv"].iloc[0]) / 2}


def main():
    days = []
    for year in YEARS:
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        snap = ss.load_snap(con, ENTRY)
        strikes = ss.build_strikes(snap, targets=[0.15])
        atm = {}
        for day, g in snap.groupby("date"):
            r = atm_iv_row(g)
            if r:
                atm[day] = r
        strikes = strikes.copy()
        strikes["straddle"] = strikes["date"].map(lambda x: atm.get(x, {}).get("straddle", np.nan))
        strikes["atm_iv"] = strikes["date"].map(lambda x: atm.get(x, {}).get("iv", np.nan))
        con.close()
        for _, r in strikes.iterrows():
            days.append(r)
        log.info("%d -> %d", year, len(days))
    m = pd.DataFrame(days).sort_values("date").reset_index(drop=True)
    # historical IV: 20-session rolling mean of atm_iv, shifted 1 (prior sessions only)
    m["hist_iv"] = m["atm_iv"].rolling(HIST_WIN, min_periods=10).mean().shift(1)
    m["iv_hgap"] = m["iv0"] - m["hist_iv"]

    def stats(x, label):
        if not len(x):
            print(f"\n### {label}: NO TRADES ###")
            return None
        cum = x["pnl_rs"].cumsum()
        dd = (cum - cum.cummax()).min()
        tp = (x["reason"] == "TP").mean() * 100
        sl = (x["reason"].astype(str).str.startswith("SL")).mean() * 100
        print(f"\n### {label} (N={len(x)}) ###")
        print(f"  win: {(x['pnl_rs']>0).mean()*100:5.1f}% | avg Rs{x['pnl_rs'].mean():7.0f} | total Rs{x['pnl_rs'].sum():10.0f} | "
              f"DD Rs{dd:9.0f} | worst Rs{x['pnl_rs'].min():8.0f} | ret/DD {x['pnl_rs'].sum()/abs(dd):.2f}")
        print(f"  exits: TP {tp:.1f}% | SL {sl:.1f}% | TIME {100-tp-sl:.1f}%")
        return dd

    # backtest engine: per day grid eval (re-query intraday for candidate days)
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
                row.update({"entry": e["prem"], "exit": exit_prem, "reason": reason,
                            "exit_t": exit_t, "minutes_held": len(grid),
                            "atm_iv": s.iloc[0].get("atm_iv", np.nan),
                            "hist_iv": s.iloc[0].get("hist_iv", np.nan),
                            "iv_hgap": s.iloc[0].get("iv_hgap", np.nan)})
                row["pnl_rs"] = (row["entry"] - row["exit"]) * LOT_QTY
                trades.append(row)
        return pd.DataFrame(trades)

    m["prev_rv"] = m["date"].map(RV)
    m["gap"] = m["iv0"] - m["prev_rv"]
    base = m[(m["straddle"] >= 130) & (m["iv0"] >= 10) & (m["iv0"] <= 40) & (m["gap"] >= 0)].copy()
    v5 = base[base["iv_hgap"] > GAP_MIN].copy()
    print("=" * 100)
    print(f"V5 = V4 + IV-histIV gap > {GAP_MIN} (hist = {HIST_WIN}-session mean of 09:20 IV, prior only)")
    print("=" * 100)
    print("days passing V4 filters:", len(base), "| passing V5 gap filter:", len(v5),
          f"({len(v5)/max(len(base),1)*100:.0f}%)")
    bt_v4 = backtest(base)
    stats(bt_v4, "V4 (reference, no hist-IV filter)")
    bt_v5 = backtest(v5)
    stats(bt_v5, "V5 (+ hist-IV gap > 3)")
    stats(bt_v4[~bt_v4["date"].isin(v5["date"])], "V4 days REMOVED by gap>3 filter")

    # ---- export V5 workbook
    x = bt_v5.sort_values("date").reset_index(drop=True)
    x["weekday"] = x["date"].dt.day_name()
    x["year"] = x["date"].dt.year
    x["theta_rs"] = (-x["theta"] * LOT_QTY).round(0)
    x["vega_rs"] = (-x["vega"] * LOT_QTY).round(0)
    x["wing_put_pct"] = ((x["spot"] - x["put_strike"]) / x["spot"] * 100).round(2)
    x["wing_call_pct"] = ((x["call_strike"] - x["spot"]) / x["spot"] * 100).round(2)
    t = x.rename(columns={
        "date": "Date", "weekday": "Weekday", "year": "Year", "spot": "NIFTY @09:20",
        "dte": "DTE", "call_strike": "Short Call", "put_strike": "Short Put",
        "straddle": "ATM Straddle", "entry": "Entry Prem", "exit": "Exit Prem",
        "pnl_rs": "P&L (Rs)", "reason": "Exit Reason", "exit_t": "Exit Time",
        "iv0": "IV @Entry", "call_d": "Call Delta", "put_d": "Put Delta",
        "theta_rs": "Theta +Rs/day", "vega_rs": "Vega Rs/1%",
        "wing_put_pct": "Put Wing %", "wing_call_pct": "Call Wing %",
        "atm_iv": "ATM IV", "hist_iv": "Hist IV 20d", "iv_hgap": "IV-Hist Gap"})[
        ["Date", "Weekday", "Year", "NIFTY @09:20", "ATM Straddle", "DTE",
         "Short Put", "Put Delta", "Put Wing %", "Short Call", "Call Delta", "Call Wing %",
         "Entry Prem", "Exit Prem", "P&L (Rs)", "Exit Reason", "Exit Time",
         "IV @Entry", "Hist IV 20d", "IV-Hist Gap", "Theta +Rs/day", "Vega Rs/1%"]]
    t = t.round({"Entry Prem": 2, "Exit Prem": 2})
    t["P&L (Rs)"] = t["P&L (Rs)"].round(0)
    t.insert(15, "Entry Time", ENTRY)
    cum = t["P&L (Rs)"].cumsum()
    dd = (cum - cum.cummax()).min()
    summary = pd.DataFrame({"Metric": [
        "SYSTEM", "Entry", "Wings", "Filters", "TP", "SL", "Time Exit", "Qty",
        "Trades", "Win Rate %", "Total P&L (Rs)", "Avg/day (Rs)", "Median (Rs)",
        "Worst Day (Rs)", "p5 (Rs)", "Max Drawdown (Rs)", "Return/DD (x)",
        "Avg Theta +Rs/day", "Avg Vega Rs/1%", "Est Annual % on 4L"],
        "Value": [
        "V5 - V4 + IV-histIV gap>3", "09:20", "0.15 delta both sides",
        "straddle>=130 | IV 10-40 | IV>=yestRV | IV>histIV+3", "60% decay",
        "IV >= entry+3.0", "15:00", LOT_QTY, len(t),
        round((t["P&L (Rs)"] > 0).mean() * 100, 1), round(t["P&L (Rs)"].sum(), 0),
        round(t["P&L (Rs)"].mean(), 0), round(t["P&L (Rs)"].median(), 0),
        round(t["P&L (Rs)"].min(), 0), round(t["P&L (Rs)"].quantile(.05), 0),
        round(dd, 0), round(t["P&L (Rs)"].sum() / abs(dd), 1),
        round(t["Theta +Rs/day"].mean(), 0), round(t["Vega Rs/1%"].mean(), 0),
        round(t["P&L (Rs)"].mean() * 245 / 400000 * 100, 1)]})
    curve = pd.DataFrame({"Date": t["Date"], "Daily P&L": t["P&L (Rs)"], "Equity": cum.round(0)})
    vlog = base.copy()
    vlog["Filter Decision"] = np.where(vlog["iv_hgap"] > GAP_MIN, "TRADE", "SKIP (gap<=3)")
    vlog2 = vlog.rename(columns={"date": "Date", "spot": "NIFTY @09:20",
        "straddle": "ATM Straddle", "iv0": "IV @Entry", "hist_iv": "Hist IV 20d",
        "iv_hgap": "IV-Hist Gap"})[
        ["Date", "NIFTY @09:20", "ATM Straddle", "IV @Entry", "Hist IV 20d",
         "IV-Hist Gap", "Filter Decision"]]
    path = OUT / "PERFECT_TRADES_V5_IVHGAP.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in [("Summary", summary), ("Trades", t), ("Equity Curve", curve),
                         ("Daily IV Log", vlog2)]:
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


if __name__ == "__main__":
    main()
