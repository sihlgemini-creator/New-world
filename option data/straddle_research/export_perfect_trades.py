"""Final master Excel: keep->130 filter, 0.15d wings @09:20, TP50/IV+3/15:00.
Source: conditional_delta_trades.csv (verified, hardened pipeline output)."""
from pathlib import Path
import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

OUT = Path(r"E:\option data\straddle_research\output")
LOT = 195

m = pd.read_csv(OUT / "conditional_delta_trades.csv", parse_dates=["date"])
m = m[(m["used_tgt"] == 0.15) & (m["straddle"] >= 130)].sort_values("date").copy()
m["weekday"] = m["date"].dt.day_name()
m["year"] = m["date"].dt.year
m["theta_rs"] = (-m["theta"] * LOT).round(0)
m["vega_rs"] = (-m["vega"] * LOT).round(0)
m["wing_put_pct"] = ((m["spot"] - m["put_strike"]) / m["spot"] * 100).round(2)
m["wing_call_pct"] = ((m["call_strike"] - m["spot"]) / m["spot"] * 100).round(2)

trades = m.rename(columns={
    "date": "Date", "weekday": "Weekday", "year": "Year", "spot": "NIFTY @09:20",
    "dte": "DTE", "call_strike": "Short Call", "put_strike": "Short Put",
    "straddle": "ATM Straddle", "entry": "Entry Prem", "exit": "Exit Prem",
    "pnl_rs": "P&L (Rs)", "reason": "Exit Reason", "exit_t": "Exit Time",
    "minutes_held": "Mins Held", "iv0": "IV @Entry",
    "call_d": "Call Delta", "put_d": "Put Delta",
    "theta_rs": "Theta +Rs/day", "vega_rs": "Vega Rs/1%",
    "wing_put_pct": "Put Wing %", "wing_call_pct": "Call Wing %"})[
    ["Date", "Weekday", "Year", "NIFTY @09:20", "ATM Straddle", "DTE",
     "Short Put", "Put Delta", "Put Wing %", "Short Call", "Call Delta", "Call Wing %",
     "Entry Prem", "Exit Prem", "P&L (Rs)", "Exit Reason", "Exit Time", "Mins Held",
     "IV @Entry", "Theta +Rs/day", "Vega Rs/1%"]].round({"Entry Prem": 2, "Exit Prem": 2})
trades["P&L (Rs)"] = trades["P&L (Rs)"].round(0)

cum = trades["P&L (Rs)"].cumsum()
dd = (cum - cum.cummax()).min()
tp = (trades["Exit Reason"] == "TP").mean() * 100
sl = (trades["Exit Reason"].astype(str).str.startswith("SL")).mean() * 100
# streaks
wins = (trades["P&L (Rs)"] > 0).astype(int)
max_loss_streak = (wins.groupby((wins != wins.shift()).cumsum()).cumsum() * (wins == 0)).max()

summary = pd.DataFrame({"Metric": [
    "SYSTEM", "Entry", "Wings", "Filters", "TP", "SL", "Time Exit", "Qty",
    "Trades", "Win Rate %", "Total P&L (Rs)", "Avg/day (Rs)", "Median (Rs)",
    "Best Day (Rs)", "Worst Day (Rs)", "p5 (Rs)", "Max Drawdown (Rs)",
    "Return/DD (x)", "TP %", "SL %", "TIME %", "Max Consecutive Losses",
    "Avg Theta +Rs/day", "Avg Vega Rs/1%", "Avg Straddle (Rs)",
    "Avg Wing Dist Put %", "Avg Wing Dist Call %",
    "Capital MIS (Rs)", "Capital NRML (Rs)", "Est Annual % on 4L"],
    "Value": [
    "FINAL (verified, hardened code)", "09:20", "0.15 delta both sides",
    "ATM straddle >= Rs130 @09:20", "50% premium decay", "IV >= entry+3.0",
    "15:00", LOT, len(trades), round((trades["P&L (Rs)"] > 0).mean() * 100, 1),
    round(trades["P&L (Rs)"].sum(), 0), round(trades["P&L (Rs)"].mean(), 0),
    round(trades["P&L (Rs)"].median(), 0), round(trades["P&L (Rs)"].max(), 0),
    round(trades["P&L (Rs)"].min(), 0), round(trades["P&L (Rs)"].quantile(.05), 0),
    round(dd, 0), round(trades["P&L (Rs)"].sum() / abs(dd), 1),
    round(tp, 1), round(sl, 1), round(100 - tp - sl, 1), int(max_loss_streak),
    round(trades["Theta +Rs/day"].mean(), 0), round(trades["Vega Rs/1%"].mean(), 0),
    round(trades["ATM Straddle"].mean(), 0),
    round(trades["Put Wing %"].mean(), 2), round(trades["Call Wing %"].mean(), 2),
    "250000 (+150000 buffer)", "400000 (+150000 buffer)",
    round(trades["P&L (Rs)"].mean() * 245 / 400000 * 100, 1)]})

curve = pd.DataFrame({"Date": trades["Date"], "Daily P&L": trades["P&L (Rs)"],
                      "Equity": cum.round(0)})
by_year = trades.groupby("Year").agg(
    Trades=("P&L (Rs)", "count"),
    Win_Pct=("P&L (Rs)", lambda v: round((v > 0).mean() * 100, 1)),
    Total_Rs=("P&L (Rs)", "sum"), Avg_Rs=("P&L (Rs)", "mean"),
    Worst=("P&L (Rs)", "min"), SL_Pct=("Exit Reason", lambda v: round(v.astype(str).str.startswith("SL").mean() * 100, 1))).reset_index()
by_wd = trades.groupby("Weekday").agg(
    Trades=("P&L (Rs)", "count"), Win_Pct=("P&L (Rs)", lambda v: round((v > 0).mean() * 100, 1)),
    Avg_Rs=("P&L (Rs)", "mean")).reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]).reset_index()

path = OUT / "PERFECT_TRADES_FINAL.xlsx"
with pd.ExcelWriter(path, engine="openpyxl") as xw:
    for name, df in [("Summary", summary), ("Trades", trades), ("Equity Curve", curve),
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
print()
print(trades[["Date", "ATM Straddle", "Short Put", "Short Call", "Entry Prem",
              "Exit Prem", "P&L (Rs)", "Exit Reason", "IV @Entry", "Theta +Rs/day"]].head(10).to_string(index=False))
print("...")
print("TOTAL: Rs", round(trades["P&L (Rs)"].sum()), "| trades:", len(trades),
      "| win %:", round((trades["P&L (Rs)"] > 0).mean() * 100, 1),
      "| DD:", round(dd), "| worst:", round(trades["P&L (Rs)"].min()))
