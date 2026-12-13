"""Export 0.15-delta strangle trades to a formatted Excel workbook."""
from pathlib import Path
import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

OUT = Path(r"E:\option data\straddle_research\output")
LOT_QTY = 195

m = pd.read_csv(OUT / "combo_backtest.csv", parse_dates=["date"])
x = m[m["tgt"] == 0.15].sort_values(["date", "exit_t"]).copy()

x["theta_rs"] = -x["theta"] * LOT_QTY
x["vega_rs"] = -x["vega"] * LOT_QTY
x["gamma_pos"] = x["gamma"] * LOT_QTY
x["weekday"] = x["date"].dt.day_name()
x["year"] = x["date"].dt.year
x["pnl_pts"] = x["pnl_pts"].round(2)
x["pnl_rs"] = x["pnl_rs"].round(0)
x["entry"] = x["entry"].round(2)
x["exit"] = x["exit"].round(2)
x["theta_pct_of_prem"] = (-x["theta"] / x["entry_prem"] * 100).round(2)

trades = x[["date", "weekday", "year", "spot", "dte", "call_strike", "put_strike",
            "call_d", "put_d", "entry", "exit", "pnl_pts", "pnl_rs", "reason",
            "exit_t", "minutes_held", "theta_rs", "vega_rs", "gamma_pos",
            "net_delta", "theta_pct_of_prem"]].rename(columns={
    "date": "Date", "weekday": "Weekday", "year": "Year", "spot": "NIFTY 09:16",
    "dte": "DTE", "call_strike": "Short Call", "put_strike": "Short Put",
    "call_d": "Call Delta", "put_d": "Put Delta",
    "entry": "Entry Premium", "exit": "Exit Premium",
    "pnl_pts": "P&L (pts)", "pnl_rs": "P&L (Rs)", "reason": "Exit Reason",
    "exit_t": "Exit Time", "minutes_held": "Minutes Held",
    "theta_rs": "Theta (Rs/day)", "vega_rs": "Vega (Rs/1%)",
    "gamma_pos": "Gamma (pos)", "net_delta": "Net Delta",
    "theta_pct_of_prem": "Theta % of Premium/day"})

# summary sheet
cum = trades["P&L (Rs)"].cumsum()
dd = (cum - cum.cummax()).min()
summary = pd.DataFrame({
    "Metric": ["Total Trades", "Win Rate %", "Total P&L (Rs)", "Avg P&L/day (Rs)",
               "Median P&L (Rs)", "Best Day (Rs)", "Worst Day (Rs)",
               "p5 Worst Day (Rs)", "Max Drawdown (Rs)", "SL Exits %", "TP Exits %",
               "TIME Exits %", "Avg Theta at Entry (Rs/day)", "Avg Vega at Entry (Rs/1%)",
               "Avg Gamma at Entry (pos)", "Avg Premium Collected", "Avg Minutes Held",
               "Avg Wing Distance Put %", "Avg Wing Distance Call %"],
    "Value": [len(trades), round((trades["P&L (Rs)"] > 0).mean() * 100, 1),
              round(trades["P&L (Rs)"].sum(), 0), round(trades["P&L (Rs)"].mean(), 0),
              round(trades["P&L (Rs)"].median(), 0), round(trades["P&L (Rs)"].max(), 0),
              round(trades["P&L (Rs)"].min(), 0),
              round(trades["P&L (Rs)"].quantile(0.05), 0), round(dd, 0),
              round((trades["Exit Reason"] == "SL").mean() * 100, 1),
              round((trades["Exit Reason"] == "TP").mean() * 100, 1),
              round((trades["Exit Reason"] == "TIME").mean() * 100, 1),
              round(trades["Theta (Rs/day)"].mean(), 0),
              round(trades["Vega (Rs/1%)"].mean(), 0),
              round(trades["Gamma (pos)"].mean(), 4),
              round(trades["Entry Premium"].mean(), 1),
              round(trades["Minutes Held"].mean(), 0),
              round(((trades["NIFTY 09:16"] - trades["Short Put"]) / trades["NIFTY 09:16"] * 100).mean(), 2),
              round(((trades["Short Call"] - trades["NIFTY 09:16"]) / trades["NIFTY 09:16"] * 100).mean(), 2)]})

by_year = trades.groupby("Year").agg(
    Trades=("P&L (Rs)", "count"), Win_Pct=("P&L (Rs)", lambda v: round((v > 0).mean() * 100, 1)),
    Total_Rs=("P&L (Rs)", "sum"), Avg_Rs=("P&L (Rs)", "mean"),
    SL_Pct=("Exit Reason", lambda v: round((v == "SL").mean() * 100, 1))).reset_index()
by_reason = trades.groupby("Exit Reason").agg(
    Trades=("P&L (Rs)", "count"), Avg_Rs=("P&L (Rs)", "mean"),
    Total_Rs=("P&L (Rs)", "sum")).reset_index()

path = OUT / "STRANGLE_015DELTA_TRADES.xlsx"
with pd.ExcelWriter(path, engine="openpyxl") as xw:
    summary.to_excel(xw, sheet_name="Summary", index=False)
    trades.to_excel(xw, sheet_name="All Trades", index=False)
    by_year.to_excel(xw, sheet_name="By Year", index=False)
    by_reason.to_excel(xw, sheet_name="By Exit Reason", index=False)
    for name, df in [("Summary", summary), ("All Trades", trades),
                     ("By Year", by_year), ("By Exit Reason", by_reason)]:
        ws = xw.sheets[name]
        fill = PatternFill("solid", fgColor="1F4E78")
        for j, col in enumerate(df.columns, 1):
            c = ws.cell(row=1, column=j)
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = fill
            width = min(max(12, len(str(col)) + 3,
                            int(df[col].astype(str).str.len().quantile(0.95)) + 2 if len(df) else 12), 40)
            ws.column_dimensions[get_column_letter(j)].width = width
        ws.freeze_panes = "A2"
        if name == "All Trades":
            ws.auto_filter.ref = ws.dimensions
print("written:", path)
