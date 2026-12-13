"""Formatted Excel workbook for a futures combo trade file."""
import pandas as pd
import sys

SL, TP = sys.argv[1], sys.argv[2]
REAL = len(sys.argv) > 3 and sys.argv[3] == "real"
SRC = (f"orb_futures_output_REAL/ORB_futures_REAL_trades_sl{SL}_tp{TP}.csv" if REAL
       else f"orb_futures_output/ORB_futures_trades_sl{SL}_tp{TP}.csv")
OUT = (f"orb_futures_output_REAL/ORB_FUTURES_REAL_TRADES_sl{SL}_tp{TP}_VIX.xlsx" if REAL
       else f"orb_futures_output/ORB_FUTURES_TRADES_sl{SL}_tp{TP}.xlsx")

tr = pd.read_csv(SRC)
for c in ("date", "signal_time", "entry_time", "exit_time"):
    tr[c] = pd.to_datetime(tr[c])
tr["date"] = tr["date"].dt.date
tr["signal_time"] = tr["signal_time"].dt.strftime("%H:%M")
tr["entry_time"] = tr["entry_time"].dt.strftime("%H:%M")
tr["exit_time"] = tr["exit_time"].dt.strftime("%H:%M")

tr = tr.rename(columns={
    "trade_id": "Trade #", "vix_open": "VIX at Entry (09:15)", "date": "Date", "side": "Side (L/S)",
    "orb_high": "ORB High", "orb_low": "ORB Low",
    "signal_time": "Signal Time", "entry_time": "Entry Time",
    "entry_price": "Entry Price", "sl_price": "SL Price", "tp_price": "TP Price",
    "exit_time": "Exit Time", "exit_price": "Exit Price",
    "exit_reason": "Exit Reason", "mins_held": "Mins Held",
    "mae_pts": "MAE (pts)", "mfe_pts": "MFE (pts)",
    "pnl_pts": "P&L (pts)", "win": "Win?", "pnl_pts_net": "P&L Net (pts)",
})

dly = pd.read_csv(SRC.replace("trades", "daily"))
dly["date"] = pd.to_datetime(dly["date"]).dt.date
dly = dly.rename(columns={"date": "Date", "trades": "Trades", "wins": "Wins",
                          "day_pnl_pts": "Day P&L (pts)", "blocked_3rd": "3rd Trade Blocked",
                          "day_net_pts": "Day Net (pts)"})

summary = pd.DataFrame({
    "Metric": ["Combo", "Total Trades", "Win Rate", "Gross P&L (pts)", "Net P&L (pts)",
               "Charges (pts)", "Avg Win (pts)", "Avg Loss (pts)", "TP Exits", "SL Exits",
               "EOD Exits", "Best Day (pts)", "Worst Day (pts)"],
    "Value": [f"Naked REAL NIFTY continuous futures | SL {SL}% | TP {TP}% | lot 65 | Rs80/trade charges",
              len(tr), f"{tr['Win?'].mean():.2%}",
              round(tr["P&L (pts)"].sum(), 1), round(tr["P&L Net (pts)"].sum(), 1),
              round(tr["P&L (pts)"].sum() - tr["P&L Net (pts)"].sum(), 1),
              round(tr.loc[tr["Win?"], "P&L (pts)"].mean(), 1),
              round(tr.loc[~tr["Win?"], "P&L (pts)"].mean(), 1),
              int((tr["Exit Reason"] == "TP").sum()), int((tr["Exit Reason"] == "SL").sum()),
              int((tr["Exit Reason"] == "EOD").sum()),
              round(dly["Day P&L (pts)"].max(), 1), round(dly["Day P&L (pts)"].min(), 1)],
})

process = pd.DataFrame({
    "Step": range(1, 9),
    "Stage": ["ENTRY"] * 3 + ["EXIT"] * 3 + ["DAILY LIMIT"] * 2,
    "Rule": [
        "ORB levels: High/Low of the 09:15-09:20 candle of the REAL NIFTY continuous futures chart, fixed all day.",
        "Signal: a 1-min futures candle CLOSES above ORB High -> LONG; CLOSES below ORB Low -> SHORT. Wick-only breaks ignored.",
        "Entry: the trade fires at the OPEN of the NEXT 1-min futures candle (Signal Time and Entry Time always 1 minute apart). Entry Price = real futures price.",
        f"SL = {SL}% and TP = {TP}% of the entry price (for shorts, SL above / TP below), fixed at entry.",
        "Every minute the bar's High/Low is checked: touching SL exits at SL price, touching TP exits at TP price. If both touch in one bar, SL is taken.",
        "Neither touched by 15:25 -> square off at the 15:25 candle close (EOD). Note: with a wide TP this combo mostly rides to EOD.",
        "Max 3 trades/day. After 2 trades, W,W or L,L blocks the 3rd (flagged in Daily Summary); mixed W,L / L,W allows it.",
        "Charges: Rs80 round trip per lot (lot 65). Deducted per trade -> P&L Net column. One position at a time; after exit the next 1-min close beyond either ORB level re-enters (min 1-min gap).",
    ],
})

with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
    summary.to_excel(xw, sheet_name="Summary", index=False)
    process.to_excel(xw, sheet_name="Process (How Trades Happen)", index=False)
    tr.to_excel(xw, sheet_name="Trades", index=False)
    dly.to_excel(xw, sheet_name="Daily Summary", index=False)
    for sheet, df in (("Summary", summary), ("Process (How Trades Happen)", process),
                      ("Trades", tr), ("Daily Summary", dly)):
        ws = xw.sheets[sheet]
        for idx, col in enumerate(df.columns, start=1):
            width = max(df[col].astype(str).str.len().max(), len(str(col))) + 2
            ws.column_dimensions[ws.cell(row=1, column=idx).column_letter].width = min(width, 60)
        ws.freeze_panes = "A2"

try:
    tr.to_csv(OUT.replace(".xlsx", "_formatted.csv"), index=False)
except PermissionError:
    print("NOTE: CSV locked in Excel; workbook saved.")
print("saved:", OUT)
