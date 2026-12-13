"""Formatted Excel workbook for the CLOSE-BASED exit variant."""
import pandas as pd
import sys

OFF = int(sys.argv[1]) if len(sys.argv) > 1 else -2
SL = int(sys.argv[2]) if len(sys.argv) > 2 else 50
TP = int(sys.argv[3]) if len(sys.argv) > 3 else 40
SRC = f"orb_strike_tpsl_output/orb_trades_closeexit_off{OFF}_sl{SL}_tp{TP}.csv"
OUT = f"orb_strike_tpsl_output/ORB_TRADES_CLOSEEXIT_off{OFF}_sl{SL}_tp{TP}.xlsx"

tr = pd.read_csv(SRC)
tr["date"] = pd.to_datetime(tr["date"]).dt.date
orb = pd.read_csv("orb_signals_2024_2026.csv")
orb["date"] = pd.to_datetime(orb["date"]).dt.date
orb = orb.groupby("date")[["orb_high", "orb_low"]].first().reset_index()
tr = tr.merge(orb, on="date", how="left")
tr["signal_time"] = pd.to_datetime(tr["signal_time"]).dt.strftime("%H:%M")
tr["entry_time"] = tr["entry_time"].astype(str).str[:5]
tr["exit_time"] = tr["exit_time"].astype(str).str[:5]

tr = tr.rename(columns={
    "trade_id": "Trade #", "date": "Date", "side": "Side", "strike": "Strike",
    "orb_high": "ORB High", "orb_low": "ORB Low",
    "signal_time": "Signal Time", "entry_time": "Entry Time",
    "spot_at_entry": "Spot Price at Entry", "entry_premium": "Entry Price (Opt)",
    "sl_price": "SL Price", "tp_price": "TP Price",
    "exit_time": "Exit Time", "exit_premium": "Exit Price (Opt)",
    "exit_reason": "Exit Reason", "bars_held": "Mins Held",
    "mae_pts": "MAE (pts)", "mfe_pts": "MFE (pts)",
    "pnl_pts": "P&L (pts)", "win": "Win?", "pnl_pts_net": "P&L Net (pts)",
})

dly = pd.read_csv(SRC.replace("trades_closeexit", "daily_closeexit"))
dly["date"] = pd.to_datetime(dly["date"]).dt.date
dly = dly.rename(columns={"date": "Date", "trades": "Trades", "wins": "Wins",
                          "day_pnl_pts": "Day P&L (pts)", "blocked_3rd": "3rd Trade Blocked",
                          "day_net_pts": "Day Net (pts)"})

summary = pd.DataFrame({
    "Metric": ["Combo", "Exit Style", "Total Trades", "Win Rate", "Gross P&L (pts)",
               "Net P&L (pts)", "Charges (pts)", "Avg Win (pts)", "Avg Loss (pts)",
               "TP Exits (close-based)", "SL Exits (close-based)", "EOD Exits",
               "Best Day (pts)", "Worst Day (pts)"],
    "Value": [f"Strike offset {OFF} | SL {SL} pts | TP {TP} pts | lot 65 | Rs80/trade charges",
              "Entry at NEXT candle open after signal close; SL/TP checked on option candle CLOSE (not wick touch); exit at that close",
              len(tr), f"{tr['Win?'].mean():.2%}",
              round(tr["P&L (pts)"].sum(), 1), round(tr["P&L Net (pts)"].sum(), 1),
              round(tr["P&L (pts)"].sum() - tr["P&L Net (pts)"].sum(), 1),
              round(tr.loc[tr["Win?"], "P&L (pts)"].mean(), 1),
              round(tr.loc[~tr["Win?"], "P&L (pts)"].mean(), 1),
              int((tr["Exit Reason"] == "TP_CLOSE").sum()),
              int((tr["Exit Reason"] == "SL_CLOSE").sum()),
              int((tr["Exit Reason"] == "EOD").sum()),
              round(dly["Day P&L (pts)"].max(), 1), round(dly["Day P&L (pts)"].min(), 1)],
})

process = pd.DataFrame({
    "Step": range(1, 10),
    "Stage": ["ENTRY"] * 3 + ["EXIT (CLOSE-BASED)"] * 4 + ["DAILY LIMIT"] * 2,
    "Rule": [
        "Signal: a 1-min NIFTY spot candle CLOSES beyond ORB High (CE) or ORB Low (PE). Wick-only breaks ignored.",
        "Entry is at the OPEN of the NEXT 1-min candle (the candle right after the signal candle). So Signal Time and Entry Time are always 1 minute apart, and no future information is used. Spot Price at Entry = spot open of that entry candle.",
        "Re-entry delay: an exit happens at the exit candle's CLOSE, so the earliest new signal is the next full candle. Example: TP exits on the 09:39 candle close -> the 09:40 candle can confirm -> entry at the 09:41 candle open. Minimum 1 minute between exit and re-entry, enforced automatically.",
        "Entry window: signal candle must start before 15:00. Strike = offset -2 vs ATM, nearest expiry. One position at a time. No option data at the entry candle = skip the trade.",
        "SL level = Entry - 50 pts, TP level = Entry + 40 pts (fixed, no trailing).",
        "Every minute, the option candle's CLOSE is compared to the levels (NOT the High/Low).",
        "Close <= SL level -> exit at that candle's CLOSE (SL_CLOSE). Close >= TP level -> exit at that candle's CLOSE (TP_CLOSE). A wick touching a level but closing back inside does NOT exit.",
        "If neither level is breached by close through the day -> square off at the 15:25 candle close (EOD).",
        "Max 3 trades/day; after 2 trades W,W or L,L the 3rd is BLOCKED (see Daily Summary); mixed W,L / L,W allows it. Charges Rs80 round trip per lot (lot 65) deducted per trade.",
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
    tr.to_csv(OUT.replace(".xlsx", ".csv"), index=False)
except PermissionError:
    print("NOTE: CSV locked in Excel; workbook saved.")
print("saved:", OUT)
print(summary[["Metric", "Value"]].head(8).to_string(index=False))
