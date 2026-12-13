"""Build a clean, formatted Excel trade workbook for the ORB combo."""
import pandas as pd

SRC = "orb_strike_tpsl_output/orb_trades_detail_off-2_sl50_tp40.csv"
OUT = "orb_strike_tpsl_output/ORB_TRADES_off-2_sl50_tp40.xlsx"

tr = pd.read_csv(SRC)
tr["date"] = pd.to_datetime(tr["date"]).dt.date
# attach per-day ORB levels so every trade shows its breakout context
orb = pd.read_csv("orb_signals_2024_2026.csv")
orb["date"] = pd.to_datetime(orb["date"]).dt.date
orb = orb.groupby("date")[["orb_high", "orb_low"]].first().reset_index()
tr = tr.merge(orb, on="date", how="left")
tr["signal_time"] = pd.to_datetime(tr["signal_time"]).dt.strftime("%H:%M")
tr["entry_time"] = tr["entry_time"].astype(str).str[:5]
tr["exit_time"] = tr["exit_time"].astype(str).str[:5]

tr = tr.rename(columns={
    "trade_id": "Trade #",
    "date": "Date",
    "side": "Side",
    "strike": "Strike",
    "orb_high": "ORB High",
    "orb_low": "ORB Low",
    "signal_time": "Signal Time",
    "entry_time": "Entry Time",
    "spot_at_entry": "Spot Price at Entry",
    "entry_premium": "Entry Price (Opt)",
    "sl_price": "SL Price",
    "tp_price": "TP Price",
    "exit_time": "Exit Time",
    "exit_premium": "Exit Price (Opt)",
    "exit_reason": "Exit Reason",
    "bars_held": "Mins Held",
    "mae_pts": "MAE (pts)",
    "mfe_pts": "MFE (pts)",
    "pnl_pts": "P&L (pts)",
    "win": "Win?",
    "pnl_pts_net": "P&L Net (pts)",
})

dly = pd.read_csv(SRC.replace("trades_detail", "daily_detail"))
dly["date"] = pd.to_datetime(dly["date"]).dt.date
dly = dly.rename(columns={"date": "Date", "trades": "Trades", "wins": "Wins",
                          "day_pnl_pts": "Day P&L (pts)", "blocked_3rd": "3rd Trade Blocked",
                          "day_net_pts": "Day Net (pts)"})

summary = pd.DataFrame({
    "Metric": ["Combo", "Total Trades", "Win Rate", "Gross P&L (pts)", "Net P&L (pts)",
               "Charges (pts)", "Avg Win (pts)", "Avg Loss (pts)", "TP Exits", "SL Exits", "EOD Exits",
               "Best Day (pts)", "Worst Day (pts)"],
    "Value": ["Strike offset -2 | SL 50 pts | TP 40 pts | lot 65 | ₹80/trade charges",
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
    "Step": range(1, 15),
    "Stage": ["ORB SETUP"] * 2 + ["ENTRY"] * 6 + ["POSITION MGMT"] * 3 + ["DAILY LIMIT"] * 2 + ["CHARGES"],
    "Rule": [
        "At 09:15-09:20 the first 5-min NIFTY spot candle forms. Its High = ORB High, Low = ORB Low. These are the day's breakout levels.",
        "ORB confirmation: a trade is VALID only when a 1-min spot candle CLOSES beyond a level. A wick that pokes past High/Low but closes back inside is IGNORED - no trade.",
        "CE entry: at the minute a 1-min candle closes ABOVE ORB High, buy the CE option at that minute's option OPEN price.",
        "PE entry: at the minute a 1-min candle closes BELOW ORB Low, buy the PE option at that minute's option OPEN price.",
        "Strike selection: offset -2 vs ATM of the nearest expiry (2 strikes OTM for CE side / ITM side for PE as per cache convention). Signal Time = breakout bar; Entry Time = same minute (option bar open).",
        "Entry window: first valid signal from 09:20 onwards. No new entries after 15:00.",
        "One position at a time: while a trade is open, every further breakout is ignored. After the exit, the next 1-min close beyond either ORB level is a fresh entry (re-entry allowed, any side).",
        "Missing option data for that minute: signal is skipped, no trade.",
        "SL = Entry Price - 50 pts. TP = Entry Price + 40 pts. Levels are fixed at entry and do not trail.",
        "Every minute the option's High/Low is checked. If Low touches SL -> exit at SL price. If High touches TP -> exit at TP price.",
        "If both SL and TP are touched within the same 1-min bar, the SL is taken (conservative). If neither is touched, the position is squared off at the 15:25 candle close (Exit Reason = EOD).",
        "Max 3 trades per day.",
        "After 2 trades: if both won (W,W) or both lost (L,L), the 3rd trade is BLOCKED for that day. If mixed (W,L or L,W), the 3rd trade is ALLOWED. Shown in '3rd Trade Blocked' column of Daily Summary.",
        "Charges: Rs 80 per round trip per lot (Rs 40 per executed order x 2), lot size 65. Deducted from every trade (shown as P&L Net).",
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
    print("NOTE: CSV not rewritten - close it in Excel first. Workbook is saved.")
print("saved:", OUT)
print(summary.to_string(index=False).replace("\u20b9", "Rs"))
