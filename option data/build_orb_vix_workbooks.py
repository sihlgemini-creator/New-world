"""Excel workbooks for the VIX-filtered ORB files (naked + hedge-10)."""
import pandas as pd
import numpy as np

D = r"E:\option data\orb_futures_output_REAL"

def build(csv, xlsx, title, charge, hedged):
    tr = pd.read_csv(csv)
    tr["dt"] = pd.to_datetime(tr["date"].astype(str) + " " + tr["entry_time"].astype(str))
    tr["d"] = tr["dt"].dt.date
    pnl_col = "pnl_pts" if "pnl_pts" in tr.columns else "total_pnl"
    net = (tr[pnl_col] - charge).round(2)
    tr = tr.rename(columns={"trade_id": "Trade #", "vix_open": "VIX at Entry (09:15)",
        "date": "Date", "side": "Side (L/S)", "orb_high": "ORB High", "orb_low": "ORB Low",
        "signal_time": "Signal Time", "entry_time": "Entry Time",
        "entry_price": "Entry Price (Fut)", "sl_price": "SL Price", "tp_price": "TP Price",
        "exit_time": "Exit Time", "exit_price": "Exit Price (Fut)",
        "exit_reason": "Exit Reason", "mins_held": "Mins Held",
        "mae_pts": "MAE (pts)", "mfe_pts": "MFE (pts)", pnl_col: "P&L (pts)",
        "win": "Win?", "fut_pnl": "Futures P&L", "hedge_pnl": "Hedge P&L",
        "hedge_strike": "Hedge Strike", "hedge_prem_paid": "Hedge Prem In",
        "hedge_prem_exit": "Hedge Prem Out"})
    tr["P&L Net (pts)"] = net
    tr["Entry Time"] = tr["dt"].dt.strftime("%H:%M")
    tr["Exit Time"] = pd.to_datetime(
        tr["Date"].astype(str) + " " + tr["Exit Time"].astype(str)).dt.strftime("%H:%M")

    dly = tr.groupby("Date").agg(Trades=("Trade #", "count"), Wins=("Win?", "sum"),
                                 **{"Day P&L (pts)": ("P&L (pts)", "sum")}).reset_index()
    dly["Day Net (pts)"] = (dly["Day P&L (pts)"] - dly["Trades"] * charge).round(2)
    eq = dly["Day Net (pts)"].cumsum()
    dd = float((eq.cummax() - eq).max())
    w = tr.loc[tr["Win?"], "P&L (pts)"]
    l = tr.loc[~tr["Win?"], "P&L (pts)"]

    summary = pd.DataFrame({"Metric": ["Strategy", "VIX Filter", "Total Trades", "Win Rate",
        "Gross P&L (pts)", "Net P&L (pts)", "Avg Win (pts)", "Avg Loss (pts)",
        "Max DD (pts)", "Profit Factor", "Avg/Trade (net)"],
        "Value": [title, "REMOVED: 12<=VIX<14 and VIX>=20 (kept VIX<12, 14-20)",
                  len(tr), f"{tr['Win?'].mean():.2%}", round(tr["P&L (pts)"].sum(), 1),
                  round(net.sum(), 1), round(w.mean(), 1), round(l.mean(), 1),
                  round(dd, 1), round(w.sum() / -l.sum(), 2), round(float(net.mean()), 2)]})

    rules = [
        "ORB: 09:15-09:20 candle High/Low = breakout levels. Signal: 1-min close beyond level (wick-only ignored).",
        "Entry: NEXT 1-min candle OPEN (Signal Time -> Entry Time always +1 min). SL 1.2% / TP 0.6% of entry, fixed. Touch exits on 1-min futures bars; EOD square-off 15:25.",
        "Daily rules: max 3 trades/day; 3rd trade blocked after W,W / L,L; mixed allows it.",
        "VIX FILTER: trade taken only if India VIX at 09:15 is < 12 or in 14-20. No trade in 12-14 or 20+.",
    ]
    if hedged:
        rules.append("Hedge: buy opposite-side option closest to Rs10 premium at entry (avg ~33 paid); exit with future; expiry settled at intrinsic. Charges Rs160/lot (futures+option).")
    else:
        rules.append("Charges: Rs80/lot round trip (futures only).")
    process = pd.DataFrame({"Step": range(1, len(rules) + 1), "Stage": ["RULE"] * len(rules), "Rule": rules})

    drop = ["dt", "Date"]
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        process.to_excel(xw, sheet_name="Process (How Trades Happen)", index=False)
        tr.drop(columns=drop).to_excel(xw, sheet_name="Trades", index=False)
        dly.to_excel(xw, sheet_name="Daily Summary", index=False)
        for sheet, df in (("Summary", summary), ("Process (How Trades Happen)", process),
                          ("Trades", tr.drop(columns=drop)), ("Daily Summary", dly)):
            ws = xw.sheets[sheet]
            for idx, col in enumerate(df.columns, start=1):
                width = max(df[col].astype(str).str.len().max(), len(str(col))) + 2
                ws.column_dimensions[ws.cell(row=1, column=idx).column_letter].width = min(width, 55)
            ws.freeze_panes = "A2"
    print("saved:", xlsx)

build(f"{D}\\ORB_futures_REAL_trades_sl1.2_tp0.6_VIXfiltered.csv",
      f"{D}\\ORB_ORB_NAKED_VIXfiltered_sl1.2_tp0.6.xlsx",
      "ORB futures NAKED | SL 1.2% / TP 0.6% | lot 65", 80/65, hedged=False)
build(f"{D}\\ORB_futures_HEDGED_sl1.2_tp0.6_prem10_VIXfiltered.csv",
      f"{D}\\ORB_ORB_HEDGE10_VIXfiltered_sl1.2_tp0.6.xlsx",
      "ORB futures + Rs10-premium option hedge | SL 1.2% / TP 0.6% | lot 65", 4*40/65, hedged=True)
