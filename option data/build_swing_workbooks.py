"""Proper Excel workbooks for the 240M_30M swing strategy: naked + hedge-15."""
import pandas as pd
import numpy as np

CHARGE_1LEG = 80 / 65
CHARGE_2LEG = 4 * 40 / 65
OUTDIR = r"E:\option data\orb_futures_output_REAL"

def build(trades_csv, out_xlsx, title, charge, legs):
    tr = pd.read_csv(trades_csv)
    tr["entry_time"] = pd.to_datetime(tr["entry_time"])
    if "exit_time" in tr.columns:
        tr["exit_time"] = pd.to_datetime(tr["exit_time"])
    else:
        tr["exit_time"] = pd.to_datetime(tr["fut_exit_time"])
    tr["d"] = tr["entry_time"].dt.date
    pnl_col = "pnl_pts" if "pnl_pts" in tr.columns else "total_pnl"
    net_col = "pnl_pts_net" if "pnl_pts_net" in tr.columns else "pnl_net"
    tr = tr.rename(columns={
        "trade_id": "Trade #", "vix_open": "VIX at Entry (09:15)", "side": "Side (L/S)", "d": "Date",
        "entry_time": "Entry Time", "entry_price": "Entry Price (Fut)",
        "sl_price": "SL Price", "tp_price": "TP Price",
        "exit_time": "Exit Time", "exit_price": "Exit Price (Fut)", "fut_exit_price": "Exit Price (Fut)",
        "exit_reason": "Exit Reason", "mins_held": "Mins Held",
        "mae_pts": "MAE (pts)", "mfe_pts": "MFE (pts)",
        pnl_col: "P&L (pts)", "win": "Win?", net_col: "P&L Net (pts)",
        "fut_pnl": "Futures P&L", "hedge_pnl": "Hedge P&L",
        "hedge_type": "Hedge", "hedge_strike": "Hedge Strike",
        "hedge_prem_in": "Hedge Prem In", "hedge_prem_out": "Hedge Prem Out",
    })
    for c in ("Entry Time", "Exit Time"):
        tr[c] = tr[c].dt.strftime("%Y-%m-%d %H:%M")

    dly = tr.groupby("Date").agg(
        Trades=("Trade #", "count"),
        Wins=("Win?", "sum"),
        **{"Day P&L (pts)": ("P&L (pts)", "sum")},
    ).reset_index()
    dly["Day Net (pts)"] = (dly["Day P&L (pts)"] - dly["Trades"] * charge).round(2)

    eq = dly["Day Net (pts)"].cumsum()
    dd = float((eq.cummax() - eq).max())
    w = tr.loc[tr["Win?"], "P&L (pts)"].sum()
    l = -tr.loc[~tr["Win?"], "P&L (pts)"].sum()

    summary = pd.DataFrame({
        "Metric": ["Strategy", "Total Trades", "Win Rate", "Gross P&L (pts)", "Net P&L (pts)",
                   "Charges (pts)", "Avg Win (pts)", "Avg Loss (pts)", "TP Exits", "SL Exits",
                   "Signal Exits", "Max DD (pts)", "Profit Factor"],
        "Value": [title, len(tr), f"{tr['Win?'].mean():.2%}",
                  round(tr["P&L (pts)"].sum(), 1),
                  round(tr["P&L Net (pts)"].sum(), 1),
                  round(tr["P&L (pts)"].sum() - tr["P&L Net (pts)"].sum(), 1),
                  round(tr.loc[tr["Win?"], "P&L (pts)"].mean(), 1),
                  round(tr.loc[~tr["Win?"], "P&L (pts)"].mean(), 1),
                  int((tr["Exit Reason"] == "TP").sum()),
                  int((tr["Exit Reason"] == "SL").sum()),
                  int((tr["Exit Reason"] == "SIGNAL_EXIT").sum()),
                  round(dd, 1), round(w / l, 2) if l > 0 else np.inf]})

    rules = [
        "Signals: 240M RSI(21)+MA(5) trend filter, 30M RSI(12)+MA(9) cross (config1_240M_30M). Entry at next candle OPEN after signal - no look-ahead.",
        "Futures levels: SL 0.8% and TP 0.6% of entry price (shorts mirrored), fixed at entry.",
        "SL/TP monitored on every 1-min futures bar; gap-through fills at bar open; neither hit -> exit at opposite signal (SIGNAL_EXIT).",
    ]
    if legs == 2:
        rules.append("Hedge: at entry, BUY opposite-side option closest to Rs15 premium (avg 28 paid); held to futures exit; if option expires first, settled at expiry intrinsic value.")
        rules.append("Charges: futures + option legs = 4 orders x Rs40 = Rs160/lot round trip.")
    else:
        rules.append("Charges: Rs80/lot round trip (futures only).")

    process = pd.DataFrame({"Step": range(1, len(rules) + 1),
                            "Stage": ["RULE"] * len(rules), "Rule": rules})

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        process.to_excel(xw, sheet_name="Process (How Trades Happen)", index=False)
        tr.drop(columns=["Date"]).to_excel(xw, sheet_name="Trades", index=False)
        dly.to_excel(xw, sheet_name="Daily Summary", index=False)
        for sheet, df in (("Summary", summary), ("Process (How Trades Happen)", process),
                          ("Trades", tr.drop(columns=["Date"])), ("Daily Summary", dly)):
            ws = xw.sheets[sheet]
            for idx, col in enumerate(df.columns, start=1):
                width = max(df[col].astype(str).str.len().max(), len(str(col))) + 2
                ws.column_dimensions[ws.cell(row=1, column=idx).column_letter].width = min(width, 55)
            ws.freeze_panes = "A2"
    print("saved:", out_xlsx)

build(rf"{OUTDIR}\ORB_240M30M_trades_sl0.8_tp0.6_VIX.csv",
      rf"{OUTDIR}\ORB_240M30M_NAKED_TRADES_sl0.8_tp0.6.xlsx",
      "240M_30M RSI swing | NAKED futures | SL 0.8% / TP 0.6% | lot 65 | Rs80/trade",
      CHARGE_1LEG, legs=1)

build(rf"{OUTDIR}\ORB_240M30M_HEDGE15_trades_VIX.csv",
      rf"{OUTDIR}\ORB_240M30M_HEDGE15_TRADES_sl0.8_tp0.6.xlsx",
      "240M_30M RSI swing | futures + option hedge ~Rs15 | SL 0.8% / TP 0.6% | lot 65 | Rs160/trade",
      CHARGE_2LEG, legs=2)
