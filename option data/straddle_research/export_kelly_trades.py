"""Trades file with Kelly + rolling-10-window calculations per trade.
Source: standard_daily_sequence.csv (1,031 trades, standard system).
Columns added: rolling-10 sum/win%/mu/sigma, binary Kelly (full), quarter-Kelly,
recommended lots on Rs6L (quarter-Kelly, worst-day risk model), sized P&L, both equity curves.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

OUT = Path(r"E:\option data\straddle_research\output")
CAPITAL = 600000
WORST_DAY_EST = 23000     # per 3-lot unit
UNIT_LOTS = 3
MAX_LOTS = 3

m = pd.read_csv(OUT / "standard_daily_sequence.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
p = m["pnl"].astype(float)

rows = []
for i in range(len(m)):
    w = p.iloc[max(0, i - 10):i]          # last 10 completed trades (prior only)
    if len(w) >= 5:
        wsum = w.sum()
        wwin = (w > 0).mean()
        wmu = w.mean()
        wsd = w.std()
        wl = w[w <= 0]
        b = (w[w > 0].mean() / abs(wl.mean())) if len(wl) and wl.mean() != 0 and len(w[w > 0]) else np.nan
        kelly_full = (wwin - (1 - wwin) / b) if (np.isfinite(b) and b > 0) else np.nan
    else:
        wsum, wwin, wmu, wsd, kelly_full = np.nan, np.nan, np.nan, np.nan, np.nan
    kf = 0.0 if not np.isfinite(kelly_full) else float(np.clip(kelly_full, 0.0, 0.25))
    kq = kf / 4.0                                            # quarter Kelly
    risk_rs = kq * CAPITAL
    lots = int(np.clip(risk_rs // WORST_DAY_EST, 1, MAX_LOTS))
    rows.append({"Rolling10_Sum": round(wsum, 0) if np.isfinite(wsum) else np.nan,
                 "Rolling10_WinPct": round(wwin * 100, 1) if np.isfinite(wwin) else np.nan,
                 "Rolling10_Mu": round(wmu, 0) if np.isfinite(wmu) else np.nan,
                 "Rolling10_Sigma": round(wsd, 0) if np.isfinite(wsd) else np.nan,
                 "Kelly_Full": round(kf, 3), "Kelly_Quarter": round(kq, 4),
                 "Rec_Lots_QK": lots})

calc = pd.DataFrame(rows)
t = pd.concat([m, calc], axis=1)
t["Sized_PnL_Rs"] = (p * t["Rec_Lots_QK"] / UNIT_LOTS).round(0)
t["Equity_Fixed"] = p.cumsum().round(0)
t["Equity_QK"] = t["Sized_PnL_Rs"].cumsum().round(0)

dd_f = (t["Equity_Fixed"] - t["Equity_Fixed"].cummax()).min()
dd_q = (t["Equity_QK"] - t["Equity_QK"].cummax()).min()

summary = pd.DataFrame({"Metric": [
    "System", "Capital assumed", "Trades",
    "Fixed 1-unit: Total Rs", "Fixed 1-unit: MaxDD Rs", "Fixed ret/DD",
    "Quarter-Kelly sized: Total Rs", "Quarter-Kelly sized: MaxDD Rs", "Quarter-Kelly ret/DD",
    "Avg Rec lots (QK)", "Full-sample Kelly f*", "Full-sample quarter-Kelly risk %",
    "Recommendation"],
    "Value": [
    "Standard 0.15d | >=130 | IV10-40 | TP60 | IV+3 | 15:00", CAPITAL, len(t),
    round(p.sum(), 0), round(dd_f, 0), round(p.sum() / abs(dd_f), 2),
    round(t["Sized_PnL_Rs"].sum(), 0), round(dd_q, 0),
    round(t["Sized_PnL_Rs"].sum() / abs(dd_q), 2),
    round(t["Rec_Lots_QK"].mean(), 2),
    round(0.677 - 0.323 / 0.66, 3), round((0.677 - 0.323 / 0.66) / 4 * 100, 1),
    "Fixed 3 lots on 6L is quarter-Kelly compliant; rolling sizing not recommended (see study)"]})

path = OUT / "TRADES_WITH_KELLY_ROLLING10.xlsx"
with pd.ExcelWriter(path, engine="openpyxl") as xw:
    for name, df in [("Summary", summary), ("Trades", t)]:
        df.to_excel(xw, sheet_name=name, index=False)
        ws = xw.sheets[name]
        fill = PatternFill("solid", fgColor="1F4E78")
        for j, col in enumerate(df.columns, 1):
            c = ws.cell(row=1, column=j)
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = fill
            w = min(max(12, len(str(col)) + 3,
                        int(df[col].astype(str).str.len().quantile(0.95)) + 2 if len(df) else 12), 32)
            ws.column_dimensions[get_column_letter(j)].width = w
        ws.freeze_panes = "A2"
        if name == "Trades":
            ws.auto_filter.ref = ws.dimensions
print("written:", path)
print("\nRec lots distribution:", t["Rec_Lots_QK"].value_counts().to_dict())
print("Fixed : total Rs", round(p.sum()), "| DD", round(dd_f))
print("QK    : total Rs", round(t['Sized_PnL_Rs'].sum()), "| DD", round(dd_q))
print(t[["date", "pnl", "Rolling10_Sum", "Rolling10_WinPct", "Kelly_Full", "Kelly_Quarter",
         "Rec_Lots_QK", "Sized_PnL_Rs"]].iloc[10:18].to_string(index=False))
