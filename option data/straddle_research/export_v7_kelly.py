"""Kelly sizing on V7 trades - ROLLING 10-TRADE WINDOW + FULL FORMULA.
Produces KELLY_SIZING_TRADES_FINAL.xlsx (identical to V7_TRADES_KELLY_FULLFORMULA.xlsx).

FORMULA (per trade i, using ONLY the prior 10 completed trades - no lookahead):
    returns r_j = PnL_j / CAPITAL            (fraction of capital)
    Kelly full : f* = mean(r) / var(r)       (continuous Kelly criterion)
    clipped    : f_c = clip(f*, 0, 0.50)
    quarter    : f_q = f_c / 4
    lots       : clip( (f_q * CAPITAL) / WORST_DAY_EST , 1, MAX_LOTS )
    sized PnL  = PnL * lots / 3

Binary Kelly kept for contrast: f = p_win - (1 - p_win)/b,  b = avgwin/avgloss
"""
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

OUT = Path(r"E:\option data\straddle_research\output")
CAPITAL = 600000
WORST_DAY_EST = 23000
UNIT_LOTS = 3
MAX_LOTS = 6

src = OUT / "PERFECT_TRADES_V7_THETA4K.xlsx"
m = pd.read_excel(src, sheet_name="Trades")
m = m.sort_values("Date").reset_index(drop=True)
p = m["P&L (Rs)"].astype(float)
r = p / CAPITAL

rows = []
for i in range(len(m)):
    w = p.iloc[max(0, i - 10):i]     # prior 10 trades only (rolling window)
    wr = r.iloc[max(0, i - 10):i]
    if len(w) >= 5:
        wsum = w.sum()
        wwin = (w > 0).mean()
        wmu = w.mean()
        wsd = w.std()
        wl = w[w <= 0]
        wp = w[w > 0]
        b = (wp.mean() / abs(wl.mean())) if len(wl) and len(wp) and wl.mean() != 0 else np.nan
        kf_bin = (wwin - (1 - wwin) / b) if (np.isfinite(b) and b > 0) else np.nan
        kf_cont = float(wr.mean() / wr.var()) if len(wr) >= 5 and wr.var() > 0 else 0.0
    else:
        wsum = wwin = wmu = wsd = kf_bin = np.nan
        kf_cont = 0.0
    kf_b = 0.0 if not np.isfinite(kf_bin) else float(np.clip(kf_bin, 0.0, 0.25))
    kf_c = float(np.clip(kf_cont, 0.0, 0.50))
    rows.append({"Rolling10_Sum": round(wsum, 0) if np.isfinite(wsum) else np.nan,
                 "Rolling10_WinPct": round(wwin * 100, 1) if np.isfinite(wwin) else np.nan,
                 "Rolling10_Mu": round(wmu, 0) if np.isfinite(wmu) else np.nan,
                 "Rolling10_Sigma": round(wsd, 0) if np.isfinite(wsd) else np.nan,
                 "Kelly_Binary": round(kf_b, 3),
                 "Kelly_Full_Cont": round(kf_cont, 4),
                 "Kelly_Cont_Clipped": round(kf_c, 4),
                 "Kelly_Cont_Quarter": round(kf_c / 4, 4),
                 "Rec_Lots_ContQK": int(np.clip((kf_c / 4 * CAPITAL) // WORST_DAY_EST, 1, MAX_LOTS)),
                 "Rec_Lots_BinQK": int(np.clip((kf_b / 4 * CAPITAL) // WORST_DAY_EST, 1, 3))})

calc = pd.DataFrame(rows)
t = pd.concat([m, calc], axis=1)
t["Sized_PnL_ContQK"] = (p * t["Rec_Lots_ContQK"] / UNIT_LOTS).round(0)
t["Sized_PnL_BinQK"] = (p * t["Rec_Lots_BinQK"] / UNIT_LOTS).round(0)
t["Equity_Fixed"] = p.cumsum().round(0)
t["Equity_ContQK"] = t["Sized_PnL_ContQK"].cumsum().round(0)
t["Equity_BinQK"] = t["Sized_PnL_BinQK"].cumsum().round(0)
dd_f = (t["Equity_Fixed"] - t["Equity_Fixed"].cummax()).min()
dd_c = (t["Equity_ContQK"] - t["Equity_ContQK"].cummax()).min()
dd_b = (t["Equity_BinQK"] - t["Equity_BinQK"].cummax()).min()

wins, losses = p[p > 0], p[p <= 0]
pw = len(wins) / len(p)
b_full = wins.mean() / abs(losses.mean())
kfull = pw - (1 - pw) / b_full
rf = r.mean() / r.var()

summary = pd.DataFrame({"Metric": [
    "System", "Capital assumed", "Trades",
    "Full-sample win prob", "Full-sample b", "Full-sample Kelly f* (binary)",
    "Full-sample Kelly f* (continuous)", "Full-sample quarter-Kelly risk % (binary)",
    "Fixed 3-lot: Total Rs", "Fixed 3-lot: MaxDD Rs", "Fixed ret/DD",
    "Cont-QK sized: Total Rs", "Cont-QK sized: MaxDD Rs", "Cont-QK ret/DD",
    "Bin-QK sized: Total Rs", "Bin-QK sized: MaxDD Rs", "Bin-QK ret/DD",
    "Rec lots Cont-QK distribution", "Rec lots Bin-QK distribution", "Recommendation"],
    "Value": [
    "V7 theta-filtered | 0.15d | 09:20 | TP60 | IV+3 | 15:00", CAPITAL, len(t),
    round(pw, 3), round(b_full, 2), round(kfull, 3),
    round(rf, 2), round(kfull / 4 * 100, 1),
    round(p.sum(), 0), round(dd_f, 0), round(p.sum() / abs(dd_f), 2),
    round(t["Sized_PnL_ContQK"].sum(), 0), round(dd_c, 0),
    round(t["Sized_PnL_ContQK"].sum() / abs(dd_c), 2),
    round(t["Sized_PnL_BinQK"].sum(), 0), round(dd_b, 0),
    round(t["Sized_PnL_BinQK"].sum() / abs(dd_b), 2),
    str(t["Rec_Lots_ContQK"].value_counts().to_dict()),
    str(t["Rec_Lots_BinQK"].value_counts().to_dict()),
    "Fixed 3 lots on 6L = 3.8% risk, inside binary quarter-Kelly; rolling full formula de-risks weak windows"]})

for path in [OUT / "KELLY_SIZING_TRADES_FINAL.xlsx", OUT / "V7_TRADES_KELLY_FULLFORMULA.xlsx"]:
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
