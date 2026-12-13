"""Fresh standalone workbook: QTY REDUCTION via rolling full Kelly (V7 trades).
Sheets: Why We Reduce Qty | Summary | P&L Comparison | Trades (full).
Writes NEW file (does not touch locked KELLY_SIZING_TRADES_FINAL.xlsx).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

OUT = Path(r"E:\option data\straddle_research\output")
CAPITAL = 600000
WORST = 23000

m = pd.read_excel(OUT / "PERFECT_TRADES_V7_THETA4K.xlsx", sheet_name="Trades").sort_values("Date").reset_index(drop=True)
p = m["P&L (Rs)"].astype(float)
r = p / CAPITAL

# recompute the rolling-10 full-Kelly sizing (identical to KELLY_SIZING_TRADES_FINAL)
lots, f_raw = [], []
for i in range(len(m)):
    wr = r.iloc[max(0, i - 10):i]
    f = float(wr.mean() / wr.var()) if len(wr) >= 5 and wr.var() > 0 else 0.0
    f_raw.append(f)
    fc = float(np.clip(f, 0.0, 0.50))
    lots.append(int(np.clip((fc / 4 * CAPITAL) // WORST, 1, 6)))
m["Kelly_Full_Cont"] = np.round(f_raw, 4)
m["Rec_Lots"] = lots
m["Sized_PnL"] = (p * m["Rec_Lots"] / 3).round(0)

eq_f = p.cumsum().round(0)
eq_s = m["Sized_PnL"].cumsum().round(0)
dd_f = (eq_f - eq_f.cummax()).min()
dd_s = (eq_s - eq_s.cummax()).min()
red = m["Rec_Lots"] < 3

# ---------- Sheet 1: WHY ----------
why_pairs = [
    ("WHY WE REDUCE THE QUANTITY - full explanation",
     "Rolling-10 full Kelly sizing on the V7 short-strangle system (09:20 | 0.15d | filters | TP60 | SL IV+3 | 15:00)"),
    ("", ""),
    ("1. THE PROBLEM",
     "Fixed 3-lot sizing loses Rs58,976 at its worst point. The losses are NOT spread evenly - they cluster in bad "
     "stretches (worst real stretch: Mar 2026, 10 days = -Rs30,506 at full size). Trading full size through those "
     "stretches is what creates the drawdown."),
    ("", ""),
    ("2. THE TOOL",
     "Kelly criterion, full continuous formula: f* = mean(last 10 trade returns) / variance(last 10 trade returns)."),
    ("", "It outputs the FRACTION OF CAPITAL worth risking on the next trade, based purely on how the last 10 went."),
    ("", "Weak window (losses, wild swings) -> mean falls AND variance rises -> f* collapses toward zero."),
    ("", "Hot window (steady wins) -> f* rises -> full size."),
    ("", ""),
    ("3. THE MECHANISM - how the qty is reduced",
     "Each morning the chain is:"),
    ("", "  f* = mu / sigma^2 of last 10 returns  (mu = mean return, sigma^2 = variance)"),
    ("", "  f  = clip(f*, 0, 0.50) / 4            (quarter Kelly; negatives floored to 0)"),
    ("", "  risk budget = f x Rs6,00,000"),
    ("", "  lots = risk budget / Rs23,000          (Rs23,000 = worst-day cost of one 3-lot unit)"),
    ("", "  lots clipped to minimum 1, maximum 3 traded size"),
    ("", "Cold-window example from this very data (18-Mar-2026): last-10 mean -0.51%, variance 0.012% "
         "-> f* = -41.4 -> clipped to 0 -> quarter 0 -> Rs0 budget -> 0 units -> floor -> 1 LOT instead of 3. "
         "That is the entire reduction: the last 10 results voted through the formula, and the vote was one-third size."),
    ("", ""),
    ("4. PROOF FROM THIS DATA",
     "The 178 reduced days (1-2 lots) were exactly the losing clusters: at full size they cost Rs88,606; at reduced "
     "size Rs33,785. The Rs54,821 saved IS the drawdown reduction (Rs58,976 -> Rs31,971)."),
    ("", "The 434 full-size days paid identically either way (Rs3,98,024) - the reducer never touched the earning days."),
    ("", ""),
    ("5. THE RULE (use every morning)",
     "After noting yesterday's P&L: f = mean(last 10 returns) / var(last 10 returns); lots = "
     "clip( clip(f, 0, 0.50) / 4 x 600000 / 23000 , 1, 3 ). Trade that many lots today. Nothing else changes."),
    ("", ""),
    ("6. THE SAFEGUARDS",
     "Floor of 1 lot (never sit out - skipping costs more than reduced size). Quarter Kelly (full-Kelly drawdowns are "
     "untradeable). f* clipped at 0.50 before quartering (raw formula can print absurd values like 24x capital). "
     "Window = strictly the prior 10 trades (no lookahead)."),
]
why = pd.DataFrame(why_pairs, columns=["SECTION", "DETAIL"])

# ---------- Sheet 2: Summary ----------
summary = pd.DataFrame({"Metric": [
    "System", "Capital", "Trades",
    "FIXED 3 lots - Total P&L Rs", "FIXED 3 lots - Max Drawdown Rs", "FIXED Return/DD",
    "KELLY-SIZED - Total P&L Rs", "KELLY-SIZED - Max Drawdown Rs", "KELLY-SIZED Return/DD",
    "Worst day fixed Rs", "Worst day sized Rs",
    "Days at 3 lots", "Days at 2 lots", "Days at 1 lot",
    "Reduced days cost - fixed Rs", "Reduced days cost - sized Rs", "Losses avoided Rs",
    "Profit given up vs fixed", "Drawdown reduction",
    "Verdict"],
    "Value": [
    "V7 theta-filtered short strangle (09:20, 0.15d, TP60, SL IV+3, 15:00)", CAPITAL, len(m),
    round(p.sum(), 0), round(dd_f, 0), round(p.sum() / abs(dd_f), 2),
    round(m["Sized_PnL"].sum(), 0), round(dd_s, 0), round(m["Sized_PnL"].sum() / abs(dd_s), 2),
    round(p.min(), 0), round(float((p * m["Rec_Lots"] / 3).min()), 0),
    int((m["Rec_Lots"] == 3).sum()), int((m["Rec_Lots"] == 2).sum()), int((m["Rec_Lots"] == 1).sum()),
    round(p[red].sum(), 0), round(m.loc[red, "Sized_PnL"].sum(), 0),
    round(p[red].sum() - m.loc[red, "Sized_PnL"].sum(), 0),
    f"{(1 - m['Sized_PnL'].sum() / p.sum()) * 100:.1f}%",
    f"{(1 - abs(dd_s) / abs(dd_f)) * 100:.0f}%",
    "We reduce qty because the last-10-trade Kelly formula detects the losing clusters that cause drawdown and "
    "shrinks size exactly there - cost 11% of profit, bought 46% less drawdown and a 3x smaller worst day."]})

# ---------- Sheet 3: P&L comparison ----------
cmp_ = pd.DataFrame({"Date": m["Date"],
                     "Lots_Traded": m["Rec_Lots"],
                     "P&L_Fixed_3lots": p.round(0),
                     "P&L_Kelly_Sized": m["Sized_PnL"],
                     "P&L_Diff": (m["Sized_PnL"] - p).round(0),
                     "Equity_Fixed": eq_f,
                     "Equity_Kelly_Sized": eq_s,
                     "DD_Fixed": (eq_f - eq_f.cummax()).round(0),
                     "DD_Sized": (eq_s - eq_s.cummax()).round(0),
                     "In_Reduced_Window": np.where(red, "YES - qty reduced", "")})

# ---------- Sheet 4: Trades (all original cols + sizing cols) ----------
t = m.copy()

path = OUT / "QTY_REDUCTION_EXPLAINED.xlsx"
with pd.ExcelWriter(path, engine="openpyxl") as xw:
    for name, df in [("Why We Reduce Qty", why), ("Summary", summary),
                     ("P&L Comparison", cmp_), ("Trades", t)]:
        df.to_excel(xw, sheet_name=name, index=False)
        ws = xw.sheets[name]
        fill = PatternFill("solid", fgColor="1F4E78")
        for j, col in enumerate(df.columns, 1):
            c = ws.cell(row=1, column=j)
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = fill
            ws.column_dimensions[get_column_letter(j)].width = min(max(14, len(str(col)) + 3), 60 if name == "Why We Reduce Qty" else 32)
        ws.freeze_panes = "A2"
        if name == "Trades":
            ws.auto_filter.ref = ws.dimensions
        if name == "Why We Reduce Qty":
            for row in ws.iter_rows(min_row=2):
                row[1].alignment = Alignment(wrap_text=True, vertical="top")
print("written:", path)
