"""Export ALL confirmed VI+ST 15m trades to a marked Excel file.

Columns: entry datetime, direction, zone coords, entry price, SL/TP (20/30),
post-entry MAX HIGH (price, time, $ move) and MIN LOW (price, time, $ move)
within 24h, and SL20/TP30 outcome. Buy rows green, sell rows red.
"""

import numpy as np
import pandas as pd
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.utils import get_column_letter
from analyze_tf_comparison import load_1m, resample, supertrend

SL, TP = 20.0, 30.0
MAX_BARS = 96  # 24h

df1 = load_1m(years=(2025, 2026))
df = resample(df1, 15)
dts = df["datetime"].to_numpy()
o = df["open"].to_numpy(); h = df["high"].to_numpy()
l = df["low"].to_numpy(); c = df["close"].to_numpy()
n = len(df)
st = supertrend(h, l, c)

rows = []
seq = 0
for i in range(1, n):
    co, cc = c[i-1], c[i]; oo, oc = o[i-1], o[i]
    ph, pl = h[i-1], l[i-1]; ch_, cl = h[i], l[i]
    dirs = []
    if oc > co and cl <= ph and cc > oc and co > oo:
        dirs.append(("BUY", float(oc), float(co)))
    if oc < co and ch_ >= pl and cc < oc and co < oo:
        dirs.append(("SELL", float(co), float(oc)))
    for d, top, bot in dirs:
        s = i + 1
        if s >= n: continue
        hh, ll, cc_ = h[s:], l[s:], c[s:]
        if d == "BUY":
            mit = np.where(ll <= bot)[0]; tap = np.where((ll <= top) & (cc_ >= bot))[0]
        else:
            mit = np.where(hh >= top)[0]; tap = np.where((hh >= bot) & (cc_ <= top))[0]
        if len(tap) == 0: continue
        tr = tap[0]
        if len(mit) and mit[0] < tr: continue
        tb = s + tr
        std = st[tb]
        if (d == "BUY" and std != 1) or (d == "SELL" and std != -1): continue
        e_idx = tb + 1
        if e_idx >= n: continue
        seq += 1
        e = float(o[e_idx])
        end = min(e_idx + MAX_BARS, n)
        hi_idx = e_idx + int(np.argmax(h[e_idx:end]))
        lo_idx = e_idx + int(np.argmin(l[e_idx:end]))
        max_h, max_h_t = float(h[hi_idx]), dts[hi_idx]
        min_l, min_l_t = float(l[lo_idx]), dts[lo_idx]
        if d == "BUY":
            fav, adv = max_h - e, e - min_l
            sl_p, tp_p = e - SL, e + TP
        else:
            fav, adv = e - min_l, max_h - e
            sl_p, tp_p = e + SL, e - TP
        # outcome SL20/TP30
        fav_run = np.maximum.accumulate((h[e_idx:end] - e) if d == "BUY" else (e - l[e_idx:end]))
        adv_run = np.maximum.accumulate((e - l[e_idx:end]) if d == "BUY" else (h[e_idx:end] - e))
        tpi = np.searchsorted(fav_run, TP); sli = np.searchsorted(adv_run, SL)
        if tpi >= len(fav_run) and sli >= len(adv_run):
            outcome, pnl = "TIME(24h)", round((float(c[end-1]) - e) if d == "BUY" else (e - float(c[end-1])), 2)
        elif sli <= tpi:
            outcome, pnl = "SL(-20)", -20.0
        else:
            outcome, pnl = "TP(+30)", 30.0
        rows.append({
            "#": seq, "Direction": d,
            "Zone Top": top, "Zone Bottom": bot,
            "Signal Bar Time": pd.Timestamp(dts[tb]),
            "Entry Time": pd.Timestamp(dts[e_idx]),
            "Entry Price": round(e, 3),
            "SL ($20)": round(sl_p, 3), "TP ($30)": round(tp_p, 3),
            "MAX HIGH After": round(max_h, 3), "Max High Time": pd.Timestamp(max_h_t),
            "Favourable $ (to high)": round(fav, 2),
            "MIN LOW After": round(min_l, 3), "Min Low Time": pd.Timestamp(min_l_t),
            "Adverse $ (to low)": round(adv, 2),
            "Outcome SL20/TP30": outcome, "PnL $": pnl,
        })

t = pd.DataFrame(rows)
print(f"Trades exported: {len(t):,}  (BUY {(t.Direction=='BUY').sum():,} / SELL {(t.Direction=='SELL').sum():,})")

out = "VI_ST_15m_all_trades.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as xw:
    t.to_excel(xw, index=False, sheet_name="All Trades")
    ws = xw.sheets["All Trades"]
    buy_fill = PatternFill("solid", fgColor="E2F0D9")
    sell_fill = PatternFill("solid", fgColor="FCE4E4")
    tp_fill = PatternFill("solid", fgColor="FFF2CC")
    head_font = Font(bold=True)
    for cell in ws[1]:
        cell.font = head_font
        cell.alignment = Alignment(horizontal="center")
    dir_col = list(t.columns).index("Direction") + 1
    out_col = list(t.columns).index("Outcome SL20/TP30") + 1
    for r in range(2, len(t) + 2):
        f = buy_fill if ws.cell(r, dir_col).value == "BUY" else sell_fill
        for col in range(1, len(t.columns) + 1):
            ws.cell(r, col).fill = f
        if ws.cell(r, out_col).value == "TP(+30)":
            ws.cell(r, out_col).fill = tp_fill
            ws.cell(r, out_col).font = Font(bold=True)
    for i, col in enumerate(t.columns, 1):
        width = max(12, min(22, int(t[col].astype(str).str.len().max() if len(t) else 10) + 2, ))
        ws.column_dimensions[get_column_letter(i)].width = max(width, len(col) + 2)
    ws.freeze_panes = "A2"

print(f"[OK] Saved: {out}")
print("\nOutcome split:")
print(t["Outcome SL20/TP30"].value_counts().to_string())
print(f"\nTotal PnL at SL20/TP30: ${t['PnL $'].sum():,.0f}")
