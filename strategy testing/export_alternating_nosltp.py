"""Export alternating trades: entry -> exit at NEXT opposite signal.
No SL/TP. For each trade record entry time/price, exit time/price (next
opposite signal's entry), duration, and MAX HIGH / MIN LOW in that window.
"""

import numpy as np
import pandas as pd
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.utils import get_column_letter
from analyze_tf_comparison import load_1m, resample, supertrend

df1 = load_1m(years=(2025, 2026))
df = resample(df1, 15)
dts = df["datetime"]
o = df["open"].to_numpy(); h = df["high"].to_numpy()
l = df["low"].to_numpy(); c = df["close"].to_numpy()
n = len(df)
st = supertrend(h, l, c)

signals = []  # (datetime, dir, entry_price)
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
        signals.append((e_idx, d, float(o[e_idx]), top, bot))

print(f"Total confirmed signals: {len(signals):,}")

# sort by actual entry time (a later-formed zone can tap earlier),
# then apply strict alternation -> trades; exit at next signal's entry
signals.sort(key=lambda x: x[0])
trades = []
last_dir = None
for sig in signals:
    if sig[1] == last_dir:
        continue
    trades.append(sig)
    last_dir = sig[1]
print(f"Alternating trades: {len(trades):,}")

rows = []
for k, (e_idx, d, e, top, bot) in enumerate(trades):
    x_idx = trades[k + 1][0] if k + 1 < len(trades) else n - 1
    window_h = h[e_idx:x_idx + 1]
    window_l = l[e_idx:x_idx + 1]
    hi_rel = int(np.argmax(window_h))
    lo_rel = int(np.argmin(window_l))
    max_h = float(window_h[hi_rel]); max_h_t = dts.iloc[e_idx + hi_rel]
    min_l = float(window_l[lo_rel]); min_l_t = dts.iloc[e_idx + lo_rel]
    x = float(o[x_idx])
    dur = (dts.iloc[x_idx] - dts.iloc[e_idx]).total_seconds() / 3600
    if d == "BUY":
        pnl = x - e; fav = max_h - e; adv = e - min_l
    else:
        pnl = e - x; fav = e - min_l; adv = max_h - e
    rows.append({
        "#": k + 1, "Direction": d,
        "Entry Date": dts.iloc[e_idx].date(), "Entry Time": dts.iloc[e_idx].time(),
        "Exit Date": dts.iloc[x_idx].date(), "Exit Time": dts.iloc[x_idx].time(),
        "Duration (hrs)": round(dur, 2),
        "Entry Price": round(e, 3), "Exit Price": round(x, 3), "PnL $": round(pnl, 2),
        "MAX HIGH in duration": round(max_h, 3), "Max High Time": max_h_t,
        "Favourable $": round(fav, 2),
        "MIN LOW in duration": round(min_l, 3), "Min Low Time": min_l_t,
        "Adverse $": round(adv, 2),
    })

t = pd.DataFrame(rows)
print(f"Total PnL (exit-to-exit, no SL/TP): ${t['PnL $'].sum():,.0f}")
print(f"BUY: {(t.Direction=='BUY').sum():,} sum ${t[t.Direction=='BUY']['PnL $'].sum():,.0f} | "
      f"SELL: {(t.Direction=='SELL').sum():,} sum ${t[t.Direction=='SELL']['PnL $'].sum():,.0f}")

out = "VI_ST_15m_alternating_trades_noSLTP.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as xw:
    t.to_excel(xw, index=False, sheet_name="Alternating Trades")
    ws = xw.sheets["Alternating Trades"]
    buy_fill = PatternFill("solid", fgColor="E2F0D9")
    sell_fill = PatternFill("solid", fgColor="FCE4E4")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center")
    dir_col = list(t.columns).index("Direction") + 1
    for r in range(2, len(t) + 2):
        f = buy_fill if ws.cell(r, dir_col).value == "BUY" else sell_fill
        for col in range(1, len(t.columns) + 1):
            ws.cell(r, col).fill = f
    for i, col in enumerate(t.columns, 1):
        ws.column_dimensions[get_column_letter(i)].width = max(14, len(col) + 3)
    ws.freeze_panes = "A2"

print(f"[OK] Saved: {out}")
