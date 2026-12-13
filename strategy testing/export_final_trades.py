"""Export final config trades: alternating signals + NI>=0.4, SL $17.5 / TP $15.
Excel with entry/exit details, outcome marking, max high/low, intensity value."""

import numpy as np
import pandas as pd
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.utils import get_column_letter
from analyze_tf_comparison import load_1m, resample, supertrend

SL, TP, NI_THR = 17.5, 15.0, 0.40
LOT = 10.0
COST = 0.40
MAX_BARS = 96

df1 = load_1m(years=(2025, 2026))
df = resample(df1, 15)
dts = df["datetime"]
o = df["open"].to_numpy(); h = df["high"].to_numpy()
l = df["low"].to_numpy(); c = df["close"].to_numpy()
n = len(df)
st = supertrend(h, l, c)

hk = pd.read_excel(r"XAUUSD_Hawkes_Backtest/XAUUSD_Hawkes_Backtest.xlsx", sheet_name="Hawkes_Intensity")
hk["datetime"] = pd.to_datetime(hk["datetime"])
ni_map = hk.set_index("datetime")["normalized_intensity"]

signals = []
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
        signals.append((e_idx, d, float(o[e_idx])))

signals.sort(key=lambda x: x[0])
alt, last = [], None
for s in signals:
    if s[1] != last:
        alt.append(s)
        last = s[1]
print(f"Alternating signals: {len(alt)}")

rows = []
seq = 0
for e_idx, d, e in alt:
    mt = pd.Timestamp(dts.iloc[e_idx]) - pd.Timedelta(minutes=15)
    ni = ni_map.get(mt, np.nan)
    if not np.isfinite(ni) or ni < NI_THR:
        continue
    end = min(e_idx + MAX_BARS, n)
    if d == "BUY":
        sl_p, tp_p = e - SL, e + TP
        fav_run = np.maximum.accumulate(h[e_idx:end] - e)
        adv_run = np.maximum.accumulate(e - l[e_idx:end])
    else:
        sl_p, tp_p = e + SL, e - TP
        fav_run = np.maximum.accumulate(e - l[e_idx:end])
        adv_run = np.maximum.accumulate(h[e_idx:end] - e)
    tpi = np.searchsorted(fav_run, TP); sli = np.searchsorted(adv_run, SL)
    hi_idx = e_idx + int(np.argmax(h[e_idx:end]))
    lo_idx = e_idx + int(np.argmin(l[e_idx:end]))
    if tpi >= len(fav_run) and sli >= len(adv_run):
        outcome = "TIME(24h)"
        x_idx = end - 1
        pnl_pts = (float(c[x_idx]) - e) if d == "BUY" else (e - float(c[x_idx]))
    elif sli <= tpi:
        outcome = f"SL(-{SL})"
        x_idx = e_idx + sli
        pnl_pts = -SL
    else:
        outcome = f"TP(+{TP})"
        x_idx = e_idx + tpi
        pnl_pts = TP
    seq += 1
    rows.append({
        "#": seq, "Direction": d,
        "Entry Date": dts.iloc[e_idx].date(), "Entry Time": dts.iloc[e_idx].time(),
        "Entry Price": round(e, 3),
        "Hawkes NI (candle-1)": round(float(ni), 4),
        "SL Price": round(sl_p, 3), "TP Price": round(tp_p, 3),
        "Exit Date": dts.iloc[x_idx].date(), "Exit Time": dts.iloc[x_idx].time(),
        "Exit Price": round(float(c[x_idx]), 3),
        "Outcome": outcome, "PnL pts": round(pnl_pts, 2),
        "PnL $ (0.10 lot, net)": round(pnl_pts * LOT - COST, 2),
        "MAX HIGH After": round(float(h[hi_idx]), 3), "Max High Time": pd.Timestamp(dts.iloc[hi_idx]),
        "MIN LOW After": round(float(l[lo_idx]), 3), "Min Low Time": pd.Timestamp(dts.iloc[lo_idx]),
        "Duration (hrs)": round((dts.iloc[x_idx] - dts.iloc[e_idx]).total_seconds() / 3600, 2),
    })

t = pd.DataFrame(rows)
wins = t["PnL $ (0.10 lot, net)"] > 0
print(f"Trades: {len(t):,} | wins: {wins.sum()} ({wins.mean()*100:.1f}%) | "
      f"total net: ${t['PnL $ (0.10 lot, net)'].sum():,.0f}")
print(t["Outcome"].value_counts().to_string())

out = "FINAL_SL17.5_TP15_NI0.4_trades.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as xw:
    t.to_excel(xw, index=False, sheet_name="Trades SL17.5 TP15 NI>=0.4")
    ws = xw.sheets["Trades SL17.5 TP15 NI>=0.4"]
    buy_fill = PatternFill("solid", fgColor="E2F0D9")
    sell_fill = PatternFill("solid", fgColor="FCE4E4")
    tp_fill = PatternFill("solid", fgColor="FFF2CC")
    sl_font = Font(color="C00000", bold=True)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center")
    dir_col = list(t.columns).index("Direction") + 1
    out_col = list(t.columns).index("Outcome") + 1
    pnl_col = list(t.columns).index("PnL $ (0.10 lot, net)") + 1
    for r in range(2, len(t) + 2):
        f = buy_fill if ws.cell(r, dir_col).value == "BUY" else sell_fill
        for col in range(1, len(t.columns) + 1):
            ws.cell(r, col).fill = f
        if ws.cell(r, out_col).value.startswith("TP"):
            ws.cell(r, out_col).fill = tp_fill
            ws.cell(r, out_col).font = Font(bold=True)
        if ws.cell(r, out_col).value.startswith("SL"):
            ws.cell(r, out_col).font = sl_font
    for i, col in enumerate(t.columns, 1):
        ws.column_dimensions[get_column_letter(i)].width = max(14, len(col) + 3)
    ws.freeze_panes = "A2"

print(f"\n[OK] Saved: {out}")
