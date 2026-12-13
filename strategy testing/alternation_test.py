"""Alternation rule: after a BUY, skip all BUY signals until a SELL appears
(and vice versa). Compare stats vs trading every signal."""

import pandas as pd

t = pd.read_excel("VI_ST_15m_all_trades.xlsx")
print(f"All signals: {len(t):,}")

# strict alternation filter
keep = []
last = None
for d in t["Direction"]:
    if d != last:
        keep.append(True)
        last = d
    else:
        keep.append(False)
alt = t[keep].copy()
print(f"Alternating-only trades: {len(alt):,} "
      f"(BUY {(alt.Direction=='BUY').sum():,} / SELL {(alt.Direction=='SELL').sum():,})")


def stats(d, label):
    n = len(d)
    tp = (d["Outcome SL20/TP30"] == "TP(+30)").sum()
    sl = (d["Outcome SL20/TP30"] == "SL(-20)").sum()
    tm = (d["Outcome SL20/TP30"] == "TIME(24h)").sum()
    gross = d["PnL $"].sum()
    net = gross - 0.40 * n
    fav = d["Favourable $ (to high)"] if label.startswith("BUY") else d["Favourable $ (to high)"]
    print(f"\n--- {label} ---")
    print(f"  trades: {n:,} | TP {tp} ({tp/n*100:.1f}%) | SL {sl} ({sl/n*100:.1f}%) | TIME {tm} ({tm/n*100:.1f}%)")
    print(f"  gross PnL (SL20/TP30): ${gross:,.0f} | after $0.40 cost: ${net:,.0f} | avg ${net/n:.2f}/trade")
    print(f"  avg favourable move: ${d['Favourable $ (to high)'].mean():.2f} | avg adverse: ${d['Adverse $ (to low)'].mean():.2f}")


stats(t, "ALL signals (every trade)")
stats(alt, "ALTERNATING only")
stats(alt[alt.Direction == "BUY"], "ALTERNATING - BUY leg")
stats(alt[alt.Direction == "SELL"], "ALTERNATING - SELL leg")

# buy-only alternating = just the alternating sequence's buys vs original buys
print("\nKey question: does waiting change the quality of each leg?")
print(f"Original BUYs : n={(t.Direction=='BUY').sum():,} avg PnL ${t[t.Direction=='BUY']['PnL $'].mean():.2f}")
print(f"Alternat BUYs : n={(alt.Direction=='BUY').sum():,} avg PnL ${alt[alt.Direction=='BUY']['PnL $'].mean():.2f}")
print(f"Original SELLs: n={(t.Direction=='SELL').sum():,} avg PnL ${t[t.Direction=='SELL']['PnL $'].mean():.2f}")
print(f"Alternat SELLs: n={(alt.Direction=='SELL').sum():,} avg PnL ${alt[alt.Direction=='SELL']['PnL $'].mean():.2f}")
