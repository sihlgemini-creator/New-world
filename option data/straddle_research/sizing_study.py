"""Position sizing & drawdown study on the standard system daily sequence
(09:20 close | 0.15d | >=130 | IV10-40 | TP60 | IV+3 | 15:00).
Sizes tested:
  A fixed 1 unit (baseline)
  B rolling-10 gate:      last10 net >= 0 -> 1x else 0.5x
  C rolling-10 graded:    >=0 -> 1x | (-10000,0) -> 0.5x | <= -10000 -> skip
  D rolling Kelly mult:   m = (mu10/s2_10)/(mu_full/s2_full), clip [0.5,1.5]
Also reports Kelly statistics for the system.
"""
import logging
from datetime import datetime, timedelta
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("size")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY

TP, IV_SP = 0.60, 3.0

# ---- rebuild standard daily sequence ----
def snap_at(con, t):
    hh, mm = map(int, t.split(":"))
    s = datetime(2000, 1, 1, hh, mm); e = s + timedelta(minutes=1)
    return con.execute(f"""
        SELECT CAST(timestamp AS DATE) AS date, expiry, strike, option_type,
               close, spot, iv, delta, (expiry - CAST(timestamp AS DATE)) AS dte
        FROM nifty_options
        WHERE CAST(timestamp AS TIME) BETWEEN TIME '{s.strftime('%H:%M:%S')}'
          AND TIME '{e.strftime('%H:%M:%S')}' AND iv>0 AND iv<150 AND close>0
    """).df()

pnl = []
for year in YEARS:
    con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
    snap = snap_at(con, "09:20")
    rows = []
    strad = {}
    for day, g in snap.groupby("date"):
        e = g[g["dte"] >= 0]
        if not len(e):
            continue
        e = e[e["dte"] == e["dte"].min()]
        spot = e["spot"].median()
        if not np.isfinite(spot) or spot <= 0:
            continue
        atm = int(np.floor(spot / 50 + 0.5)) * 50
        ce = e[(e["option_type"] == "CE") & (e["strike"] == atm)]
        pe = e[(e["option_type"] == "PE") & (e["strike"] == atm)]
        if not len(ce) or not len(pe):
            continue
        strad[day] = ce["close"].iloc[0] + pe["close"].iloc[0]
        calls = e[e["option_type"] == "CE"].dropna(subset=["delta", "close"])
        puts = e[e["option_type"] == "PE"].dropna(subset=["delta", "close"])
        if not len(calls) or not len(puts):
            continue
        cw = calls.iloc[(calls["delta"].abs() - 0.15).abs().argmin()]
        pw = puts.iloc[(puts["delta"].abs() - 0.15).abs().argmin()]
        rows.append({"date": day, "expiry": e["expiry"].iloc[0], "tgt": 0.15,
                     "call_strike": int(cw["strike"]), "put_strike": int(pw["strike"]),
                     "entry_prem": cw["close"] + pw["close"],
                     "iv0": (cw["iv"] + pw["iv"]) / 2})
    st = pd.DataFrame(rows)
    st["straddle"] = st["date"].map(strad)
    st = st[(st["straddle"] >= 130) & (st["iv0"] >= 10) & (st["iv0"] <= 40)]
    intra = ss.load_intraday(con, st, "09:20")
    con.close()
    for day, g in intra.groupby("date"):
        s = st[st["date"] == day]
        if not len(s):
            continue
        grid = ss.make_grid(g, s.iloc[0])
        if grid is None:
            continue
        e = grid.iloc[0]
        if e["prem"] <= 0:
            continue
        exit_prem, reason = grid["prem"].iloc[-1], "TIME"
        for t, r in grid.iterrows():
            if r["prem"] <= e["prem"] * (1 - TP):
                exit_prem, reason = r["prem"], "TP"
                break
            if r["iv"] >= e["iv"] + IV_SP:
                exit_prem, reason = r["prem"], "SL_IV"
                break
        pnl.append({"date": day, "pnl": (e["prem"] - exit_prem) * LOT_QTY})
    log.info("%d -> %d", year, len(pnl))

m = pd.DataFrame(pnl).sort_values("date").reset_index(drop=True)
m.to_csv(OUT / "standard_daily_sequence.csv", index=False)
p = m["pnl"].astype(float)

print("=" * 100)
print("KELLY CRITERION ANALYSIS | standard system daily P&L")
print("=" * 100)
wins = p[p > 0]; losses = p[p <= 0]
pw_ = len(wins) / len(p)
b = wins.mean() / abs(losses.mean())
f_star = pw_ - (1 - pw_) / b
print(f"win prob {pw_:.3f} | avg win Rs{wins.mean():.0f} | avg loss Rs{losses.mean():.0f} | b {b:.2f}")
print(f"FULL KELLY f* = {f_star:.3f}  -> risk {f_star*100:.0f}% of capital per trade")
print(f"(on Rs6L: full-Kelly risk budget Rs{f_star*600000:,.0f}/trade)")
print(f"mu {p.mean():.0f} | sigma {p.std():.0f} | daily mu/sigma {p.mean()/p.std():.3f}")
print(f"cont-Kelly f (mu/sigma^2) = {p.mean()/p.var():.2e} -> on 6L: Rs{p.mean()/p.var()*600000:,.0f}/day")

print("\n" + "=" * 100)
print("ROLLING-10 SIZING SIMULATIONS (units applied to each trade in sequence)")
print("=" * 100)
mu_f, s2_f = p.mean(), p.var()

def simulate(mult_fn, label):
    eq = (p * pd.Series([mult_fn(i) for i in range(len(p))], index=p.index)).cumsum()
    dd = (eq - eq.cummax()).min()
    tot = eq.iloc[-1]
    n_u = sum(mult_fn(i) for i in range(len(p)))
    print(f"\n### {label} ###")
    print(f"  total Rs{tot:10.0f} | maxDD Rs{dd:9.0f} | ret/DD {tot/abs(dd):5.2f} | unit-days {n_u:.0f}")
    return tot, dd

simulate(lambda i: 1.0, "A: fixed 1 unit (baseline)")

def mult_b(i):
    if i < 10:
        return 1.0
    return 1.0 if p.iloc[i-10:i].sum() >= 0 else 0.5
simulate(mult_b, "B: rolling-10 gate (bad streak -> half size)")

def mult_c(i):
    if i < 10:
        return 1.0
    s10 = p.iloc[i-10:i].sum()
    if s10 >= 0:
        return 1.0
    if s10 > -10000:
        return 0.5
    return 0.0
simulate(mult_c, "C: rolling-10 graded (half on cold, skip on deep cold)")

def mult_d(i):
    if i < 10:
        return 1.0
    w = p.iloc[i-10:i]
    mu10, s10v = w.mean(), w.var()
    if s10v <= 0 or mu10 <= 0:
        return 0.5
    k = (mu10 / s10v) / (mu_f / s2_f)
    return float(min(1.5, max(0.5, k)))
simulate(mult_d, "D: rolling-10 Kelly multiplier (clip 0.5-1.5)")
