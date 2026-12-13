"""Entry-price test: 0.15d system entered at 09:17 candle OPEN vs 09:20 CLOSE.
Filters: straddle>=130 | IV 10-40 | TP60 | SL IV+3 | 15:00 (V4 frame, no vol filters).
Entry premium uses the bar OPEN price; wings picked by delta at that bar.
"""
import logging
from datetime import datetime, timedelta
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("e917")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY

TP = 0.60
IV_SP = 3.0


def snap_at(con, t):
    hh, mm = map(int, t.split(":"))
    s = datetime(2000, 1, 1, hh, mm)
    e = s + timedelta(minutes=1)
    return con.execute(f"""
        SELECT CAST(timestamp AS DATE) AS date, expiry, strike, option_type,
               open, close, spot, iv, delta,
               (expiry - CAST(timestamp AS DATE)) AS dte
        FROM nifty_options
        WHERE CAST(timestamp AS TIME) BETWEEN TIME '{s.strftime('%H:%M:%S')}'
          AND TIME '{e.strftime('%H:%M:%S')}'
          AND iv > 0 AND iv < 150 AND open > 0 AND close > 0
    """).df()


def build(snap, use_open):
    px = "open" if use_open else "close"
    rows = []
    for day, g in snap.groupby("date"):
        e = g[(g["dte"] >= 0)]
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
        straddle = ce[px].iloc[0] + pe[px].iloc[0]
        calls = e[e["option_type"] == "CE"].dropna(subset=["delta", px])
        puts = e[e["option_type"] == "PE"].dropna(subset=["delta", px])
        if not len(calls) or not len(puts):
            continue
        cw = calls.iloc[(calls["delta"].abs() - 0.15).abs().argmin()]
        pw = puts.iloc[(puts["delta"].abs() - 0.15).abs().argmin()]
        rows.append({"date": day, "expiry": e["expiry"].iloc[0], "tgt": 0.15, "spot": spot,
                     "straddle": straddle, "call_strike": int(cw["strike"]),
                     "put_strike": int(pw["strike"]),
                     "entry_prem": cw[px] + pw[px], "iv0": (cw["iv"] + pw["iv"]) / 2})
    return pd.DataFrame(rows)


def run(entry_time, use_open):
    trades = []
    for year in YEARS:
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        snap = snap_at(con, entry_time)
        st = build(snap, use_open)
        st = st[(st["straddle"] >= 130) & (st["iv0"] >= 10) & (st["iv0"] <= 40)]
        intra = ss.load_intraday(con, st, entry_time)
        con.close()
        for day, g in intra.groupby("date"):
            s = st[st["date"] == day]
            if not len(s):
                continue
            grid = ss.make_grid(g, s.iloc[0])
            if grid is None:
                continue
            prem = grid["prem"].ffill()
            e_prem = s.iloc[0]["entry_prem"]
            e_iv = s.iloc[0]["iv0"]
            if e_prem <= 0:
                continue
            exit_prem, reason = prem.iloc[-1], "TIME"
            for t, r in grid.iterrows():
                if prem.loc[t] <= e_prem * (1 - TP):
                    exit_prem, reason = prem.loc[t], "TP"
                    break
                if r["iv"] >= e_iv + IV_SP:
                    exit_prem, reason = prem.loc[t], "SL_IV"
                    break
            trades.append({"pnl": (e_prem - exit_prem) * LOT_QTY, "reason": reason})
        log.info("%s open=%s %d -> %d", entry_time, use_open, year, len(trades))
    return pd.DataFrame(trades)


print("=" * 100)
print("ENTRY PRICE TEST | 0.15d | >=130 | IV10-40 | TP60 | IV+3 | 15:00")
print("=" * 100)
for label, t, uo in [("09:25 OPEN", "09:25", True), ("09:21 OPEN", "09:21", True),
                     ("09:20 CLOSE (standard)", "09:20", False)]:
    m = run(t, uo)
    cum = m["pnl"].cumsum()
    dd = (cum - cum.cummax()).min()
    tp = (m["reason"] == "TP").mean() * 100
    sl = (m["reason"].astype(str).str.startswith("SL")).mean() * 100
    print(f"\n### ENTRY {label} (N={len(m)}) ###")
    print(f"  win: {(m['pnl']>0).mean()*100:5.1f}% | avg Rs{m['pnl'].mean():7.0f} | total Rs{m['pnl'].sum():10.0f} | "
          f"DD Rs{dd:9.0f} | worst Rs{m['pnl'].min():8.0f} | ret/DD {m['pnl'].sum()/abs(dd):.2f}")
    print(f"  exits: TP {tp:.1f}% | SL {sl:.1f}% | TIME {100-tp-sl:.1f}%")
