"""Entry-time comparison: same final system entered at 09:16 vs 09:20 vs 09:30.
System: 0.15d wings, TP 50% decay, SL = IV entry+3.0 pts, 15:00 exit, 195 qty.
Wings/greeks/IV0 re-read at the actual entry candle.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("etime")

from combo_backtest import DB_DIR, OUT, YEARS, LOT_QTY

TGT = 0.15
ENTRY_TIMES = ["09:16", "09:20", "09:30"]
IV_SP = 3.0


def _win(t):
    hh, mm = t.split(":")
    end = f"{hh}:{int(mm)+1:02d}:59"
    return f"TIME '{t}:00' AND TIME '{end}'"


def load_snap(con, t):
    lo, hi = t, f"{t.split(':')[0]}:{int(t.split(':')[1])+1:02d}:59"
    return con.execute(f"""
        SELECT CAST(timestamp AS DATE) AS date, expiry, strike, option_type,
               close, spot, iv, delta,
               (expiry - CAST(timestamp AS DATE)) AS dte
        FROM nifty_options
        WHERE CAST(timestamp AS TIME) BETWEEN TIME '{lo}:00' AND TIME '{hi}'
          AND iv > 0 AND iv < 150 AND close > 0
    """).df()


def build_strikes(snap):
    rows = []
    for day, g in snap.groupby("date"):
        e = g[g["dte"] == g["dte"].min()]
        e = e[e["dte"] >= 0]
        if not len(e):
            continue
        spot = e["spot"].median()
        if not np.isfinite(spot) or spot <= 0:
            continue
        calls = e[e["option_type"] == "CE"]
        puts = e[e["option_type"] == "PE"]
        if not len(calls) or not len(puts):
            continue
        cw = calls.iloc[(calls["delta"].abs() - TGT).abs().argmin()]
        pw = puts.iloc[(puts["delta"].abs() - TGT).abs().argmin()]
        rows.append({"date": day, "expiry": e["expiry"].iloc[0], "spot": spot,
                     "dte": int(e["dte"].iloc[0]),
                     "call_strike": int(cw["strike"]), "put_strike": int(pw["strike"]),
                     "entry_prem": cw["close"] + pw["close"], "iv0": (cw["iv"] + pw["iv"]) / 2})
    return pd.DataFrame(rows)


def load_intraday(con, strikes, t):
    con0 = con
    con0.register("strikes_df", strikes[["date", "expiry", "call_strike", "put_strike"]])
    df = con0.execute(f"""
        SELECT CAST(o.timestamp AS DATE) AS date, CAST(o.timestamp AS TIME) AS t,
               o.strike, o.option_type, o.close, o.spot, o.iv
        FROM nifty_options o
        JOIN strikes_df s
          ON CAST(o.timestamp AS DATE) = s.date
         AND o.expiry = s.expiry
         AND (o.strike = s.call_strike OR o.strike = s.put_strike)
        WHERE CAST(o.timestamp AS TIME) BETWEEN TIME '{t}:00' AND TIME '15:00:59'
          AND o.close > 0 AND o.iv > 0
    """).df()
    con0.unregister("strikes_df")
    return df


def run_day(g, s):
    g = g.copy()
    g["t"] = g["t"].astype(str)
    sel_c = (g["option_type"] == "CE") & (g["strike"] == s["call_strike"])
    sel_p = (g["option_type"] == "PE") & (g["strike"] == s["put_strike"])
    grid = pd.concat([
        g.groupby("t")["spot"].median().rename("spot"),
        g[sel_c].groupby("t")["close"].last().rename("call"),
        g[sel_p].groupby("t")["close"].last().rename("put"),
        g[sel_c].groupby("t")["iv"].mean().rename("civ"),
        g[sel_p].groupby("t")["iv"].mean().rename("piv"),
    ], axis=1).sort_index().dropna(subset=["spot"]).ffill().dropna(subset=["call", "civ"])
    if not len(grid) or len(grid) < 30:
        return None
    grid["prem"] = grid["call"] + grid["put"]
    grid["iv"] = (grid["civ"] + grid["piv"]) / 2
    e = grid.iloc[0]
    if e["prem"] <= 0:
        return None
    exit_prem, reason = grid["prem"].iloc[-1], "TIME"
    for t, r in grid.iterrows():
        if r["prem"] <= e["prem"] * 0.5:
            exit_prem, reason = r["prem"], "TP"
            break
        if r["iv"] >= e["iv"] + IV_SP:
            exit_prem, reason = r["prem"], "SL_IV"
            break
    return {"entry": e["prem"], "exit": exit_prem, "reason": reason,
            "iv0": e["iv"], "ivmax": grid["iv"].max(),
            "prem_min": grid["prem"].min(), "minutes": len(grid)}


def main():
    all_res = {}
    for et in ENTRY_TIMES:
        res = []
        for year in YEARS:
            con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
            snap = load_snap(con, et)
            strikes = build_strikes(snap)
            intra = load_intraday(con, strikes, et)
            con.close()
            for day, g in intra.groupby("date"):
                s = strikes[strikes["date"] == day]
                if not len(s):
                    continue
                r = run_day(g, s.iloc[0])
                if r:
                    r["date"] = day
                    res.append(r)
            log.info("%s %d done -> %d", et, year, len(res))
        all_res[et] = pd.DataFrame(res)
        all_res[et].to_csv(OUT / f"entry_time_{et.replace(':', '')}.csv", index=False)

    print("=" * 102)
    print(f"ENTRY-TIME COMPARISON | 0.15d wings | TP50% | SL IV+{IV_SP} | 15:00 exit | 195 qty")
    print("=" * 102)
    for et in ENTRY_TIMES:
        x = all_res[et]
        pnl = (x["entry"] - x["exit"]) * LOT_QTY
        cum = pnl.cumsum(); dd = (cum - cum.cummax()).min()
        tp = (x["reason"] == "TP").mean() * 100
        sl = (x["reason"] == "SL_IV").mean() * 100
        print(f"\n### ENTRY AT {et} (N={len(x)}) ###")
        print(f"  win: {(pnl>0).mean()*100:5.1f}% | avg Rs{pnl.mean():7.0f} | total Rs{pnl.sum():10.0f} | "
              f"DD Rs{dd:9.0f} | worst Rs{pnl.min():8.0f} | p5 Rs{pnl.quantile(.05):7.0f}")
        print(f"  exits: TP {tp:4.1f}% | SL_IV {sl:4.1f}% | TIME {100-tp-sl:4.1f}% | avg mins held {x['minutes'].mean():.0f}")
        print(f"  avg entry prem Rs{x['entry'].mean():.1f} | avg IV0 {x['iv0'].mean():.1f} | avg IV max {x['ivmax'].mean():.1f}")


if __name__ == "__main__":
    main()
