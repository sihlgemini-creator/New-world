"""Monthly-expiry HOLD strategy test.
Enter: first trading day of each month, 09:20, nearest monthly contract
       (expiry within current month), 0.15-delta wings, 195 qty.
Hold multi-day. Daily check at each day's 09:20 marks:
  TP: strangle premium <= 50% of entry
  SL: IV >= entry IV + 3
  TIME: DTE <= 2 (exit before gamma week)
Report: win rate, P&L, hold days, exit mix.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("mhold")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY

ENTRY = "09:20"
TPS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
IV_SP = 3.0


def monthly_candidates(snap):
    """per entry-day: monthly expiry = the contract expiring in that calendar month
    with the LARGEST dte (the current-month monthly, not weekly)."""
    out = []
    for day, g in snap.groupby("date"):
        g = g[g["dte"] >= 0]
        if not len(g):
            continue
        month_exps = [x for x in sorted(g["expiry"].unique()) if x.month == day.month and x >= day]
        if not month_exps:
            continue
        exp = month_exps[-1]
        dte = (exp - day).days
        if dte < 5:
            continue
        e = g[g["expiry"] == exp]
        spot = e["spot"].median()
        if not np.isfinite(spot) or spot <= 0:
            continue
        calls = e[e["option_type"] == "CE"].dropna(subset=["delta", "close"])
        puts = e[e["option_type"] == "PE"].dropna(subset=["delta", "close"])
        if not len(calls) or not len(puts):
            continue
        cw = calls.iloc[(calls["delta"].abs() - 0.15).abs().argmin()]
        pw = puts.iloc[(puts["delta"].abs() - 0.15).abs().argmin()]
        iv = np.nanmean([cw["iv"], pw["iv"]])
        if not np.isfinite(iv) or iv <= 0 or iv >= 150:
            continue
        out.append({"date": day, "expiry": exp, "dte0": dte, "spot": spot,
                    "call_strike": int(cw["strike"]), "put_strike": int(pw["strike"]),
                    "entry_prem": cw["close"] + pw["close"], "iv0": iv,
                    "call_d": abs(cw["delta"]), "put_d": abs(pw["delta"]),
                    "tgt": 0.15})
    return pd.DataFrame(out)


def marks_for(con, sel):
    """daily 09:20 prices for the selected contracts, for all days from entry to expiry."""
    con.register("sel_df", sel[["date", "expiry", "call_strike", "put_strike"]])
    df = con.execute("""
        SELECT CAST(o.timestamp AS DATE) AS day, s.date AS entry_day, s.expiry,
               o.strike, o.option_type, o.close, o.iv
        FROM nifty_options o
        JOIN sel_df s
          ON o.expiry = s.expiry
         AND (o.strike = s.call_strike OR o.strike = s.put_strike)
         AND CAST(o.timestamp AS DATE) >= s.date
         AND CAST(o.timestamp AS DATE) <= s.expiry
        WHERE CAST(o.timestamp AS TIME) BETWEEN TIME '09:20:00' AND TIME '09:20:59'
          AND o.close > 0 AND o.iv > 0
    """).df()
    con.unregister("sel_df")
    return df


def main():
    all_trades = []
    for year in YEARS:
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        snap = ss.load_snap(con, ENTRY)
        sel = monthly_candidates(snap)
        # one entry per month: the earliest candidate date of each month
        sel["month"] = sel["date"].dt.to_period("M")
        sel = sel.sort_values("date").groupby("month").first().reset_index()
        marks = marks_for(con, sel)
        con.close()
        for _, s in sel.iterrows():
            mm = marks[(marks["entry_day"] == s["date"]) & (marks["expiry"] == s["expiry"])]
            if not len(mm):
                continue
            prem_by_day = {}
            for day, g in mm.groupby("day"):
                csel = g[(g["option_type"] == "CE") & (g["strike"] == s["call_strike"])]
                psel = g[(g["option_type"] == "PE") & (g["strike"] == s["put_strike"])]
                if len(csel) and len(psel):
                    prem_by_day[day] = (csel["close"].iloc[-1] + psel["close"].iloc[-1],
                                        (csel["iv"].mean() + psel["iv"].mean()) / 2)
            days_sorted = sorted(prem_by_day)
            if not days_sorted or days_sorted[0] != s["date"]:
                continue
            e_prem, e_iv = prem_by_day[s["date"]]
            if e_prem <= 0:
                continue
            for TP in TPS:
                exit_prem, reason, exit_day, hold = None, "TIME", days_sorted[-1], 0
                for k, day in enumerate(days_sorted):
                    if day == s["date"]:
                        continue
                    prem, iv = prem_by_day[day]
                    dte = (s["expiry"] - day).days
                    hold = k
                    if prem <= e_prem * (1 - TP):
                        exit_prem, reason, exit_day = prem, "TP", day
                        break
                    if iv >= e_iv + IV_SP:
                        exit_prem, reason, exit_day = prem, "SL_IV", day
                        break
                    if dte <= 2:
                        exit_prem, reason, exit_day = prem, "TIME_DTE2", day
                        break
                if exit_prem is None:
                    exit_prem = prem_by_day[days_sorted[-1]][0]
                all_trades.append({"entry_day": s["date"], "expiry": s["expiry"], "dte0": s["dte0"],
                                   "spot": s["spot"], "call_strike": s["call_strike"],
                                   "put_strike": s["put_strike"], "entry": e_prem, "exit": exit_prem,
                                   "reason": reason, "exit_day": exit_day, "hold_days": hold,
                                   "iv0": e_iv, "tp": TP,
                                   "pnl_rs": (e_prem - exit_prem) * LOT_QTY})
        log.info("%d -> %d", year, len(all_trades))
    m = pd.DataFrame(all_trades).sort_values("entry_day").reset_index(drop=True)
    m.to_csv(OUT / "monthly_hold_tpgrid.csv", index=False)
    print("=" * 100)
    print("MONTHLY-HOLD + SMALL TP GRID | 1st trading day | 0.15d monthly wings | SL IV+3 | DTE<=2 | 195 qty")
    print("=" * 100)
    for tpv in TPS:
        x = m[m["tp"] == tpv].sort_values("entry_day")
        cum = x["pnl_rs"].cumsum()
        dd = (cum - cum.cummax()).min()
        tp_ = (x["reason"] == "TP").mean() * 100
        sl = (x["reason"] == "SL_IV").mean() * 100
        print(f"\n### TP {int(tpv*100)}% (N={len(x)}) ###")
        print(f"  win: {(x['pnl_rs']>0).mean()*100:5.1f}% | avg Rs{x['pnl_rs'].mean():8.0f}/mo | "
              f"total Rs{x['pnl_rs'].sum():10.0f} | DD Rs{dd:10.0f} | worst Rs{x['pnl_rs'].min():8.0f} | "
              f"ret/DD {x['pnl_rs'].sum()/abs(dd) if dd else 0:.2f}")
        print(f"  exits: TP {tp_:.1f}% | SL_IV {sl:.1f}% | DTE {100-tp_-sl:.1f}% | avg hold {x['hold_days'].mean():.1f}d")


if __name__ == "__main__":
    main()
