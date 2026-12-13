"""Per-leg TP/SL management test on final system (09:20, 0.15d, >=130):
- Each leg has its OWN TP: when that leg's premium decays TP_LEG x, book that leg only.
- Re-entry option: after a leg TP, re-sell the SAME strike at market (once per leg max).
- Position SL: IV >= entry IV + 3 -> close ALL open legs (kill switch).
- 15:00: close whatever remains.
P&L per leg instance = (sell prem - buyback prem) x 195.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("legs")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY
from tpsl_grid import atm_straddle

ENTRY = "09:20"
IV_SP = 3.0
TP_LEG = [0.50, 0.60]
REENTRY = [False, True]


def simulate(call, put, iv, c0, p0, iv0, tp_leg, reentry):
    """Return total pnl points for the day given per-minute leg premiums."""
    open_c, open_p = [(0, c0)], [(0, p0)]   # list of (entry_min, entry_prem)
    c_re, p_re = 0, 0                        # re-entry counters
    pnl = 0.0
    sl_i = None
    for i in range(1, len(call)):
        if iv[i] >= iv0 + IV_SP:
            sl_i = i
            break
        # leg TP checks (and optional re-entry) at minute i-1 close prices
        if np.isfinite(call[i - 1]):
            still = []
            for (em, ep) in open_c:
                if call[i - 1] <= ep * (1 - tp_leg):
                    pnl += ep - call[i - 1]
                    if reentry and c_re < 1:
                        still.append((i, call[i]))
                        c_re += 1
                else:
                    still.append((em, ep))
            open_c = still
        if np.isfinite(put[i - 1]):
            still = []
            for (em, ep) in open_p:
                if put[i - 1] <= ep * (1 - tp_leg):
                    pnl += ep - put[i - 1]
                    if reentry and p_re < 1:
                        still.append((i, put[i]))
                        p_re += 1
                else:
                    still.append((em, ep))
            open_p = still
    end = sl_i if sl_i is not None else len(call) - 1
    for (em, ep) in open_c:
        pnl += ep - call[end]
    for (em, ep) in open_p:
        pnl += ep - put[end]
    return pnl * LOT_QTY, ("SL" if sl_i is not None else "TIME")


def main():
    days = []
    for year in YEARS:
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        snap = ss.load_snap(con, ENTRY)
        strikes = ss.build_strikes(snap, targets=[0.15])
        strad = atm_straddle(snap)
        strikes = strikes.merge(strad, on="date", how="inner")
        strikes = strikes[strikes["straddle"] >= 130]
        intra = ss.load_intraday(con, strikes, ENTRY)
        con.close()
        for day, g in intra.groupby("date"):
            s = strikes[strikes["date"] == day]
            if not len(s):
                continue
            grid = ss.make_grid(g, s.iloc[0])
            if grid is None:
                continue
            e = grid.iloc[0]
            if e["prem"] <= 0:
                continue
            days.append({"date": day, "call": grid["call"].values, "put": grid["put"].values,
                         "iv": grid["iv"].values, "c0": e["call"], "p0": e["put"], "iv0": e["iv"]})
        log.info("%d -> %d days", year, len(days))

    results = {}
    for tp_leg in TP_LEG:
        for re in REENTRY:
            pnls, reasons = [], []
            for d in days:
                pnl, r = simulate(d["call"], d["put"], d["iv"], d["c0"], d["p0"], d["iv0"], tp_leg, re)
                pnls.append(pnl)
                reasons.append(r)
            p = pd.Series(pnls)
            cum = p.cumsum()
            dd = (cum - cum.cummax()).min()
            results[(tp_leg, re)] = p
            print(f"\n### LEG TP {int(tp_leg*100)}% | re-entry {'ON' if re else 'OFF'} (N={len(p)}) ###")
            print(f"  win: {(p>0).mean()*100:5.1f}% | avg Rs{p.mean():7.0f} | total Rs{p.sum():10.0f} | "
                  f"DD Rs{dd:9.0f} | worst Rs{p.min():8.0f} | ret/DD {p.sum()/abs(dd):.2f}")

    # baseline V2 reference
    print("\n--- reference: V2 position-level TP60/IV+3 = Rs 489984 | DD -61506 | ret/DD 7.97 ---")
    rows = []
    for (tp_leg, re), p in results.items():
        cum = p.cumsum()
        dd = (cum - cum.cummax()).min()
        rows.append({"tp_leg": tp_leg, "reentry": re, "total": p.sum(), "dd": dd,
                     "ret_dd": p.sum() / abs(dd), "worst": p.min(), "win": (p > 0).mean() * 100})
    pd.DataFrame(rows).to_csv(OUT / "per_leg_tp_test.csv", index=False)
    print("saved", OUT / "per_leg_tp_test.csv")


if __name__ == "__main__":
    main()
