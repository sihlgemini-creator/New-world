"""Cheap-day (straddle < 130 at 09:20) delta ladder:
test 0.10 / 0.15 / 0.20 / 0.25 wings on the SAME cheap days,
same exits (TP 50% | SL IV+3 | 15:00), 195 qty.
Shows which delta actually profits in the low-premium regime.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("ladder")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY

ENTRY = "09:20"
IV_SP = 3.0
LADDER = [0.10, 0.15, 0.20, 0.25]


def atm_straddle(snap):
    rows = []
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
        rows.append({"date": day, "straddle": ce["close"].iloc[0] + pe["close"].iloc[0]})
    return pd.DataFrame(rows)


def main():
    trades = []
    for year in YEARS:
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        snap = ss.load_snap(con, ENTRY)
        strikes = ss.build_strikes(snap, targets=LADDER)
        strad = atm_straddle(snap)
        strikes = strikes.merge(strad, on="date", how="inner")
        cheap = strikes[strikes["straddle"] < 130]
        intra = ss.load_intraday(con, cheap, ENTRY)
        con.close()
        runner = ss.exits_runner_factory(dict(iv_sp=IV_SP))
        for (day, tgt), g in intra.groupby(["date", "tgt"]):
            s = cheap[(cheap["date"] == day) & (cheap["tgt"] == tgt)]
            if not len(s):
                continue
            r = runner(g, s.iloc[0])
            if r:
                r2 = dict(r)
                r2.update({k: s.iloc[0][k] for k in
                           ["straddle", "spot", "dte", "call_strike", "put_strike",
                            "call_d", "put_d", "theta", "vega", "iv0"]})
                r2["date"] = day
                r2["tgt"] = tgt
                r2["pnl_rs"] = (r2["entry"] - r2["exit"]) * LOT_QTY
                trades.append(r2)
        log.info("%d -> %d", year, len(trades))
    m = pd.DataFrame(trades)
    m.to_csv(OUT / "cheap_day_delta_ladder.csv", index=False)
    ndays = m["date"].nunique()
    print("=" * 100)
    print(f"CHEAP-DAY DELTA LADDER | straddle < 130 @ {ENTRY} | same {ndays} cheap days, each delta tested")
    print(f"Exits: TP50% | SL IV+{IV_SP} | 15:00 | 195 qty")
    print("=" * 100)
    for tgt in LADDER:
        x = m[m["tgt"] == tgt].sort_values("date")
        cum = x["pnl_rs"].cumsum()
        dd = (cum - cum.cummax()).min()
        tp = (x["reason"] == "TP").mean() * 100
        sl = (x["reason"].astype(str).str.startswith("SL")).mean() * 100
        wing_p = (x["spot"] - x["put_strike"]).mean() / x["spot"].mean() * 100
        wing_c = (x["call_strike"] - x["spot"]).mean() / x["spot"].mean() * 100
        print(f"\n### {tgt} DELTA wings on cheap days (N={len(x)}) ###")
        print(f"  win: {(x['pnl_rs']>0).mean()*100:5.1f}% | avg Rs{x['pnl_rs'].mean():7.0f} | total Rs{x['pnl_rs'].sum():9.0f} | "
              f"DD Rs{dd:8.0f} | worst Rs{x['pnl_rs'].min():7.0f} | p5 Rs{x['pnl_rs'].quantile(.05):6.0f}")
        print(f"  exits: TP {tp:4.1f}% | SL {sl:4.1f}% | TIME {100-tp-sl:4.1f}%")
        print(f"  wings: put -{wing_p:.2f}% / call +{wing_c:.2f}% | theta +Rs{-x['theta'].mean()*LOT_QTY:6.0f} | "
              f"vega Rs{x['vega'].mean()*LOT_QTY:5.0f} | avg prem Rs{x['entry'].mean():.0f}")


if __name__ == "__main__":
    main()
