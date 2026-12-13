"""Conditional-delta system test:
   09:20 entry.
   If ATM straddle >= 130 -> sell 0.15-delta wings (normal rule)
   If ATM straddle <  130 -> sell 0.10-delta wings (wider, instead of skipping)
   Exits: TP 50% decay | SL IV entry+3 | 15:00. 195 qty.
Compares with the final system (skip <130 days entirely).
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("cond")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY

ENTRY = "09:20"
IV_SP = 3.0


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
        strikes = ss.build_strikes(snap, targets=[0.10, 0.15])
        strad = atm_straddle(snap)
        strikes = strikes.merge(strad, on="date", how="inner")
        intra = ss.load_intraday(con, strikes, ENTRY)
        con.close()
        runner = ss.exits_runner_factory(dict(iv_sp=IV_SP))
        day_trades = {}
        for (day, tgt), g in intra.groupby(["date", "tgt"]):
            s = strikes[(strikes["date"] == day) & (strikes["tgt"] == tgt)]
            if not len(s):
                continue
            r = runner(g, s.iloc[0])
            if r:
                r["date"] = day
                r["tgt"] = tgt
                day_trades[(day, tgt)] = (r, s.iloc[0])
        for (day, _), (r, s) in day_trades.items():
            tgt_use = 0.10 if s["straddle"] < 130 else 0.15
            if abs(s["tgt"] - tgt_use) > 1e-9:
                continue  # keep only the rule-matching wing for this day
            r2 = dict(r)
            r2.update({k: s[k] for k in ["straddle", "spot", "dte", "call_strike",
                                         "put_strike", "call_d", "put_d", "theta", "vega", "iv0"]})
            r2["used_tgt"] = tgt_use
            trades.append(r2)
        log.info("%d -> %d trades", year, len(trades))
    m = pd.DataFrame(trades)
    m["pnl_rs"] = (m["entry"] - m["exit"]) * LOT_QTY
    m["used_tgt"] = np.where(m["straddle"] < 130, 0.10, 0.15)
    m.to_csv(OUT / "conditional_delta_trades.csv", index=False)

    def report(x, label):
        if not len(x):
            print(f"\n### {label}: NO TRADES ###")
            return
        cum = x.sort_values(["date"])["pnl_rs"].cumsum()
        dd = (cum - cum.cummax()).min()
        tp = (x["reason"] == "TP").mean() * 100
        sl = (x["reason"].astype(str).str.startswith("SL")).mean() * 100
        print(f"\n### {label} (N={len(x)}) ###")
        print(f"  win: {(x['pnl_rs']>0).mean()*100:5.1f}% | avg Rs{x['pnl_rs'].mean():7.0f} | total Rs{x['pnl_rs'].sum():10.0f} | "
              f"DD Rs{dd:9.0f} | worst Rs{x['pnl_rs'].min():8.0f} | p5 Rs{x['pnl_rs'].quantile(.05):7.0f}")
        print(f"  exits: TP {tp:4.1f}% | SL {sl:4.1f}% | TIME {100-tp-sl:4.1f}%")
        print(f"  avg straddle Rs{x['straddle'].mean():.0f} | theta +Rs{-x['theta'].mean()*LOT_QTY:6.0f}/day | "
              f"vega Rs{x['vega'].mean()*LOT_QTY:6.0f}/1% | wings used: {sorted(x['used_tgt'].unique())}")

    print("=" * 100)
    print("CONDITIONAL-DELTA SYSTEM | 09:20 | straddle<130 -> 0.10d wings | straddle>=130 -> 0.15d wings")
    print("=" * 100)
    cheap = m[m["straddle"] < 130]
    normal = m[m["straddle"] >= 130]
    report(m, "ALL DAYS (conditional)")
    report(normal, "NORMAL DAYS (straddle >= 130, 0.15d wings)")
    report(cheap, "CHEAP DAYS (straddle < 130, 0.10d wings) <- the new trades")

    # comparison: skip-cheap (final system) vs conditional
    print("\n--- COMPARISON ---")
    x = normal
    cum = x.sort_values("date")["pnl_rs"].cumsum()
    print(f"SKIP-CHEAP system (0.15d only, N={len(x)}): total Rs{x['pnl_rs'].sum():.0f} | "
          f"avg Rs{x['pnl_rs'].mean():.0f} | DD Rs{(cum-cum.cummax()).min():.0f}")
    x = m
    cum = x.sort_values("date")["pnl_rs"].cumsum()
    print(f"CONDITIONAL system (adds 0.10d cheap days, N={len(x)}): total Rs{x['pnl_rs'].sum():.0f} | "
          f"avg Rs{x['pnl_rs'].mean():.0f} | DD Rs{(cum-cum.cummax()).min():.0f}")


if __name__ == "__main__":
    main()
