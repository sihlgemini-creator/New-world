"""TP x SL combo grid on the FINAL system:
09:20 entry | 0.15d wings | straddle>=130 | 15:00 exit | 195 qty.
TP = premium decay fraction; SL = IV entry + X pts. Vectorized per day.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("grid")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY

ENTRY = "09:20"
TPS = [0.30, 0.40, 0.50, 0.60, 0.70]
IV_SPS = [2.0, 3.0, 4.0, 5.0, None]   # None = no IV stop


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
    results = []
    days = 0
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
            results.append({"date": day, "entry": e["prem"], "iv0": e["iv"],
                            "prem": grid["prem"].values, "iv": grid["iv"].values})
            days += 1
        log.info("%d -> %d days", year, days)

    rows = []
    for tp in TPS:
        for sp in IV_SPS:
            pnls = []
            for r in results:
                prem, iv = r["prem"], r["iv"]
                tp_hit = np.nonzero(prem <= r["entry"] * (1 - tp))[0]
                tp_i = tp_hit[0] if len(tp_hit) else len(prem) - 1
                if sp is None:
                    sl_i = len(prem) - 1
                else:
                    sl_hit = np.nonzero(iv >= r["iv0"] + sp)[0]
                    sl_i = sl_hit[0] if len(sl_hit) else len(prem) - 1
                i = min(tp_i, sl_i)
                pnls.append((r["entry"] - prem[i]) * LOT_QTY)
            p = pd.Series(pnls)
            cum = p.cumsum()
            dd = (cum - cum.cummax()).min()
            rows.append({"TP": tp, "SL": f"IV+{sp}" if sp else "none",
                         "N": len(p), "win": (p > 0).mean() * 100, "avg": p.mean(),
                         "total": p.sum(), "dd": dd, "worst": p.min(),
                         "ret_dd": p.sum() / abs(dd) if dd else np.nan})
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "tpsl_combo_grid.csv", index=False)

    print("=" * 108)
    print(f"TP x SL GRID | {ENTRY} | 0.15d | straddle>=130 | 15:00 | {LOT_QTY} qty | N={days} days")
    print("=" * 108)
    piv = m.pivot(index="TP", columns="SL", values="ret_dd").round(2)
    print("\nRETURN/DRAWDOWN ratio (higher = better):")
    print(piv.to_string())
    piv2 = m.pivot(index="TP", columns="SL", values="total").round(0)
    print("\nTOTAL P&L Rs (5.8 yrs):")
    print(piv2.to_string())
    print("\nTOP 5 by return/drawdown:")
    print(m.sort_values("ret_dd", ascending=False).head(5).to_string(index=False))
    print("\nBOTTOM 3:")
    print(m.sort_values("ret_dd").head(3).to_string(index=False))


if __name__ == "__main__":
    main()
