"""Exit-rule test v2 on 0.15-delta strangle:
  TP: 50% premium decay (unchanged)
  SL_GAMMA: position gamma >= G_MULT x entry gamma
  SL_VEGA:  wing IV >= entry IV + V_SPIKE pts
  TIME: 15:00
Grid: G_MULT in {2,3}, V_SPIKE in {2,3}; baseline old rule for comparison.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("exit3")

from combo_backtest import DB_DIR, OUT, YEARS, LOT_QTY, load_year, build_strikes

TGT = 0.15
GRID = [(2.0, 2.0), (2.0, 3.0), (3.0, 2.0), (3.0, 3.0)]


def load_intraday(con0, strikes):
    con0.register("strikes_df", strikes[["date", "tgt", "expiry", "call_strike", "put_strike"]])
    df = con0.execute("""
        SELECT CAST(o.timestamp AS DATE) AS date, CAST(o.timestamp AS TIME) AS t,
               s.tgt, o.strike, o.option_type, o.close, o.spot, o.iv, o.gamma
        FROM nifty_options o
        JOIN strikes_df s
          ON CAST(o.timestamp AS DATE) = s.date
         AND o.expiry = s.expiry
         AND (o.strike = s.call_strike OR o.strike = s.put_strike)
        WHERE CAST(o.timestamp AS TIME) BETWEEN TIME '09:16:00' AND TIME '15:00:59'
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
        g[sel_c].groupby("t")["iv"].mean().rename("call_iv"),
        g[sel_p].groupby("t")["iv"].mean().rename("put_iv"),
        g[sel_c].groupby("t")["gamma"].mean().rename("call_g"),
        g[sel_p].groupby("t")["gamma"].mean().rename("put_g"),
    ], axis=1).sort_index()
    grid = grid.dropna(subset=["spot"])
    if not len(grid) or grid.index[0] > "09:17:59" or len(grid) < 60:
        return None
    grid = grid.ffill().dropna(subset=["call", "put"])
    if not len(grid):
        return None
    grid["prem"] = grid["call"] + grid["put"]
    grid["iv"] = (grid["call_iv"] + grid["put_iv"]) / 2
    grid["gamma"] = grid["call_g"] + grid["put_g"]
    e = grid.iloc[0]
    if e["prem"] <= 0 or not np.isfinite(e["gamma"]) or e["gamma"] <= 0:
        return None
    out = {"entry": e["prem"], "gamma0": e["gamma"], "iv0": e["iv"],
           "exit15": grid["prem"].iloc[-1]}
    # ordered per-minute evaluation: TP50% first, then gamma/vega triggers
    tp_prem = np.nan
    exits = {}
    for t, r in grid.iterrows():
        if not np.isfinite(tp_prem) and r["prem"] <= e["prem"] * 0.5:
            tp_prem = r["prem"]
            continue
        if np.isfinite(tp_prem):
            continue  # already booked TP; stop scanning
        for gm, vs in GRID:
            if (gm, vs) not in exits:
                if r["gamma"] >= e["gamma"] * gm or r["iv"] >= e["iv"] + vs:
                    exits[(gm, vs)] = (t, "SL_GV" if (r["gamma"] >= e["gamma"] * gm and r["iv"] >= e["iv"] + vs) else
                                       "SL_G" if r["gamma"] >= e["gamma"] * gm else "SL_V",
                                       r["prem"])
    out["tp_prem"] = tp_prem
    for gm, vs in GRID:
        if (gm, vs) in exits:
            out[f"exit_{gm}_{vs}"] = exits[(gm, vs)][2]
            out[f"reason_{gm}_{vs}"] = exits[(gm, vs)][1]
        else:
            out[f"exit_{gm}_{vs}"] = tp_prem if np.isfinite(tp_prem) else grid["prem"].iloc[-1]
            out[f"reason_{gm}_{vs}"] = "TP" if np.isfinite(tp_prem) else "NONE"
    return out


def main():
    results = []
    for year in YEARS:
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        snap = load_year(year, con)
        strikes = build_strikes(snap)
        strikes = strikes[strikes["tgt"] == TGT]
        intra = load_intraday(con, strikes)
        con.close()
        for (day, _), g in intra.groupby(["date", "tgt"]):
            s = strikes[strikes["date"] == day]
            if not len(s):
                continue
            r = run_day(g, s.iloc[0])
            if r:
                r["date"] = day
                r["pnl_tp"] = (r["entry"] - (r["tp_prem"] if np.isfinite(r["tp_prem"]) else r["exit15"])) * LOT_QTY
                for gm, vs in GRID:
                    r[f"pnl_{gm}_{vs}"] = (r["entry"] - r[f"exit_{gm}_{vs}"]) * LOT_QTY
                results.append(r)
        log.info("%d done -> %d", year, len(results))
    m = pd.DataFrame(results)
    m.to_csv(OUT / "exit_rule_gamma_vega.csv", index=False)

    old = pd.read_csv(OUT / "combo_backtest.csv", parse_dates=["date"])
    old = old[old["tgt"] == TGT]

    def stats(col, reason_col, label):
        pnl = m[col]
        cum = pnl.cumsum()
        dd = (cum - cum.cummax()).min()
        if reason_col is None:
            tp = m["tp_prem"].notna().mean() * 100
            slg = slv = slgv = 0.0
            none = 100 - tp
        else:
            r = m[reason_col]
            tp = float("nan")
            slg = (r == "SL_G").mean() * 100
            slv = (r == "SL_V").mean() * 100
            slgv = (r == "SL_GV").mean() * 100
            none = (r == "NONE").mean() * 100
        print(f"\n### {label} (N={len(m)}) ###")
        print(f"  win: {(pnl>0).mean()*100:5.1f}% | avg Rs{pnl.mean():7.0f} | total Rs{pnl.sum():10.0f} | "
              f"DD Rs{dd:9.0f} | worst Rs{pnl.min():8.0f} | p5 Rs{pnl.quantile(.05):7.0f}")
        print(f"  exits: TP50% {tp:4.1f}% | G-trigger {slg+slgv:4.1f}% | V-trigger {slv+slgv:4.1f}% | no trigger {none:4.1f}%")

    print("=" * 92)
    print("RULE: TP 50% decay, plus exit if gamma doubles or IV spikes (0.15d wings, 195 qty)")
    print("=" * 92)
    stats("pnl_tp", None, "BASELINE: TP 50% only, no greek exits (exit 15:00 otherwise)")
    for gm, vs in GRID:
        stats(f"pnl_{gm}_{vs}", f"reason_{gm}_{vs}", f"SL if gamma >= {gm}x entry  OR  IV >= entry+{vs} pts")
    cum = old.sort_values(["date", "exit_t"])["pnl_rs"].cumsum()
    dd = (cum - cum.cummax()).min()
    print(f"\n### OLD (wing-touch SL, TP50%) reference: avg Rs{old['pnl_rs'].mean():.0f} | "
          f"total Rs{old['pnl_rs'].sum():.0f} | DD Rs{dd:.0f} | worst Rs{old['pnl_rs'].min():.0f}")


if __name__ == "__main__":
    main()
