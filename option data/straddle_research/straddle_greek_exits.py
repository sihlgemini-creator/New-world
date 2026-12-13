"""Straddle Greek-exit study (cheap days, straddle<130, sell ATM straddle, 195 qty):
Baseline: TP60% decay, 15:00.
Exits tested (each fires -> close at that 1-min candle close):
  GAMMA15 : position gamma >= 1.5 x entry gamma
  GAMMA20 : position gamma >= 2.0 x entry gamma
  DELTA15 : |net delta per share| >= 0.15
  DELTA20 : |net delta per share| >= 0.20
  VEGA15  : position vega >= 1.5 x entry vega
  THETA50 : |theta| <= 0.5 x |entry theta|  (decay engine weakened)
  ALL     : any of the above
Position greeks = CE + PE per-share values x 195 for Rs where relevant.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("sg")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY

ENTRY = "09:20"
TP = 0.60

CONFIGS = {
    "TP-only (no greek exit)": {},
    "GAMMA >= 1.5x entry": dict(gmult=1.5),
    "GAMMA >= 2.0x entry": dict(gmult=2.0),
    "|DELTA| >= 0.15": dict(dabs=0.15),
    "|DELTA| >= 0.20": dict(dabs=0.20),
    "VEGA >= 1.5x entry": dict(vmult=1.5),
    "Theta halves": dict(tfrac=0.50),
    "ALL combined": dict(gmult=1.5, dabs=0.15, vmult=1.5, tfrac=0.50),
}


def load_straddle_days(year):
    con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
    snap = ss.load_snap(con, ENTRY)
    strikes = []
    for day, g in snap.groupby("date"):
        e = g[(g["dte"] >= 0)]
        if not len(e):
            continue
        e = e[e["dte"] == e["dte"].min()]
        spot = e["spot"].median()
        if not np.isfinite(spot) or spot <= 0:
            continue
        atm = int(np.floor(spot / 50 + 0.5)) * 50
        ce = e[(e["option_type"] == "CE") & (e["strike"] == atm)].dropna(subset=["close", "iv"])
        pe = e[(e["option_type"] == "PE") & (e["strike"] == atm)].dropna(subset=["close", "iv"])
        if not len(ce) or not len(pe):
            continue
        straddle = ce["close"].iloc[0] + pe["close"].iloc[0]
        if not (straddle < 130):
            continue
        strikes.append({"date": day, "expiry": e["expiry"].iloc[0], "atm": atm,
                        "dte": int(e["dte"].iloc[0]), "straddle": straddle})
    st = pd.DataFrame(strikes)
    if not len(st):
        con.close()
        return []
    con.register("strikes_df", st[["date", "expiry", "atm"]])
    intra = con.execute("""
        SELECT CAST(o.timestamp AS DATE) AS date, CAST(o.timestamp AS TIME) AS t,
               o.strike, o.option_type, o.close, o.spot, o.iv, o.delta, o.gamma
        FROM nifty_options o
        JOIN strikes_df s
          ON CAST(o.timestamp AS DATE) = s.date AND o.expiry = s.expiry AND o.strike = s.atm
        WHERE CAST(o.timestamp AS TIME) BETWEEN TIME '09:20:00' AND TIME '15:00:59'
          AND o.close > 0 AND o.iv > 0
    """).df()
    con.unregister("strikes_df")
    con.close()
    days = []
    for day, g in intra.groupby("date"):
        s = st[st["date"] == day].iloc[0]
        g = g.copy()
        g["t"] = g["t"].astype(str)
        sel_c, sel_p = g["option_type"] == "CE", g["option_type"] == "PE"
        grid = pd.concat([
            g.groupby("t")["spot"].median().rename("spot"),
            g[sel_c].groupby("t")["close"].last().rename("call"),
            g[sel_p].groupby("t")["close"].last().rename("put"),
            g[sel_c].groupby("t")["iv"].mean().rename("civ"),
            g[sel_p].groupby("t")["iv"].mean().rename("piv"),
            g[sel_c].groupby("t")["delta"].last().rename("cd"),
            g[sel_p].groupby("t")["delta"].last().rename("pd"),
            g[sel_c].groupby("t")["gamma"].last().rename("cg"),
            g[sel_p].groupby("t")["gamma"].last().rename("pg"),
        ], axis=1).sort_index().ffill().dropna(subset=["call", "cd"])
        if len(grid) < 30:
            continue
        grid["prem"] = grid["call"] + grid["put"]
        grid["iv"] = (grid["civ"] + grid["piv"]) / 2
        grid["delta"] = grid["cd"] + grid["pd"]
        grid["gamma"] = grid["cg"] + grid["pg"]
        T = max(float(s["dte"]), 0.1) / 365.0
        th_c, vg_c = ss.bs_theta_vega(grid["spot"].values, s["atm"], T, grid["iv"].values / 100)
        th_p, vg_p = ss.bs_theta_vega(grid["spot"].values, s["atm"], T, grid["iv"].values / 100)
        grid["theta"] = th_c + th_p
        grid["vega"] = vg_c + vg_p
        days.append(grid)
    return days


def main():
    days = []
    for year in YEARS:
        d_ = load_straddle_days(year)
        days.extend(d_)
        log.info("%d -> %d days", year, len(days))

    rows = []
    for name, cfg in CONFIGS.items():
        pnls = []
        for grid in days:
            e = grid.iloc[0]
            if e["prem"] <= 0:
                continue
            exit_prem = grid["prem"].iloc[-1]
            for t, r in grid.iterrows():
                if r["prem"] <= e["prem"] * (1 - TP):
                    exit_prem = r["prem"]
                    break
                fired = False
                if cfg.get("gmult") and r["gamma"] >= e["gamma"] * cfg["gmult"]:
                    fired = True
                if cfg.get("dabs") and abs(r["delta"]) >= cfg["dabs"]:
                    fired = True
                if cfg.get("vmult") and r["vega"] >= e["vega"] * cfg["vmult"]:
                    fired = True
                if cfg.get("tfrac") and abs(r["theta"]) <= abs(e["theta"]) * cfg["tfrac"]:
                    fired = True
                if fired:
                    exit_prem = r["prem"]
                    break
            pnls.append((e["prem"] - exit_prem) * LOT_QTY)
        p = pd.Series(pnls)
        cum = p.cumsum()
        dd = (cum - cum.cummax()).min()
        rows.append({"cfg": name, "N": len(p), "win": (p > 0).mean() * 100, "avg": p.mean(),
                     "total": p.sum(), "dd": dd, "worst": p.min(),
                     "ret_dd": p.sum() / abs(dd) if dd else np.nan})
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "straddle_greek_exits.csv", index=False)
    print("=" * 100)
    print(f"STRADDLE GREEK-EXIT STUDY | cheap days (<130) | sell ATM straddle | TP60 | 15:00 | {LOT_QTY} qty")
    print(f"N={len(days)} days")
    print("=" * 100)
    for _, r in m.iterrows():
        print(f"\n{ r['cfg']:<28} win {r['win']:5.1f}% | avg Rs{r['avg']:7.0f} | total Rs{r['total']:9.0f} | "
              f"DD Rs{r['dd']:9.0f} | worst Rs{r['worst']:8.0f} | ret/DD {r['ret_dd']:5.2f}")


if __name__ == "__main__":
    main()
