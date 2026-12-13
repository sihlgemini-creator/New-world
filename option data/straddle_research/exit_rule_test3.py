"""Combo Greek exit test on 0.15-delta strangle.
TP 50% decay first; while open, exit if ANY of:
  IV_TRIG : IV >= iv0 + IV_SP pts                (vega event)
  TH_TRIG : |theta_t| <= TH_FRAC x |theta0|      (decay engine weakened)
  VG_TRIG : vega_t >= VG_MULT x vega0            (position more IV-sensitive)
Else 15:00. Reports single triggers + full combo.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("exit4")

from combo_backtest import DB_DIR, OUT, YEARS, LOT_QTY, load_year, build_strikes

TGT = 0.15
R = 0.065

CONFIGS = {
    "BASE (no greek exit)": dict(iv_sp=None, th_frac=None, vg_mult=None),
    "IV +3 pts":            dict(iv_sp=3.0, th_frac=None, vg_mult=None),
    "Theta to 50%":         dict(iv_sp=None, th_frac=0.50, vg_mult=None),
    "Vega x1.5":            dict(iv_sp=None, th_frac=None, vg_mult=1.5),
    "COMBO: IV+3 | Th50% | VGx1.5": dict(iv_sp=3.0, th_frac=0.50, vg_mult=1.5),
    "COMBO: IV+2 | Th60% | VGx1.3": dict(iv_sp=2.0, th_frac=0.60, vg_mult=1.3),
}


def bs_theta_vega(S, K, T, sigma):
    sigma = np.maximum(sigma, 1e-6); T = np.maximum(T, 1e-6)
    d1 = (np.log(S / K) + (R + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    nd1 = norm.pdf(d1)
    vega = S * nd1 * np.sqrt(T) / 100.0
    theta = -(S * sigma * nd1) / (2 * np.sqrt(T))
    return theta / 365.0, vega


def load_intraday(con0, strikes):
    con0.register("strikes_df", strikes[["date", "tgt", "expiry", "call_strike", "put_strike"]])
    df = con0.execute("""
        SELECT CAST(o.timestamp AS DATE) AS date, CAST(o.timestamp AS TIME) AS t,
               s.tgt, o.strike, o.option_type, o.close, o.spot, o.iv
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
    ], axis=1).sort_index()
    grid = grid.dropna(subset=["spot"]).ffill().dropna(subset=["call", "call_iv"])
    if not len(grid) or grid.index[0] > "09:17:59" or len(grid) < 60:
        return None
    grid["prem"] = grid["call"] + grid["put"]
    grid["iv"] = (grid["call_iv"] + grid["put_iv"]) / 2
    e = grid.iloc[0]
    if e["prem"] <= 0:
        return None
    T = max(float(s["dte"]), 0.1) / 365.0
    th_c0, vg_c0 = bs_theta_vega(e["spot"], s["call_strike"], T, e["iv"] / 100)
    th_p0, vg_p0 = bs_theta_vega(e["spot"], s["put_strike"], T, e["iv"] / 100)
    theta0, vega0 = th_c0 + th_p0, vg_c0 + vg_p0
    th_c, vg_c = bs_theta_vega(grid["spot"].values, s["call_strike"], T, grid["iv"].values / 100)
    th_p, vg_p = bs_theta_vega(grid["spot"].values, s["put_strike"], T, grid["iv"].values / 100)
    grid["theta"] = th_c + th_p
    grid["vega"] = vg_c + vg_p
    out = {"entry": e["prem"], "iv0": e["iv"], "theta0": theta0, "vega0": vega0,
           "exit15": grid["prem"].iloc[-1]}
    for name, cfg in CONFIGS.items():
        exit_prem, reason = None, "TIME"
        for t, r in grid.iterrows():
            if r["prem"] <= e["prem"] * 0.5:
                exit_prem, reason = r["prem"], "TP"
                break
            fired = []
            if cfg["iv_sp"] and r["iv"] >= e["iv"] + cfg["iv_sp"]:
                fired.append("IV")
            if cfg["th_frac"] and abs(r["theta"]) <= abs(theta0) * cfg["th_frac"]:
                fired.append("TH")
            if cfg["vg_mult"] and r["vega"] >= vega0 * cfg["vg_mult"]:
                fired.append("VG")
            if fired:
                exit_prem, reason = r["prem"], "+".join(fired)
                break
        out[f"prem|{name}"] = exit_prem if exit_prem is not None else grid["prem"].iloc[-1]
        out[f"reason|{name}"] = reason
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
                results.append(r)
        log.info("%d done -> %d", year, len(results))
    m = pd.DataFrame(results)
    m.to_csv(OUT / "exit_rule_combo_greeks.csv", index=False)

    print("=" * 100)
    print("COMBO GREEK EXIT TEST | 0.15d wings | TP50% first | IV/Theta/Vega triggers | 15:00 | 195 qty")
    print("=" * 100)
    for name in CONFIGS:
        pnl = (m["entry"] - m[f"prem|{name}"]) * LOT_QTY
        cum = pnl.cumsum(); dd = (cum - cum.cummax()).min()
        rs = m[f"reason|{name}"]
        splits = rs.value_counts(normalize=True).mul(100).round(1).to_dict()
        sp = ", ".join(f"{k} {v}%" for k, v in sorted(splits.items(), key=lambda kv: -kv[1]))
        print(f"\n### {name} ###")
        print(f"  win: {(pnl>0).mean()*100:5.1f}% | avg Rs{pnl.mean():7.0f} | total Rs{pnl.sum():10.0f} | "
              f"DD Rs{dd:9.0f} | worst Rs{pnl.min():8.0f} | p5 Rs{pnl.quantile(.05):7.0f}")
        print(f"  exits: {sp}")


if __name__ == "__main__":
    main()
