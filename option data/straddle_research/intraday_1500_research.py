"""Intraday 15:00-sqoff strangle research.
Sell 0.15-delta wings at 09:16, exit at 15:00. Uses duckdb greeks data.
Outputs: output/intraday_1500_research.csv + regime tables.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("i1500")

DB_DIR = Path(r"E:\strategy testing\20 min st optimization\duckdb_greeks")
OUT = Path(r"E:\option data\straddle_research\output")
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
LOT_QTY = 195


def load_year(year):
    con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
    snaps = con.execute("""
        SELECT expiry, strike, option_type, timestamp, close, spot, iv, delta,
               CAST(timestamp AS DATE) AS d, CAST(timestamp AS TIME) AS t
        FROM nifty_options
        WHERE (CAST(timestamp AS TIME) BETWEEN TIME '09:16:00' AND TIME '09:17:59'
            OR CAST(timestamp AS TIME) BETWEEN TIME '14:59:00' AND TIME '15:00:59')
          AND iv > 0 AND iv < 150 AND close > 0
    """).df()
    path = con.execute("""
        SELECT CAST(timestamp AS DATE) AS d,
               MIN(spot) AS spot_min, MAX(spot) AS spot_max
        FROM nifty_options
        WHERE CAST(timestamp AS TIME) BETWEEN TIME '09:16:00' AND TIME '15:00:59'
        GROUP BY 1
    """).df()
    con.close()
    snaps["dte"] = (snaps["expiry"] - snaps["d"]).dt.days
    return snaps, path


def one_day(g):
    """g: snapshot rows for one day (both windows). Returns entry/exit features."""
    e = g[g["dte"] == g["dte"].min()]
    open_rows = e[e["t"].astype(str) < "09:18:00"]
    exit_rows = e[e["t"].astype(str) >= "14:59:00"]
    if not len(open_rows) or not len(exit_rows):
        return None
    spot0 = open_rows["spot"].median()
    if not np.isfinite(spot0) or spot0 <= 0:
        return None
    calls = open_rows[open_rows["option_type"] == "CE"]
    puts = open_rows[open_rows["option_type"] == "PE"]
    if not len(calls) or not len(puts):
        return None
    cw = calls.iloc[(calls["delta"].abs() - 0.15).abs().argmin()]
    pw = puts.iloc[(puts["delta"].abs() - 0.15).abs().argmin()]
    # entry/exit premium for those strikes
    ce_e = exit_rows[(exit_rows["option_type"] == "CE") & (exit_rows["strike"] == cw["strike"])]
    pe_e = exit_rows[(exit_rows["option_type"] == "PE") & (exit_rows["strike"] == pw["strike"])]
    if not len(ce_e) or not len(pe_e):
        return None
    prem0 = cw["close"] + pw["close"]
    prem1 = ce_e["close"].mean() + pe_e["close"].mean()
    iv0 = np.nanmean([cw["iv"], pw["iv"]])
    iv1 = np.nanmean([ce_e["iv"].mean(), pe_e["iv"].mean()])
    return {"Date": g["d"].iloc[0], "spot0": spot0,
            "spot1500": exit_rows["spot"].median(),
            "prem0": prem0, "prem1": prem1,
            "pnl_pts": prem0 - prem1,
            "iv0": iv0, "iv1": iv1, "iv_chg": iv1 - iv0,
            "call_wing": cw["strike"], "put_wing": pw["strike"],
            "call_d": abs(cw["delta"]), "put_d": abs(pw["delta"])}


def main():
    days, paths = [], []
    for y in YEARS:
        snaps, path = load_year(y)
        for d, g in snaps.groupby("d"):
            try:
                r = one_day(g)
                if r:
                    days.append(r)
            except Exception:
                pass
        paths.append(path.rename(columns={"d": "Date"}))
        log.info("%d done -> %d days", y, len(days))
    m = pd.DataFrame(days).merge(pd.concat(paths), on="Date", how="left")

    # join 09:16 straddle greeks + regime labels
    g = pd.read_csv(OUT / "greeks_strangle_research.csv", parse_dates=["Date"])
    m = m.merge(g[["Date", "atm", "straddle", "iv", "theta", "vega", "dte",
                   "iv_rv_gap", "Is Expiry Day", "Closing Decay %", "Max Decay %",
                   "Realized Vol % (1m returns)"]], on="Date", how="inner",
                suffixes=("", "_strad"))
    m["pnl_rs"] = m["pnl_pts"] * LOT_QTY
    m["win"] = m["pnl_rs"] > 0
    m["theta_strangle"] = -m["theta"] * 0.75          # wings carry ~75% of ATM theta
    m["stop2x_hit"] = m["pnl_rs"] < -2 * m["theta_strangle"] * LOT_QTY
    m["touch_intraday"] = (m["spot_min"] <= m["put_wing"]) | (m["spot_max"] >= m["call_wing"])
    m.to_csv(OUT / "intraday_1500_research.csv", index=False)
    log.info("saved %d days", len(m))

    def rep(label, mask):
        x = m[mask]
        if len(x) < 20:
            return
        print(f"\n--- {label} (N={len(x)}, {len(x)/len(m)*100:.0f}%) ---")
        print(f"  win rate: {x['win'].mean()*100:5.1f}% | avg PnL: Rs{x['pnl_rs'].mean():7.0f} | "
              f"median: Rs{x['pnl_rs'].median():6.0f} | p5: Rs{x['pnl_rs'].quantile(.05):7.0f}")
        print(f"  touch intraday: {x['touch_intraday'].mean()*100:5.1f}% | "
              f"stop(-2x theta) hit: {x['stop2x_hit'].mean()*100:5.1f}% | "
              f"avg IV chg 9:16->15:00: {x['iv_chg'].mean():+.2f} pts (vega PnL Rs{-x['iv_chg'].mean()*x['vega'].mean()*LOT_QTY:6.0f})")

    print("=" * 74)
    print("INTRADAY 15:00 SQ-OFF RESEARCH - sell 0.15d wings 09:16, exit 15:00 (195 qty)")
    print("=" * 74)
    rep("ALL DAYS", m.index == m.index)
    for lo, hi in [(0, 12), (12, 15), (15, 18), (18, 22), (22, 100)]:
        rep(f"straddle IV {lo}-{hi}%", (m["iv"] >= lo) & (m["iv"] < hi))
    for lo, hi in [(-100, 0), (0, 5), (5, 10), (10, 100)]:
        rep(f"IV-RV gap {lo}-{hi}", (m["iv_rv_gap"] >= lo) & (m["iv_rv_gap"] < hi))
    rep("DTE 0 (expiry)", m["dte"] == 0)
    rep("DTE 1", m["dte"] == 1)
    rep("DTE 2", m["dte"] == 2)
    rep("DTE 3-5", (m["dte"] >= 3) & (m["dte"] <= 5))
    rep("DTE 6+", m["dte"] >= 6)
    rep("straddle > Rs160", m["straddle"] > 160)
    rep("straddle 130-160", (m["straddle"] >= 130) & (m["straddle"] <= 160))
    rep("straddle < Rs130", m["straddle"] < 130)


if __name__ == "__main__":
    main()
