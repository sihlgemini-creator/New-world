"""Greeks-based strangle entry research.
For each trading day (2021-2026): 09:16 ATM straddle IV/premium + computed BS
theta & vega -> bucket by Greek regimes -> measure day's real outcome
(decay, wing touch, close-beyond) -> derive entry rules.
Output: output/greeks_strangle_research.csv + printed rule tables.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("gr")

DB_DIR = Path(r"E:\strategy testing\20 min st optimization\duckdb_greeks")
OUT = Path(r"E:\option data\straddle_research\output")
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
R = 0.065
LOT_QTY = 195  # 3 lots x 65


def bs_theta_vega(S, K, T, sigma, typ):
    sigma = np.maximum(sigma, 1e-6)
    T = np.maximum(T, 1e-6)
    d1 = (np.log(S / K) + (R + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    nd1 = norm.pdf(d1)
    common = -(S * sigma * nd1) / (2 * np.sqrt(T))
    if typ == "CE":
        theta = common - R * K * np.exp(-R * T) * norm.cdf(d2)
    else:
        theta = common + R * K * np.exp(-R * T) * norm.cdf(-d2)
    vega = S * nd1 * np.sqrt(T) / 100.0  # per 1% IV move
    return theta / 365.0, vega  # theta per calendar day


def load_year(year):
    con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
    df = con.execute("""
        SELECT expiry, strike, option_type, timestamp, close, spot, iv, delta
        FROM nifty_options
        WHERE CAST(timestamp AS TIME) BETWEEN TIME '09:16:00' AND TIME '09:17:59'
          AND iv > 0 AND iv < 150 AND close > 0
    """).df()
    con.close()
    df["date"] = df["timestamp"].dt.normalize()
    df["dte"] = (df["expiry"] - df["date"]).dt.days
    df = df[df["dte"] >= 0]
    return df


def day_features(g):
    """g: all 09:16 rows for one day -> straddle greek features."""
    day = g["date"].iloc[0]
    exp = g.loc[g["dte"] == g["dte"].min()]          # nearest expiry
    spot = exp["spot"].median()
    if not np.isfinite(spot) or spot <= 0:
        return None
    atm = int(np.floor(spot / 50 + 0.5)) * 50
    near = exp[(exp["strike"] >= atm - 100) & (exp["strike"] <= atm + 100)]
    ce = near[(near["option_type"] == "CE") & (near["strike"] == atm)]
    pe = near[(near["option_type"] == "PE") & (near["strike"] == atm)]
    if len(ce) == 0 or len(pe) == 0:
        return None
    ce, pe = ce.iloc[0], pe.iloc[0]
    prem = ce["close"] + pe["close"]
    iv = np.nanmean([ce["iv"], pe["iv"]]) / 100.0
    dte = int(exp["dte"].iloc[0])
    T = max(dte, 0.1) / 365.0
    th_c, vg_c = bs_theta_vega(spot, atm, T, iv, "CE")
    th_p, vg_p = bs_theta_vega(spot, atm, T, iv, "PE")
    theta = th_c + th_p
    vega = vg_c + vg_p
    # 0.15-delta wing strikes: search the FULL chain of nearest expiry
    calls = exp[exp["option_type"] == "CE"].sort_values("strike")
    puts = exp[exp["option_type"] == "PE"].sort_values("strike", ascending=False)
    cd = calls.iloc[(calls["delta"].abs() - 0.15).abs().argmin()]
    pd_ = puts.iloc[(puts["delta"].abs() - 0.15).abs().argmin()]
    call_wing = (cd["strike"] - spot) / spot * 100
    put_wing = (spot - pd_["strike"]) / spot * 100
    return {"Date": day, "spot": spot, "atm": atm, "straddle": prem,
            "iv": iv * 100, "theta": theta, "vega": vega, "dte": dte,
            "theta_pct": theta / prem * 100, "vega_theta": abs(vega) / abs(theta),
            "put_wing_pct": put_wing, "call_wing_pct": call_wing,
            "put_wing_delta": abs(pd_["delta"]), "call_wing_delta": abs(cd["delta"])}


def main():
    feats = []
    for y in YEARS:
        g = load_year(y)
        for day, grp in g.groupby("date"):
            try:
                f = day_features(grp)
                if f:
                    feats.append(f)
            except Exception:
                pass
        log.info("%d done, features so far %d", y, len(feats))
    f = pd.DataFrame(feats)
    log.info("features: %d days", len(f))

    # join outcomes from straddle research
    d = pd.read_csv(OUT / "daily_summary.csv", parse_dates=["Date"])
    d["prev_rv"] = d["Realized Vol % (1m returns)"].shift(1)   # known at entry
    m = f.merge(d[["Date", "Max Decay %", "Closing Decay %", "Max Expansion %",
                   "Realized Vol % (1m returns)", "prev_rv",
                   "NIFTY Open", "NIFTY High", "NIFTY Low",
                   "NIFTY Open-Close Change %", "Is Expiry Day", "Expiry Regime",
                   "Weekday", "Year"]],
                on="Date", how="inner")
    # wing outcomes using that day's ACTUAL 0.15-delta wings
    dn = (m["NIFTY Open"] - m["NIFTY Low"]) / m["NIFTY Open"] * 100
    up = (m["NIFTY High"] - m["NIFTY Open"]) / m["NIFTY Open"] * 100
    m["touch_put"] = dn >= m["put_wing_pct"]
    m["touch_call"] = up >= m["call_wing_pct"]
    m["touch_either"] = m["touch_put"] | m["touch_call"]
    m["close_put"] = m["NIFTY Open-Close Change %"] <= -m["put_wing_pct"]
    m["close_call"] = m["NIFTY Open-Close Change %"] >= m["call_wing_pct"]
    m["close_beyond"] = m["close_put"] | m["close_call"]
    m["iv_rv_gap"] = m["iv"] - m["Realized Vol % (1m returns)"] * np.sqrt(252)
    atomic = None
    m.to_csv(OUT / "greeks_strangle_research.csv", index=False)
    log.info("saved %s rows=%d", OUT / "greeks_strangle_research.csv", len(m))

    def report(label, mask):
        g = m[mask]
        if len(g) < 20:
            return
        print(f"\n--- {label} (N={len(g)}, {len(g)/len(m)*100:.0f}% of days) ---")
        print(f"  avg close decay: {g['Closing Decay %'].mean():5.1f}% | avg max decay: {g['Max Decay %'].mean():5.1f}%")
        print(f"  wing touched: {g['touch_either'].mean()*100:5.1f}% | close beyond wings: {g['close_beyond'].mean()*100:5.1f}%")
        print(f"  short earns theta/day: Rs{-g['theta'].mean()*LOT_QTY:6.0f} | vega/1% IV: Rs{-g['vega'].mean()*LOT_QTY:6.0f} (short loses if IV up)")
        print(f"  avg wings: put -{g['put_wing_pct'].mean():.2f}% (d {g['put_wing_delta'].mean():.2f}) | call +{g['call_wing_pct'].mean():.2f}% (d {g['call_wing_delta'].mean():.2f})")

    print("=" * 70)
    print("GREEK REGIME RESEARCH — what happens AFTER each Greek signature at 09:16")
    print("=" * 70)
    for lo, hi in [(0, 12), (12, 15), (15, 18), (18, 22), (22, 100)]:
        report(f"IV {lo}-{hi}%", (m["iv"] >= lo) & (m["iv"] < hi))
    for lo, hi in [(0, 3), (3, 5), (5, 8), (8, 100)]:
        report(f"theta/premium {lo}-{hi}%/day", (m["theta_pct"] >= lo) & (m["theta_pct"] < hi))
    for lo, hi in [(-100, -5), (-5, 0), (0, 5), (5, 10), (10, 100)]:
        report(f"IV minus annualized-RV {lo}-{hi} pts", (m["iv_rv_gap"] >= lo) & (m["iv_rv_gap"] < hi))
    for lo, hi in [(0, 100), (100, 130), (130, 160), (160, 1000)]:
        report(f"straddle premium Rs{lo}-{hi}", (m["straddle"] >= lo / 100 * 100) & (m["straddle"] < hi))
    report("DTE 0 (expiry)", m["dte"] == 0)
    report("DTE 1", m["dte"] == 1)
    report("DTE 2", m["dte"] == 2)
    report("DTE 3-5", (m["dte"] >= 3) & (m["dte"] <= 5))
    report("DTE 6+", m["dte"] >= 6)
    report("EXPIRY DAY", m["Is Expiry Day"] == True)
    report("NON-EXPIRY", m["Is Expiry Day"] == False)


if __name__ == "__main__":
    main()
