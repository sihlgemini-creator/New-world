"""Delta-combo strangle backtest with 1-minute exits.
Combos: put delta x call delta in {0.10, 0.15, 0.20, 0.25}.
Entry: 09:16, nearest expiry, wings picked by delta from live chain.
Exits (1-min candles, exit at triggering candle close):
  SL: spot >= short call strike OR spot <= short put strike
  TP: strangle premium <= TP_PCT of entry (default 50%)
  TIME: 15:00
Outputs per combo: win%, avg/median PnL, SL/TP/TIME split, expectancy, greeks at entry.
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("combo")

DB_DIR = Path(r"E:\strategy testing\20 min st optimization\duckdb_greeks")
OUT = Path(r"E:\option data\straddle_research\output")
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
LOT_QTY = 195
TARGETS = [0.10, 0.15, 0.20, 0.25]
TP_PCT = 0.50
SL_ENABLED = True
R = 0.065


def bs(S, K, T, sigma, typ):
    sigma = max(sigma, 1e-6); T = max(T, 1e-6)
    d1 = (np.log(S / K) + (R + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    nd1 = norm.pdf(d1)
    theta = -(S * sigma * nd1) / (2 * np.sqrt(T))
    theta += -R * K * np.exp(-R * T) * norm.cdf(d2) if typ == "CE" else R * K * np.exp(-R * T) * norm.cdf(-d2)
    gamma = nd1 / (S * sigma * np.sqrt(T))
    vega = S * nd1 * np.sqrt(T) / 100.0
    return theta / 365.0, vega, gamma


def load_year(year, con0):
    snap = con0.execute("""
        SELECT CAST(timestamp AS DATE) AS date, expiry, strike, option_type,
               close, spot, iv, delta,
               (expiry - CAST(timestamp AS DATE)) AS dte
        FROM nifty_options
        WHERE CAST(timestamp AS TIME) BETWEEN TIME '09:16:00' AND TIME '09:17:59'
          AND iv > 0 AND iv < 150 AND close > 0
    """).df()
    snap = snap[snap["dte"] >= 0]
    return snap


def build_strikes(snap):
    """per day x target: wing strikes + entry premium/greeks."""
    rows = []
    for day, g in snap.groupby("date"):
        e = g[g["dte"] == g["dte"].min()]
        if not len(e):
            continue
        spot = e["spot"].median()
        if not np.isfinite(spot) or spot <= 0:
            continue
        dte = int(e["dte"].iloc[0])
        for tgt in TARGETS:
            calls = e[e["option_type"] == "CE"]
            puts = e[e["option_type"] == "PE"]
            if not len(calls) or not len(puts):
                continue
            cw = calls.iloc[(calls["delta"].abs() - tgt).abs().argmin()]
            pw = puts.iloc[(puts["delta"].abs() - tgt).abs().argmin()]
            prem = cw["close"] + pw["close"]
            iv = np.nanmean([cw["iv"], pw["iv"]]) / 100.0
            T = max(dte, 0.1) / 365.0
            th_c, vg_c, gm_c = bs(spot, cw["strike"], T, iv, "CE")
            th_p, vg_p, gm_p = bs(spot, pw["strike"], T, iv, "PE")
            net_d = -abs(cw["delta"]) + abs(pw["delta"])
            rows.append({"date": day, "tgt": tgt, "spot": spot, "dte": dte, "expiry": e["expiry"].iloc[0],
                         "call_strike": int(cw["strike"]), "put_strike": int(pw["strike"]),
                         "entry_prem": prem,
                         "theta": th_c + th_p, "vega": vg_c + vg_p, "gamma": gm_c + gm_p,
                         "net_delta": net_d,
                         "call_d": abs(cw["delta"]), "put_d": abs(pw["delta"])})
    return pd.DataFrame(rows)


def load_intraday(con0, strikes):
    con0.register("strikes_df", strikes[["date", "tgt", "expiry", "call_strike", "put_strike"]])
    df = con0.execute("""
        SELECT CAST(o.timestamp AS DATE) AS date, CAST(o.timestamp AS TIME) AS t,
               s.tgt, o.strike, o.option_type, o.close, o.spot
        FROM nifty_options o
        JOIN strikes_df s
          ON CAST(o.timestamp AS DATE) = s.date
         AND o.expiry = s.expiry
         AND (o.strike = s.call_strike OR o.strike = s.put_strike)
        WHERE CAST(o.timestamp AS TIME) BETWEEN TIME '09:16:00' AND TIME '15:00:59'
          AND o.close > 0
    """).df()
    con0.unregister("strikes_df")
    return df


def run_day(day_rows, s):
    """day_rows: intraday rows for one day+combo. s: strike info row."""
    if not len(day_rows):
        return None
    g = day_rows.copy()
    g["t"] = g["t"].astype(str)
    spot = g.groupby("t")["spot"].median()
    call = g[(g["option_type"] == "CE") & (g["strike"] == s["call_strike"])].groupby("t")["close"].last()
    put = g[(g["option_type"] == "PE") & (g["strike"] == s["put_strike"])].groupby("t")["close"].last()
    grid = pd.concat([spot.rename("spot"), call.rename("call"), put.rename("put")], axis=1).sort_index()
    grid = grid.dropna(subset=["spot"])
    if grid.index[0] > "09:17:59" or len(grid) < 60:
        return None
    grid["prem"] = grid["call"].ffill() + grid["put"].ffill()
    grid = grid.dropna(subset=["prem"])
    if not len(grid):
        return None
    entry = grid["prem"].iloc[0]
    if entry <= 0:
        return None
    exit_prem, reason, exit_t = None, "TIME", grid.index[-1]
    tp_level = entry * TP_PCT
    for t, r in grid.iterrows():
        if SL_ENABLED and (r["spot"] >= s["call_strike"] or r["spot"] <= s["put_strike"]):
            exit_prem, reason, exit_t = r["prem"], "SL", t
            break
        if r["prem"] <= tp_level:
            exit_prem, reason, exit_t = r["prem"], "TP", t
            break
    if exit_prem is None:
        exit_prem = grid["prem"].iloc[-1]
    return {"pnl_pts": entry - exit_prem, "reason": reason, "exit_t": exit_t,
            "entry": entry, "exit": exit_prem, "minutes_held": len(grid)}


def main():
    results = []
    for year in YEARS:
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        snap = load_year(year, con)
        strikes = build_strikes(snap)
        intra = load_intraday(con, strikes)
        con.close()
        n = 0
        for (day, tgt), g in intra.groupby(["date", "tgt"]):
            s = strikes[(strikes["date"] == day) & (strikes["tgt"] == tgt)]
            if not len(s):
                continue
            r = run_day(g, s.iloc[0])
            if r:
                row = dict(s.iloc[0])
                row.update(r)
                row["pnl_rs"] = row["pnl_pts"] * LOT_QTY
                results.append(row)
                n += 1
        log.info("%d done: %d trades", year, n)
    m = pd.DataFrame(results)
    m.to_csv(OUT / "combo_backtest.csv", index=False)
    log.info("saved %d trades", len(m))

    print("=" * 96)
    print(f"DELTA-COMBO BACKTEST | entry 09:16 | SL=spot touches wing | TP={int(TP_PCT*100)}% decay | exit 15:00 | qty {LOT_QTY}")
    print("=" * 96)
    for tgt in TARGETS:
        x = m[m["tgt"] == tgt]
        if not len(x):
            continue
        wins = x[x["pnl_rs"] > 0]
        sl = x[x["reason"] == "SL"]; tp = x[x["reason"] == "TP"]
        eq = x["pnl_rs"].cumsum() if False else None
        # max drawdown on daily-sequential pnl
        cum = x.sort_values(["date", "exit_t"])["pnl_rs"].cumsum()
        dd = (cum - cum.cummax()).min()
        print(f"\n### BOTH WINGS 0.{int(tgt*100):02d} DELTA (N={len(x)}) ###")
        print(f"  win rate: {len(wins)/len(x)*100:5.1f}% | avg PnL: Rs{x['pnl_rs'].mean():7.0f} | median: Rs{x['pnl_rs'].median():6.0f}")
        print(f"  total PnL: Rs{x['pnl_rs'].sum():9.0f} | max drawdown: Rs{dd:8.0f} | p5: Rs{x['pnl_rs'].quantile(.05):7.0f}")
        print(f"  exits: TP {len(tp)/len(x)*100:4.1f}% | SL {len(sl)/len(x)*100:4.1f}% | TIME {(1-len(tp)/len(x)-len(sl)/len(x))*100:4.1f}%")
        print(f"  entry greeks/strangle: theta Rs{x['theta'].mean()*LOT_QTY:6.0f}/day | vega Rs{x['vega'].mean()*LOT_QTY:5.0f}/1% | "
              f"gamma {x['gamma'].mean():.5f} | net delta {x['net_delta'].mean():+.3f}")
        print(f"  avg wings distance: put -{(x['spot']-x['put_strike'])/x['spot']*100:.2f}% | call +{(x['call_strike']-x['spot'])/x['spot']*100:.2f}% | avg prem Rs{x['entry'].mean():.0f}")


if __name__ == "__main__":
    main()
