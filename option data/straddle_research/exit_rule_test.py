"""Exit-rule test on 0.15-delta strangle:
  TP: premium decay >= Rs600 (3.08 pts x 195)
  SL: either wing |delta| >= 0.23  (delta-based stop)
  TIME: 15:00
Compares with previous system (SL=spot touches wing, TP=50% decay).
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("exit2")

from combo_backtest import DB_DIR, OUT, YEARS, LOT_QTY, load_year, build_strikes

TGT = 0.15
TP_RS = 600.0
TP_PTS = TP_RS / LOT_QTY
SL_DELTA = 0.23


def load_intraday_d(con0, strikes):
    con0.register("strikes_df", strikes[["date", "tgt", "expiry", "call_strike", "put_strike"]])
    df = con0.execute("""
        SELECT CAST(o.timestamp AS DATE) AS date, CAST(o.timestamp AS TIME) AS t,
               s.tgt, o.strike, o.option_type, o.close, o.spot, o.delta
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


def run_day2(g, s):
    g = g.copy()
    g["t"] = g["t"].astype(str)
    grid = pd.concat([
        g.groupby("t")["spot"].median().rename("spot"),
        g[(g["option_type"] == "CE") & (g["strike"] == s["call_strike"])].groupby("t")["close"].last().rename("call"),
        g[(g["option_type"] == "PE") & (g["strike"] == s["put_strike"])].groupby("t")["close"].last().rename("put"),
        g[(g["option_type"] == "CE") & (g["strike"] == s["call_strike"])].groupby("t")["delta"].last().rename("call_d"),
        g[(g["option_type"] == "PE") & (g["strike"] == s["put_strike"])].groupby("t")["delta"].last().rename("put_d"),
    ], axis=1).sort_index()
    grid = grid.dropna(subset=["spot"])
    if not len(grid) or grid.index[0] > "09:17:59" or len(grid) < 60:
        return None
    grid[["call", "put", "call_d", "put_d"]] = grid[["call", "put", "call_d", "put_d"]].ffill()
    grid["prem"] = grid["call"] + grid["put"]
    grid = grid.dropna(subset=["prem", "call_d"])
    if not len(grid):
        return None
    entry = grid["prem"].iloc[0]
    if entry <= 0:
        return None
    exit_prem, reason, exit_t = None, "TIME", grid.index[-1]
    wing_touch = None
    for t, r in grid.iterrows():
        if wing_touch is None and (r["spot"] >= s["call_strike"] or r["spot"] <= s["put_strike"]):
            wing_touch = t
        if abs(r["call_d"]) >= SL_DELTA or abs(r["put_d"]) >= SL_DELTA:
            exit_prem, reason, exit_t = r["prem"], "SL_DELTA", t
            break
        if entry - r["prem"] >= TP_PTS:
            exit_prem, reason, exit_t = r["prem"], "TP600", t
            break
    if exit_prem is None:
        exit_prem = grid["prem"].iloc[-1]
    return {"pnl_pts": entry - exit_prem, "reason": reason, "exit_t": exit_t,
            "wing_touch_t": wing_touch, "minutes_held": len(grid),
            "entry": entry, "exit": exit_prem}


def main():
    results = []
    for year in YEARS:
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        snap = load_year(year, con)
        strikes = build_strikes(snap)
        strikes = strikes[strikes["tgt"] == TGT]
        intra = load_intraday_d(con, strikes)
        con.close()
        for (day, tgt), g in intra.groupby(["date", "tgt"]):
            s = strikes[(strikes["date"] == day)]
            if not len(s):
                continue
            r = run_day2(g, s.iloc[0])
            if r:
                row = dict(s.iloc[0])
                row.update(r)
                row["pnl_rs"] = row["pnl_pts"] * LOT_QTY
                results.append(row)
        log.info("%d done -> %d", year, len(results))
    m = pd.DataFrame(results)
    m.to_csv(OUT / "exit_rule_theta600_delta023.csv", index=False)

    old = pd.read_csv(OUT / "combo_backtest.csv", parse_dates=["date"])
    old = old[old["tgt"] == TGT]

    def stats(x, label):
        cum = x.sort_values(["date", "exit_t"])["pnl_rs"].cumsum()
        dd = (cum - cum.cummax()).min()
        tp = (x["reason"] == "TP600").mean() * 100 if "TP600" in x["reason"].values else (x["reason"] == "TP").mean() * 100
        sl = (x["reason"].astype(str).str.startswith("SL")).mean() * 100
        print(f"\n### {label} (N={len(x)}) ###")
        print(f"  win rate: {(x['pnl_rs']>0).mean()*100:5.1f}% | avg: Rs{x['pnl_rs'].mean():7.0f} | median: Rs{x['pnl_rs'].median():7.0f}")
        print(f"  total: Rs{x['pnl_rs'].sum():10.0f} | max DD: Rs{dd:9.0f} | p5: Rs{x['pnl_rs'].quantile(.05):7.0f} | worst: Rs{x['pnl_rs'].min():8.0f}")
        print(f"  exits: TP {tp:4.1f}% | SL {sl:4.1f}% | TIME {100-tp-sl:4.1f}% | avg hold {x['minutes_held'].mean():.0f} min")
    print("=" * 90)
    stats(m, "NEW RULE: TP Rs600 decay | SL when wing delta >= 0.23 | 15:00")
    stats(old, "OLD RULE: TP 50% decay | SL when spot touches wing | 15:00")
    # overlap analysis
    wt = m.dropna(subset=["wing_touch_t"])
    print(f"\nDays where spot touched the wing under NEW rule: {len(wt)} "
          f"({len(wt)/len(m)*100:.1f}%) - of those, SL_DELTA caught first on "
          f"{(wt['reason']=='SL_DELTA').mean()*100:.0f}%")
    slnew = m[m["reason"] == "SL_DELTA"]
    if len(slnew):
        print(f"NEW-rule SL exits: N={len(slnew)}, avg Rs{slnew['pnl_rs'].mean():.0f}, "
              f"median Rs{slnew['pnl_rs'].median():.0f}, worst Rs{slnew['pnl_rs'].min():.0f}")


if __name__ == "__main__":
    main()
