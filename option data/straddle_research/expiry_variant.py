"""Expiry-variant test on V4 rules: weekly (baseline) vs biweekly vs monthly.
V4 rules: 09:20 | 0.15d wings | straddle>=130 | 10<=IV<=40 | IV>=yest RV | TP60 | SL IV+3 | 15:00.
Expiry policy per day:
  weekly   = nearest expiry
  biweekly = 2nd nearest expiry
  monthly  = farthest expiry available that day (the monthly contract)
"""
import logging
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("exp")

import strangle_system as ss
from strangle_system import DB_DIR, OUT, YEARS, LOT_QTY, DAILY_SUMMARY
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

ENTRY = "09:20"
TP = 0.60
IV_SP = 3.0

d = pd.read_csv(DAILY_SUMMARY, parse_dates=["Date"]).sort_values("Date")
d["prev_rv_ann"] = d["Realized Vol % (1m returns)"] * np.sqrt(252)
RV = d.set_index("Date")["prev_rv_ann"]


def pick_expiry(g, mode):
    exps = sorted(g[g["dte"] >= 0]["expiry"].unique())
    if not len(exps):
        return None
    if mode == "weekly":
        return exps[0]
    if mode == "biweekly":
        return exps[1] if len(exps) > 1 else None
    return exps[-1]


def build_for_expiry(snap, mode):
    rows = []
    for day, g in snap.groupby("date"):
        exp = pick_expiry(g, mode)
        if exp is None:
            continue
        e = g[g["expiry"] == exp]
        spot = e["spot"].median()
        if not np.isfinite(spot) or spot <= 0:
            continue
        dte = int((exp - day).days)
        T = max(dte, 0.1) / 365.0
        atm = int(np.floor(spot / 50 + 0.5)) * 50
        ce = e[(e["option_type"] == "CE") & (e["strike"] == atm)]
        pe = e[(e["option_type"] == "PE") & (e["strike"] == atm)]
        if not len(ce) or not len(pe):
            continue
        straddle = ce["close"].iloc[0] + pe["close"].iloc[0]
        calls = e[e["option_type"] == "CE"].dropna(subset=["delta", "close"])
        puts = e[e["option_type"] == "PE"].dropna(subset=["delta", "close"])
        if not len(calls) or not len(puts):
            continue
        cw = calls.iloc[(calls["delta"].abs() - 0.15).abs().argmin()]
        pw = puts.iloc[(puts["delta"].abs() - 0.15).abs().argmin()]
        iv = np.nanmean([cw["iv"], pw["iv"]])
        if not np.isfinite(iv) or iv <= 0 or iv >= 150:
            continue
        th_c, vg_c = ss.bs_theta_vega(spot, cw["strike"], T, iv / 100)
        th_p, vg_p = ss.bs_theta_vega(spot, pw["strike"], T, iv / 100)
        prv = RV.get(day, np.nan)
        rows.append({"date": day, "tgt": 0.15, "expiry": exp, "dte": dte, "spot": spot,
                     "straddle": straddle, "call_strike": int(cw["strike"]),
                     "put_strike": int(pw["strike"]), "entry_prem": cw["close"] + pw["close"],
                     "iv0": iv, "theta": th_c + th_p, "vega": vg_c + vg_p, "prev_rv": prv})
    return pd.DataFrame(rows)


def run(mode):
    trades = []
    for year in YEARS:
        con = duckdb.connect(str(DB_DIR / f"nifty_options_greeks_{year}.duckdb"), read_only=True)
        snap = ss.load_snap(con, ENTRY)
        strikes = build_for_expiry(snap, mode)
        if not len(strikes):
            con.close()
            continue
        strikes = strikes[(strikes["straddle"] >= 130) & (strikes["iv0"] >= 10) & (strikes["iv0"] <= 40)
                          & (strikes["prev_rv"].notna()) & (strikes["iv0"] >= strikes["prev_rv"])]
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
            exit_prem, reason = grid["prem"].iloc[-1], "TIME"
            for t, r in grid.iterrows():
                if r["prem"] <= e["prem"] * (1 - TP):
                    exit_prem, reason = r["prem"], "TP"
                    break
                if r["iv"] >= e["iv"] + IV_SP:
                    exit_prem, reason = r["prem"], "SL_IV"
                    break
            row = dict(s.iloc[0])
            row.update({"entry": e["prem"], "exit": exit_prem, "reason": reason})
            row["pnl_rs"] = (row["entry"] - row["exit"]) * LOT_QTY
            trades.append(row)
        log.info("%s %d -> %d", mode, year, len(trades))
    return pd.DataFrame(trades)


def stats(x, label):
    cum = x["pnl_rs"].cumsum()
    dd = (cum - cum.cummax()).min()
    tp = (x["reason"] == "TP").mean() * 100
    sl = (x["reason"].astype(str).str.startswith("SL")).mean() * 100
    print(f"\n### {label} (N={len(x)}) ###")
    print(f"  win: {(x['pnl_rs']>0).mean()*100:5.1f}% | avg Rs{x['pnl_rs'].mean():7.0f} | total Rs{x['pnl_rs'].sum():10.0f} | "
          f"DD Rs{dd:9.0f} | worst Rs{x['pnl_rs'].min():8.0f} | ret/DD {x['pnl_rs'].sum()/abs(dd):.2f}")
    print(f"  exits: TP {tp:.1f}% | SL {sl:.1f}% | TIME {100-tp-sl:.1f}%")
    print(f"  avg DTE {x['dte'].mean():.1f} | avg theta +Rs{-x['theta'].mean()*LOT_QTY:6.0f}/day | "
          f"avg prem Rs{x['entry'].mean():.0f}")
    return x


print("=" * 100)
print("EXPIRY VARIANT TEST on V4 rules (09:20 | 0.15d | >=130 | IV 10-40 | gap>=0 | TP60 | IV+3 | 15:00)")
print("=" * 100)
for mode in ["weekly", "biweekly", "monthly"]:
    x = run(mode)
    x.to_csv(OUT / f"expiry_variant_{mode}.csv", index=False)
    stats(x, mode.upper())
