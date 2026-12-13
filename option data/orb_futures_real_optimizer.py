"""
ORB futures optimizer on REAL NIFTY continuous futures 1-min data.

File: nifty continuos future data (2).csv  (date,time,open,high,low,close,...)
ORB levels: High/Low of the 09:15-09:20 futures candle (09:15,09:16,09:17,
09:18,09:19 1-min bars). Signal: 1-min candle CLOSES beyond the level. Entry:
NEXT candle's OPEN. Exits: SL/TP touch (SL first if both in one bar), EOD
square-off at the 15:25 candle close. Daily rules: max 3 trades/day, 3rd trade
blocked after W,W / L,L, allowed if mixed. Charges Rs80 RT per lot (lot 65).

Runs BOTH grids: points 10-100 step 10 and percent 0.2-3.0 step 0.2.
Outputs -> orb_futures_output_REAL/
"""

import itertools
import json
import os
import time

import numpy as np
import pandas as pd

CFG = {
    "fut_csv": "nifty continuos future data (2).csv",
    "start": "2024-01-01", "end": "2026-10-21",
    "entry_cutoff": "15:00", "eod_time": "15:25",
    "max_trades_per_day": 3,
    "lot_size": 65, "brokerage_per_order": 40.0,
    "out_dir": "orb_futures_output_REAL",
}
CHARGE = 2 * CFG["brokerage_per_order"] / CFG["lot_size"]


def load_days():
    df = pd.read_csv(CFG["fut_csv"], skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df["dt"] = pd.to_datetime(df["date"].str.strip() + " " + df["time"].str.strip(),
                              format="%d-%m-%Y %H:%M", errors="coerce")
    df = df.dropna(subset=["dt"]).sort_values("dt").drop_duplicates("dt")
    df = df[(df.dt >= CFG["start"]) & (df.dt <= CFG["end"] + " 23:59")]
    df["time"] = df.dt.dt.strftime("%H:%M")
    df = df[(df.time >= "09:15") & (df.time <= "15:29")]
    df["date"] = df.dt.dt.date
    days = {}
    for date, day in df.groupby("date"):
        # ORB candle = 09:15-09:20 (bars 09:15..09:19)
        ref = day[day.time < "09:20"]
        if len(ref) < 5:
            continue
        days[date] = {"o": day.open.to_numpy(), "h": day.high.to_numpy(),
                      "l": day.low.to_numpy(), "c": day.close.to_numpy(),
                      "time": day.time.to_numpy(),
                      "orb_high": float(ref.high.max()), "orb_low": float(ref.low.min())}
    return days


def sim_day(day, sl, tp, pct):
    o, h, l, c, times = day["o"], day["h"], day["l"], day["c"], day["time"]
    o_h, o_l = day["orb_high"], day["orb_low"]
    n = len(c)
    trades = []
    pos = None
    i = 0
    while i < n:
        t = times[i]
        if pos is not None:
            direction, entry, sl_p, tp_p = pos
            if direction == 1:
                hit_sl = l[i] <= sl_p
                hit_tp = h[i] >= tp_p
            else:
                hit_sl = h[i] >= sl_p
                hit_tp = l[i] <= tp_p
            if hit_sl:
                exit_p, why = sl_p, "SL"
            elif hit_tp:
                exit_p, why = tp_p, "TP"
            elif t >= CFG["eod_time"]:
                exit_p, why = c[i], "EOD"
            else:
                i += 1
                continue
            pnl = direction * (exit_p - entry)
            trades.append((pnl, pnl > 0, why))
            pos = None
            i += 1
            continue
        if len(trades) >= CFG["max_trades_per_day"]:
            i += 1
            continue
        if len(trades) == 2 and (trades[0][1] == trades[1][1]):
            i += 1
            continue
        if t >= CFG["entry_cutoff"] or t < "09:20":
            i += 1
            continue
        cc = c[i]
        direction = 1 if cc > o_h else (-1 if cc < o_l else 0)
        if direction == 0:
            i += 1
            continue
        if i + 1 >= n:
            break
        entry = o[i + 1]
        if pct:
            if direction == 1:
                sl_p = entry * (1 - sl / 100.0)
                tp_p = entry * (1 + tp / 100.0)
            else:
                sl_p = entry * (1 + sl / 100.0)
                tp_p = entry * (1 - tp / 100.0)
        elif direction == 1:
            sl_p, tp_p = entry - sl, entry + tp
        else:
            sl_p, tp_p = entry + sl, entry - tp
        pos = (direction, entry, sl_p, tp_p)
        i += 1
        continue
    return trades


def max_dd(eq):
    if not len(eq):
        return 0.0
    peak = np.maximum.accumulate(eq)
    return float((peak - eq).max())


def run_grid(days, pct, vals, tag):
    rows = []
    best_net, best_led, best_combo = -np.inf, None, None
    for sl, tp in itertools.product(vals, vals):
        all_tr, daily = [], []
        for date, day in days.items():
            tr = sim_day(day, sl, tp, pct)
            all_tr.extend([(date,) + x for x in tr])
            daily.append(sum(x[0] for x in tr) - len(tr) * CHARGE)
        gross = sum(x[1] for x in all_tr)
        net = gross - len(all_tr) * CHARGE
        eq = np.cumsum(daily)
        w = sum(x[1] for x in all_tr if x[2])
        lo = -sum(x[1] for x in all_tr if not x[2])
        key = ("sl_pct", "tp_pct") if pct else ("sl", "tp")
        rows.append({key[0]: sl, key[1]: tp, "trades": len(all_tr),
                     "win_rate": round(sum(1 for x in all_tr if x[2]) / len(all_tr), 4) if all_tr else 0,
                     "gross_pnl_pts": round(gross, 1), "net_pnl_pts": round(net, 1),
                     "max_dd_pts": round(max_dd(eq), 1),
                     "profit_factor": round(w / lo, 2) if lo > 0 else np.inf})
        if net > best_net:
            best_net, best_led, best_combo = net, all_tr, (sl, tp)
    res = pd.DataFrame(rows).sort_values("net_pnl_pts", ascending=False)
    res.to_csv(os.path.join(CFG["out_dir"], f"ORB_futures_REAL_{tag}_all_results.csv"), index=False)
    with pd.ExcelWriter(os.path.join(CFG["out_dir"], f"ORB_futures_REAL_{tag}_rankings.xlsx")) as xw:
        res.to_excel(xw, sheet_name="all", index=False)
    led = pd.DataFrame(best_led, columns=["date", "pnl_pts", "win", "exit_reason"])
    led["pnl_pts_net"] = (led.pnl_pts - CHARGE).round(2)
    led.to_csv(os.path.join(CFG["out_dir"], f"ORB_futures_REAL_{tag}_ledger_best.csv"), index=False)
    json.dump({key[0]: best_combo[0], key[1]: best_combo[1], "net_pnl_pts": float(best_net),
               "trades": int(len(led))},
              open(os.path.join(CFG["out_dir"], f"ORB_futures_REAL_{tag}_best.json"), "w"), indent=2)
    print(f"\n=== TOP 10 {tag} (real futures) ===")
    print(res.head(10).to_string(index=False))
    return best_combo


def main():
    os.makedirs(CFG["out_dir"], exist_ok=True)
    t0 = time.time()
    days = load_days()
    print(f"days: {len(days)}  ({time.time()-t0:.0f}s)")
    print("sample:", list(days)[0], "orb_high", round(list(days.values())[0]["orb_high"], 2))

    run_grid(days, pct=True, vals=[round(x * 0.2, 1) for x in range(1, 16)], tag="PCT")
    print(f"\npct grid done ({time.time()-t0:.0f}s)")
    run_grid(days, pct=False, vals=range(10, 101, 10), tag="PTS")
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
