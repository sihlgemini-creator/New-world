"""
ORB naked futures optimizer (buy/sell).

Long futures when a 1-min candle CLOSES above ORB High; short when it CLOSES
below ORB Low. Entry at the NEXT candle's OPEN (no look-ahead). SL/TP in
futures points (grid 10-100 step 10, all pairs, both orientations), exit when
the bar's Low/High touches the level (SL taken if both touched in one bar).
EOD square-off 15:25. Daily rules: max 3 trades/day, 3rd blocked after W,W /
L,L, allowed if mixed. Charges Rs80 RT per lot (lot 65). PnL in points.

NOTE: NIFTY spot 1-min is used as the futures proxy (no futures feed in the
workspace). Levels/points are spot points; real futures differ by basis.
"""

import itertools
import json
import os
import time

import numpy as np
import pandas as pd

CFG = {
    "signals_csv": "orb_signals_2024_2026.csv",
    "spot_1m_csv": "NIFTY_SPOT_RESAMPLED_2024_2026_1_TO_15M/NIFTY_SPOT_1M_2024_2026.csv",
    "entry_cutoff": "15:00",
    "eod_time": "15:25",
    "max_trades_per_day": 3,
    "brokerage_per_order": 40.0,
    "lot_size": 65,
    "grid_start": 10, "grid_stop": 100, "grid_step": 10,
    "out_dir": "orb_futures_output",
}
CHARGE_PTS = 2 * CFG["brokerage_per_order"] / CFG["lot_size"]


def load_days():
    spot = pd.read_csv(CFG["spot_1m_csv"], parse_dates=["Datetime"])
    spot = spot.sort_values("Datetime").drop_duplicates("Datetime")
    spot["date"] = spot.Datetime.dt.date
    spot["time"] = spot.Datetime.dt.strftime("%H:%M")
    sig = pd.read_csv(CFG["signals_csv"])
    sig["date"] = pd.to_datetime(sig["date"]).dt.date
    orb = sig.groupby("date")[["orb_high", "orb_low"]].first()
    days = {}
    for date, day in spot.groupby("date"):
        if date in orb.index:
            days[date] = {"o": day.Open.to_numpy(), "h": day.High.to_numpy(),
                          "l": day.Low.to_numpy(), "c": day.Close.to_numpy(),
                          "time": day.time.to_numpy(),
                          "orb_high": float(orb.loc[date, "orb_high"]),
                          "orb_low": float(orb.loc[date, "orb_low"])}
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
            if hit_sl and hit_tp:
                exit_p, why = sl_p, "SL"
            elif hit_sl:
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
            sl_p, tp_p = entry + sl, entry - tp   # short: SL above, TP below
        pos = (direction, entry, sl_p, tp_p)
        i += 1
        continue
    return trades


def max_dd(eq):
    if not len(eq):
        return 0.0
    peak = np.maximum.accumulate(eq)
    return float((peak - eq).max())


def main():
    os.makedirs(CFG["out_dir"], exist_ok=True)
    t0 = time.time()
    days = load_days()
    print(f"days: {len(days)}  ({time.time()-t0:.0f}s)")

    vals = [round(x * 0.2, 1) for x in range(1, 16)]   # 0.2% .. 3.0%
    rows = []
    best_net, best_led, best_combo = -np.inf, None, None
    for sl, tp in itertools.product(vals, vals):
        all_tr, daily = [], []
        for date, day in days.items():
            tr = sim_day(day, sl, tp, pct=True)
            all_tr.extend([(date,) + x for x in tr])
            daily.append(sum(x[0] for x in tr) - len(tr) * CHARGE_PTS)
        gross = sum(x[1] for x in all_tr)
        net = gross - len(all_tr) * CHARGE_PTS
        eq = np.cumsum(daily)
        w = sum(x[1] for x in all_tr if x[2])
        lo = -sum(x[1] for x in all_tr if not x[2])
        rows.append({"sl_pct": sl, "tp_pct": tp, "trades": len(all_tr),
                     "win_rate": round(sum(1 for x in all_tr if x[2]) / len(all_tr), 4) if all_tr else 0,
                     "gross_pnl_pts": round(gross, 1), "net_pnl_pts": round(net, 1),
                     "max_dd_pts": round(max_dd(eq), 1),
                     "profit_factor": round(w / lo, 2) if lo > 0 else np.inf})
        if net > best_net:
            best_net, best_led, best_combo = net, all_tr, (sl, tp)

    res = pd.DataFrame(rows).sort_values("net_pnl_pts", ascending=False)
    res.to_csv(os.path.join(CFG["out_dir"], "ORB_futures_PCT_all_results.csv"), index=False)
    with pd.ExcelWriter(os.path.join(CFG["out_dir"], "ORB_futures_PCT_rankings.xlsx")) as xw:
        res.to_excel(xw, sheet_name="all", index=False)

    led = pd.DataFrame(best_led, columns=["date", "pnl_pts", "win", "exit_reason"])
    led["pnl_pts_net"] = (led.pnl_pts - CHARGE_PTS).round(2)
    led.to_csv(os.path.join(CFG["out_dir"], "ORB_futures_PCT_ledger_best.csv"), index=False)
    json.dump({"sl_pct": best_combo[0], "tp_pct": best_combo[1], "net_pnl_pts": float(best_net),
               "trades": int(len(led))},
              open(os.path.join(CFG["out_dir"], "ORB_futures_PCT_best.json"), "w"), indent=2)

    print("\n=== TOP 10 ===")
    print(res.head(10).to_string(index=False))
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
