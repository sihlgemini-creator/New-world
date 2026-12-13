"""TSL variant on real-futures ORB, big-SL/small-TP combos.

Base: SL/TP in % (0.2-3.0 grid, sl > tp only), next-open entry, touch exits.
TSL (single jump, ratchet never relaxes): once the trade's unrealized profit
TOUCHES entry + trig_pct (of entry price), the stop jumps from entry-sl to
entry + lock, where lock is either 0 (breakeven) or tp/2 (lock half target).
Then normal SL/TP touch exits continue with the new stop. EOD 15:25.
Daily rules unchanged. Charges Rs80 RT / lot 65. PnL in points.
"""
import itertools
import os
import time

import numpy as np
import pandas as pd
import orb_futures_real_optimizer as R

OUT = "orb_futures_output_REAL/ORB_futures_REAL_TSL_all_results.csv"
CHARGE = R.CHARGE


def sim_day(day, sl, tp, trig, lock_mode):
    o, h, l, c, times = day["o"], day["h"], day["l"], day["c"], day["time"]
    o_h, o_l = day["orb_high"], day["orb_low"]
    n = len(c)
    trades = []
    pos = None
    i = 0
    while i < n:
        t = times[i]
        if pos is not None:
            direction, entry, sl_p, tp_p, tsl_armed = pos
            # TSL trigger on touch; new stop locks half of ACHIEVED profit
            # (never beyond current price -> no instant-fill artifact)
            if not tsl_armed:
                if direction == 1 and h[i] >= entry * (1 + trig / 100.0):
                    sl_p = entry if lock_mode == "BE" else entry + (h[i] - entry) * 0.5
                    tsl_armed = True
                elif direction == -1 and l[i] <= entry * (1 - trig / 100.0):
                    sl_p = entry if lock_mode == "BE" else entry - (entry - l[i]) * 0.5
                    tsl_armed = True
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
            elif t >= R.CFG["eod_time"]:
                exit_p, why = c[i], "EOD"
            else:
                pos = (direction, entry, sl_p, tp_p, tsl_armed)
                i += 1
                continue
            pnl = direction * (exit_p - entry)
            trades.append((pnl, pnl > 0, why))
            pos = None
            i += 1
            continue
        if len(trades) >= R.CFG["max_trades_per_day"]:
            i += 1
            continue
        if len(trades) == 2 and (trades[0][1] == trades[1][1]):
            i += 1
            continue
        if t >= R.CFG["entry_cutoff"] or t < "09:20":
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
        if direction == 1:
            sl_p = entry * (1 - sl / 100.0)
            tp_p = entry * (1 + tp / 100.0)
        else:
            sl_p = entry * (1 + sl / 100.0)
            tp_p = entry * (1 - tp / 100.0)
        pos = (direction, entry, sl_p, tp_p, False)
        i += 1
        continue
    return trades


def max_dd(eq):
    if not len(eq):
        return 0.0
    peak = np.maximum.accumulate(eq)
    return float((peak - eq).max())


def main():
    t0 = time.time()
    days = R.load_days()
    print(f"days: {len(days)}  ({time.time()-t0:.0f}s)")
    vals = [round(x * 0.2, 1) for x in range(1, 16)]
    rows = []
    for sl, tp in itertools.product(vals, vals):
        if sl <= tp:
            continue  # big SL / small TP only
        for trig in (0.2, 0.4, 0.6):
            for lock_mode in ("BE", "HALF"):
                all_tr, daily = [], []
                for date, day in days.items():
                    tr = sim_day(day, sl, tp, trig, lock_mode)
                    all_tr.extend([(date,) + x for x in tr])
                    daily.append(sum(x[0] for x in tr) - len(tr) * CHARGE)
                gross = sum(x[1] for x in all_tr)
                net = gross - len(all_tr) * CHARGE
                w = sum(x[1] for x in all_tr if x[2])
                lo = -sum(x[1] for x in all_tr if not x[2])
                rows.append({"sl_pct": sl, "tp_pct": tp, "tsl_trig_pct": trig,
                             "tsl_lock": lock_mode, "trades": len(all_tr),
                             "win_rate": round(sum(1 for x in all_tr if x[2]) / len(all_tr), 4) if all_tr else 0,
                             "gross_pnl_pts": round(gross, 1), "net_pnl_pts": round(net, 1),
                             "max_dd_pts": round(max_dd(np.cumsum(daily)), 1),
                             "profit_factor": round(w / lo, 2) if lo > 0 else np.inf})
    res = pd.DataFrame(rows).sort_values("net_pnl_pts", ascending=False)
    res.to_csv(OUT, index=False)
    print(f"\n=== TOP 12 by net P&L ===")
    print(res.head(12).to_string(index=False))
    print("\n=== TOP 8 by lowest drawdown (net>3000) ===")
    print(res[res.net_pnl_pts > 3000].sort_values("max_dd_pts").head(8).to_string(index=False))
    print(f"\ntotal {time.time()-t0:.0f}s  rows {len(res)}")


if __name__ == "__main__":
    main()
