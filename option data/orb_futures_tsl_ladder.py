"""Two-step TSL ladder on real-futures combo SL 1.2% / TP 0.6%.

Ladder (for longs; mirrored for shorts):
  profit touches +0.3% -> SL moves from 1.2% to 0.7% below entry
  profit touches +0.5% -> SL moves from 0.7% to 0.2% below entry
  profit touches +0.6% -> TP exit (full book out)
Stops ratchet only downward (never relax), each level set on the trigger bar's
actual extreme so no stop is ever marketable at set time. Everything else
identical: next-open entry, touch exits, EOD 15:25, daily 3-trade WW/LL rules.
"""
import numpy as np
import pandas as pd
import orb_futures_real_optimizer as R

SL0, TP = 1.2, 0.6
LADDER = [(0.3, 0.7), (0.5, 0.2)]   # (profit trigger %, new SL distance %)
OUT = "orb_futures_output_REAL/ORB_futures_REAL_TSL_LADDER_sl1.2_tp0.6.csv"
CHARGE = R.CHARGE


def sim_day(date, day):
    o, h, l, c, times = day["o"], day["h"], day["l"], day["c"], day["time"]
    o_h, o_l = day["orb_high"], day["orb_low"]
    n = len(c)
    trades = []
    pos = None
    i = 0
    while i < n:
        t = times[i]
        if pos is not None:
            direction, entry, sl_dist, tp_p, step, entry_i = pos
            # walk the ladder: apply every trigger the bar's extreme passes
            while step < len(LADDER):
                trig, new_dist = LADDER[step]
                hit = (h[i] >= entry * (1 + trig / 100.0)) if direction == 1 \
                      else (l[i] <= entry * (1 - trig / 100.0))
                if not hit:
                    break
                sl_dist = new_dist
                step += 1
            sl_p = entry * (1 - sl_dist / 100.0) if direction == 1 else entry * (1 + sl_dist / 100.0)
            if direction == 1:
                hit_sl = l[i] <= sl_p
                hit_tp = h[i] >= tp_p
            else:
                hit_sl = h[i] >= sl_p
                hit_tp = l[i] <= tp_p
            if hit_sl:
                exit_p, why = sl_p, f"SL{sl_dist:g}"
            elif hit_tp:
                exit_p, why = tp_p, "TP"
            elif t >= R.CFG["eod_time"]:
                exit_p, why = c[i], "EOD"
            else:
                pos = (direction, entry, sl_dist, tp_p, step, entry_i)
                i += 1
                continue
            pnl = direction * (exit_p - entry)
            mae = float(min((l[entry_i:i + 1] - entry) * direction))
            mfe = float(max((h[entry_i:i + 1] - entry) * direction))
            trades.append({"date": date, "side": "LONG" if direction == 1 else "SHORT",
                           "orb_high": o_h, "orb_low": o_l,
                           "signal_time": times[entry_i - 1], "entry_time": times[entry_i],
                           "entry_price": round(entry, 2),
                           "final_sl_dist_pct": sl_dist,
                           "exit_time": t, "exit_price": round(exit_p, 2),
                           "exit_reason": why, "mins_held": i - entry_i,
                           "mae_pts": round(mae, 2), "mfe_pts": round(mfe, 2),
                           "pnl_pts": round(pnl, 2), "win": pnl > 0})
            pos = None
            i += 1
            continue
        if len(trades) >= R.CFG["max_trades_per_day"]:
            i += 1
            continue
        if len(trades) == 2 and (trades[0]["win"] == trades[1]["win"]):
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
            tp_p = entry * (1 + TP / 100.0)
        else:
            tp_p = entry * (1 - TP / 100.0)
        pos = (direction, entry, SL0, tp_p, 0, i + 1)
        i += 1
        continue
    return trades


def main():
    days = R.load_days()
    rows, daily = [], []
    for date, day in days.items():
        tr = sim_day(date, day)
        rows.extend(tr)
        daily.append(sum(x["pnl_pts"] for x in tr) - len(tr) * CHARGE)
    led = pd.DataFrame(rows)
    led.insert(0, "trade_id", range(1, len(led) + 1))
    led["pnl_pts_net"] = (led.pnl_pts - CHARGE).round(2)
    led.to_csv(OUT, index=False)

    eq = np.cumsum(daily)
    dd = float((np.maximum.accumulate(eq) - eq).max())
    per = led.groupby(led.date).size()
    bad = sum(1 for _, g in led.groupby(led.date)
              if len(g) == 3 and g.win.iloc[0] == g.win.iloc[1])
    w = led.loc[led.win, "pnl_pts"].sum()
    lo = -led.loc[~led.win, "pnl_pts"].sum()
    print("combo: SL 1.2% / TP 0.6% with ladder TSL (+0.3->0.7, +0.5->0.2)")
    print("trades:", len(led), "| win rate:", round(led.win.mean(), 4),
          "| gross:", round(led.pnl_pts.sum(), 1), "| net:", round(led.pnl_pts_net.sum(), 1))
    print("max DD:", round(dd, 1), "| PF:", round(w / lo, 2) if lo > 0 else None)
    print("exit reasons:", led.exit_reason.value_counts().to_dict())
    print("final SL step used:", led.final_sl_dist_pct.value_counts().to_dict())
    print("max/day:", per.max(), "| >3:", int((per > 3).sum()), "| 3rd after WW/LL:", bad)
    print("baseline (no TSL): 897 trades, net +5170.1, DD 1788.3")
    print(led.head(8).to_string(index=False))
    print("saved:", OUT)


if __name__ == "__main__":
    main()
