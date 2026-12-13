"""Detailed trade file for the best REAL-futures combo (default SL 1.2% / TP 3.0%)."""
import sys
import numpy as np
import pandas as pd
import orb_futures_real_optimizer as R

SL_PCT = float(sys.argv[1]) if len(sys.argv) > 1 else 1.2
TP_PCT = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
OUT = f"orb_futures_output_REAL/ORB_futures_REAL_trades_sl{SL_PCT}_tp{TP_PCT}.csv"

days = R.load_days()
rows, daily = [], []
for date, day in days.items():
    o, h, l, c, times = day["o"], day["h"], day["l"], day["c"], day["time"]
    o_h, o_l = day["orb_high"], day["orb_low"]
    n = len(c)
    trades = []
    pos = None
    i = 0
    while i < n:
        t = times[i]
        if pos is not None:
            direction, entry, sl_p, tp_p, entry_i = pos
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
                i += 1
                continue
            pnl = direction * (exit_p - entry)
            mae = float(min((l[entry_i:i + 1] - entry) * direction))
            mfe = float(max((h[entry_i:i + 1] - entry) * direction))
            trades.append({"date": date, "side": "LONG" if direction == 1 else "SHORT",
                           "orb_high": o_h, "orb_low": o_l,
                           "signal_time": times[entry_i - 1], "entry_time": times[entry_i],
                           "entry_price": round(entry, 2),
                           "sl_price": round(sl_p, 2), "tp_price": round(tp_p, 2),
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
            sl_p = entry * (1 - SL_PCT / 100.0)
            tp_p = entry * (1 + TP_PCT / 100.0)
        else:
            sl_p = entry * (1 + SL_PCT / 100.0)
            tp_p = entry * (1 - TP_PCT / 100.0)
        pos = (direction, entry, sl_p, tp_p, i + 1)
        i += 1
        continue
    rows.extend(trades)
    daily.append({"date": date, "trades": len(trades), "wins": sum(1 for x in trades if x["win"]),
                  "day_pnl_pts": round(sum(x["pnl_pts"] for x in trades), 2),
                  "blocked_3rd": bool(len(trades) == 2 and trades[0]["win"] == trades[1]["win"])})

led = pd.DataFrame(rows)
led.insert(0, "trade_id", range(1, len(led) + 1))
led["pnl_pts_net"] = (led.pnl_pts - R.CHARGE).round(2)
led.to_csv(OUT, index=False)
dly = pd.DataFrame(daily)
dly["day_net_pts"] = (dly.day_pnl_pts - dly.trades * R.CHARGE).round(2)
dly.to_csv(OUT.replace("trades", "daily"), index=False)

per = led.groupby(led.date).size()
bad = sum(1 for _, g in led.groupby(led.date)
          if len(g) == 3 and g.win.iloc[0] == g.win.iloc[1])
print("combo SL", SL_PCT, "% TP", TP_PCT, "% | trades:", len(led),
      "| win:", round(led.win.mean(), 4), "| gross:", round(led.pnl_pts.sum(), 1),
      "| net:", round(led.pnl_pts_net.sum(), 1))
print("exits:", led.exit_reason.value_counts().to_dict(),
      "| max/day:", per.max(), "| >3:", int((per > 3).sum()), "| 3rd after WW/LL:", bad)
print("saved:", OUT)
