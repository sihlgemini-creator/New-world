"""Emit the per-trade ledger for a specific ORB combo from the grid."""
import sys
import pandas as pd
import orb_strike_tpsl_optimizer as m

OFF, PCT, SL, TP = -2, False, 50, 40
OUT = f"orb_strike_tpsl_output/orb_ledger_off{OFF}_({'pct' if PCT else 'pts'})_sl{SL}_tp{TP}.csv"

days = m.load_day_data()
charge_pts = m.BROKERAGE_RT / m.CFG["lot_size"]
rows = []
daily = []
for date, day in days.items():
    tr = m.sim_day(day, OFF, SL, TP, PCT, None, None)
    daily.append((date, len(tr), sum(1 for x in tr if x[1]), sum(x[0] for x in tr)))
    for i, (pnl, win) in enumerate(tr, 1):
        rows.append({"date": date, "trade_no": i, "pnl_pts": pnl, "win": win,
                     "pnl_pts_net": pnl - charge_pts})

led = pd.DataFrame(rows)
led.to_csv(OUT, index=False)
d = pd.DataFrame(daily, columns=["date", "trades", "wins", "day_pnl_pts"])
d["day_net_pts"] = d.day_pnl_pts - d.trades * charge_pts
d.to_csv(OUT.replace("orb_ledger", "orb_daily"), index=False)

print("combo: offset", OFF, "PCT" if PCT else "PTS", "SL", SL, "TP", TP)
print("trades:", len(led), "| win rate:", round(led.win.mean(), 4),
      "| gross pts:", round(led.pnl_pts.sum(), 1),
      "| net pts:", round(led.pnl_pts_net.sum(), 1))
per = led.groupby(pd.to_datetime(led.date).dt.date).size()
print("max trades/day:", per.max(), "| days>3:", int((per > 3).sum()))
print("saved:", OUT)
