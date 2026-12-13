"""Detailed per-trade export for one futures combo (SL/TP in %).

Entry: 1-min candle CLOSES beyond ORB High -> LONG at next candle's OPEN;
       closes beyond ORB Low  -> SHORT at next candle's OPEN.
Exits: touch-based on SL/TP (futures tight spreads), SL first if both in one
bar. EOD square-off at 15:25 close. Daily rules: max 3 trades/day, 3rd blocked
after W,W / L,L. Charges Rs80 RT per lot (1.23 pts). PnL in spot points.
"""
import numpy as np
import pandas as pd
import sys

SL_PCT, TP_PCT = (float(x) for x in sys.argv[1:3]) if len(sys.argv) > 2 else (0.8, 0.6)
OUT = f"orb_futures_output/ORB_futures_trades_sl{SL_PCT}_tp{TP_PCT}.csv"

SPOT_CSV = "NIFTY_SPOT_RESAMPLED_2024_2026_1_TO_15M/NIFTY_SPOT_1M_2024_2026.csv"
SIG_CSV = "orb_signals_2024_2026.csv"
ENTRY_CUTOFF, EOD_TIME, MAX_TR = "15:00", "15:25", 3
CHARGE = 80 / 65


def sim_day(day):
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
            elif t >= EOD_TIME:
                exit_p, why = c[i], "EOD"
            else:
                i += 1
                continue
            pnl = direction * (exit_p - entry)
            mae = min((l[entry_i:i + 1] - entry) * direction)
            mfe = max((h[entry_i:i + 1] - entry) * direction)
            trades.append({"date": day["date"], "side": "LONG" if direction == 1 else "SHORT",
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

        if len(trades) >= MAX_TR:
            i += 1
            continue
        if len(trades) == 2 and (trades[0]["win"] == trades[1]["win"]):
            i += 1
            continue
        if t >= ENTRY_CUTOFF or t < "09:20":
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
    return trades


def main():
    spot = pd.read_csv(SPOT_CSV, parse_dates=["Datetime"])
    spot = spot.sort_values("Datetime").drop_duplicates("Datetime")
    spot["date"] = spot.Datetime.dt.date
    spot["time"] = spot.Datetime.dt.strftime("%H:%M")
    sig = pd.read_csv(SIG_CSV)
    sig["date"] = pd.to_datetime(sig["date"]).dt.date
    orb = sig.groupby("date")[["orb_high", "orb_low"]].first()

    rows = []
    daily = []
    for date, day in spot.groupby("date"):
        if date not in orb.index:
            continue
        d = {"date": date, "o": day.Open.to_numpy(), "h": day.High.to_numpy(),
             "l": day.Low.to_numpy(), "c": day.Close.to_numpy(), "time": day.time.to_numpy(),
             "orb_high": float(orb.loc[date, "orb_high"]), "orb_low": float(orb.loc[date, "orb_low"])}
        tr = sim_day(d)
        rows.extend(tr)
        daily.append({"date": date, "trades": len(tr), "wins": sum(1 for x in tr if x["win"]),
                      "day_pnl_pts": round(sum(x["pnl_pts"] for x in tr), 2),
                      "blocked_3rd": bool(len(tr) == 2 and tr[0]["win"] == tr[1]["win"])})

    led = pd.DataFrame(rows)
    led.insert(0, "trade_id", range(1, len(led) + 1))
    led.insert(3, "orb_high", led["date"].map(orb.orb_high))
    led.insert(4, "orb_low", led["date"].map(orb.orb_low))
    led["pnl_pts_net"] = (led.pnl_pts - CHARGE).round(2)
    led.to_csv(OUT, index=False)
    dly = pd.DataFrame(daily)
    dly["day_net_pts"] = (dly.day_pnl_pts - dly.trades * CHARGE).round(2)
    dly.to_csv(OUT.replace("trades", "daily"), index=False)

    per = led.groupby(led.date).size()
    print("combo: SL", SL_PCT, "% TP", TP_PCT, "%")
    print("trades:", len(led), "| win rate:", round(led.win.mean(), 4),
          "| gross:", round(led.pnl_pts.sum(), 1), "| net:", round(led.pnl_pts_net.sum(), 1))
    print("exit reasons:", led.exit_reason.value_counts().to_dict())
    print("max trades/day:", per.max(), "| days>3:", int((per > 3).sum()))
    eq = np.cumsum(dly.day_pnl_pts - dly.trades * CHARGE)
    print("max DD:", round(float((np.maximum.accumulate(eq) - eq).max()), 1))
    print(led.head(6).to_string(index=False))
    print("saved:", OUT)


if __name__ == "__main__":
    main()
