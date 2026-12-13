"""Detailed per-trade export, CLOSE-BASED exits variant.

Same entry logic as the touch-based version (spot 1-min close beyond ORB level,
entry at option Open of the signal bar). Difference:
  - SL/TP are evaluated on each option candle's CLOSE, not High/Low touch.
  - If close <= SL price -> exit at that candle's close (reason SL_CLOSE).
  - elif close >= TP price -> exit at that candle's close (reason TP_CLOSE).
  - EOD square-off at 15:25 close unchanged.
Combo: strike_offset -2, POINTS, SL 50 / TP 40.
"""
import numpy as np
import pandas as pd
import os
import sys
import orb_strike_tpsl_optimizer as m

OFF = int(sys.argv[1]) if len(sys.argv) > 1 else -2
SL = int(sys.argv[2]) if len(sys.argv) > 2 else 50
TP = int(sys.argv[3]) if len(sys.argv) > 3 else 40
PCT = False
CFG = m.CFG
OUT = f"orb_strike_tpsl_output/orb_trades_closeexit_off{OFF}_sl{SL}_tp{TP}.csv"
charge_pts = m.BROKERAGE_RT / CFG["lot_size"]


def sim_day_detail(day):
    close, times = day["close"], day["time"]
    spot_open = day["open"]
    o_h, o_l = day["orb_high"], day["orb_low"]
    n = len(close)
    trades = []
    pos = None
    i = 0
    while i < n:
        t = times[i]
        if pos is not None:
            (side, strike, entry, sl_p, tp_p, entry_i,
             o, h, l, c, sig_time) = pos
            mae = min(mae, l[i] - entry)
            mfe = max(mfe, h[i] - entry)
            cc = c[i]
            if not np.isnan(cc) and cc <= sl_p:
                exit_p, why = cc, "SL_CLOSE"
            elif not np.isnan(cc) and cc >= tp_p:
                exit_p, why = cc, "TP_CLOSE"
            elif t >= CFG["eod_time"]:
                exit_p, why = (cc if not np.isnan(cc) else entry), "EOD"
            else:
                i += 1
                continue
            pnl = exit_p - entry
            trades.append({
                "date": day["date"], "side": side, "strike": strike,
                "signal_time": sig_time, "entry_time": times[entry_i],
                "spot_at_entry": round(spot_open[entry_i], 2),
                "entry_premium": round(entry, 2),
                "sl_price": round(sl_p, 2), "tp_price": round(tp_p, 2),
                "exit_time": t, "exit_premium": round(exit_p, 2),
                "exit_reason": why, "bars_held": i - entry_i,
                "mae_pts": round(mae, 2), "mfe_pts": round(mfe, 2),
                "pnl_pts": round(pnl, 2), "win": pnl > 0,
                "pnl_pts_net": round(pnl - charge_pts, 2),
            })
            pos = None
            i += 1
            continue

        if len(trades) >= CFG["max_trades_per_day"]:
            i += 1
            continue
        if len(trades) == 2 and (trades[0]["win"] == trades[1]["win"]):
            i += 1
            continue
        if t >= CFG["entry_cutoff"] or t < "09:20":
            i += 1
            continue
        c = close[i]
        side = "CE" if c > o_h else ("PE" if c < o_l else None)
        if side is None:
            i += 1
            continue
        # signal bar i just closed beyond the level; enter at the NEXT bar's open
        if i + 1 >= n or t >= CFG["entry_cutoff"]:
            i += 1
            continue
        prem = day["prem"].get((side, OFF))
        if prem is None or np.isnan(prem["o"].iloc[i + 1]):
            i += 1
            continue
        entry = prem["o"].iloc[i + 1]
        if PCT:
            sl_p = entry * (1 - SL / 100.0)
            tp_p = entry * (1 + TP / 100.0)
        else:
            sl_p, tp_p = entry - SL, entry + TP
        strike = day["strikes"][(side, OFF)]
        sig_time = times[i]
        mae = mfe = 0.0
        pos = (side, strike, entry, sl_p, tp_p, i + 1,
               prem["o"].to_numpy(), prem["h"].to_numpy(), prem["l"].to_numpy(), prem["c"].to_numpy(), sig_time)
        i += 1  # entry bar is i+1; start managing it next iteration
        continue
    return trades


def main():
    spot = pd.read_csv(CFG["spot_1m_csv"], parse_dates=["Datetime"])
    spot = spot.sort_values("Datetime").drop_duplicates("Datetime")
    spot["date"] = spot.Datetime.dt.date
    spot["time"] = spot.Datetime.dt.strftime("%H:%M")
    sig = pd.read_csv(CFG["signals_csv"])
    sig["date"] = pd.to_datetime(sig["date"]).dt.date
    orb = sig.groupby("date")[["orb_high", "orb_low"]].first()

    rows = []
    daily_rows = []
    for date, day in spot.groupby("date"):
        if date not in orb.index:
            continue
        key = date.strftime("%Y%m%d")
        f = os.path.join(CFG["strikes_dir"], f"strikes_1m_{key}.parquet")
        if not os.path.exists(f):
            continue
        strikes = pd.read_parquet(f)
        prem, used = {}, {}
        for side in ("CE", "PE"):
            sub = strikes[(strikes.Option_Type == side) & (strikes.Offset == OFF)]
            if sub.empty:
                continue
            sub = sub[sub.Expiry == sub.Expiry.min()]
            s = sub.set_index("min_dt").sort_index()
            al = pd.DataFrame(index=day.Datetime)
            al[["o", "h", "l", "c"]] = s[["Open", "High", "Low", "Close"]]
            prem[(side, OFF)] = al
            used[(side, OFF)] = int(s.Strike.iloc[0])
        d = {"date": date, "close": day.Close.to_numpy(), "open": day.Open.to_numpy(),
             "time": day.time.to_numpy(),
             "orb_high": float(orb.loc[date, "orb_high"]), "orb_low": float(orb.loc[date, "orb_low"]),
             "prem": prem, "strikes": used}
        tr = sim_day_detail(d)
        rows.extend(tr)
        daily_rows.append({"date": date, "trades": len(tr),
                           "wins": sum(1 for x in tr if x["win"]),
                           "day_pnl_pts": round(sum(x["pnl_pts"] for x in tr), 2)})
        daily_rows[-1]["blocked_3rd"] = bool(len(tr) == 2 and tr[0]["win"] == tr[1]["win"])

    led = pd.DataFrame(rows)
    led.insert(0, "trade_id", range(1, len(led) + 1))
    led.to_csv(OUT, index=False)
    dly = pd.DataFrame(daily_rows)
    dly["day_net_pts"] = (dly.day_pnl_pts - dly.trades * charge_pts).round(2)
    dly.to_csv(OUT.replace("trades_closeexit", "daily_closeexit"), index=False)

    print("trades:", len(led), "| win rate:", round(led.win.mean(), 4),
          "| gross:", round(led.pnl_pts.sum(), 1), "| net:", round(led.pnl_pts_net.sum(), 1))
    print("exit reasons:", led.exit_reason.value_counts().to_dict())
    print(led.head(6).to_string(index=False))
    print("saved:", OUT)


if __name__ == "__main__":
    main()
