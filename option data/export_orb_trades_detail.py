"""Detailed per-trade export for one ORB combo: entry/exit times, strike,
premium prices, SL/TP levels, exit reason, MAE/MFE, bar-by-bar what happened.

Combo: strike_offset -2, POINTS mode, SL 50 / TP 40 (matches the highlighted
row in the user's filtered all_results view).
"""
import numpy as np
import pandas as pd
import orb_strike_tpsl_optimizer as m

OFF, PCT, SL, TP = -2, False, 50, 40
CFG = m.CFG
OUT = f"orb_strike_tpsl_output/orb_trades_detail_off{OFF}_sl{SL}_tp{TP}.csv"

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
            hit_sl = l[i] <= sl_p
            hit_tp = h[i] >= tp_p
            if hit_sl:
                exit_p, why = sl_p, "SL"
            elif hit_tp:
                exit_p, why = tp_p, "TP"
            elif t >= CFG["eod_time"]:
                exit_p, why = (c[i] if not np.isnan(c[i]) else entry), "EOD"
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
            continue  # WW or LL -> 3rd trade blocked
        if t >= CFG["entry_cutoff"] or t < "09:20":
            i += 1
            continue
        c = close[i]
        side = "CE" if c > o_h else ("PE" if c < o_l else None)
        if side is None:
            i += 1
            continue
        prem = day["prem"].get((side, OFF))
        if prem is None or np.isnan(prem["o"].iloc[i]):
            i += 1
            continue
        entry = prem["o"].iloc[i]
        if PCT:
            sl_p = entry * (1 - SL / 100.0)
            tp_p = entry * (1 + TP / 100.0)
        else:
            sl_p, tp_p = entry - SL, entry + TP
        strike = day["strikes"][(side, OFF)]
        sig_time = times[i]
        mae = mfe = 0.0
        pos = (side, strike, entry, sl_p, tp_p, i,
               prem["o"].to_numpy(), prem["h"].to_numpy(), prem["l"].to_numpy(), prem["c"].to_numpy(), sig_time)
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

    import os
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
                           "day_pnl_pts": round(sum(x["pnl_pts"] for x in tr), 2),
                           "blocked_3rd": len(tr) == 2 and len({x["win"] for x in tr}) == 1 and False})
        # blocked flag: day stopped at 2 with same outcomes
        daily_rows[-1]["blocked_3rd"] = bool(len(tr) == 2 and tr[0]["win"] == tr[1]["win"])

    led = pd.DataFrame(rows)
    led.insert(0, "trade_id", range(1, len(led) + 1))
    led.to_csv(OUT, index=False)
    dly = pd.DataFrame(daily_rows)
    dly["day_net_pts"] = (dly.day_pnl_pts - dly.trades * charge_pts).round(2)
    dly.to_csv(OUT.replace("trades_detail", "daily_detail"), index=False)

    print("trades:", len(led), "| win rate:", round(led.win.mean(), 4),
          "| gross:", round(led.pnl_pts.sum(), 1), "| net:", round(led.pnl_pts_net.sum(), 1))
    print("exit reasons:", led.exit_reason.value_counts().to_dict())
    print(led.head(8).to_string(index=False))
    print("saved:", OUT)


if __name__ == "__main__":
    main()
