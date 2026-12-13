"""TSL variant test on the options combo: offset -3, SL 20 / TP 10.

Plain version already run (net -782.3 pts). This version: once the option
candle CLOSE reaches entry + 5 (TSL trigger), the stop ratchets from
entry - 20 to entry - 10. Everything else identical: next-candle-open entry,
close-based SL/TP exits, EOD 15:25, daily 3-trade + WW/LL rules, Rs80 RT.
"""
import numpy as np
import pandas as pd
import os
import orb_strike_tpsl_optimizer as m

OFF, SL, TP = -3, 20, 10
TSL_TRIGGER, TSL_NEW_SL = 5, -10     # +5 pts in profit -> SL moves to entry-10
CFG = m.CFG
OUT = f"orb_strike_tpsl_output/orb_trades_TSL_off{OFF}_sl{SL}_tp{TP}_trig{TSL_TRIGGER}_to{TSL_NEW_SL}.csv"
CHARGE = m.BROKERAGE_RT / CFG["lot_size"]


def sim_day(day):
    close, times = day["close"], day["time"]
    o_h, o_l = day["orb_high"], day["orb_low"]
    n = len(close)
    trades = []
    pos = None
    i = 0
    while i < n:
        t = times[i]
        if pos is not None:
            entry, sl_p, tp_p, tsl_on, vc = pos
            cc = vc[i]
            if not np.isnan(cc):
                if (not tsl_on) and cc >= entry + TSL_TRIGGER:
                    sl_p = entry + TSL_NEW_SL
                    tsl_on = True
                    pos = (entry, sl_p, tp_p, tsl_on, vc)   # persist the ratchet
                if cc <= sl_p:
                    pnl, why = cc - entry, "SL_CLOSE"
                elif cc >= tp_p:
                    pnl, why = cc - entry, "TP_CLOSE"
                elif t >= CFG["eod_time"]:
                    pnl, why = cc - entry, "EOD"
                else:
                    i += 1
                    continue
            elif t >= CFG["eod_time"]:
                pnl, why = 0.0, "EOD"
            else:
                i += 1
                continue
            trades.append((pnl, pnl > 0, why, tsl_on))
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
        c = close[i]
        side = "CE" if c > o_h else ("PE" if c < o_l else None)
        if side is None:
            i += 1
            continue
        if i + 1 >= n:
            break
        prem = day["prem"].get((side, OFF))
        if prem is None or np.isnan(prem["o"].iloc[i + 1]):
            i += 1
            continue
        entry = prem["o"].iloc[i + 1]
        sl_p, tp_p = entry - SL, entry + TP
        pos = (entry, sl_p, tp_p, False, prem["c"].to_numpy())
        i += 1
        continue
    return trades


def main():
    days = m.load_day_data()
    rows, daily = [], []
    for date, day in days.items():
        tr = sim_day(day)
        rows.extend([(date,) + x for x in tr])
        daily.append(sum(x[0] for x in tr) - len(tr) * CHARGE)
    led = pd.DataFrame(rows, columns=["date", "pnl_pts", "win", "exit_reason", "tsl_activated"])
    led["pnl_pts_net"] = (led.pnl_pts - CHARGE).round(2)
    led.to_csv(OUT, index=False)

    eq = np.cumsum(daily)
    peak = np.maximum.accumulate(eq)
    print("combo: offset", OFF, "| SL", SL, "TP", TP,
          f"| TSL: +{TSL_TRIGGER} pts -> SL {TSL_NEW_SL}")
    print("trades:", len(led), "| win rate:", round(led.win.mean(), 4),
          "| gross:", round(led.pnl_pts.sum(), 1), "| net:", round(led.pnl_pts_net.sum(), 1))
    print("max DD pts:", round(float((peak - eq).max()), 1))
    print("exit reasons:", led.exit_reason.value_counts().to_dict())
    print("TSL activated on", int(led.tsl_activated.sum()), "trades")
    w = led.loc[led.win, "pnl_pts"].sum()
    l = -led.loc[~led.win, "pnl_pts"].sum()
    print("profit factor:", round(w / l, 2) if l > 0 else None)
    print("plain version was: 1446 trades, net -782.3")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
