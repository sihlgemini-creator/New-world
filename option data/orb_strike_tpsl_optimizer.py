"""
ORB option strike + TP/SL optimizer.

Runs the ORB signals through option premium execution and optimizes:
  - Strike depth: k = 0..3  (CE buys strike offset -k, PE buys offset +k; 0 = ATM)
  - TP/SL in premium POINTS: all (sl, tp) pairs 10..100 step 10, both orientations
    (tp>sl AND sl>tp), exit when premium High/Low touches the level
  - TP/SL in premium PERCENT: same grid on entry premium
  - Daily limits: max 3 trades/day; after 2 trades, WW or LL blocks the 3rd,
    mixed (WL/LW) allows it. Applied inside the simulation.

Entry: option premium OPEN of the 1-min bar at signal time (1-min candle closed
beyond ORB level on spot). One position at a time; after an exit the next
1-min close beyond either ORB level re-enters. No new entries after 15:00.
EOD square-off at 15:25 close. If TP and SL both touch in the same bar -> SL
(conservative). Charges: flat brokerage per order per lot.

Outputs (orb_strike_tpsl_output/):
  - orb_strike_tpsl_all_results.csv     one row per combo
  - orb_strike_tpsl_rankings.xlsx       sorted by net PnL
  - orb_strike_tpsl_best.json           best combo by net PnL
  - orb_strike_tpsl_trade_ledger_best.csv  per-trade log for the best combo
"""

import itertools
import json
import os
import time

import numpy as np
import pandas as pd

CFG = {
    "signals_csv": "orb_signals_2024_2026.csv",       # used only for the date/ORB levels
    "spot_1m_csv": "NIFTY_SPOT_RESAMPLED_2024_2026_1_TO_15M/NIFTY_SPOT_1M_2024_2026.csv",
    "strikes_dir": "opt_cache_strikes",
    "entry_cutoff": "15:00",
    "eod_time": "15:25",
    "max_trades_per_day": 3,
    "brokerage_per_order": 40.0,   # Rs per executed order
    "lot_size": 65,
    "strike_offsets": [-3, -2, -1, 0, 1, 2, 3],   # offset vs ATM strike; applied to both CE and PE
    "grid_start": 10, "grid_stop": 100, "grid_step": 10,   # points AND percent
    "out_dir": "orb_strike_tpsl_output_NEXTOPEN_CLOSEEXIT",
}

BROKERAGE_RT = 2 * CFG["brokerage_per_order"]


# ---------------------------------------------------------------- data prep
def load_day_data():
    """Per-day spot arrays + per (side, offset) premium OHLC arrays."""
    spot = pd.read_csv(CFG["spot_1m_csv"], parse_dates=["Datetime"])
    spot = spot.sort_values("Datetime").drop_duplicates("Datetime")
    spot["date"] = spot.Datetime.dt.date
    spot["time"] = spot.Datetime.dt.strftime("%H:%M")

    sig = pd.read_csv(CFG["signals_csv"])
    sig["date"] = pd.to_datetime(sig["date"]).dt.date
    orb = sig.groupby("date")[["orb_high", "orb_low"]].first()

    days = {}
    for date, day in spot.groupby("date"):
        if date not in orb.index:
            continue
        key = date.strftime("%Y%m%d")
        f = os.path.join(CFG["strikes_dir"], f"strikes_1m_{key}.parquet")
        if not os.path.exists(f):
            continue
        strikes = pd.read_parquet(f)
        prem = {}
        strikes_used = {}
        for side in ("CE", "PE"):
            for o in CFG["strike_offsets"]:
                sub = strikes[(strikes.Option_Type == side) & (strikes.Offset == o)]
                if sub.empty:
                    prem[(side, o)] = None
                    continue
                # nearest expiry only (first expiry in file)
                sub = sub[sub.Expiry == sub.Expiry.min()]
                s = sub.set_index("min_dt").sort_index()
                aligned = pd.DataFrame(index=day.Datetime)
                aligned[["o", "h", "l", "c"]] = s[["Open", "High", "Low", "Close"]]
                prem[(side, o)] = aligned
                strikes_used[(side, o)] = int(s.Strike.iloc[0])
        days[date] = {
            "close": day.Close.to_numpy(),
            "time": day.time.to_numpy(),
            "orb_high": float(orb.loc[date, "orb_high"]),
            "orb_low": float(orb.loc[date, "orb_low"]),
            "prem": prem,
            "strikes": strikes_used,
        }
    return days


# ---------------------------------------------------------------- simulation
def sim_day(day, off, sl, tp, pct, cutoff_idx, eod_idx):
    """Simulate one day. Returns list of trades (prem pts pnl, result)."""
    close = day["close"]
    times = day["time"]
    o_h, o_l = day["orb_high"], day["orb_low"]
    n = len(close)
    trades = []
    pos = None  # (side, entry, sl_p, tp_p, prem arrays)
    i = 0
    while i < n:
        t = times[i]
        if pos is not None:
            side, entry, sl_p, tp_p, o, h, l, c = pos
            cc = c[i]
            if not np.isnan(cc) and cc <= sl_p:
                exit_p, why = cc, "SL_CLOSE"
            elif not np.isnan(cc) and cc >= tp_p:
                exit_p, why = cc, "TP_CLOSE"
            elif t >= CFG["eod_time"] or i == eod_idx:
                exit_p, why = (cc if not np.isnan(cc) else entry), "EOD"
            else:
                i += 1
                continue
            pnl = exit_p - entry
            trades.append((pnl, pnl > 0))
            pos = None
            i += 1
            continue

        # flat: check daily trade-limit rule before taking a new trade
        if len(trades) >= CFG["max_trades_per_day"]:
            i += 1
            continue
        if len(trades) == 2 and (trades[0][1] == trades[1][1]):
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
        # signal bar i just closed beyond the level -> enter at NEXT bar's open
        if i + 1 >= n:
            break
        prem = day["prem"].get((side, off))
        if prem is None or np.isnan(prem["o"].iloc[i + 1]):
            i += 1
            continue
        entry = prem["o"].iloc[i + 1]
        if pct:
            sl_p = entry * (1 - sl / 100.0)
            tp_p = entry * (1 + tp / 100.0)
        else:
            sl_p, tp_p = entry - sl, entry + tp
        pos = (side, entry, sl_p, tp_p,
               prem["o"].to_numpy(), prem["h"].to_numpy(), prem["l"].to_numpy(), prem["c"].to_numpy())
        i += 1  # entry bar is i+1; manage it from the next iteration
        continue
    return trades


def max_drawdown(equity):
    peak = np.maximum.accumulate(equity)
    return float((peak - equity).max()) if len(equity) else 0.0


# ---------------------------------------------------------------- main
def main():
    os.makedirs(CFG["out_dir"], exist_ok=True)
    t0 = time.time()
    days = load_day_data()
    print(f"days loaded: {len(days)}  ({time.time()-t0:.0f}s)")

    vals = list(range(CFG["grid_start"], CFG["grid_stop"] + 1, CFG["grid_step"]))
    combos = []
    for off in CFG["strike_offsets"]:
        for pct in (False, True):
            for sl, tp in itertools.product(vals, vals):
                combos.append((off, pct, sl, tp))
    print(f"combos: {len(combos)}")

    charge_pts = BROKERAGE_RT / CFG["lot_size"]   # Rs80/lot in premium points
    rows = []
    ledger_best = None
    best_pnl = -np.inf
    for ci, (off, pct, sl, tp) in enumerate(combos):
        all_trades = []
        daily_net = []
        n_trades = 0
        n_wins = 0
        for date, day in days.items():
            tr = sim_day(day, off, sl, tp, pct, None, None)
            all_trades.extend([(date,) + x for x in tr])
            n_trades += len(tr)
            n_wins += sum(1 for x in tr if x[1])
            daily_net.append(sum(x[0] for x in tr) - len(tr) * charge_pts)
        gross_pts = sum(t[1] for t in all_trades)
        net_pts = gross_pts - n_trades * charge_pts
        eq = np.cumsum(daily_net)
        dd = max_drawdown(eq)
        wins_pts = sum(t[1] for t in all_trades if t[2])
        losses_pts = -sum(t[1] for t in all_trades if not t[2])
        pf = (wins_pts / losses_pts) if losses_pts > 0 else np.inf
        rows.append({
            "strike_offset": off, "mode": "PCT" if pct else "PTS", "sl": sl, "tp": tp,
            "trades": n_trades, "win_rate": round(n_wins / n_trades, 4) if n_trades else 0,
            "gross_pnl_pts": round(gross_pts, 1), "net_pnl_pts": round(net_pts, 1),
            "max_dd_pts": round(dd, 1), "profit_factor": round(pf, 2),
        })
        if net_pts > best_pnl:
            best_pnl = net_pts
            ledger_best = (off, pct, sl, tp, all_trades)

        if (ci + 1) % 200 == 0:
            print(f"{ci+1}/{len(combos)}  elapsed {time.time()-t0:.0f}s")

    res = pd.DataFrame(rows).sort_values("net_pnl_pts", ascending=False)
    res.to_csv(os.path.join(CFG["out_dir"], "orb_strike_tpsl_all_results.csv"), index=False)

    with pd.ExcelWriter(os.path.join(CFG["out_dir"], "orb_strike_tpsl_rankings.xlsx")) as xw:
        res.to_excel(xw, sheet_name="all_combos", index=False)
        res.groupby("mode").head(20).to_excel(xw, sheet_name="top20_by_mode", index=False)

    k, pct, sl, tp, trades = ledger_best
    led = pd.DataFrame(trades, columns=["date", "pnl_pts", "win"])
    led["pnl_pts_net"] = led.pnl_pts - charge_pts
    led.to_csv(os.path.join(CFG["out_dir"], "orb_strike_tpsl_trade_ledger_best.csv"), index=False)

    best = {"strike_offset": k, "mode": "PCT" if pct else "PTS", "sl": sl, "tp": tp,
            "net_pnl_pts": float(best_pnl), "trades": int(len(led)),
            "win_rate": float(led.win.mean())}
    json.dump(best, open(os.path.join(CFG["out_dir"], "orb_strike_tpsl_best.json"), "w"), indent=2)

    print("\n=== TOP 10 ===")
    print(res.head(10).to_string(index=False))
    print("\nbest:", best)
    print(f"total time {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
