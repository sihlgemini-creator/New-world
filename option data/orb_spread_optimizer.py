"""
ORB spread optimizer: debit AND credit vertical spreads on ORB signals.

Signal (unchanged): 1-min NIFTY spot candle CLOSES beyond ORB High -> CE side;
beyond ORB Low -> PE side. Entry at the NEXT candle's OPEN (realistic, no
look-ahead). Exits are CLOSE-BASED on the spread's net premium.

Spread construction (nearest expiry):
  CE side: long leg = offset 0 (ATM), short leg = offset +4 (4 strikes OTM)
  PE side: long leg = offset 0 (ATM), short leg = offset -3 (3 strikes OTM;
           -4 is not available in the strike cache, which spans offsets -3..+6)
  DEBIT spread : buy the ATM leg, sell the far leg (1st buy, 2nd sell)
  CREDIT spread: sell the ATM leg, buy the far leg (1st sell, 2nd buy)

Spread value v = prem_atm - prem_far.
  Debit position P&L = v_exit - v_entry   (long the spread)
  Credit position P&L = v_entry - v_exit  (short the spread; exact mirror)

SL/TP grids on the spread premium: points 10-100 step 10 and percent 10-100
step 10, all pairs, both orientations. Daily rules unchanged: max 3 trades/day,
3rd trade blocked after W,W / L,L, allowed if mixed. Charges Rs80 RT per lot
(1.23 pts) deducted per trade. EOD square-off 15:25 close.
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
    "strikes_dir": "opt_cache_strikes",
    "entry_cutoff": "15:00",
    "eod_time": "15:25",
    "max_trades_per_day": 3,
    "brokerage_per_order": 40.0,
    "lot_size": 65,
    "leg_ce": 4,          # far-leg offset for CE spreads (OTM side, max +6)
    "leg_pe": 3,          # far-leg offset for PE spreads (limited by cache min -3)
    "grid_start": 10, "grid_stop": 100, "grid_step": 10,
    "out_dir": "orb_spread_output",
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
        if date not in orb.index:
            continue
        f = os.path.join(CFG["strikes_dir"], f"strikes_1m_{date.strftime('%Y%m%d')}.parquet")
        if not os.path.exists(f):
            continue
        strikes = pd.read_parquet(f)
        spreads = {}
        for side, leg in (("CE", CFG["leg_ce"]), ("PE", CFG["leg_pe"])):
            legs = {}
            for off in (0, leg):
                sub = strikes[(strikes.Option_Type == side) & (strikes.Offset == off)]
                if sub.empty:
                    legs = None
                    break
                sub = sub[sub.Expiry == sub.Expiry.min()]
                s = sub.set_index("min_dt").sort_index()
                al = pd.DataFrame(index=day.Datetime)
                al[["o", "c"]] = s[["Open", "Close"]]
                legs[off] = al
            if legs:
                v = legs[0]["o"].to_numpy() - legs[leg]["o"].to_numpy()   # spread value, open
                vc = legs[0]["c"].to_numpy() - legs[leg]["c"].to_numpy()  # spread value, close
                spreads[side] = (v, vc, int(legs[0].Strike.iloc[0]) if "Strike" in legs[0] else None)
        days[date] = {"close": day.Close.to_numpy(), "time": day.time.to_numpy(),
                      "orb_high": float(orb.loc[date, "orb_high"]),
                      "orb_low": float(orb.loc[date, "orb_low"]),
                      "spreads": spreads}
    return days


def sim_day(day, credit, sl, tp, pct):
    """credit=False -> debit (long spread); credit=True -> credit (short spread)."""
    close, times = day["close"], day["time"]
    o_h, o_l = day["orb_high"], day["orb_low"]
    n = len(close)
    sign = -1.0 if credit else 1.0
    trades = []
    pos = None
    i = 0
    while i < n:
        t = times[i]
        if pos is not None:
            entry, sl_p, tp_p, entry_i, vc = pos
            cc = vc[i]
            if not np.isnan(cc):
                pnl_if_exit = sign * (cc - entry)
                if pnl_if_exit <= -sl_p:
                    pnl, why = pnl_if_exit, "SL_CLOSE"
                elif pnl_if_exit >= tp_p:
                    pnl, why = pnl_if_exit, "TP_CLOSE"
                elif t >= CFG["eod_time"]:
                    pnl, why = pnl_if_exit, "EOD"
                else:
                    i += 1
                    continue
            elif t >= CFG["eod_time"]:
                pnl, why = 0.0, "EOD"
            else:
                i += 1
                continue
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
        c = close[i]
        side = "CE" if c > o_h else ("PE" if c < o_l else None)
        if side is None or side not in day["spreads"]:
            i += 1
            continue
        if i + 1 >= n:
            break
        v, vc, _ = day["spreads"][side]
        entry = v[i + 1]
        if np.isnan(entry):
            i += 1
            continue
        if pct:
            base = abs(entry)
            sl_p = base * sl / 100.0
            tp_p = base * tp / 100.0
        else:
            sl_p, tp_p = float(sl), float(tp)
        pos = (entry, sl_p, tp_p, i + 1, vc)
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

    vals = range(CFG["grid_start"], CFG["grid_stop"] + 1, CFG["grid_step"])
    rows = {False: [], True: []}
    ledgers = {}
    best = {False: -np.inf, True: -np.inf}
    for credit in (False, True):
        for pct in (False, True):
            for sl, tp in itertools.product(vals, vals):
                all_tr, daily = [], []
                for date, day in days.items():
                    tr = sim_day(day, credit, sl, tp, pct)
                    all_tr.extend([(date,) + x for x in tr])
                    daily.append(sum(x[0] for x in tr) - len(tr) * CHARGE_PTS)
                gross = sum(x[1] for x in all_tr)
                net = gross - len(all_tr) * CHARGE_PTS
                eq = np.cumsum(daily)
                w = sum(x[1] for x in all_tr if x[2])
                l = -sum(x[1] for x in all_tr if not x[2])
                rows[credit].append({
                    "variant": "CREDIT" if credit else "DEBIT",
                    "mode": "PCT" if pct else "PTS", "sl": sl, "tp": tp,
                    "trades": len(all_tr),
                    "win_rate": round(sum(1 for x in all_tr if x[2]) / len(all_tr), 4) if all_tr else 0,
                    "gross_pnl_pts": round(gross, 1), "net_pnl_pts": round(net, 1),
                    "max_dd_pts": round(max_dd(eq), 1),
                    "profit_factor": round(w / l, 2) if l > 0 else np.inf,
                })
                if net > best[credit]:
                    best[credit] = net
                    ledgers[credit] = all_tr
        tag = "CREDIT" if credit else "DEBIT"
        print(f"{tag} done  ({time.time()-t0:.0f}s)")

    res = pd.concat([pd.DataFrame(rows[False]), pd.DataFrame(rows[True])])
    res = res.sort_values("net_pnl_pts", ascending=False)
    res.to_csv(os.path.join(CFG["out_dir"], "ORB_spread_all_results.csv"), index=False)
    with pd.ExcelWriter(os.path.join(CFG["out_dir"], "ORB_spread_rankings.xlsx")) as xw:
        res.to_excel(xw, sheet_name="all", index=False)
        res.groupby("variant").head(20).to_excel(xw, sheet_name="top20_each", index=False)

    for credit, tag in ((False, "DEBIT"), (True, "CREDIT")):
        led = pd.DataFrame(ledgers[credit], columns=["date", "pnl_pts", "win", "exit_reason"])
        led["pnl_pts_net"] = (led.pnl_pts - CHARGE_PTS).round(2)
        led.to_csv(os.path.join(CFG["out_dir"], f"ORB_spread_ledger_best_{tag}.csv"), index=False)
        json.dump({"variant": tag, "net_pnl_pts": float(best[credit]), "trades": int(len(led))},
                  open(os.path.join(CFG["out_dir"], f"ORB_spread_best_{tag}.json"), "w"), indent=2)

    print("\n=== TOP 10 DEBIT ===")
    print(pd.DataFrame(rows[False]).sort_values("net_pnl_pts", ascending=False).head(10).to_string(index=False))
    print("\n=== TOP 10 CREDIT ===")
    print(pd.DataFrame(rows[True]).sort_values("net_pnl_pts", ascending=False).head(10).to_string(index=False))
    print(f"\ntotal {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
