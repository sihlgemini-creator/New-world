"""Futures ORB combo SL 1.2% / TP 0.6% with protective-option hedge.

Futures leg: identical to the winning combo (next-open entry, touch SL/TP,
EOD 15:25). At the same entry minute, buy the opposite-side option whose
premium is CLOSEST to 40 pts (hedge debit ~40/trade):
  LONG futures  -> buy PE (closest premium to 40)
  SHORT futures -> buy CE (closest premium to 40)
Both legs exit at the same minute: futures at its SL/TP price / EOD close,
option at that minute's premium close. Combined P&L per trade:
  futures_pnl + (opt_exit_prem - opt_entry_prem)
Charges: 4 orders per round trip (fut+opt) = Rs160/lot = 2.46 pts.
Daily rules unchanged (3 trades/day, WW/LL block).
"""
import numpy as np
import pandas as pd
import os
import orb_futures_real_optimizer as R

SL_PCT, TP_PCT, TARGET_PREM = 1.2, 0.6, 15.0
CHARGE = 6 * 40.0 / 65.0   # fut RT + 2 option legs x 2     # 2 legs x buy+sell
OUT = "orb_futures_output_REAL/ORB_futures_HEDGED_sl1.2_tp0.6_COLLAR10.csv"


def load_option_days(fut_days):
    opt = {}
    for date in fut_days:
        f = os.path.join("opt_cache_strikes", f"strikes_1m_{date.strftime('%Y%m%d')}.parquet")
        if not os.path.exists(f):
            continue
        df = pd.read_parquet(f)
        df = df[df.Expiry == df.Expiry.min()]
        s = df.set_index("min_dt").sort_index()
        idx = pd.DatetimeIndex([pd.Timestamp(f"{date} {t}") for t in fut_days[date]["time"]])
        al = pd.DataFrame(index=idx)
        for c in ("Open", "Close"):
            al[c] = s[c].reindex(idx)
        al["Strike"] = s["Strike"].reindex(idx).ffill()
        al["Offset"] = s["Offset"].reindex(idx).ffill()
        opt[date] = al
    return opt


def pick_hedge(al, side, i, target):
    """strike of given side whose open premium at bar i is closest to target."""
    sub = al[al.Offset.notna()]
    # offsets are shared columns per ticker rows; need per-side separate frames
    return None


def sim(date, day, al):
    o, h, l, c, times = day["o"], day["h"], day["l"], day["c"], day["time"]
    o_h, o_l = day["orb_high"], day["orb_low"]
    n = len(c)
    oo = al["Open"].to_numpy()
    cc_ = al["Close"].to_numpy()
    strike = al["Strike"].to_numpy()
    off = al["Offset"].to_numpy()
    ticker_side = al.index.to_numpy()  # placeholder
    trades = []
    pos = None
    i = 0
    while i < n:
        t = times[i]
        if pos is not None:
            direction, entry, sl_p, tp_p, h_entry, h_exit, h_strike, h_prem = pos
            if direction == 1:
                hit_sl = l[i] <= sl_p
                hit_tp = h[i] >= tp_p
            else:
                hit_sl = h[i] >= sl_p
                hit_tp = l[i] <= tp_p
            if hit_sl:
                fut_exit, why = sl_p, "SL"
            elif hit_tp:
                fut_exit, why = tp_p, "TP"
            elif t >= R.CFG["eod_time"]:
                fut_exit, why = c[i], "EOD"
            else:
                i += 1
                continue
            opt_exit_prem = cc_[i] if not np.isnan(cc_[i]) else h_prem
            fut_pnl = direction * (fut_exit - entry)
            hedge_pnl = opt_exit_prem - h_prem
            trades.append({"date": date, "side": "LONG+FUT_PE" if direction == 1 else "SHORT+FUT_CE",
                           "entry_time": times[h_entry], "entry_price": round(entry, 2),
                           "hedge_strike": h_strike, "hedge_prem_paid": round(h_prem, 2),
                           "exit_time": t, "exit_price": round(fut_exit, 2),
                           "hedge_prem_exit": round(opt_exit_prem, 2),
                           "exit_reason": why,
                           "fut_pnl": round(fut_pnl, 2), "hedge_pnl": round(hedge_pnl, 2)})
            pos = None
            i += 1
            continue
        if len(trades) >= R.CFG["max_trades_per_day"]:
            i += 1
            continue
        if len(trades) == 2 and ((trades[0]["fut_pnl"] + trades[0]["hedge_pnl"]) > 0 ==
                                 (trades[1]["fut_pnl"] + trades[1]["hedge_pnl"]) > 0):
            i += 1
            continue
        if t >= R.CFG["entry_cutoff"] or t < "09:20":
            i += 1
            continue
        cc0 = c[i]
        direction = 1 if cc0 > o_h else (-1 if cc0 < o_l else 0)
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
        # choose hedge strike at entry bar i+1: side opposite to direction
        j = i + 1
        valid = ~np.isnan(oo[j::1]) if False else None
        # rows where this ticker's premium exists at bar j
        mask = ~np.isnan(oo)
        cand = np.where(mask[j])[0]
        if len(cand) == 0:
            i += 1
            continue
        prems = oo[cand, j] if oo.ndim == 2 else oo[j]
        # oo is 1-D per aligned frame (one ticker) -> need per-side frames; handled in main
        i += 1
        continue
    return trades


def main():
    days = R.load_days()
    # build per-side premium matrices: for each side, matrix [bar, offset_idx]
    import glob
    rows_all = []
    daily = []
    for date, day in days.items():
        f = os.path.join("opt_cache_strikes", f"strikes_1m_{date.strftime('%Y%m%d')}.parquet")
        if not os.path.exists(f):
            continue
        df = pd.read_parquet(f)
        df = df[df.Expiry == df.Expiry.min()]
        n = len(day["c"])
        # matrix per side: offsets -3..6
        offs = sorted(df.Offset.unique())
        mat = {}
        for side in ("CE", "PE"):
            sub = df[df.Option_Type == side]
            m_open = np.full((n, len(offs)), np.nan)
            m_close = np.full((n, len(offs)), np.nan)
            m_str = np.zeros((n, len(offs)))
            s = sub.set_index("min_dt").sort_index()
            idx = pd.DatetimeIndex([pd.Timestamp(f"{date} {t}") for t in day["time"]])
            for k, off in enumerate(offs):
                so = sub[sub.Offset == off].set_index("min_dt").sort_index()
                mo = so["Open"].reindex(idx).to_numpy()
                mc = so["Close"].reindex(idx).to_numpy()
                m_open[:, k] = mo
                m_close[:, k] = mc
                m_str[:, k] = so["Strike"].reindex(idx).ffill().bfill().iloc[0] if len(so) else 0
            mat[side] = (m_open, m_close, m_str, offs)

        o, h, l, c, times = day["o"], day["h"], day["l"], day["c"], day["time"]
        o_h, o_l = day["orb_high"], day["orb_low"]
        trades = []
        pos = None
        i = 0
        while i < n:
            t = times[i]
            if pos is not None:
                direction, entry, sl_p, tp_p, ei, k, h_strike, h_prem, mclose, k2, s_prem, sclose, s_str = pos
                if direction == 1:
                    hit_sl = l[i] <= sl_p
                    hit_tp = h[i] >= tp_p
                else:
                    hit_sl = h[i] >= sl_p
                    hit_tp = l[i] <= tp_p
                if hit_sl:
                    fut_exit, why = sl_p, "SL"
                elif hit_tp:
                    fut_exit, why = tp_p, "TP"
                elif t >= R.CFG["eod_time"]:
                    fut_exit, why = c[i], "EOD"
                else:
                    i += 1
                    continue
                opt_exit = mclose[i, k]
                if np.isnan(opt_exit):
                    opt_exit = h_prem
                s_exit = sclose[i, k2]
                if np.isnan(s_exit):
                    s_exit = s_prem
                fut_pnl = direction * (fut_exit - entry)
                hedge_pnl = (opt_exit - h_prem) + (s_prem - s_exit)
                trades.append({"date": date,
                               "side": "LONG fut + PE" if direction == 1 else "SHORT fut + CE",
                               "signal_time": times[ei - 1], "entry_time": times[ei],
                               "entry_price": round(entry, 2),
                               "hedge_strike": h_strike, "hedge_prem_paid": round(h_prem, 2),
                               "exit_time": t, "exit_price": round(fut_exit, 2),
                               "hedge_prem_exit": round(opt_exit, 2),
                               "short_leg_strike": s_str[i, k2], "short_prem_recv": round(s_prem, 2),
                               "exit_reason": why,
                               "fut_pnl": round(fut_pnl, 2), "hedge_pnl": round(hedge_pnl, 2)})
                pos = None
                i += 1
                continue
            if len(trades) >= R.CFG["max_trades_per_day"]:
                i += 1
                continue
            if len(trades) == 2:
                r0 = trades[0]["fut_pnl"] + trades[0]["hedge_pnl"]
                r1 = trades[1]["fut_pnl"] + trades[1]["hedge_pnl"]
                if (r0 > 0) == (r1 > 0):
                    i += 1
                    continue
            if t >= R.CFG["entry_cutoff"] or t < "09:20":
                i += 1
                continue
            cc0 = c[i]
            direction = 1 if cc0 > o_h else (-1 if cc0 < o_l else 0)
            if direction == 0:
                i += 1
                continue
            if i + 1 >= n:
                break
            entry = o[i + 1]
            if direction == 1:
                sl_p = entry * (1 - SL_PCT / 100.0)
                tp_p = entry * (1 + TP_PCT / 100.0)
                side = "PE"
            else:
                sl_p = entry * (1 + SL_PCT / 100.0)
                tp_p = entry * (1 - TP_PCT / 100.0)
                side = "CE"
            m_open, m_close, m_str, offs = mat[side]
            other = 'CE' if side == 'PE' else 'PE'
            s_open, s_close, s_str, s_offs = mat[other]
            j = i + 1
            prems = m_open[j]
            ok = ~np.isnan(prems)
            if not ok.any():
                i += 1
                continue
            k = int(np.nanargmin(np.where(ok, np.abs(prems - TARGET_PREM), np.inf)))
            h_prem = prems[k]
            sprems = s_open[j]
            sok = ~np.isnan(sprems)
            if not sok.any():
                i += 1
                continue
            k2 = int(np.nanargmin(np.where(sok, np.abs(sprems - TARGET_PREM), np.inf)))
            s_prem = sprems[k2]
            pos = (direction, entry, sl_p, tp_p, j, k, m_str[j, k], h_prem, m_close, k2, s_prem, s_close, s_str)
            i += 1
            continue
        for tr in trades:
            tr["total_pnl"] = round(tr["fut_pnl"] + tr["hedge_pnl"], 2)
            tr["win"] = tr["total_pnl"] > 0
        rows_all.extend(trades)
        daily.append(sum(x["total_pnl"] for x in trades) - len(trades) * CHARGE)

    led = pd.DataFrame(rows_all)
    led["pnl_pts_net"] = (led.total_pnl - CHARGE).round(2)
    led.insert(0, "trade_id", range(1, len(led) + 1))
    led.to_csv(OUT, index=False)
    eq = np.cumsum(daily)
    dd = float((np.maximum.accumulate(eq) - eq).max())
    print("combo: SL 1.2% / TP 0.6% + COLLAR (buy opposite-side ~Rs10 premium AND sell same-side ~Rs10 premium)")
    print("trades:", len(led), "| win rate:", round(led.win.mean(), 4))
    print("fut pnl:", round(led.fut_pnl.sum(), 1),
          "| hedge pnl:", round(led.hedge_pnl.sum(), 1),
          "| gross:", round(led.total_pnl.sum(), 1),
          "| net after 2-leg charges:", round(led.pnl_pts_net.sum(), 1))
    print("max DD:", round(dd, 1))
    print("avg short-leg premium received:", round(led.short_prem_recv.mean(), 1))
    print("avg hedge premium paid:", round(led.hedge_prem_paid.mean(), 1))
    print("worst 5 trades:", led.nsmallest(5, "total_pnl")[["date", "side", "fut_pnl", "hedge_pnl", "total_pnl", "exit_reason"]].to_string(index=False))
    print("baseline naked (1-leg charges): 897 trades, net +5170.1, DD 1788.3")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
