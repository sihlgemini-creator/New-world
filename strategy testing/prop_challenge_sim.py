"""Prop challenge simulation: VI + Supertrend signals, 15m 2025-2026.

Challenge rules ($5K account, from screenshot):
  Phase 1: target +8% ($400), Phase 2: target +5% ($250)
  Max total loss: 10% ($500) | Daily drawdown: 5% ($250)
  Min 3 trading days per phase.

Strategy: SL $20 / TP $30 (best grid combo), risk per trade = $50 (1%)
=> position 2.5 units ($1 per $1 move). Daily stop: halt after day hits -$200.

Part A: strict chronological simulation of the actual signal sequence.
Part B: Monte Carlo (2,000 runs) pass-probability estimate.
"""

import numpy as np
import pandas as pd
from analyze_tf_comparison import load_1m, resample, supertrend

SL, TP = 20.0, 30.0
RISK_DOLLARS = 50.0
UNITS = RISK_DOLLARS / SL          # 2.5
DAY_STOP = -200.0                  # buffer below $250 daily limit
P1_TARGET, P2_TARGET = 400.0, 250.0
MAX_LOSS = -500.0
COST_PER_UNIT = 0.40

MAX_BARS = 96
df1 = load_1m(years=(2025, 2026))
df = resample(df1, 15)
dt = df["datetime"].dt.date.to_numpy()
o = df["open"].to_numpy(); h = df["high"].to_numpy()
l = df["low"].to_numpy(); c = df["close"].to_numpy()
n = len(df)
st = supertrend(h, l, c)

trades = []  # (date, dir, pnl_per_unit)

for i in range(1, n):
    co, cc = c[i-1], c[i]; oo, oc = o[i-1], o[i]
    ph, pl = h[i-1], l[i-1]; ch_, cl = h[i], l[i]
    dirs = []
    if oc > co and cl <= ph and cc > oc and co > oo:
        dirs.append(("bull", float(oc), float(co)))
    if oc < co and ch_ >= pl and cc < oc and co < oo:
        dirs.append(("bear", float(co), float(oc)))
    for d, top, bot in dirs:
        s = i + 1
        if s >= n: continue
        hh, ll, cc_ = h[s:], l[s:], c[s:]
        if d == "bull":
            mit = np.where(ll <= bot)[0]; tap = np.where((ll <= top) & (cc_ >= bot))[0]
        else:
            mit = np.where(hh >= top)[0]; tap = np.where((hh >= bot) & (cc_ <= top))[0]
        if len(tap) == 0: continue
        tr = tap[0]
        if len(mit) and mit[0] < tr: continue
        tb = s + tr
        std = st[tb]
        if (d == "bull" and std != 1) or (d == "bear" and std != -1): continue
        e_idx = tb + 1
        if e_idx >= n: continue
        e = float(o[e_idx])
        end = min(e_idx + MAX_BARS, n)
        if d == "bull":
            fav = np.maximum.accumulate(h[e_idx:end] - e)
            adv = np.maximum.accumulate(e - l[e_idx:end])
            time_pnl = float(c[end - 1]) - e
        else:
            fav = np.maximum.accumulate(e - l[e_idx:end])
            adv = np.maximum.accumulate(h[e_idx:end] - e)
            time_pnl = e - float(c[end - 1])
        tpi = np.searchsorted(fav, TP); sli = np.searchsorted(adv, SL)
        if tpi >= len(fav) and sli >= len(adv):
            pnl = time_pnl
        elif sli <= tpi:
            pnl = -SL
        else:
            pnl = TP
        trades.append((dt[e_idx], d, pnl - COST_PER_UNIT))

t = pd.DataFrame(trades, columns=["date", "dir", "pnl"])
print(f"Signals: {len(t):,} | buy {(t.dir=='bull').sum():,} | sell {(t.dir=='bear').sum():,}")


def simulate(pnls, dates, target, max_loss, units, day_stop, min_days=3):
    """Chronological sim of one phase. Returns (passed, days, peak_dd)."""
    equity = 0.0
    day_pnl = 0.0
    cur_date = None
    days = 0
    peak = 0.0
    max_dd = 0.0
    target_done_day = None
    for p, d in zip(pnls, dates):
        if d != cur_date:
            cur_date = d
            day_pnl = 0.0
            days += 1
        if day_pnl <= day_stop:
            continue  # daily stop hit, no more trades today
        equity += p * units
        day_pnl += p * units
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
        if equity <= max_loss:
            return "FAILED_MAXLOSS", days, max_dd
        if day_pnl <= -250:
            pass  # limit breached -> treated as fail at day end; check below
        if day_pnl <= -250 + 1e-9:
            return "FAILED_DAILY", days, max_dd
        if equity >= target:
            target_done_day = days
    if equity >= target and days >= min_days:
        return "PASSED", days, max_dd
    if equity >= target:
        return "PASSED_MIN_DAYS_PENDING", target_done_day, max_dd
    return "END_OF_DATA", days, max_dd


def run_both_phases(sub, label):
    print("\n" + "=" * 80)
    print(f"CHRONOLOGICAL SIMULATION — {label} (SL ${SL} / TP ${TP}, risk ${RISK_DOLLARS}/trade = 1%)")
    print("=" * 80)
    pnls = sub.pnl.to_numpy(); dates = sub.date.to_numpy()
    # Phase 1
    # walk sequentially: find where phase1 completes, continue phase2 from there
    equity = 0.0; day_pnl = 0.0; cur = None; days1 = 0
    idx = 0; p1_end = None; failed = None
    peak = 0.0
    for k, (p, d) in enumerate(zip(pnls, dates)):
        if d != cur:
            cur = d; day_pnl = 0.0; days1 += 1
        if day_pnl <= DAY_STOP: continue
        equity += p * UNITS; day_pnl += p * UNITS
        peak = max(peak, equity)
        if equity <= MAX_LOSS: failed = "MAXLOSS"; break
        if day_pnl <= -250: failed = "DAILY"; break
        if equity >= P1_TARGET: p1_end = k; break
    if failed:
        print(f"Phase 1: FAILED ({failed}) after {days1} trading days, equity ${equity:.0f}")
        return
    print(f"Phase 1: PASSED in {days1} trading days (trade #{p1_end+1})")
    # Phase 2 continues
    equity2 = 0.0; day_pnl = 0.0; cur = None; days2 = 0
    for k in range(p1_end + 1, len(pnls)):
        p, d = pnls[k], dates[k]
        if d != cur:
            cur = d; day_pnl = 0.0; days2 += 1
        if day_pnl <= DAY_STOP: continue
        equity2 += p * UNITS; day_pnl += p * UNITS
        if equity2 <= MAX_LOSS or day_pnl <= -250: failed = "P2"; break
        if equity2 >= P2_TARGET: break
    if failed == "P2":
        print(f"Phase 2: FAILED after {days2} days, equity ${equity2:.0f}")
    elif equity2 >= P2_TARGET:
        print(f"Phase 2: PASSED in {days2} trading days")
        print(f"TOTAL: challenge passed in {days1 + days2} trading days, profit ${P1_TARGET + P2_TARGET:.0f}")
    else:
        print(f"Phase 2: ran out of data after {days2} days, equity ${equity2:.0f} (target ${P2_TARGET})")


def monte_carlo(sub, label, runs=2000):
    pnls = sub.pnl.to_numpy() * UNITS
    wins = []
    days_list = []
    fail_max = fail_daily = 0
    rng = np.random.default_rng(42)
    for _ in range(runs):
        eq = 0.0; day = 0.0; peak = 0.0; dd = 0.0; ndays = 0
        while True:
            # simulate a day of ~1-6 trades
            k = rng.integers(1, 7)
            day = 0.0; ndays += 1
            for _ in range(k):
                if day <= DAY_STOP: break
                p = pnls[rng.integers(0, len(pnls))]
                eq += p; day += p
                peak = max(peak, eq); dd = max(dd, peak - eq)
                if eq <= MAX_LOSS: fail_max += 1; break
                if day <= -250: fail_daily += 1; break
            else:
                if eq >= P1_TARGET + P2_TARGET:
                    wins.append(dd); days_list.append(ndays)
                    break
                continue
            break
    wr = len(wins) / runs * 100
    print(f"\nMONTE CARLO ({runs} runs, {label}):")
    print(f"  Pass both phases (+$650): {wr:.1f}% | fail max-loss: {fail_max/runs*100:.1f}% | fail daily: {fail_daily/runs*100:.1f}%")
    if days_list:
        print(f"  Median time to pass: {int(np.median(days_list))} trading days | avg max DD when passing: ${np.mean(wins):.0f}")


run_both_phases(t, "ALL signals")
run_both_phases(t[t.dir == "bull"], "BUY-only signals")
monte_carlo(t, "ALL signals")
monte_carlo(t[t.dir == "bull"], "BUY-only signals")
