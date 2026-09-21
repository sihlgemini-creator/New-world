"""
Numba-accelerated 1-minute trade simulator.

Hard rules implemented (master spec §6/§7/§25/§26/§27):
- entries only at pre-computed 1m bar indices (signal candle close boundary)
- entry price = that bar's OPEN
- entries only after 09:19 and not after ENTRY_CUTOFF
- one position at a time; sequential re-entry allowed
- SL/TP sequencing from 1m OHLC; if BOTH hit within one 1m bar -> SL first
  (documented conservative rule; never favorable ordering)
- forced square-off at OPEN of the 15:19 bar (flat before 15:20); if the day
  ends earlier, exit at the day's last bar CLOSE
- zero transaction costs (documented research-stage limitation)

Track A (intraday) only. Positional uses sim_positional (overnight allowed,
no square-off, exit at signal or SL/TP on 1m data, gap handled at next open).
"""
import numpy as np
from numba import njit

FLAT, LONG, SHORT = 0, 1, -1


@njit(cache=True)
def simulate_intraday(o, h, l, c, minute, day_id, bar_split,
                      entry_idx, entry_dir, sl_pts, tp_pts,
                      entry_after, entry_cutoff, squareoff_min,
                      split_filter):
    """
    entry_idx/entry_dir: int64/int8 arrays of candidate entries (sorted by idx).
    sl_pts/tp_pts: per-entry stop/target distance in points (float64 arrays).
    split_filter: int8; -1 = all bars, else only trade in bars with that split
    (entries whose entry bar belongs to the split; trade may continue past it
    only until square-off same day, which is guaranteed intraday anyway).
    Returns trade records as columns array (n_trades x 12):
      entry_i, exit_i, dir, entry_px, exit_px, points, mfe, mae,
      exit_reason(0=tp,1=sl,2=squareoff,3=eod_lastbar), entry_day, exit_minute, entry_minute
    """
    n = len(o)
    max_tr = len(entry_idx)
    rec = np.empty((max_tr, 13), dtype=np.float64)
    ntr = 0
    ei = 0
    i = 0
    pos = FLAT
    entry_px = sl = tp = 0.0
    mfe = mae = 0.0
    entry_bar = 0
    entry_day = 0

    while i < n:
        if pos == FLAT:
            # consume candidate entries at/before i
            while ei < max_tr and entry_idx[ei] < i:
                ei += 1
            if ei < max_tr and entry_idx[ei] == i:
                d = entry_dir[ei]
                ok = (minute[i] > entry_after and minute[i] <= entry_cutoff
                      and (split_filter < 0 or bar_split[i] == split_filter))
                # do not enter if this is the last bar of the day
                nxt_same_day = (i + 1 < n) and (day_id[i + 1] == day_id[i])
                if ok and nxt_same_day:
                    pos = d
                    entry_px = o[i]
                    if d == LONG:
                        sl = entry_px - sl_pts[ei]
                        tp = entry_px + tp_pts[ei]
                    else:
                        sl = entry_px + sl_pts[ei]
                        tp = entry_px - tp_pts[ei]
                    mfe = 0.0; mae = 0.0
                    entry_bar = i; entry_day = day_id[i]
                ei += 1
            i += 1
        else:
            # manage open position on bar i (starting from entry bar itself,
            # using prices after the entry open)
            hh = h[i]; ll = l[i]
            if pos == LONG:
                if hh - entry_px > mfe: mfe = hh - entry_px
                if entry_px - ll > mae: mae = entry_px - ll
                hit_sl = ll <= sl
                hit_tp = hh >= tp
            else:
                if entry_px - ll > mfe: mfe = entry_px - ll
                if hh - entry_px > mae: mae = hh - entry_px
                hit_sl = hh >= sl
                hit_tp = ll <= tp

            exit_now = False
            exit_px = 0.0
            reason = -1
            last_bar_of_day = (i + 1 >= n) or (day_id[i + 1] != day_id[i])
            if hit_sl and hit_tp:
                exit_now = True; reason = 1
                exit_px = sl           # conservative: SL first
            elif hit_sl:
                exit_now = True; reason = 1; exit_px = sl
            elif hit_tp:
                exit_now = True; reason = 0; exit_px = tp
            elif minute[i] == squareoff_min - 1 and not last_bar_of_day \
                    and minute[i + 1] >= squareoff_min:
                # at 15:18 bar close -> exit at 15:19 bar OPEN (flat before 15:20)
                exit_now = True; reason = 2; exit_px = o[i + 1]
                i += 1  # consume the square-off bar
            elif last_bar_of_day:
                # day ends early (or we are at/past square-off): close at last CLOSE
                exit_now = True; reason = 3; exit_px = c[i]

            if exit_now:
                pts = (exit_px - entry_px) * pos
                rec[ntr, 0] = entry_bar
                rec[ntr, 1] = i
                rec[ntr, 2] = pos
                rec[ntr, 3] = entry_px
                rec[ntr, 4] = exit_px
                rec[ntr, 5] = pts
                rec[ntr, 6] = mfe
                rec[ntr, 7] = mae
                rec[ntr, 8] = reason
                rec[ntr, 9] = entry_day
                rec[ntr, 10] = minute[i]
                rec[ntr, 11] = minute[entry_bar]
                rec[ntr, 12] = bar_split[entry_bar]
                ntr += 1
                pos = FLAT
            i += 1

    # position still open at very end -> close at last close (shouldn't happen intraday)
    if pos != FLAT:
        i = n - 1
        pts = (c[i] - entry_px) * pos
        rec[ntr, 0] = entry_bar; rec[ntr, 1] = i; rec[ntr, 2] = pos
        rec[ntr, 3] = entry_px; rec[ntr, 4] = c[i]; rec[ntr, 5] = pts
        rec[ntr, 6] = mfe; rec[ntr, 7] = mae; rec[ntr, 8] = 3
        rec[ntr, 9] = entry_day; rec[ntr, 10] = minute[i]
        rec[ntr, 11] = minute[entry_bar]; rec[ntr, 12] = bar_split[entry_bar]
        ntr += 1
    return rec[:ntr]


@njit(cache=True)
def simulate_intraday_ex(o, h, l, c, minute, day_id, bar_split,
                         entry_idx, entry_dir, sl_pts, tp_pts,
                         entry_after, entry_cutoff, squareoff_min,
                         split_filter,
                         exit_idx, exit_dir,
                         trail_mode, trail_act_r, trail_dist_mult):
    """
    Extended intraday simulator (file-12 spec):
    - same entry/sequencing/square-off rules as simulate_intraday
    - exit_idx/exit_dir: 1m-resolution indicator-reversal exit signals; a signal
      whose mapped bar == i (signal candle close = i-1) exits at OPEN of bar i.
      Signals at/before the entry bar are ignored. Pass empty arrays to disable.
    - trail_mode 0: off; 1: break-even then trail; 2: pure trail.
      Trailing activates once MFE >= trail_act_r * initial SL distance; trail
      distance = trail_dist_mult * initial SL distance (SL is ATR-based per
      entry, so this covers point/ATR-style trailing).
    Extra exit reason: 5 = exit_signal.
    """
    n = len(o)
    max_tr = len(entry_idx)
    rec = np.empty((max_tr, 13), dtype=np.float64)
    ntr = 0
    ei = 0
    ep = 0
    n_exit = len(exit_idx)
    i = 0
    pos = FLAT
    entry_px = sl = tp = 0.0
    sl0 = 0.0
    mfe = mae = 0.0
    run_ext = 0.0          # highest (long) / lowest (short) favorable extreme
    entry_bar = 0
    entry_day = 0

    while i < n:
        if pos == FLAT:
            while ei < max_tr and entry_idx[ei] < i:
                ei += 1
            if ei < max_tr and entry_idx[ei] == i:
                d = entry_dir[ei]
                ok = (minute[i] > entry_after and minute[i] <= entry_cutoff
                      and (split_filter < 0 or bar_split[i] == split_filter))
                nxt_same_day = (i + 1 < n) and (day_id[i + 1] == day_id[i])
                if ok and nxt_same_day:
                    pos = d
                    entry_px = o[i]
                    sl0 = sl_pts[ei]
                    if d == LONG:
                        sl = entry_px - sl0
                        tp = entry_px + tp_pts[ei]
                    else:
                        sl = entry_px + sl0
                        tp = entry_px - tp_pts[ei]
                    mfe = 0.0; mae = 0.0; run_ext = 0.0
                    entry_bar = i; entry_day = day_id[i]
                    while ep < n_exit and exit_idx[ep] <= entry_bar:
                        ep += 1
                ei += 1
            i += 1
        else:
            # 1) pending indicator-reversal exit -> exit at this bar's OPEN
            if ep < n_exit and exit_idx[ep] == i and exit_dir[ep] == -pos:
                exit_px = o[i]
                pts = (exit_px - entry_px) * pos
                rec[ntr, 0] = entry_bar; rec[ntr, 1] = i; rec[ntr, 2] = pos
                rec[ntr, 3] = entry_px; rec[ntr, 4] = exit_px; rec[ntr, 5] = pts
                rec[ntr, 6] = mfe; rec[ntr, 7] = mae; rec[ntr, 8] = 5
                rec[ntr, 9] = entry_day; rec[ntr, 10] = minute[i]
                rec[ntr, 11] = minute[entry_bar]; rec[ntr, 12] = bar_split[entry_bar]
                ntr += 1
                pos = FLAT
                ep += 1
                i += 1
                continue
            while ep < n_exit and exit_idx[ep] < i:
                ep += 1

            hh = h[i]; ll = l[i]
            if pos == LONG:
                if hh - entry_px > run_ext: run_ext = hh - entry_px
                if run_ext > mfe: mfe = run_ext
                if entry_px - ll > mae: mae = entry_px - ll
                # trailing update (ratchet up only)
                if trail_mode > 0 and run_ext >= trail_act_r * sl0:
                    new_sl = entry_px + run_ext - trail_dist_mult * sl0
                    if trail_mode == 1 and entry_px > new_sl:
                        new_sl = entry_px
                    if new_sl > sl: sl = new_sl
                hit_sl = ll <= sl
                hit_tp = hh >= tp
            else:
                if entry_px - ll > run_ext: run_ext = entry_px - ll
                if run_ext > mfe: mfe = run_ext
                if hh - entry_px > mae: mae = hh - entry_px
                if trail_mode > 0 and run_ext >= trail_act_r * sl0:
                    new_sl = entry_px - run_ext + trail_dist_mult * sl0
                    if trail_mode == 1 and entry_px < new_sl:
                        new_sl = entry_px
                    if new_sl < sl: sl = new_sl
                hit_sl = hh >= sl
                hit_tp = ll <= tp

            exit_now = False
            exit_px = 0.0
            reason = -1
            last_bar_of_day = (i + 1 >= n) or (day_id[i + 1] != day_id[i])
            if hit_sl and hit_tp:
                exit_now = True; reason = 1
                exit_px = sl           # conservative: SL first
            elif hit_sl:
                exit_now = True; reason = 1; exit_px = sl
            elif hit_tp:
                exit_now = True; reason = 0; exit_px = tp
            elif minute[i] == squareoff_min - 1 and not last_bar_of_day \
                    and minute[i + 1] >= squareoff_min:
                exit_now = True; reason = 2; exit_px = o[i + 1]
                i += 1
            elif last_bar_of_day:
                exit_now = True; reason = 3; exit_px = c[i]

            if exit_now:
                pts = (exit_px - entry_px) * pos
                rec[ntr, 0] = entry_bar
                rec[ntr, 1] = i
                rec[ntr, 2] = pos
                rec[ntr, 3] = entry_px
                rec[ntr, 4] = exit_px
                rec[ntr, 5] = pts
                rec[ntr, 6] = mfe
                rec[ntr, 7] = mae
                rec[ntr, 8] = reason
                rec[ntr, 9] = entry_day
                rec[ntr, 10] = minute[i]
                rec[ntr, 11] = minute[entry_bar]
                rec[ntr, 12] = bar_split[entry_bar]
                ntr += 1
                pos = FLAT
            i += 1

    if pos != FLAT:
        i = n - 1
        pts = (c[i] - entry_px) * pos
        rec[ntr, 0] = entry_bar; rec[ntr, 1] = i; rec[ntr, 2] = pos
        rec[ntr, 3] = entry_px; rec[ntr, 4] = c[i]; rec[ntr, 5] = pts
        rec[ntr, 6] = mfe; rec[ntr, 7] = mae; rec[ntr, 8] = 3
        rec[ntr, 9] = entry_day; rec[ntr, 10] = minute[i]
        rec[ntr, 11] = minute[entry_bar]; rec[ntr, 12] = bar_split[entry_bar]
        ntr += 1
    return rec[:ntr]


@njit(cache=True)
def simulate_positional(o, h, l, c, minute, day_id, bar_split,
                        entry_idx, entry_dir, sl_pts, tp_pts,
                        entry_after, split_filter, max_hold_bars):
    """
    Positional variant: overnight holding allowed, no square-off.
    Entries after 09:19 only, at 1m open. Exits: SL/TP on 1m sequencing,
    or max holding bars. Same conservative same-bar rule.
    """
    n = len(o)
    max_tr = len(entry_idx)
    rec = np.empty((max_tr, 13), dtype=np.float64)
    ntr = 0
    ei = 0
    i = 0
    pos = FLAT
    entry_px = sl = tp = 0.0
    mfe = mae = 0.0
    entry_bar = 0
    entry_day = 0

    while i < n:
        if pos == FLAT:
            while ei < max_tr and entry_idx[ei] < i:
                ei += 1
            if ei < max_tr and entry_idx[ei] == i:
                d = entry_dir[ei]
                ok = (minute[i] > entry_after
                      and (split_filter < 0 or bar_split[i] == split_filter))
                if ok:
                    pos = d
                    entry_px = o[i]
                    if d == LONG:
                        sl = entry_px - sl_pts[ei]
                        tp = entry_px + tp_pts[ei]
                    else:
                        sl = entry_px + sl_pts[ei]
                        tp = entry_px - tp_pts[ei]
                    mfe = 0.0; mae = 0.0
                    entry_bar = i; entry_day = day_id[i]
                ei += 1
            i += 1
        else:
            hh = h[i]; ll = l[i]
            if pos == LONG:
                if hh - entry_px > mfe: mfe = hh - entry_px
                if entry_px - ll > mae: mae = entry_px - ll
                hit_sl = ll <= sl; hit_tp = hh >= tp
            else:
                if entry_px - ll > mfe: mfe = entry_px - ll
                if hh - entry_px > mae: mae = hh - entry_px
                hit_sl = hh >= sl; hit_tp = ll <= tp
            exit_now = False; exit_px = 0.0; reason = -1
            if hit_sl and hit_tp:
                exit_now = True; reason = 1; exit_px = sl
            elif hit_sl:
                exit_now = True; reason = 1; exit_px = sl
            elif hit_tp:
                exit_now = True; reason = 0; exit_px = tp
            elif i - entry_bar >= max_hold_bars:
                exit_now = True; reason = 4; exit_px = o[i] if i > entry_bar else c[i]
            if exit_now:
                pts = (exit_px - entry_px) * pos
                rec[ntr, 0] = entry_bar; rec[ntr, 1] = i; rec[ntr, 2] = pos
                rec[ntr, 3] = entry_px; rec[ntr, 4] = exit_px; rec[ntr, 5] = pts
                rec[ntr, 6] = mfe; rec[ntr, 7] = mae; rec[ntr, 8] = reason
                rec[ntr, 9] = entry_day; rec[ntr, 10] = minute[i]
                rec[ntr, 11] = minute[entry_bar]; rec[ntr, 12] = bar_split[entry_bar]
                ntr += 1
                pos = FLAT
            i += 1
    if pos != FLAT:
        i = n - 1
        pts = (c[i] - entry_px) * pos
        rec[ntr, 0] = entry_bar; rec[ntr, 1] = i; rec[ntr, 2] = pos
        rec[ntr, 3] = entry_px; rec[ntr, 4] = c[i]; rec[ntr, 5] = pts
        rec[ntr, 6] = mfe; rec[ntr, 7] = mae; rec[ntr, 8] = 4
        rec[ntr, 9] = entry_day; rec[ntr, 10] = minute[i]
        rec[ntr, 11] = minute[entry_bar]; rec[ntr, 12] = bar_split[entry_bar]
        ntr += 1
    return rec[:ntr]


@njit(cache=True)
def simulate_positional_ex(o, h, l, c, minute, day_id, bar_split,
                           entry_idx, entry_dir, sl_pts, tp_pts,
                           entry_after, split_filter, max_hold_bars,
                           exit_idx, exit_dir,
                           trail_mode, trail_act_r, trail_dist_mult):
    """
    Extended positional simulator (file-12 spec): overnight holding, no
    square-off, max_hold_bars (4 trading days = 1500 1m bars), optional
    indicator-reversal exits (exit at OPEN of the mapped 1m bar; reason 5)
    and optional break-even/trailing stop (same semantics as intraday_ex).
    """
    n = len(o)
    max_tr = len(entry_idx)
    rec = np.empty((max_tr, 13), dtype=np.float64)
    ntr = 0
    ei = 0
    ep = 0
    n_exit = len(exit_idx)
    i = 0
    pos = FLAT
    entry_px = sl = tp = 0.0
    sl0 = 0.0
    mfe = mae = 0.0
    run_ext = 0.0
    entry_bar = 0
    entry_day = 0

    while i < n:
        if pos == FLAT:
            while ei < max_tr and entry_idx[ei] < i:
                ei += 1
            if ei < max_tr and entry_idx[ei] == i:
                d = entry_dir[ei]
                ok = (minute[i] > entry_after
                      and (split_filter < 0 or bar_split[i] == split_filter))
                if ok:
                    pos = d
                    entry_px = o[i]
                    sl0 = sl_pts[ei]
                    if d == LONG:
                        sl = entry_px - sl0
                        tp = entry_px + tp_pts[ei]
                    else:
                        sl = entry_px + sl0
                        tp = entry_px - tp_pts[ei]
                    mfe = 0.0; mae = 0.0; run_ext = 0.0
                    entry_bar = i; entry_day = day_id[i]
                    while ep < n_exit and exit_idx[ep] <= entry_bar:
                        ep += 1
                ei += 1
            i += 1
        else:
            if ep < n_exit and exit_idx[ep] == i and exit_dir[ep] == -pos:
                exit_px = o[i]
                pts = (exit_px - entry_px) * pos
                rec[ntr, 0] = entry_bar; rec[ntr, 1] = i; rec[ntr, 2] = pos
                rec[ntr, 3] = entry_px; rec[ntr, 4] = exit_px; rec[ntr, 5] = pts
                rec[ntr, 6] = mfe; rec[ntr, 7] = mae; rec[ntr, 8] = 5
                rec[ntr, 9] = entry_day; rec[ntr, 10] = minute[i]
                rec[ntr, 11] = minute[entry_bar]; rec[ntr, 12] = bar_split[entry_bar]
                ntr += 1
                pos = FLAT
                ep += 1
                i += 1
                continue
            while ep < n_exit and exit_idx[ep] < i:
                ep += 1

            hh = h[i]; ll = l[i]
            if pos == LONG:
                if hh - entry_px > run_ext: run_ext = hh - entry_px
                if run_ext > mfe: mfe = run_ext
                if entry_px - ll > mae: mae = entry_px - ll
                if trail_mode > 0 and run_ext >= trail_act_r * sl0:
                    new_sl = entry_px + run_ext - trail_dist_mult * sl0
                    if trail_mode == 1 and entry_px > new_sl:
                        new_sl = entry_px
                    if new_sl > sl: sl = new_sl
                hit_sl = ll <= sl; hit_tp = hh >= tp
            else:
                if entry_px - ll > run_ext: run_ext = entry_px - ll
                if run_ext > mfe: mfe = run_ext
                if hh - entry_px > mae: mae = hh - entry_px
                if trail_mode > 0 and run_ext >= trail_act_r * sl0:
                    new_sl = entry_px - run_ext + trail_dist_mult * sl0
                    if trail_mode == 1 and entry_px < new_sl:
                        new_sl = entry_px
                    if new_sl < sl: sl = new_sl
                hit_sl = hh >= sl; hit_tp = ll <= tp
            exit_now = False; exit_px = 0.0; reason = -1
            if hit_sl and hit_tp:
                exit_now = True; reason = 1; exit_px = sl
            elif hit_sl:
                exit_now = True; reason = 1; exit_px = sl
            elif hit_tp:
                exit_now = True; reason = 0; exit_px = tp
            elif i - entry_bar >= max_hold_bars:
                exit_now = True; reason = 4; exit_px = o[i] if i > entry_bar else c[i]
            if exit_now:
                pts = (exit_px - entry_px) * pos
                rec[ntr, 0] = entry_bar; rec[ntr, 1] = i; rec[ntr, 2] = pos
                rec[ntr, 3] = entry_px; rec[ntr, 4] = exit_px; rec[ntr, 5] = pts
                rec[ntr, 6] = mfe; rec[ntr, 7] = mae; rec[ntr, 8] = reason
                rec[ntr, 9] = entry_day; rec[ntr, 10] = minute[i]
                rec[ntr, 11] = minute[entry_bar]; rec[ntr, 12] = bar_split[entry_bar]
                ntr += 1
                pos = FLAT
            i += 1
    if pos != FLAT:
        i = n - 1
        pts = (c[i] - entry_px) * pos
        rec[ntr, 0] = entry_bar; rec[ntr, 1] = i; rec[ntr, 2] = pos
        rec[ntr, 3] = entry_px; rec[ntr, 4] = c[i]; rec[ntr, 5] = pts
        rec[ntr, 6] = mfe; rec[ntr, 7] = mae; rec[ntr, 8] = 4
        rec[ntr, 9] = entry_day; rec[ntr, 10] = minute[i]
        rec[ntr, 11] = minute[entry_bar]; rec[ntr, 12] = bar_split[entry_bar]
        ntr += 1
    return rec[:ntr]
