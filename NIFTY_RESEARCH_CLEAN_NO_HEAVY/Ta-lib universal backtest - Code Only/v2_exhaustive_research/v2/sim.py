"""V2 Numba Simulators — Audited, Zero-Lookahead, Real Gap-Open & SL-First Engine.

Rules:
- Signal confirmed at completed timeframe candle T -> entry at next 1m bar OPEN (T+1).
- Positions strictly sequential: FLAT -> PENDING ENTRY -> LONG/SHORT -> EXIT -> FLAT.
- Never same-bar double fill.
- Real market gap execution: gaps opening beyond SL/TP fill at the actual 1m bar OPEN price.
- Same-bar SL + TP touch -> SL first (conservative institutional standard).
- Trailing stops ratchet strictly in profitable direction using available OHLC.
- Exit reasons: 0=tp, 1=sl, 2=squareoff, 3=eod, 4=max_hold, 5=exit_signal, 6=time, 7=tp_gap, 8=sl_gap
"""
import numpy as np
from numba import njit

FLAT, LONG, SHORT = 0, 1, -1


@njit(cache=True)
def sim_intra(o, h, l, c, minute, day_id, bar_split,
              ei_, ed_, sl_pts, tp_pts,
              entry_after, entry_cutoff, squareoff_min, split_filter,
              xi_, xd_, trail_mode, trail_act_r, trail_dist_mult,
              max_hold_min):
    n = len(o)
    n_ei = len(ei_)
    max_tr = min(n_ei, 50000)
    rec = np.empty((max_tr, 13), np.float64)
    ntr = 0
    ei = 0
    ep = 0
    nx = len(xi_)
    i = 0
    pos = FLAT
    entry_px = sl = tp = sl0 = mfe = mae = run_ext = 0.0
    entry_bar = 0
    entry_day = 0
    entry_min = 0

    while i < n:
        if pos == FLAT:
            while ei < n_ei and ei_[ei] < i:
                ei += 1
            if ei < n_ei and ei_[ei] == i:
                d = ed_[ei]
                ok = (minute[i] > entry_after and minute[i] <= entry_cutoff
                      and (split_filter < 0 or bar_split[i] == split_filter))
                nxtsame = (i + 1 < n) and (day_id[i + 1] == day_id[i])
                if ok and nxtsame:
                    pos = d
                    entry_px = o[i]
                    sl0 = sl_pts[ei]
                    if d == LONG:
                        sl = entry_px - sl0
                        tp = entry_px + tp_pts[ei]
                    else:
                        sl = entry_px + sl0
                        tp = entry_px - tp_pts[ei]
                    mfe = mae = run_ext = 0.0
                    entry_bar = i
                    entry_day = day_id[i]
                    entry_min = minute[i]
                    while ep < nx and xi_[ep] <= entry_bar:
                        ep += 1
                ei += 1
            i += 1
        else:
            # 1. Indicator-based Reversal Exit Signal
            if ep < nx and xi_[ep] == i and xd_[ep] == -pos:
                ex = o[i]
                pts = (ex - entry_px) * pos
                if ntr < max_tr:
                    rec[ntr] = [entry_bar, i, pos, entry_px, ex, pts, mfe, mae, 5,
                                entry_day, minute[i], minute[entry_bar],
                                bar_split[entry_bar]]
                    ntr += 1
                pos = FLAT
                ep += 1
                i += 1
                continue
            while ep < nx and xi_[ep] < i:
                ep += 1

            # 2. Intrabar & Gap-Open Evaluation
            oo = o[i]
            hh = h[i]
            ll = l[i]

            # Track MFE / MAE
            if pos == LONG:
                if hh - entry_px > run_ext:
                    run_ext = hh - entry_px
                if run_ext > mfe:
                    mfe = run_ext
                if entry_px - ll > mae:
                    mae = entry_px - ll
                if trail_mode > 0 and run_ext >= trail_act_r * sl0:
                    nsl = entry_px + run_ext - trail_dist_mult * sl0
                    if trail_mode == 1 and entry_px > nsl:
                        nsl = entry_px
                    if nsl > sl:
                        sl = nsl
            else:
                if entry_px - ll > run_ext:
                    run_ext = entry_px - ll
                if run_ext > mfe:
                    mfe = run_ext
                if hh - entry_px > mae:
                    mae = hh - entry_px
                if trail_mode > 0 and run_ext >= trail_act_r * sl0:
                    nsl = entry_px - run_ext + trail_dist_mult * sl0
                    if trail_mode == 1 and entry_px < nsl:
                        nsl = entry_px
                    if nsl < sl:
                        sl = nsl

            exit_now = False
            ex = 0.0
            reason = -1
            last_bar = (i + 1 >= n) or (day_id[i + 1] != day_id[i])

            # Check Gap Openings first
            if pos == LONG:
                if oo >= tp:
                    exit_now = True; reason = 7; ex = oo  # TP Gap
                elif oo <= sl:
                    exit_now = True; reason = 8; ex = oo  # SL Gap
                elif ll <= sl and hh >= tp:
                    exit_now = True; reason = 1; ex = sl  # SL First
                elif ll <= sl:
                    exit_now = True; reason = 1; ex = sl
                elif hh >= tp:
                    exit_now = True; reason = 0; ex = tp
            else:
                if oo <= tp:
                    exit_now = True; reason = 7; ex = oo  # TP Gap
                elif oo >= sl:
                    exit_now = True; reason = 8; ex = oo  # SL Gap
                elif hh >= sl and ll <= tp:
                    exit_now = True; reason = 1; ex = sl  # SL First
                elif hh >= sl:
                    exit_now = True; reason = 1; ex = sl
                elif ll <= tp:
                    exit_now = True; reason = 0; ex = tp

            if not exit_now:
                if max_hold_min > 0 and minute[i] - entry_min >= max_hold_min:
                    exit_now = True; reason = 6; ex = c[i]
                elif minute[i] == squareoff_min - 1 and not last_bar and minute[i + 1] >= squareoff_min:
                    exit_now = True; reason = 2; ex = o[i + 1]; i += 1
                elif last_bar:
                    exit_now = True; reason = 3; ex = c[i]

            if exit_now:
                pts = (ex - entry_px) * pos
                if ntr < max_tr:
                    rec[ntr] = [entry_bar, i, pos, entry_px, ex, pts, mfe, mae,
                                reason, entry_day, minute[i], minute[entry_bar],
                                bar_split[entry_bar]]
                    ntr += 1
                pos = FLAT
            i += 1

    if pos != FLAT:
        i = n - 1
        pts = (c[i] - entry_px) * pos
        if ntr < max_tr:
            rec[ntr] = [entry_bar, i, pos, entry_px, c[i], pts, mfe, mae, 3,
                        entry_day, minute[i], minute[entry_bar],
                        bar_split[entry_bar]]
            ntr += 1
    return rec[:ntr].copy()


@njit(cache=True)
def sim_pos(o, h, l, c, minute, day_id, bar_split,
            ei_, ed_, sl_pts, tp_pts, entry_after, split_filter,
            max_hold_bars, xi_, xd_, trail_mode, trail_act_r, trail_dist_mult):
    n = len(o)
    n_ei = len(ei_)
    max_tr = min(n_ei, 50000)
    rec = np.empty((max_tr, 13), np.float64)
    ntr = 0
    ei = 0
    ep = 0
    nx = len(xi_)
    i = 0
    pos = FLAT
    entry_px = sl = tp = sl0 = mfe = mae = run_ext = 0.0
    entry_bar = 0
    entry_day = 0

    while i < n:
        if pos == FLAT:
            while ei < n_ei and ei_[ei] < i:
                ei += 1
            if ei < n_ei and ei_[ei] == i:
                d = ed_[ei]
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
                    mfe = mae = run_ext = 0.0
                    entry_bar = i
                    entry_day = day_id[i]
                    while ep < nx and xi_[ep] <= entry_bar:
                        ep += 1
                ei += 1
            i += 1
        else:
            # 1. Indicator-based Reversal Exit Signal
            if ep < nx and xi_[ep] == i and xd_[ep] == -pos:
                ex = o[i]
                pts = (ex - entry_px) * pos
                if ntr < max_tr:
                    rec[ntr] = [entry_bar, i, pos, entry_px, ex, pts, mfe, mae, 5,
                                entry_day, minute[i], minute[entry_bar],
                                bar_split[entry_bar]]
                    ntr += 1
                pos = FLAT
                ep += 1
                i += 1
                continue
            while ep < nx and xi_[ep] < i:
                ep += 1

            # 2. Intrabar & Gap-Open Evaluation
            oo = o[i]
            hh = h[i]
            ll = l[i]

            if pos == LONG:
                if hh - entry_px > run_ext:
                    run_ext = hh - entry_px
                if run_ext > mfe:
                    mfe = run_ext
                if entry_px - ll > mae:
                    mae = entry_px - ll
                if trail_mode > 0 and run_ext >= trail_act_r * sl0:
                    nsl = entry_px + run_ext - trail_dist_mult * sl0
                    if trail_mode == 1 and entry_px > nsl:
                        nsl = entry_px
                    if nsl > sl:
                        sl = nsl
            else:
                if entry_px - ll > run_ext:
                    run_ext = entry_px - ll
                if run_ext > mfe:
                    mfe = run_ext
                if hh - entry_px > mae:
                    mae = hh - entry_px
                if trail_mode > 0 and run_ext >= trail_act_r * sl0:
                    nsl = entry_px - run_ext + trail_dist_mult * sl0
                    if trail_mode == 1 and entry_px < nsl:
                        nsl = entry_px
                    if nsl < sl:
                        sl = nsl

            exit_now = False
            ex = 0.0
            reason = -1

            # Check Gap Openings first
            if pos == LONG:
                if oo >= tp:
                    exit_now = True; reason = 7; ex = oo  # TP Gap
                elif oo <= sl:
                    exit_now = True; reason = 8; ex = oo  # SL Gap
                elif ll <= sl and hh >= tp:
                    exit_now = True; reason = 1; ex = sl  # SL First
                elif ll <= sl:
                    exit_now = True; reason = 1; ex = sl
                elif hh >= tp:
                    exit_now = True; reason = 0; ex = tp
            else:
                if oo <= tp:
                    exit_now = True; reason = 7; ex = oo  # TP Gap
                elif oo >= sl:
                    exit_now = True; reason = 8; ex = oo  # SL Gap
                elif hh >= sl and ll <= tp:
                    exit_now = True; reason = 1; ex = sl  # SL First
                elif hh >= sl:
                    exit_now = True; reason = 1; ex = sl
                elif ll <= tp:
                    exit_now = True; reason = 0; ex = tp

            if not exit_now and max_hold_bars > 0 and (i - entry_bar >= max_hold_bars):
                exit_now = True; reason = 4; ex = o[i] if i > entry_bar else c[i]

            if exit_now:
                pts = (ex - entry_px) * pos
                if ntr < max_tr:
                    rec[ntr] = [entry_bar, i, pos, entry_px, ex, pts, mfe, mae,
                                reason, entry_day, minute[i], minute[entry_bar],
                                bar_split[entry_bar]]
                    ntr += 1
                pos = FLAT
            i += 1

    if pos != FLAT:
        i = n - 1
        pts = (c[i] - entry_px) * pos
        if ntr < max_tr:
            rec[ntr] = [entry_bar, i, pos, entry_px, c[i], pts, mfe, mae, 4,
                        entry_day, minute[i], minute[entry_bar],
                        bar_split[entry_bar]]
            ntr += 1
    return rec[:ntr].copy()
