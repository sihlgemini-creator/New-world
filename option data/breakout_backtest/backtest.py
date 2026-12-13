"""
NIFTY intraday options breakout backtest (2024-2026, GFDL 1-min data).

TIMESTAMP CONVENTION (GFDL): the Time field is the candle CLOSE time.
The 09:15:59 row is the "9:15 candle" covering 09:15:00-09:15:59.
5-min candle = close-times 09:15:59..09:19:59.
Monitoring starts with the 09:20:59 candle.
Signal at candle with close-time T -> entry at OPEN of candle with close-time T+1min.

Run:  python backtest.py           (uses config.yaml; writes all outputs)
"""

import glob
import json
import os
import re
import sys
import time as _time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:
    yaml = None

BASE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(BASE, "config.yaml")

TICKER_RE = re.compile(r"^NIFTY(\d{2}[A-Z]{3}\d{2})(\d+)(CE|PE)\.NFO$")


def t2m(t):
    """'HH:MM:SS' -> minutes since midnight."""
    h, m, _ = t.split(":")
    return int(h) * 60 + int(m)


def m2t(m):
    return f"{m // 60:02d}:{m % 60:02d}:59"


def load_config():
    if yaml is not None and os.path.exists(CFG_PATH):
        with open(CFG_PATH) as f:
            return yaml.safe_load(f)
    # minimal fallback
    import json as _j
    with open(os.path.join(BASE, "config.json")) as f:
        return _j.load(f)


def validate_config(cfg):
    """Enforce strategy-parameter constraints. Raises ValueError on violation."""
    st = cfg["strategy"]
    lo, hi = 5, 100  # allowed TP/SL combo range (premium points)
    for k in ("sl_points", "target_points"):
        v = float(st[k])
        if not (lo <= v <= hi):
            raise ValueError(f"strategy.{k}={v} outside allowed range [{lo}, {hi}]")
    if int(st.get("max_trades_per_day", 1)) < 1:
        raise ValueError("max_trades_per_day must be >= 1")


# ---------------------------------------------------------------- data loading

def find_data_files(cfg, log=None):
    root = os.path.abspath(os.path.join(BASE, cfg["data"]["root_dir"]))
    files = []
    for y in cfg["data"]["years"]:
        ydir = os.path.join(root, str(y))
        if not os.path.isdir(ydir):
            print(f"[data] WARNING: year dir missing: {ydir}")
            continue
        for f in sorted(glob.glob(os.path.join(ydir, "**", cfg["data"]["file_glob"]), recursive=True)):
            files.append(f)
    # The vendor sometimes ships the same trading day in two places:
    # (a) the same date in two month folders (e.g. 30012025 in JANUARY and
    #     FEB 2025), and
    # (b) a processed copy of the whole year under 2026/Nifty_Greeks_Calculated
    #     (same OHLC, extra computed columns, non-index rows stripped).
    # Processing both would duplicate every trade of that day. Deduplicate by
    # date: prefer the plain month-folder file (never a "greeks" tree), then
    # the shortest path, then lexicographic order.
    def rank(p):
        return ("greeks" in p.lower(), len(p), p)

    by_date, out = {}, []
    for f in sorted(files, key=rank):
        d = f[-12:-4]
        if d in by_date:
            msg = f"duplicate_file_for_date {d}: kept {by_date[d]}, skipped {f}"
            if log is not None:
                log.append(msg)
            else:
                print(f"[data] WARNING: {msg}")
            continue
        by_date[d] = f
        out.append(f)
    return sorted(out)


def load_day(path, cfg):
    """Read one daily CSV, keep NIFTY rows and session times.

    Validates every candle: numeric/finite/positive OHLC, High >= max(O,C),
    Low <= min(O,C), High >= Low, non-missing Ticker/Time. Invalid rows are
    dropped and COUNTED (never repaired). Duplicate (Ticker, Time) rows keep
    the last occurrence deterministically and are counted.

    Returns (df, issues, counts).
    """
    issues = []
    counts = {"rows_loaded": 0, "not_nifty": 0, "rejected": 0, "deduped": 0, "retained": 0}
    try:
        df = pd.read_csv(path, usecols=cfg["data"]["usecols"])
    except Exception as e:
        issues.append(f"read_error: {e}")
        return None, issues, counts
    counts["rows_loaded"] = len(df)

    # missing ticker/time
    miss = df["Ticker"].isna() | df["Time"].isna()
    if miss.any():
        issues.append(f"missing_ticker_or_time:{int(miss.sum())}")
        df = df[~miss]

    is_nifty = df["Ticker"].str.startswith(cfg["data"]["ticker_prefix"], na=False)
    counts["not_nifty"] = int((~is_nifty).sum())
    df = df[is_nifty]
    if df.empty:
        issues.append("no_nifty_rows")
        return df, issues, counts

    t0, t1 = t2m(cfg["session"]["first_time"]), t2m(cfg["session"]["eod_time"])
    mins = df["Time"].str.slice(0, 5).apply(lambda s: int(s[:2]) * 60 + int(s[3:5]))
    df = df[(mins >= t0) & (mins <= t1)].copy()
    if df.empty:
        issues.append("no_rows_in_session_window")
        return df, issues, counts

    # numeric / finite / positive
    for c in ("Open", "High", "Low", "Close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = (~np.isfinite(df[["Open", "High", "Low", "Close"]])).any(axis=1)
    bad |= (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
    # structural OHLC consistency
    bad |= df["High"] < df[["Open", "Close"]].max(axis=1)
    bad |= df["Low"] > df[["Open", "Close"]].min(axis=1)
    bad |= df["High"] < df["Low"]
    n_bad = int(bad.sum())
    if n_bad:
        issues.append(f"invalid_ohlc_rows:{n_bad}")
        counts["rejected"] = n_bad
        df = df[~bad]
    dup = df.duplicated(subset=["Ticker", "Time"]).sum()
    if dup:
        issues.append(f"duplicate_ticker_time_rows:{int(dup)}")
        counts["deduped"] = int(dup)
        df = df.drop_duplicates(subset=["Ticker", "Time"], keep="last")
    counts["retained"] = len(df)
    df["_m"] = df["Time"].str.slice(0, 2).astype(int) * 60 + df["Time"].str.slice(3, 5).astype(int)
    return df, issues, counts


# ------------------------------------------------------------------ selection

def parse_ticker(t):
    m = TICKER_RE.match(t)
    if not m:
        return None, None, None
    return m.group(1), int(m.group(2)), m.group(3)


EXPIRY_FMT = "%d%b%y"


def current_expiry(df):
    """Nearest (current) expiry among all parsed NIFTY tickers present today."""
    exps = {p[0] for p in df["Ticker"].map(parse_ticker) if p[0] is not None}
    if not exps:
        return None
    return min(exps, key=lambda e: datetime.strptime(e, EXPIRY_FMT))


def select_contracts(df, cfg, log):
    """Contracts whose 9:15 candle Open is in [premium_min, premium_max].

    CE and PE are selected independently. Returns (records, diag) where diag
    holds pre-truncation eligible counts per option type.
    """
    first_m = t2m(cfg["session"]["first_time"])
    opens = df[df["_m"] == first_m][["Ticker", "Open"]]
    if opens.empty:
        log.append("no_915_candle")
        return [], {"eligible_ce": 0, "eligible_pe": 0}
    pmn, pmx = cfg["strategy"]["premium_min"], cfg["strategy"]["premium_max"]
    qual = opens[(opens["Open"] >= pmn) & (opens["Open"] <= pmx)].copy()
    if qual.empty:
        log.append("no_contracts_in_premium_range")
        return [], {"eligible_ce": 0, "eligible_pe": 0}
    qual["dist"] = (qual["Open"] - cfg["strategy"]["premium_target"]).abs()
    parsed = qual["Ticker"].map(parse_ticker)
    qual["expiry"] = [p[0] for p in parsed]
    qual["strike"] = [p[1] for p in parsed]
    qual["cp"] = [p[2] for p in parsed]
    n_unparsed = int(qual["cp"].isna().sum())
    if n_unparsed:
        # malformed symbols must never silently become trades
        log.append(f"unparsed_tickers_dropped:{n_unparsed} "
                   f"e.g. {qual[qual['cp'].isna()]['Ticker'].head(3).tolist()}")
    qual = qual[qual["cp"].notna()]
    # optional: current (nearest) expiry only — never trade the next expiry
    if cfg["strategy"].get("restrict_to_current_expiry", True):
        cur = current_expiry(df)
        if cur is None:
            log.append("no_parseable_expiry; day skipped")
            return [], {"eligible_ce": 0, "eligible_pe": 0}
        n_before = len(qual)
        qual = qual[qual["expiry"] == cur]
        if len(qual) < n_before:
            log.append(f"restricted_to_current_expiry:{cur} "
                       f"({n_before - len(qual)} far-expiry contract(s) dropped)")
        if qual.empty:
            log.append(f"no_contracts_in_premium_range_for_current_expiry:{cur}")
            return [], {"eligible_ce": 0, "eligible_pe": 0}
    diag = {"eligible_ce": int((qual["cp"] == "CE").sum()),
            "eligible_pe": int((qual["cp"] == "PE").sum())}
    rule = cfg["strategy"].get("selection_rule", "closeness_to_95")
    if rule == "closeness_to_95":
        qual = qual.sort_values(["dist", "Ticker"])  # deterministic tie-break
    # max trades applied independently per option type so a full CE list
    # never truncates away all PE contracts (or vice versa)
    maxt = cfg["strategy"].get("max_trades_per_day", 0)
    if maxt:
        parts = []
        for cp in ("CE", "PE"):
            g = qual[qual["cp"] == cp]
            if len(g) > maxt:
                log.append(f"selection_truncated_{cp}:{len(g)}->{maxt}")
                g = g.head(maxt)
            parts.append(g)
        qual = pd.concat(parts) if parts else qual
    return qual.to_dict("records"), diag


# ------------------------------------------------------------------ backtest core

def build_5m(sub, first_m):
    """First 5-min candle from 1-min rows.

    Requires the EXACT five close-times first_m .. first_m+4 (no gaps, no
    extras) before constructing the candle; returns None otherwise.
    """
    win = sub[(sub["_m"] >= first_m) & (sub["_m"] <= first_m + 4)]
    # exactly five rows AND exactly the five consecutive minutes: guards
    # against both a missing candle and a duplicated candle in the window
    if len(win) != 5 or set(win["_m"]) != set(range(first_m, first_m + 5)):
        return None
    w = win.sort_values("_m")
    return {
        "open": float(w.iloc[0]["Open"]),
        "high": float(w["High"].max()),
        "low": float(w["Low"].min()),
        "close": float(w.iloc[-1]["Close"]),
    }


def run_contract(ticker, sub, cfg, date_str, meta, log):
    """Backtest one contract. Returns trade dict or None."""
    first_m = t2m(cfg["session"]["first_time"])
    mon_m = t2m(cfg["session"]["monitor_start"])
    eod_m = t2m(cfg["session"]["eod_time"])
    sub = sub.sort_values("_m").reset_index(drop=True)

    o = sub[sub["_m"] == first_m]
    if o.empty:
        return None  # logged at day level
    open915 = float(o.iloc[0]["Open"])

    f5 = build_5m(sub, first_m)
    if f5 is None:
        log.append(f"{ticker}: fewer_than_5_candles_for_5m")
        return None
    if f5["high"] < f5["low"] or min(f5.values()) <= 0:
        log.append(f"{ticker}: invalid_5m_ohlc")
        return None

    # signal: first completed candle (close-time >= mon_m) with Close strictly
    # above the 5m high; breakout can occur at ANY time after the opening range
    sig = sub[(sub["_m"] >= mon_m) & (sub["Close"] > f5["high"])]
    if sig.empty:
        return None
    sig_m = int(sig.iloc[0]["_m"])
    sig_close = float(sig.iloc[0]["Close"])
    # entry at OPEN of next 1-min candle (close-time T+1min), actual price from data
    ent = sub[sub["_m"] == sig_m + 1]
    if ent.empty:
        log.append(f"{ticker}: entry_candle_missing")
        return None
    entry_px = float(ent.iloc[0]["Open"])
    entry_m = sig_m + 1
    if entry_px <= 0:
        log.append(f"{ticker}: invalid_entry_price")
        return None

    sl = entry_px - cfg["strategy"]["sl_points"]
    tgt = entry_px + cfg["strategy"]["target_points"]
    stop_first = cfg["strategy"].get("stop_first_on_both", True)

    if cfg["strategy"].get("scale_out", False):
        return _run_scale_out(ticker, sub, cfg, date_str, meta, f5, open915,
                              first_m, sig_m, sig_close, entry_m, entry_px,
                              sl, tgt, log)

    # Exit priority, evaluated on each 1-min candle starting WITH the entry
    # candle (entry happens at that candle's Open):
    #   1. Open <= SL            -> exit at the actual Open      (SL_GAP)
    #   2. Open >= target        -> exit at the actual Open      (TARGET_GAP)
    #   3. High >= tgt and Low <= SL (both touched, sequence unknown)
    #                              -> stop-loss first            (SL_BOTH_IN_CANDLE)
    #   4. Low  <= SL            -> if sl_fill == "close" (default): exit at THIS
    #                              candle's Close (SL_CLOSE), else at the fixed
    #                              SL price (SL)
    #   5. High >= tgt           -> if target_fill == "close" (default): exit at
    #                              THIS candle's Close (TARGET_CLOSE), else at the
    #                              fixed TP price (TARGET)
    # Gap exits always fill at the candle's actual Open. Intracandle exits fill
    # at the candle's Close (no guaranteed fixed-price fills) unless the config
    # selects "fixed" fill mode.
    # If none of these occur by the EOD cutoff -> EOD exit (see below).
    fill_sl_close = cfg["strategy"].get("sl_fill", "close") == "close"
    fill_tp_close = cfg["strategy"].get("target_fill", "close") == "close"
    # optional ratchet (lock-in): once a candle's High reaches entry + trigger,
    # the effective SL tightens to entry - ratchet_sl (can only move up).
    # The ratchet applies from the NEXT candle after the trigger candle
    # (intra-candle sequence unknowable -> conservative). trigger 0 = disabled.
    trig = float(cfg["strategy"].get("ratchet_trigger_points", 0))
    rat_sl_off = float(cfg["strategy"].get("ratchet_sl_points", 0))
    sl_eff = sl
    exit_px = exit_m = None
    reason = None
    after = sub[sub["_m"] >= entry_m]
    for _, r in after.iterrows():
        lo, hi, op, cl = float(r["Low"]), float(r["High"]), float(r["Open"]), float(r["Close"])
        if op <= sl_eff:  # gap down through SL: fill at the actual open
            exit_px, exit_m, reason = op, int(r["_m"]), "SL_GAP"
            break
        if op >= tgt:  # gap up through target: fill at the actual open
            exit_px, exit_m, reason = op, int(r["_m"]), "TARGET_GAP"
            break
        hit_sl, hit_tg = lo <= sl_eff, hi >= tgt
        if hit_sl and hit_tg:
            if stop_first:
                exit_px, exit_m, reason = (cl, int(r["_m"]), "SL_BOTH_IN_CANDLE") if fill_sl_close \
                    else (sl_eff, int(r["_m"]), "SL_BOTH_IN_CANDLE")
            else:
                exit_px, exit_m, reason = (cl, int(r["_m"]), "TARGET_CLOSE") if fill_tp_close \
                    else (tgt, int(r["_m"]), "TARGET")
            break
        if hit_sl:
            if fill_sl_close:  # SL touched intracandle: exit at candle CLOSE
                exit_px, exit_m, reason = cl, int(r["_m"]), "SL_CLOSE"
            else:
                exit_px, exit_m, reason = sl_eff, int(r["_m"]), "SL"
            break
        if hit_tg:
            if fill_tp_close:  # target touched intracandle: exit at candle CLOSE
                exit_px, exit_m, reason = cl, int(r["_m"]), "TARGET_CLOSE"
            else:
                exit_px, exit_m, reason = tgt, int(r["_m"]), "TARGET"
            break
        # no exit this candle: arm the ratchet for subsequent candles
        if trig > 0 and hi >= entry_px + trig:
            sl_eff = max(sl_eff, entry_px - rat_sl_off)
    if exit_px is None:
        eod = sub[sub["_m"] == eod_m]
        if not eod.empty:
            exit_px, exit_m, reason = float(eod.iloc[0]["Close"]), eod_m, "EOD"
        else:
            # Explicit EOD fallback: last available REAL candle at or before
            # the cutoff (candles are sorted by _m). If there is no candle
            # at all, the trade is unresolved: it is NOT added to the trade
            # list and the reason is logged — never invent an exit price.
            avail = sub[sub["_m"] <= eod_m]
            if avail.empty:
                log.append(f"{ticker}: unresolved_no_exit_candle; trade discarded")
                return None
            last = avail.iloc[-1]
            log.append(f"{ticker}: eod_candle_missing; used last available candle "
                       f"{m2t(int(last['_m']))} close as EOD fill")
            exit_px, exit_m, reason = float(last["Close"]), int(last["_m"]), "EOD_LAST_AVAILABLE"

    return {
        "date": date_str, "ticker": ticker, "expiry": meta["expiry"],
        "strike": meta["strike"], "cp": meta["cp"],
        "selection_time": m2t(first_m), "premium_915_open": open915,
        "five_open": f5["open"], "five_high": f5["high"], "five_low": f5["low"], "five_close": f5["close"],
        "breakout_time": m2t(sig_m), "breakout_close": sig_close,
        "entry_time": m2t(entry_m), "entry": entry_px, "sl": sl, "target": tgt,
        "exit_time": m2t(exit_m), "exit": exit_px, "exit_reason": reason,
        "holding_min": exit_m - entry_m,
    }


def _run_scale_out(ticker, sub, cfg, date_str, meta, f5, open915,
                   first_m, sig_m, sig_close, entry_m, entry_px, sl, tgt, log):
    """Scale-out exit: book tp1_qty at entry+tp1_points, let the remaining qty
    ride to the full target / SL / EOD. Conservative conventions identical to
    the single-leg path: gaps fill at the candle Open, intracandle exits fill
    at the candle Close, SL+TP1 in one candle -> whole position stopped first.
    """
    st = cfg["strategy"]
    q_tot = float(st["scale_qty_total"])
    q1 = float(st["scale_tp1_qty"])
    q2 = q_tot - q1
    tp1 = entry_px + float(st["scale_tp1_points"])
    eod_m = t2m(cfg["session"]["eod_time"])

    leg1_px = leg1_m = None
    exit_px = exit_m = None
    reason = None
    for _, r in sub[sub["_m"] >= entry_m].iterrows():
        lo, hi, op, cl = float(r["Low"]), float(r["High"]), float(r["Open"]), float(r["Close"])
        m = int(r["_m"])
        if leg1_px is None:
            if op <= sl:  # gap down through SL: whole position out at the open
                exit_px, exit_m, reason = op, m, "SL_GAP"
                break
            hit_sl, hit_tp1 = lo <= sl, hi >= tp1
            if hit_sl and hit_tp1:  # sequence unknown -> stop-first, whole position
                exit_px, exit_m, reason = cl, m, "SL_BOTH_IN_CANDLE"
                break
            if hit_sl:
                exit_px, exit_m, reason = cl, m, "SL_CLOSE"
                break
            if hit_tp1:  # book leg 1 at this candle's close; leg 2 continues
                leg1_px, leg1_m = cl, m
                continue
            if op >= tp1:  # gapped above TP1: book leg 1 at the open
                leg1_px, leg1_m = op, m
                continue
        else:
            if op <= sl:
                exit_px, exit_m, reason = op, m, "SL_GAP"
                break
            if op >= tgt:
                exit_px, exit_m, reason = op, m, "TARGET_GAP"
                break
            hit_sl, hit_tg = lo <= sl, hi >= tgt
            if hit_sl and hit_tg:
                exit_px, exit_m, reason = cl, m, "SL_BOTH_IN_CANDLE"
                break
            if hit_sl:
                exit_px, exit_m, reason = cl, m, "SL_CLOSE"
                break
            if hit_tg:
                exit_px, exit_m, reason = cl, m, "TARGET_CLOSE"
                break

    if exit_px is None:  # EOD: close whatever is still open
        eod = sub[sub["_m"] == eod_m]
        if not eod.empty:
            exit_px, exit_m, reason = float(eod.iloc[0]["Close"]), eod_m, "EOD"
        else:
            avail = sub[sub["_m"] <= eod_m]
            if avail.empty:
                log.append(f"{ticker}: unresolved_no_exit_candle; trade discarded")
                return None
            last = avail.iloc[-1]
            log.append(f"{ticker}: eod_candle_missing; used last available candle "
                       f"{m2t(int(last['_m']))} close as EOD fill")
            exit_px, exit_m, reason = float(last["Close"]), int(last["_m"]), "EOD_LAST_AVAILABLE"

    if leg1_px is None:
        # TP1 never hit: the whole position exits at the single final fill
        gross = (exit_px - entry_px) * q_tot
        rec = {"qty": q_tot, "scale_gross": gross,
               "scale_leg1_time": None, "scale_leg1_price": None, "scale_leg1_qty": 0}
    else:
        gross = (leg1_px - entry_px) * q1 + (exit_px - entry_px) * q2
        rec = {"qty": q_tot, "scale_gross": gross,
               "scale_leg1_time": m2t(leg1_m), "scale_leg1_price": leg1_px,
               "scale_leg1_qty": q1}

    return {
        "date": date_str, "ticker": ticker, "expiry": meta["expiry"],
        "strike": meta["strike"], "cp": meta["cp"],
        "selection_time": m2t(first_m), "premium_915_open": open915,
        "five_open": f5["open"], "five_high": f5["high"], "five_low": f5["low"], "five_close": f5["close"],
        "breakout_time": m2t(sig_m), "breakout_close": sig_close,
        "entry_time": m2t(entry_m), "entry": entry_px, "sl": sl, "target": tgt,
        "exit_time": m2t(exit_m), "exit": exit_px, "exit_reason": reason,
        "holding_min": exit_m - entry_m, **rec,
    }


# ------------------------------------------------------------------ costs / P&L

def apply_costs_and_pnl(trades, cfg):
    """
    Calculate option trade P&L without brokerage or transaction costs.

    net P&L == gross P&L exactly; all cost fields are zero.
    """
    costs_cfg = cfg.get("costs", {})
    qty = float(costs_cfg.get("qty", 1))

    if qty <= 0:
        raise ValueError("Quantity must be greater than zero.")

    for trade in trades:
        entry = float(trade["entry"])
        exit_price = float(trade["exit"])

        # scale-out trades carry a precomputed blended gross (two legs)
        gross_pnl = trade.get("scale_gross")
        if gross_pnl is None:
            gross_pnl = (exit_price - entry) * qty
        gross_pnl = float(gross_pnl)

        trade["qty"] = trade.get("qty", qty)  # scale-out trades carry their own qty
        trade["gross"] = gross_pnl
        trade["costs"] = 0.0
        trade["slippage_cost"] = 0.0
        trade["transaction_charges"] = 0.0
        trade["total_costs"] = 0.0
        trade["net"] = gross_pnl

        trade["ret_on_premium"] = (
            (exit_price - entry) / entry
            if entry > 0 else 0.0
        )

        trade["result"] = (
            "WIN" if gross_pnl > 0
            else "LOSS" if gross_pnl < 0
            else "BE"
        )

    return trades


# ------------------------------------------------------------------ engine

def run_backtest(cfg, log, progress=True):
    files = find_data_files(cfg, log)
    log.append(f"data_files_found: {len(files)}")
    trades, skips = [], {}
    day_records = []  # per-trading-day diagnostics (incl. zero-trade days)
    ticker_seen = set()
    parse_fail_samples = []
    n_parsed_ok = 0
    total_dup_rows = 0
    total_rejected_rows = 0
    t_start = _time.time()
    cur_month = None
    for i, path in enumerate(files):
        date_str = path[-12:-4]  # DDMMYYYY
        try:
            dt = datetime.strptime(date_str, "%d%m%Y")
        except ValueError:
            log.append(f"bad_filename_date: {path}")
            continue
        month_key = dt.strftime("%Y-%m")
        if progress and month_key != cur_month:
            cur_month = month_key
            print(f"[{month_key}] file {i+1}/{len(files)}  trades={len(trades)}  "
                  f"elapsed={_time.time()-t_start:.0f}s", flush=True)
        try:
            df, issues, counts = load_day(path, cfg)
        except Exception as e:
            log.append(f"{date_str}: load_exception: {e}")
            continue
        day_log = list(issues)
        total_dup_rows += counts["deduped"]
        total_rejected_rows += counts["rejected"]
        rec = {"date": dt, "trades": 0, "eligible_ce": 0, "eligible_pe": 0,
               "rows": counts["retained"], "rejected": counts["rejected"],
               "deduped": counts["deduped"]}
        if df is None or df.empty:
            rec["note"] = "; ".join(day_log)
            day_records.append(rec)
            if day_log:
                log.append(f"{date_str}: {'; '.join(day_log)}")
            continue

        # ticker parse audit over this day's unique NIFTY symbols
        for tk in df["Ticker"].unique():
            if tk not in ticker_seen:
                ticker_seen.add(tk)
                if parse_ticker(tk)[2] is None:
                    if len(parse_fail_samples) < 20:
                        parse_fail_samples.append(tk)
                else:
                    n_parsed_ok += 1

        groups = dict(tuple(df.groupby("Ticker")))
        first_m = t2m(cfg["session"]["first_time"])
        if not any(first_m in set(g["_m"]) for g in groups.values()):
            rec["note"] = "no_915_candle_day_skipped"
            day_records.append(rec)
            log.append(f"{date_str}: no_915_candle_day_skipped")
            continue

        selected, diag = select_contracts(df, cfg, day_log)
        rec["eligible_ce"], rec["eligible_pe"] = diag["eligible_ce"], diag["eligible_pe"]
        if not selected:
            rec["note"] = "; ".join(day_log)
            day_records.append(rec)
            if day_log:
                log.append(f"{date_str}: {'; '.join(day_log)}")
            continue
        for r in selected:
            sub = groups.get(r["Ticker"])
            if sub is None:
                continue
            tr = run_contract(r["Ticker"], sub, cfg, date_str,
                              {"expiry": r["expiry"], "strike": r["strike"], "cp": r["cp"]},
                              day_log)
            if tr:
                trades.append(tr)
                rec["trades"] += 1
            else:
                skips[r["Ticker"]] = skips.get(r["Ticker"], 0)
        rec["note"] = "; ".join(day_log)
        day_records.append(rec)
        if day_log:
            log.append(f"{date_str}: {'; '.join(day_log[:20])}")
    apply_costs_and_pnl(trades, cfg)

    # ---- ticker parsing / data-quality diagnostics ----
    n_days_no_eligible = sum(1 for r in day_records
                             if r["eligible_ce"] == 0 and r["eligible_pe"] == 0)
    log.append("\n=== TICKER PARSING / DATA-QUALITY DIAGNOSTICS ===")
    log.append(f"unique_nifty_tickers_seen: {len(ticker_seen)}")
    log.append(f"tickers_parsed_ok: {n_parsed_ok}")
    log.append(f"tickers_failed_parse: {len(ticker_seen) - n_parsed_ok} "
               f"examples: {parse_fail_samples}")
    log.append(f"total_rows_rejected_invalid_ohlc: {total_rejected_rows}")
    log.append(f"total_duplicate_ticker_time_rows_deduped: {total_dup_rows}")
    log.append(f"days_with_no_eligible_ce_and_pe: {n_days_no_eligible}")
    log.append(f"engine_done: trades={len(trades)} elapsed={_time.time()-t_start:.0f}s")
    return trades, day_records


# ------------------------------------------------------------------ reporting

def trades_frame(trades):
    cols = ["date", "ticker", "expiry", "strike", "cp", "selection_time", "premium_915_open",
            "five_open", "five_high", "five_low", "five_close", "breakout_time", "breakout_close",
            "entry_time", "entry", "sl", "target", "exit_time", "exit", "exit_reason",
            "holding_min", "qty", "gross", "costs", "slippage_cost", "transaction_charges",
            "total_costs", "net", "ret_on_premium", "result",
            "scale_leg1_time", "scale_leg1_price", "scale_leg1_qty"]
    if not trades:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(trades)
    for c in ("scale_leg1_time", "scale_leg1_price", "scale_leg1_qty"):
        if c not in df.columns:
            df[c] = None
    df["date"] = pd.to_datetime(df["date"], format="%d%m%Y")
    return df[cols].sort_values(["date", "entry_time", "ticker"]).reset_index(drop=True)


def all_trading_dates(cfg):
    """Dates (as datetime) for which a data file exists, i.e. valid trading days."""
    dates = []
    for f in find_data_files(cfg):
        try:
            dates.append(datetime.strptime(f[-12:-4], "%d%m%Y"))
        except ValueError:
            pass
    return sorted(dates)


def daily_summary(tr, all_dates=None, day_records=None):
    diag_cols = ["eligible_ce", "eligible_pe", "rows", "rejected", "deduped", "note"]
    if tr.empty:
        d = pd.DataFrame(columns=["date", "trades", "gross", "costs", "net", "wins", "losses",
                                  "ce_trades", "pe_trades"])
    else:
        g = tr.groupby("date")
        d = pd.DataFrame({
            "trades": g.size(),
            "gross": g["gross"].sum(),
            "costs": g["costs"].sum(),
            "net": g["net"].sum(),
            "wins": g.apply(lambda x: (x["result"] == "WIN").sum(), include_groups=False),
            "losses": g.apply(lambda x: (x["result"] == "LOSS").sum(), include_groups=False),
            "ce_trades": g.apply(lambda x: (x["cp"] == "CE").sum(), include_groups=False),
            "pe_trades": g.apply(lambda x: (x["cp"] == "PE").sum(), include_groups=False),
        }).reset_index()
    if day_records is not None:
        dd = pd.DataFrame(day_records)
        dd["date"] = pd.to_datetime(dd["date"])
        keep = ["date"] + [c for c in diag_cols if c in dd.columns]
        d = dd[keep].merge(d, on="date", how="left")
        for c in ["trades", "wins", "losses", "ce_trades", "pe_trades"]:
            if c in d.columns:
                d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0).astype(int)
        for c in ["gross", "costs", "net"]:
            if c in d.columns:
                d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
    elif all_dates is not None:
        # include zero-trade days
        full = pd.DataFrame({"date": pd.to_datetime(all_dates)})
        d = full.merge(d, on="date", how="left")
        for c in ["trades", "wins", "losses", "ce_trades", "pe_trades"]:
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0).astype(int)
        for c in ["gross", "costs", "net"]:
            d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
    d["cum_net"] = d["net"].cumsum()
    return d.sort_values("date").reset_index(drop=True)


def max_consecutive(vals, target):
    best = cur = 0
    for v in vals:
        cur = cur + 1 if v == target else 0
        best = max(best, cur)
    return best


def metrics(tr, daily):
    if tr.empty:
        zeros = {k: 0 for k in
                 ["total_days", "total_trades", "ce_trades", "pe_trades", "wins", "losses",
                  "breakeven", "max_consec_wins", "max_consec_losses", "max_drawdown"]}
        # undefined (not zero-performance) metrics are reported as NaN = N/A
        na = {k: np.nan for k in
              ["win_rate_pct", "avg_win", "avg_loss", "profit_factor",
               "expectancy_net_per_trade", "max_drawdown_pct",
               "avg_holding_min", "largest_win", "largest_loss"]}
        m = {**zeros, **na, "gross_pnl": 0.0, "net_pnl": 0.0, "total_costs": 0.0,
             "drawdown_baseline": "n/a - no trades",
             "note": "no trades generated; N/A metrics are undefined, not zero performance"}
        return m, pd.Series(dtype=float), pd.Series(dtype=float)
    eq = tr.sort_values(["date", "entry_time", "ticker"])["net"].cumsum()
    peak = eq.cummax()
    dd = (eq - peak)
    # Percentage drawdown baseline: the running peak of the equity curve.
    # Peaks at or below zero are meaningless as a denominator (equity starts
    # at 0), so those points are excluded rather than producing a bogus %.
    with np.errstate(divide="ignore", invalid="ignore"):
        dd_pct = dd / peak.where(peak > 0) * 100
    dd_pct = dd_pct.dropna()
    wins = tr[tr["result"] == "WIN"]["net"]
    losses = tr[tr["result"] == "LOSS"]["net"]
    gp = wins.sum()
    gl = -losses.sum()
    m = {
        "total_days": int(daily.shape[0]),
        "total_trades": int(tr.shape[0]),
        "ce_trades": int((tr["cp"] == "CE").sum()),
        "pe_trades": int((tr["cp"] == "PE").sum()),
        "wins": int((tr["result"] == "WIN").sum()),
        "losses": int((tr["result"] == "LOSS").sum()),
        "breakeven": int((tr["result"] == "BE").sum()),
        "win_rate_pct": round(100 * (tr["result"] == "WIN").mean(), 2),
        "gross_pnl": round(float(tr["gross"].sum()), 2),
        "net_pnl": round(float(tr["net"].sum()), 2),
        "total_costs": round(float(tr["costs"].sum()), 2),
        "avg_win": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loss": round(float(losses.mean()), 2) if len(losses) else 0.0,
        "profit_factor": round(float(gp / gl), 3) if gl > 0 else np.nan,
        "expectancy_net_per_trade": round(float(tr["net"].mean()), 3),
        "max_drawdown": round(float(dd.min()), 2),
        "max_drawdown_pct": round(float(dd_pct.min()), 2) if len(dd_pct) else 0.0,
        "drawdown_baseline": "equity = cumulative net P&L from 0, ordered by (date, entry_time, ticker); "
                             "pct DD = DD / running peak, peak<=0 excluded",
        "max_consec_wins": max_consecutive(tr.sort_values(["date", "entry_time"])["result"].tolist(), "WIN"),
        "max_consec_losses": max_consecutive(tr.sort_values(["date", "entry_time"])["result"].tolist(), "LOSS"),
        "avg_holding_min": round(float(tr["holding_min"].mean()), 2),
        "largest_win": round(float(tr["net"].max()), 2),
        "largest_loss": round(float(tr["net"].min()), 2),
    }
    return m, eq, dd


def build_report(tr, daily, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = os.path.join(BASE, "outputs")
    charts = os.path.join(outdir, "charts")
    os.makedirs(charts, exist_ok=True)
    tr = tr.sort_values(["date", "entry_time", "ticker"]).reset_index(drop=True)
    tr = tr.copy()
    tr["date"] = pd.to_datetime(tr["date"])  # no-op normally; fixes empty-frame dtype
    m, eq, dd = metrics(tr, daily)

    tr.to_csv(os.path.join(outdir, "trades.csv"), index=False)
    daily.to_csv(os.path.join(outdir, "daily_summary.csv"), index=False)

    tr["month"] = tr["date"].dt.to_period("M").astype(str)
    tr["year"] = tr["date"].dt.year
    monthly = tr.groupby("month").agg(trades=("net", "size"), gross=("gross", "sum"),
                                      costs=("costs", "sum"), net=("net", "sum")).reset_index()
    yearly = tr.groupby("year").agg(trades=("net", "size"), gross=("gross", "sum"),
                                    costs=("costs", "sum"), net=("net", "sum")).reset_index()
    by_entry = tr.groupby("entry_time").agg(trades=("net", "size"), net=("net", "sum"),
                                            win_rate=("result", lambda s: 100 * (s == "WIN").mean())).reset_index()
    by_reason = tr.groupby("exit_reason").agg(trades=("net", "size"), net=("net", "sum")).reset_index()
    by_cp = tr.groupby("cp").agg(trades=("net", "size"), net=("net", "sum"),
                                 win_rate=("result", lambda s: 100 * (s == "WIN").mean())).reset_index()
    tr["entry_hour"] = tr["entry_time"].str.slice(0, 2)
    by_hour = tr.groupby("entry_hour").agg(trades=("net", "size"),
                                           win_rate=("result", lambda s: 100 * (s == "WIN").mean()),
                                           net=("net", "sum")).reset_index()

    # charts
    plt.figure(figsize=(10, 5)); plt.plot(tr["date"], eq); plt.title("Cumulative Net P&L")
    plt.xlabel("Date"); plt.ylabel("Net P&L (points x qty)"); plt.tight_layout()
    plt.savefig(os.path.join(charts, "01_cumulative_net_pnl.png")); plt.close()

    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(tr["date"], eq); ax[0].set_title("Equity curve (cumulative net P&L)")
    ax[1].fill_between(tr["date"], dd, 0); ax[1].set_title("Drawdown")
    plt.tight_layout(); plt.savefig(os.path.join(charts, "02_equity_drawdown.png")); plt.close()

    plt.figure(figsize=(10, 5)); plt.bar(monthly["month"], monthly["net"])
    plt.title("Monthly Net P&L"); plt.xticks(rotation=90); plt.tight_layout()
    plt.savefig(os.path.join(charts, "03_monthly_pnl.png")); plt.close()

    plt.figure(figsize=(6, 4)); plt.bar(by_cp["cp"], by_cp["net"])
    plt.title("Net P&L: CE vs PE"); plt.tight_layout()
    plt.savefig(os.path.join(charts, "04_ce_vs_pe.png")); plt.close()

    plt.figure(figsize=(7, 4)); plt.bar(by_hour["entry_hour"], by_hour["win_rate"])
    plt.title("Win rate by entry-hour bucket"); plt.xlabel("entry hour"); plt.ylabel("win %")
    plt.tight_layout(); plt.savefig(os.path.join(charts, "05_win_rate_by_entry_hour.png")); plt.close()

    plt.figure(figsize=(8, 4)); plt.hist(tr["ret_on_premium"].dropna(), bins=50)
    plt.title("Return on premium distribution (gross)"); plt.tight_layout()
    plt.savefig(os.path.join(charts, "06_return_distribution.png")); plt.close()

    plt.figure(figsize=(7, 4)); plt.bar(by_reason["exit_reason"], by_reason["trades"])
    plt.title("Exit reason counts"); plt.tight_layout()
    plt.savefig(os.path.join(charts, "07_exit_reasons.png")); plt.close()

    # excel
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active; ws.title = "dashboard"
    ws.append(["metric", "value"])
    for k, v in m.items():
        ws.append([k, "N/A" if isinstance(v, float) and np.isnan(v) else v])
    ws.append(["cost_model", "NONE - net P&L equals gross P&L; all cost fields are zero"])
    ws.append(["cost_impact", 0.0])

    def add_df(name, df):
        w = wb.create_sheet(name)
        w.append(list(df.columns))
        for row in df.itertuples(index=False):
            w.append(list(row))
    add_df("trades", tr.drop(columns=["month", "year", "entry_hour"]))
    add_df("daily", daily)
    add_df("monthly", monthly)
    add_df("yearly", yearly)
    add_df("by_entry_time", by_entry)
    add_df("exit_reasons", by_reason)
    add_df("ce_pe", by_cp)
    wb.save(os.path.join(outdir, "report.xlsx"))
    return m, monthly, yearly


# ------------------------------------------------------------------ validation

def validate(tr, cfg, log):
    """Re-check sampled trades against raw CSVs."""
    log.append("\n=== MANUAL VALIDATION (trades re-verified against raw CSVs) ===")

    # global structural checks (not just on samples)
    dup_trades = tr.duplicated(subset=["date", "ticker"]).sum()
    log.append(f"duplicate_(date,ticker)_trades: {int(dup_trades)} "
               f"-> {'PASS' if dup_trades == 0 else 'FAIL'}")
    bad_seq = (pd.to_datetime(tr["exit_time"].str.slice(0, 5).map(
        lambda s: f"2000-01-01 {s}:00"), errors="coerce")
        < pd.to_datetime(tr["entry_time"].str.slice(0, 5).map(
        lambda s: f"2000-01-01 {s}:00"), errors="coerce")).sum()
    log.append(f"trades_with_exit_before_entry: {int(bad_seq)} -> {'PASS' if bad_seq == 0 else 'FAIL'}")
    cost_bad = ((tr["costs"] != 0) | (tr["net"] != tr["gross"])).sum()
    log.append(f"trades_with_nonzero_costs_or_net!=gross: {int(cost_bad)} "
               f"-> {'PASS' if cost_bad == 0 else 'FAIL'}")

    raw = {}
    def get_raw(date_str, ticker):
        key = (date_str, ticker)
        if key not in raw:
            from datetime import datetime as _dt
            dt = _dt.strptime(date_str, "%d%m%Y")
            path = None
            root = os.path.abspath(os.path.join(BASE, cfg["data"]["root_dir"]))
            for f in glob.glob(os.path.join(root, str(dt.year), "**",
                                            f"GFDLNFO_OPTIONS_{date_str}.csv"), recursive=True):
                path = f
                break
            if path is None:
                raw[key] = None
            else:
                df = pd.read_csv(path, usecols=cfg["data"]["usecols"])
                df = df[df["Ticker"] == ticker]
                raw[key] = df
        return raw[key]

    picks = {}
    def pick(label, mask):
        sel = tr[mask]
        if len(sel) and label not in picks:
            picks[label] = sel.iloc[0]

    pick("winner", tr["result"] == "WIN")
    pick("loser", tr["result"] == "LOSS")
    pick("gap_through_sl", tr["exit_reason"] == "SL_GAP")
    both = tr[tr["exit_reason"] == "SL_BOTH_IN_CANDLE"]
    pick("both_sl_and_target_in_one_candle", tr["exit_reason"] == "SL_BOTH_IN_CANDLE")
    pick("eod_exit", tr["exit_reason"] == "EOD")
    # add a few random
    for _, r in tr.sample(min(6, len(tr)), random_state=1).iterrows():
        pick(f"random_{len(picks)}", tr.index == r.name)

    n_ok = 0
    for label, r in picks.items():
        date_str = r["date"].strftime("%d%m%Y")
        df = get_raw(date_str, r["ticker"])
        if df is None or df.empty:
            log.append(f"[{label}] {r['ticker']} {date_str}: RAW DATA NOT FOUND - cannot verify")
            continue
        checks = []
        t2mi = lambda t: int(t[:2]) * 60 + int(t[3:5])
        ent = df[df["Time"] == r["entry_time"]]
        checks.append(("entry_candle_exists_in_raw", len(ent) > 0))
        checks.append(("entry_price==next_candle_open", len(ent) > 0 and abs(float(ent.iloc[0]["Open"]) - r["entry"]) < 1e-9))
        # selection rule re-verified against raw: 9:15 candle open in [90, 100]
        c915 = df[df["Time"] == cfg["session"]["first_time"]]
        checks.append(("premium_915_open_in_90_100", len(c915) > 0 and
                       cfg["strategy"]["premium_min"] <= float(c915.iloc[0]["Open"]) <= cfg["strategy"]["premium_max"]))
        sl_pts = cfg["strategy"]["sl_points"]
        tp_pts = cfg["strategy"]["target_points"]
        checks.append((f"sl==entry-{sl_pts}", abs(r["sl"] - (r["entry"] - sl_pts)) < 1e-9))
        checks.append((f"target==entry+{tp_pts}", abs(r["target"] - (r["entry"] + tp_pts)) < 1e-9))
        checks.append(("entry_time>breakout_time", t2mi(r["entry_time"]) > t2mi(r["breakout_time"])))
        checks.append(("entry_time>=09:21", t2mi(r["entry_time"]) >= t2mi("09:21:59")))
        checks.append(("exit_time>=entry_time", t2mi(r["exit_time"]) >= t2mi(r["entry_time"])))
        bo = df[(df["Time"] == r["breakout_time"])]
        checks.append(("breakout_candle_exists_in_raw", len(bo) > 0))
        checks.append(("breakout_close>5m_high", len(bo) > 0 and float(bo.iloc[0]["Close"]) > r["five_high"]))
        f5ok = True
        win5 = df[(df["Time"] >= "09:15:59") & (df["Time"] <= "09:19:59")]
        if len(win5) >= 5:
            f5ok = (abs(float(win5["High"].max()) - r["five_high"]) < 1e-9 and
                    abs(float(win5.iloc[-1]["Close"]) - r["five_close"]) < 1e-9 and
                    abs(float(win5.iloc[0]["Open"]) - r["five_open"]) < 1e-9)
        checks.append(("5m_ohlc_matches_raw", f5ok))
        ex = df[df["Time"] == r["exit_time"]]
        checks.append(("exit_candle_exists_in_raw", len(ex) > 0))
        exok = len(ex) > 0  # a missing exit candle must FAIL, not auto-pass
        if len(ex):
            er = ex.iloc[0]
            if r["exit_reason"] == "SL":
                exok = float(er["Low"]) <= r["sl"] and abs(r["exit"] - r["sl"]) < 1e-9
            elif r["exit_reason"] == "SL_CLOSE":
                # SL touched intracandle -> exit at THIS candle's close
                exok = float(er["Low"]) <= r["sl"] and abs(float(er["Close"]) - r["exit"]) < 1e-9
            elif r["exit_reason"] == "SL_BOTH_IN_CANDLE":
                exok = float(er["Low"]) <= r["sl"]
                if cfg["strategy"].get("sl_fill", "close") == "close":
                    exok = exok and abs(float(er["Close"]) - r["exit"]) < 1e-9
                else:
                    exok = exok and abs(r["exit"] - r["sl"]) < 1e-9
            elif r["exit_reason"] == "TARGET":
                exok = float(er["High"]) >= r["target"] and abs(r["exit"] - r["target"]) < 1e-9
            elif r["exit_reason"] == "TARGET_CLOSE":
                # target achieved intracandle -> exit at THIS candle's close
                exok = float(er["High"]) >= r["target"] and abs(float(er["Close"]) - r["exit"]) < 1e-9
            elif r["exit_reason"] == "SL_GAP":
                exok = float(er["Open"]) <= r["sl"] and abs(float(er["Open"]) - r["exit"]) < 1e-9
            elif r["exit_reason"] == "TARGET_GAP":
                exok = float(er["Open"]) >= r["target"] and abs(float(er["Open"]) - r["exit"]) < 1e-9
            elif r["exit_reason"] == "EOD":
                exok = abs(float(er["Close"]) - r["exit"]) < 1e-9
            elif r["exit_reason"] == "EOD_LAST_AVAILABLE":
                # exit must equal the Close of the exact last raw candle at/before 15:15:59
                avail = df[df["Time"] <= cfg["session"]["eod_time"]]
                exok = (len(avail) > 0 and
                        avail.iloc[-1]["Time"] == r["exit_time"] and
                        abs(float(avail.iloc[-1]["Close"]) - r["exit"]) < 1e-9)
        checks.append(("exit_consistent_with_raw", bool(exok)))
        checks.append(("all_cost_fields_zero", all(float(r[c]) == 0.0
                                                   for c in ("costs", "slippage_cost",
                                                             "transaction_charges", "total_costs"))))
        checks.append(("net==gross", abs(r["net"] - r["gross"]) < 1e-9))
        pnl_ok = abs((r["exit"] - r["entry"]) * r["qty"] - r["gross"]) < 1e-6
        checks.append(("gross_pnl_reconciles", pnl_ok))
        allok = all(c for _, c in checks)
        n_ok += allok
        failed = [n for n, c in checks if not c]
        log.append(f"[{label}] {r['ticker']} {date_str} exit={r['exit_reason']} "
                   f"entry={r['entry_time']}@{r['entry']} exit={r['exit_time']}@{r['exit']} "
                   f"-> {'PASS' if allok else 'FAIL: ' + ', '.join(failed)}")
    # ---- opening 5-minute candle sample audit (independent recomputation) ----
    log.append("\n=== OPENING 5-MIN CANDLE SAMPLE AUDIT (recomputed from raw CSV) ===")
    for _, r in tr.head(3).iterrows():
        date_str = r["date"].strftime("%d%m%Y")
        df = get_raw(date_str, r["ticker"])
        if df is None or df.empty:
            log.append(f"{r['ticker']} {date_str}: RAW DATA NOT FOUND - cannot audit 5m candle")
            continue
        rows = df[(df["Time"] >= "09:15:59") & (df["Time"] <= "09:19:59")].sort_values("Time")
        log.append(f"{r['ticker']} {date_str}: reported 5m "
                   f"O={r['five_open']} H={r['five_high']} L={r['five_low']} C={r['five_close']}")
        for _, rr in rows.iterrows():
            log.append(f"    src {rr['Time']}  O={rr['Open']}  H={rr['High']}  L={rr['Low']}  C={rr['Close']}")
        if len(rows) == 5:
            rec = {"open": float(rows.iloc[0]["Open"]),
                   "high": float(rows["High"].max()),
                   "low": float(rows["Low"].min()),
                   "close": float(rows.iloc[-1]["Close"])}
            ok = (len(rows["Time"].unique()) == 5 and
                  abs(rec["open"] - r["five_open"]) < 1e-9 and
                  abs(rec["high"] - r["five_high"]) < 1e-9 and
                  abs(rec["low"] - r["five_low"]) < 1e-9 and
                  abs(rec["close"] - r["five_close"]) < 1e-9)
            log.append(f"    recomputed O={rec['open']} H={rec['high']} L={rec['low']} C={rec['close']} "
                       f"-> {'MATCH' if ok else 'MISMATCH'}")
        else:
            log.append(f"    WARNING: expected 5 constituent rows, found {len(rows)}")

    if len(both) == 0:
        log.append("[note] no both-SL-and-target-in-one-candle trade occurred in the dataset")
    log.append(f"validation: {n_ok}/{len(picks)} sampled trades passed all checks")

    # reconciliation trades/daily/monthly
    tr_net = float(tr["net"].sum())
    d_net = float(daily_summary(tr)["net"].sum())
    tr["month"] = tr["date"].dt.to_period("M").astype(str)
    m_net = float(tr.groupby("month")["net"].sum().sum())
    log.append(f"reconciliation: trades_net={tr_net:.2f} daily_net={d_net:.2f} monthly_net={m_net:.2f} "
               f"-> {'PASS' if abs(tr_net - d_net) < 1e-6 and abs(tr_net - m_net) < 1e-6 else 'FAIL'}")


def main():
    cfg = load_config()
    validate_config(cfg)
    log = [f"run_at: {datetime.now().isoformat()}",
           f"config: {json.dumps(cfg, default=str)[:500]}"]
    trades, day_records = run_backtest(cfg, log)
    os.makedirs(os.path.join(BASE, "outputs"), exist_ok=True)
    tr = trades_frame(trades)
    daily = daily_summary(tr, all_dates=all_trading_dates(cfg), day_records=day_records)
    m, monthly, yearly = build_report(tr, daily, cfg)
    if not tr.empty:
        validate(tr, cfg, log)
    else:
        log.append("validation: NO TRADES generated; skipped trade-level validation")
    with open(os.path.join(BASE, "outputs", "validation_log.txt"), "w") as f:
        f.write("\n".join(log))
    print("\n=== METRICS ===")
    for k, v in m.items():
        print(f"{k}: {v}")
    print("yearly:", yearly.to_dict("records"))
    print("outputs:", os.path.join(BASE, "outputs"))


if __name__ == "__main__":
    main()
