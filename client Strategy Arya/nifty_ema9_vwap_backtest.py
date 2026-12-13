#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
 EMA 9 + VWAP CROSSOVER — NIFTY ATM CE/PE OPTIONS BACKTEST  (v2, hardened)
================================================================================

STRATEGY (unchanged, non-negotiable):
  BULLISH -> Buy ATM CE: prev Close <= prev EMA9 AND <= prev VWAP;
             current completed Close > EMA9 AND > VWAP.
  BEARISH -> Buy ATM PE: exact reverse.
  Entry: OPEN of the immediately following candle.
  CE SL = signal candle LOW; PE SL = signal candle HIGH (SPOT-based, fixed).
  Square-off 15:15 IST. One position at a time. No targets/trailing/indicator
  exits. Long options only. Intraday only.

DATA SEMANTICS (verified against the files):
  * Spot: 5-minute candles labelled by OPEN time; candle t covers [t, t+5min).
  * Options: GFDL ~1-minute OHLC candles labelled by CLOSE time (seconds :59);
    candle labelled t+0:59 covers [t, t+1min) and its OPEN is the price at t.
    They are candles, NOT ticks.
  * Therefore "first option candle with label >= T" is exactly the candle whose
    interval starts at T, usable with open price at T.
  * Option daily files exist under TWO prefixes: GFDLNFO_OPTIONS_DDMMYYYY.csv
    and GFDLNFO_BACKADJUSTED_DDMMYYYY.csv (2021 + part of 2022). Both are indexed.
  * Time column is NOT zero-padded in BACKADJUSTED files ("9:22:59").
  * Spot VWAP is missing for 2018-2020 (and mostly 2021-2022). NO signals can
    be generated there; this is a data limitation, reported, not repaired.

CONSERVATIVE EXECUTION ASSUMPTIONS (documented, flagged per trade):
  * Intrabar SL with 5-min spot: exact event order unknown. On a stop candle
    the exit uses the first option candle at/after the stop candle OPEN ->
    warning CONSERVATIVE_INTRABAR_SL. Genuine gap-through (open beyond SL)
    is distinguished -> warning GAP_THROUGH_SL.
  * Entry-candle SL: the entry candle itself is monitored for the SL after
    entry (fixed bug: entry candle was previously skipped for exits).
  * Same-candle SL+square-off: SL is applied first (never the more profitable
    outcome) -> warning CONFLICT_SL_SQ_SAME_CANDLE.
  * No valid option price at the required exit time -> trade status UNRESOLVED
    with the trigger timestamp recorded. Unresolved trades are EXCLUDED from
    realized P&L and reported separately. NO last-tick-of-day fallback, no
    synthetic fills, zero-priced candles never used.

CONTRACT SELECTION:
  * ATM = nearest listed strike of the nearest expiry >= trade date (expiry
    rule NEAREST_EXPIRY_GTE_TRADE_DATE), using entry-candle-open spot and only
    that day's listed contracts. Equidistant strikes resolve UP (round-half-up,
    documented). Entry requires a valid (>0) opening price in the candle at the
    entry timestamp; otherwise the trade is SKIPPED with an explicit reason.

COSTS / QUANTITY:
  * 1 lot per trade (lot schedule in CONFIG). Slippage 1.0 pt per side.
    Brokerage Rs 20/order (x2), STT 0.1% on sell, exchange 0.05% both sides,
    GST 18% on (brokerage+txn), stamp 0.03% on buy.

RUN:
  python nifty_ema9_vwap_backtest.py                         # full configured range
  python nifty_ema9_vwap_backtest.py --start 2025-01-01 --end 2025-02-28
  python nifty_ema9_vwap_backtest.py --limit-days 20         # smoke test
================================================================================
"""

import argparse
import datetime as dt
import json
import os
import pickle
import re
import sys
import time

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# CONFIGURATION
# --------------------------------------------------------------------------- #
CONFIG = {
    "spot_parquet": "spot_5m.parquet",
    "option_data_root": "E:/option data",
    "output_dir": "output",
    "start_date": "2019-01-01",
    "end_date": "2026-10-09",
    "square_off_time": "15:15",          # IST, intraday square-off
    "last_entry_time": "15:00",          # no fresh entry at/after this time
    # Entry rule:
    #   CROSSOVER   - fresh cross: PREV close on one side of BOTH lines, current
    #                 close on the other side (original documented strategy).
    #   CONTINUATION- signal candle = the candle that CLOSED on one side of both
    #                 lines (PE: close < EMA9 AND < VWAP; CE: close > both);
    #                 entry at the NEXT candle open. No crossover confirmation.
    "signal_rule": "CONTINUATION",
    "expiry_rule": "NEAREST_EXPIRY_GTE_TRADE_DATE",
    "slippage_points": 1.0,
    # margin assumed blocked per lot for the SOLD leg (approximation; used for
    # capital-utilization / return-on-capital reporting only, not for fills)
    "short_leg_margin_per_lot": 150000.0,
    "costs": {
        "brokerage_per_order": 20.0,
        "stt_pct": 0.001,
        "exchange_txn_pct": 0.0005,
        "gst_pct": 0.18,
        "stamp_duty_pct_buy": 0.0003,
    },
    "lot_sizes": [
        {"from": "2019-01-01", "to": "2024-11-20", "lot": 75},
        {"from": "2024-11-21", "to": "2026-12-31", "lot": 25},
    ],
}

MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
          "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}
TICKER_RE = re.compile(r"^NIFTY(\d{2})([A-Z]{3})(\d{2})(\d+)(CE|PE)\.NFO$")
FILE_RE = re.compile(r"GFDLNFO_(?:OPTIONS|BACKADJUSTED)_(\d{2})(\d{2})(\d{4})\.csv$",
                     re.IGNORECASE)
INDEX_CACHE = "option_index_v2.pkl"   # v2: new filename -> stale v1 cache never reused


def lot_size_for(date_str):
    d = str(date_str)[:10]
    for rule in CONFIG["lot_sizes"]:
        if rule["from"] <= d <= rule["to"]:
            return rule["lot"]
    return CONFIG["lot_sizes"][-1]["lot"]


# --------------------------------------------------------------------------- #
# PHASE 2/3 — OPTION DATA INDEX, PARSING, ATM SELECTION
# --------------------------------------------------------------------------- #
def index_option_files(root, cache_path=INDEX_CACHE):
    """trade date (YYYY-MM-DD) -> CSV path, for BOTH file prefixes."""
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    idx = {}
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            m = FILE_RE.search(fn)
            if not m:
                continue
            dd, mm, yyyy = m.groups()
            try:
                d = dt.date(int(yyyy), int(mm), int(dd)).isoformat()
            except ValueError:
                continue
            idx[d] = os.path.join(dirpath, fn)
    with open(cache_path, "wb") as f:
        pickle.dump(idx, f)
    return idx


def parse_ticker(t):
    """NIFTY06FEB2522450PE.NFO -> (datetime.date expiry, int strike, 'PE')."""
    m = TICKER_RE.match(str(t))
    if not m:
        return None
    dd, mon, yy, strike, cp = m.groups()
    if mon not in MONTHS:
        return None
    try:
        return dt.date(2000 + int(yy), MONTHS[mon], int(dd)), int(strike), cp
    except ValueError:
        return None


def load_day(path, trade_date):
    """One day's option CSV -> NIFTY index-option 1-min candles only.
    Columns: Ticker, Open, High, Low, Close, expiry, strike, cp, ts (the
    candle CLOSE timestamp, :59 seconds)."""
    df = pd.read_csv(path, usecols=["Ticker", "Time", "Open", "High", "Low", "Close"],
                     dtype={"Ticker": str, "Time": str})
    df = df[df["Ticker"].str.match(TICKER_RE, na=False)]
    if df.empty:
        return df
    parsed = df["Ticker"].map(parse_ticker)
    df["expiry"] = parsed.map(lambda x: x[0] if x else None)
    df["strike"] = parsed.map(lambda x: x[1] if x else None)
    df["cp"] = parsed.map(lambda x: x[2] if x else None)
    df = df.dropna(subset=["expiry"])
    parts = df["Time"].str.split(":", expand=True).astype(int)  # handles "9:22:59"
    d = dt.date.fromisoformat(trade_date)
    df["ts"] = [dt.datetime(d.year, d.month, d.day, h, m, s)
                for h, m, s in parts.itertuples(index=False)]
    return df


def open_price_at(day_df, ticker, t):
    """OPEN price of the option candle covering the minute starting at t
    (first candle with close-label >= t), if that candle starts within
    [t, t+1min) and has a valid (>0) open. Returns (ts, price) or None."""
    if day_df is None or day_df.empty:
        return None
    sub = day_df[(day_df["Ticker"] == ticker) & (day_df["ts"] >= t) &
                 (day_df["ts"] < t + pd.Timedelta(minutes=1))]
    if sub.empty:
        return None
    r = sub.sort_values("ts").iloc[0]
    px = float(r["Open"])
    if not np.isfinite(px) or px <= 0:
        return None
    return r["ts"], px


def next_valid_open(day_df, ticker, t):
    """First valid (>0) OPEN at/after t (any candle). Returns (ts, price) or None."""
    if day_df is None or day_df.empty:
        return None
    sub = day_df[(day_df["Ticker"] == ticker) & (day_df["ts"] >= t) & (day_df["Open"] > 0)]
    if sub.empty:
        return None
    r = sub.sort_values("ts").iloc[0]
    return r["ts"], float(r["Open"])


def select_atm(day_df, side, spot_price, trade_date):
    """Nearest expiry >= trade date (among listed contracts), then nearest
    listed strike to spot (equidistant -> round UP). Returns
    (symbol, strike, expiry_iso, reason_if_failed_tuple)."""
    if day_df is None or day_df.empty:
        return None, None, None, "NO_OPTION_DATA"
    sub = day_df[day_df["cp"] == side]
    if sub.empty:
        return None, None, None, "NO_VALID_EXPIRY"
    td = dt.date.fromisoformat(trade_date)
    expiries = sorted({e for e in sub["expiry"].unique() if e >= td})
    if not expiries:
        return None, None, None, "NO_VALID_EXPIRY"
    expiry = expiries[0]
    strikes = np.sort(sub.loc[sub["expiry"] == expiry, "strike"].unique())
    if len(strikes) == 0:
        return None, None, None, "NO_ELIGIBLE_STRIKE"
    # nearest listed strike; equidistant -> higher strike (round-half-up, documented)
    idx = int(np.argmin(np.abs(strikes - spot_price)))
    best = strikes[idx]
    if idx + 1 < len(strikes) and abs(strikes[idx + 1] - spot_price) == abs(best - spot_price):
        best = strikes[idx + 1]  # tie -> higher strike
    sym = f"NIFTY{expiry.strftime('%d%b%y').upper()}{int(best)}{side}.NFO"
    return sym, int(best), expiry.isoformat(), None


# --------------------------------------------------------------------------- #
# SIGNALS (completed candles only; previous candle = previous completed candle
# of the SAME session — the previous close is the day-anchored reference)
# --------------------------------------------------------------------------- #
def signal_conditions_ok(direction, close, ema9, vwap, prev_close, prev_ema9,
                         prev_vwap, rule=None):
    """Check one signal-candidate row against the configured rule.
    For CROSSOVER the 'current' values are the candidate candle and the
    'prev' values its preceding candle. For CONTINUATION only the candidate
    candle's own close vs its own indicators matters."""
    rule = rule or CONFIG["signal_rule"]
    if rule == "CONTINUATION":
        if direction == "BULLISH":
            return close > ema9 and close > vwap
        return close < ema9 and close < vwap
    if direction == "BULLISH":
        return (prev_close <= prev_ema9 and prev_close <= prev_vwap and
                close > ema9 and close > vwap)
    return (prev_close >= prev_ema9 and prev_close >= prev_vwap and
            close < ema9 and close < vwap)


def generate_signals(spot, rule=None):
    if spot is None or len(spot) == 0:
        return pd.DataFrame(columns=["signal_time", "date", "direction", "open",
                                     "high", "low", "close", "ema9", "vwap",
                                     "prev_close", "prev_ema9", "prev_vwap",
                                     "signal_row", "signal_key"])
    rule = rule or CONFIG["signal_rule"]
    df = spot.sort_values("Datetime").reset_index(drop=True)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    c, e, v = df["Close"], df["EMA_9"], df["VWAP"]
    pc, pe, pv = c.shift(1), e.shift(1), v.shift(1)
    same_day = pd.Series(df["Datetime"].dt.date.values[1:] ==
                         df["Datetime"].dt.date.values[:-1], index=df.index[1:])
    same_day = same_day.reindex(df.index, fill_value=False)
    if rule == "CONTINUATION":
        # signal candle = candle that closed beyond BOTH lines; entry next open.
        # Only the candle's own indicators are required, so the day's first
        # candle is also eligible.
        valid = e.notna() & v.notna()
        bullish = valid & (c > e) & (c > v)
        bearish = valid & (c < e) & (c < v)
    else:
        valid = e.notna() & v.notna() & pe.notna() & pv.notna() & same_day
        bullish = valid & (pc <= pe) & (pc <= pv) & (c > e) & (c > v)
        bearish = valid & (pc >= pe) & (pc >= pv) & (c < e) & (c < v)

    rows = []
    for i in df.index[bullish.fillna(False)]:
        rows.append(_sig_row(df, i, "BULLISH"))
    for i in df.index[bearish.fillna(False)]:
        rows.append(_sig_row(df, i, "BEARISH"))
    sig = pd.DataFrame(rows)
    if len(sig):
        sig = sig.sort_values("signal_time").reset_index(drop=True)
        sig["signal_key"] = sig["signal_time"].astype(str) + "|" + sig["direction"]
    else:
        sig["signal_key"] = []
    return sig


def _sig_row(df, i, direction):
    r = df.loc[i]
    p = df.loc[i - 1] if i > 0 else None
    return {
        "signal_time": r["Datetime"], "date": str(r["Datetime"])[:10],
        "direction": direction,
        "open": r["Open"], "high": r["High"], "low": r["Low"], "close": r["Close"],
        "ema9": r["EMA_9"], "vwap": r["VWAP"],
        "prev_close": p["Close"] if p is not None else np.nan,
        "prev_ema9": p["EMA_9"] if p is not None else np.nan,
        "prev_vwap": p["VWAP"] if p is not None else np.nan,
        "signal_row": int(i),
    }


# --------------------------------------------------------------------------- #
# PHASE 4/5/6 — COMBO ENTRY, SPOT SL, SQUARE-OFF, REVERSE-SIGNAL EXIT
#
# Trade structure (per user instruction):
#   BUY side (close above both) -> BUY ATM CE + SELL ATM PE
#   SELL side (close below both) -> BUY ATM PE + SELL ATM CE
# Each leg is selected independently ATM at the entry candle's spot open.
# Exits close BOTH legs: spot-based SL, 15:15 square-off, or a reverse signal
# (exit at the reverse signal candle's CLOSE price). A reverse signal also
# acts as a fresh entry signal, so the opposite combo opens at the next
# candle's open (normal next-candle-open entry rule).
# --------------------------------------------------------------------------- #
def close_price_at(day_df, ticker, t):
    """CLOSE price of the option candle covering the minute starting at t
    (label in [t, t+1min)). Returns (ts, close) or None if invalid."""
    if day_df is None or day_df.empty:
        return None
    sub = day_df[(day_df["Ticker"] == ticker) & (day_df["ts"] >= t) &
                 (day_df["ts"] < t + pd.Timedelta(minutes=1))]
    if sub.empty:
        return None
    r = sub.sort_values("ts").iloc[-1]
    px = float(r["Close"])
    if not np.isfinite(px) or px <= 0:
        return None
    return r["ts"], px


def _leg_entry(day_opt, side, action, spot_open, date, entry_ts):
    """Select one leg and get its entry fill. action is 'BUY' or 'SELL'.
    Returns dict or (None, reason)."""
    symbol, strike, expiry, err = select_atm(day_opt, side, spot_open, date)
    if symbol is None:
        return None, f"ATM_SELECTION_FAILED:{err}"
    fill = open_price_at(day_opt, symbol, entry_ts)
    if fill is None:
        return None, ("CONTRACT_NOT_AVAILABLE_AT_ENTRY" if
                      (day_opt["Ticker"] == symbol).any() else "NO_VALID_ENTRY_OPEN")
    ts, raw = fill
    slip = CONFIG["slippage_points"]
    px = raw + slip if action == "BUY" else max(raw - slip, 0.0)
    return {"symbol": symbol, "strike": strike, "expiry": expiry,
            "ts": ts, "raw": raw, "px": px}, None


def _try_enter(s, entry_candle, entry_ts, day_opt, date, last_entry_ts):
    """Combo entry at the OPEN of the candle after the signal candle.
    BOTH legs must be executable, otherwise no trade (no partial fills).
    Returns (trade_dict, position_dict) or (None, skip_dict)."""
    if entry_ts > last_entry_ts:
        return None, {"status": "SKIPPED", "reason": "ENTRY_AFTER_LAST_ENTRY_TIME"}
    buy_side = "CE" if s["direction"] == "BULLISH" else "PE"
    sell_side = "PE" if buy_side == "CE" else "CE"
    sl = float(s["low"]) if buy_side == "CE" else float(s["high"])
    spot_open = float(entry_candle["Open"])
    # signal-based SL sanity at entry (gap beyond SL -> invalid, SL never changed)
    if buy_side == "CE" and spot_open < sl:
        return None, {"status": "INVALID", "reason": "ENTRY_GAP_BEYOND_SIGNAL_SL"}
    if buy_side == "PE" and spot_open > sl:
        return None, {"status": "INVALID", "reason": "ENTRY_GAP_BEYOND_SIGNAL_SL"}

    leg_buy, err = _leg_entry(day_opt, buy_side, "BUY", spot_open, date, entry_ts)
    if leg_buy is None:
        return None, {"status": "SKIPPED", "reason": f"BUY_LEG_{err}"}
    leg_sell, err = _leg_entry(day_opt, sell_side, "SELL", spot_open, date, entry_ts)
    if leg_sell is None:
        return None, {"status": "SKIPPED", "reason": f"SELL_LEG_{err}"}

    lot = lot_size_for(date)
    trade = {
        "trade_id": "", "date": date, "direction": s["direction"],
        "side": buy_side,                       # bought-option side
        "signal_time": s["signal_time"],
        "signal_open": s["open"], "signal_high": s["high"], "signal_low": s["low"],
        "signal_close": s["close"], "signal_ema9": s["ema9"], "signal_vwap": s["vwap"],
        "prev_close": s["prev_close"], "prev_ema9": s["prev_ema9"],
        "prev_vwap": s["prev_vwap"],
        # bought leg
        "symbol": leg_buy["symbol"], "strike": leg_buy["strike"],
        "expiry": leg_buy["expiry"],
        "entry_time": leg_buy["ts"], "spot_at_entry": spot_open,
        "option_entry_raw": leg_buy["raw"], "option_entry": leg_buy["px"],
        # sold leg
        "sell_symbol": leg_sell["symbol"], "sell_strike": leg_sell["strike"],
        "sell_expiry": leg_sell["expiry"],
        "sell_entry_time": leg_sell["ts"],
        "sell_entry_raw": leg_sell["raw"], "sell_entry": leg_sell["px"],
        "sl": sl, "qty": lot, "lot_size": lot,
        "status": "OPEN", "warnings": "",
    }
    pos = {"side": buy_side, "sl": sl, "entry_i": s["_entry_i"],
           "_entry_ts": None,
           "buy_symbol": leg_buy["symbol"], "sell_symbol": leg_sell["symbol"]}
    return trade, pos


def _exit_both_legs(pos, day_opt, t, get_px, warning):
    """Build an exit event closing both legs at time t using get_px(symbol, t).
    Returns exit-event dict (possibly unresolved)."""
    b = get_px(pos["buy_symbol"], t)
    s_ = get_px(pos["sell_symbol"], t)
    if b is None or s_ is None:
        return {"reason": None, "unresolved": True, "trigger_ts": t,
                "warning": warning + ";NO_EXECUTABLE_PRICE"}
    return {"reason": None, "unresolved": False, "exit_ts": b[0],
            "buy_raw": b[1], "sell_raw": s_[1],
            "warning": warning + ("" if b[0] == s_[0] else ";LEGS_FILLED_AT_DIFFERENT_CANDLES")}


def _check_exit(pos, candles, i, ts, day_opt, so_ts):
    """Stop on candle i (incl. entry candle) and 15:15 square-off; closes BOTH
    legs. Conservative: on the square-off candle the SL is checked first."""
    sl = pos["sl"]
    is_ce = pos["side"] == "CE"
    out = None
    if ts >= pos["_entry_ts"]:
        gap = (float(candles[i]["Open"]) <= sl) if is_ce else (float(candles[i]["Open"]) >= sl)
        breach = (float(candles[i]["Low"]) <= sl) if is_ce else (float(candles[i]["High"]) >= sl)
        if gap or breach:
            warn = "GAP_THROUGH_SL" if gap else "CONSERVATIVE_INTRABAR_SL"
            if ts >= so_ts:
                warn += ";CONFLICT_SL_SQ_SAME_CANDLE"
            out = _exit_both_legs(pos, day_opt, ts, next_valid_open, warn)
            out["reason"] = "SPOT_SL"
    if out is None and ts >= so_ts:
        out = _exit_both_legs(pos, day_opt, so_ts,
                              lambda sym, t: open_price_at(day_opt, sym, t) or
                              next_valid_open(day_opt, sym, t),
                              "SQ_OFF_NEXT_VALID_CANDLE")
        out["reason"] = "INTRADAY_SQUARE_OFF"
        if out["unresolved"]:
            out["warning"] = "NO_EXECUTABLE_PRICE"
    return out


def _reverse_exit(pos, day_opt, sig_candle_open_ts):
    """Exit both legs at the reverse signal candle's CLOSE price. The reverse
    candle covers [T, T+5); its close executes at T+5, given by the CLOSE of
    the last 1-min option candle inside it (label T+4:59)."""
    t = sig_candle_open_ts + pd.Timedelta(minutes=4)
    out = _exit_both_legs(pos, day_opt, t, close_price_at, "REVERSE_SIGNAL_EXIT")
    out["reason"] = "REVERSE_SIGNAL"
    return out


def _finalize_trade(trade, out):
    """Close the combo from an exit event; unresolved exits keep NaN P&L.
    Buy leg:  gross contribution = (exit - entry) * qty
    Sell leg: gross contribution = (entry - exit) * qty"""
    slip = CONFIG["slippage_points"]
    if out.get("unresolved"):
        trade.update({
            "exit_time": pd.NaT, "exit_trigger_time": out["trigger_ts"],
            "exit_reason": "UNRESOLVED_" + str(out.get("reason") or "EXIT"),
            "option_exit_raw": np.nan, "option_exit": np.nan,
            "sell_exit_raw": np.nan, "sell_exit": np.nan,
            "gross_pnl": np.nan, "total_costs": np.nan, "net_pnl": np.nan,
            "brokerage": np.nan, "stt": np.nan, "txn_charges": np.nan,
            "gst": np.nan, "stamp_duty": np.nan, "holding_minutes": np.nan,
            "capital_allocated": trade["option_entry"] * trade["qty"] +
            CONFIG["short_leg_margin_per_lot"],
            "return_pct": np.nan, "status": "UNRESOLVED",
            "warnings": out["warning"],
        })
        return
    exit_ts = out["exit_ts"]
    # buy leg exits with a SELL (slip down); sell leg exits with a BUY (slip up)
    buy_exit = max(out["buy_raw"] - slip, 0.0)
    sell_exit = out["sell_raw"] + slip
    qty = trade["qty"]
    c = CONFIG["costs"]
    buy_val = trade["option_entry"] * qty          # bought leg entry cost
    buy_back_val = sell_exit * qty                 # sell leg buy-back cost
    sell1_val = trade["sell_entry"] * qty          # initial sell of sold leg
    sell2_val = buy_exit * qty                     # final sell of bought leg
    gross = (buy_exit - trade["option_entry"]) * qty + \
            (trade["sell_entry"] - sell_exit) * qty
    orders = 4
    brokerage = orders * c["brokerage_per_order"]
    stt = (sell1_val + sell2_val) * c["stt_pct"]           # STT on sells only
    txn = (buy_val + buy_back_val + sell1_val + sell2_val) * c["exchange_txn_pct"]
    gst = (brokerage + txn) * c["gst_pct"]
    stamp = (buy_val + buy_back_val) * c["stamp_duty_pct_buy"]
    costs = brokerage + stt + txn + gst + stamp
    capital = buy_val + CONFIG["short_leg_margin_per_lot"]
    entry_ts = pd.Timestamp(trade["entry_time"]).to_pydatetime()
    trade.update({
        "exit_time": exit_ts, "exit_trigger_time": exit_ts,
        "exit_reason": out["reason"],
        "option_exit_raw": out["buy_raw"], "option_exit": buy_exit,
        "sell_exit_raw": out["sell_raw"], "sell_exit": sell_exit,
        "gross_pnl": gross, "total_costs": costs, "net_pnl": gross - costs,
        "brokerage": brokerage, "stt": stt, "txn_charges": txn,
        "gst": gst, "stamp_duty": stamp,
        "holding_minutes": (exit_ts - entry_ts).total_seconds() / 60,
        "capital_allocated": capital,
        "return_pct": (gross - costs) / capital * 100 if capital else np.nan,
        "status": "CLOSED", "warnings": out["warning"],
    })


# --------------------------------------------------------------------------- #
# PHASE 7 — ENGINE
# --------------------------------------------------------------------------- #
def run_engine(spot, signals, option_index):
    trades, ledger = [], []
    spot = spot.reset_index(drop=True)
    candle_by_ts = {}  # date -> list of candle dicts

    for date, day_sigs in signals.groupby("date"):
        day_spot = spot[spot["Datetime"].astype(str).str[:10] == date]
        if day_spot.empty:
            continue
        day_spot = day_spot.sort_values("Datetime").reset_index(drop=True)
        candles = day_spot.to_dict("records")
        candle_by_ts[date] = candles
        day_rows = []  # one ledger row per qualifying signal, updated in place
        for _, s in day_sigs.iterrows():
            row = {**{k: v for k, v in s.to_dict().items() if k != "signal_row"},
                   "status": "QUALIFIED", "reason": "", "trade_id": ""}
            ledger.append(row)
            day_rows.append(row)

        opt_path = option_index.get(date)
        if not opt_path:
            for row in day_rows:
                row["status"] = "SKIPPED"
                row["reason"] = "NO_OPTION_DATA_FILE"
            continue
        try:
            day_opt = load_day(opt_path, date)
        except Exception as ex:
            for row in day_rows:
                row["status"] = "SKIPPED"
                row["reason"] = f"OPTION_FILE_ERROR:{ex}"
            continue
        if day_opt.empty:
            for row in day_rows:
                row["status"] = "SKIPPED"
                row["reason"] = "EMPTY_OPTION_FILE"
            continue

        so_h, so_m = map(int, CONFIG["square_off_time"].split(":"))
        so_ts = dt.datetime.combine(dt.date.fromisoformat(date), dt.time(so_h, so_m))
        le_h, le_m = map(int, CONFIG["last_entry_time"].split(":"))
        last_entry_ts = dt.datetime.combine(dt.date.fromisoformat(date), dt.time(le_h, le_m))

        pending = {}
        for row in day_rows:
            pending.setdefault(row["signal_time"], []).append(row)

        position = None   # dict(side, sl, buy_symbol, sell_symbol, entry_i, _entry_ts)
        for i in range(1, len(candles)):
            cur = candles[i]
            ts = cur["Datetime"]
            if not isinstance(ts, dt.datetime):
                ts = pd.Timestamp(ts).to_pydatetime()

            # ---- signals of the just-completed candle i-1 ----
            rows = pending.pop(candles[i - 1]["Datetime"], [])

            # 1. reverse-signal exit (executes at t = close of candle i-1)
            if position is not None and rows:
                opp = [r for r in rows
                       if (r["direction"] == "BULLISH") != (position["side"] == "CE")]
                if opp:
                    out = _reverse_exit(position, day_opt,
                                        pd.Timestamp(candles[i - 1]["Datetime"]))
                    _finalize_trade(trades[-1], out)
                    position = None

            # 2. stop-loss / square-off on candle i (entry candle included)
            if position is not None and i >= position["entry_i"]:
                out = _check_exit(position, candles, i, ts, day_opt, so_ts)
                if out is not None:
                    _finalize_trade(trades[-1], out)
                    position = None

            # 3. entries at this candle's open
            if rows:
                if position is not None:
                    for row in rows:
                        row["status"] = "SKIPPED"
                        row["reason"] = "POSITION_OPEN"
                        row["trade_id"] = trades[-1]["trade_id"] if trades else ""
                    rows = []
                elif len(rows) > 1:
                    for row in rows:
                        row["status"] = "INVALID"
                        row["reason"] = "CONFLICT_BULLISH_BEARISH_SAME_TIMESTAMP"
                    rows = []
            for row in rows:
                s = dict(row)
                s["_entry_i"] = i
                trade, pos_or_skip = _try_enter(s, cur, ts, day_opt, date, last_entry_ts)
                if trade is not None:
                    pos_or_skip["_entry_ts"] = ts
                    trades.append(trade)
                    position = pos_or_skip
                    row["status"] = "EXECUTED"
                    # monitor the ENTRY candle itself for the stop-loss
                    out = _check_exit(position, candles, i, ts, day_opt, so_ts)
                    if out is not None:
                        _finalize_trade(trades[-1], out)
                        position = None
                    break
                row["status"] = pos_or_skip["status"]
                row["reason"] = pos_or_skip["reason"]

        # signal on the day's last candle -> no next candle
        for key, rows in pending.items():
            for row in rows:
                row["status"] = "SKIPPED"
                row["reason"] = "NO_NEXT_CANDLE"
        pending = {}

        if position is not None:
            # no exit event fired (should be impossible: square-off is last) ->
            # mark unresolved, never a synthetic fill
            t = trades[-1]
            t["status"] = "UNRESOLVED"
            t["exit_reason"] = "UNRESOLVED_EOD"
            t["warnings"] = (t.get("warnings", "") + ";POSITION_OPEN_AT_EOD").strip(";")
            for col in ("exit_time", "option_exit_raw", "option_exit", "gross_pnl",
                        "total_costs", "net_pnl", "holding_minutes", "return_pct"):
                t[col] = np.nan
            position = None

    for i, t in enumerate(trades, 1):
        t["trade_id"] = f"T{i:05d}"
    # backfill trade ids into ledger for executed trades (chronological order)
    exec_ids = [t["trade_id"] for t in trades]
    k = 0
    for row in ledger:
        if row["status"] == "EXECUTED" and k < len(exec_ids):
            row["trade_id"] = exec_ids[k]
            k += 1
    return pd.DataFrame(trades), pd.DataFrame(ledger)


# --------------------------------------------------------------------------- #
# PHASE 8 — DATA VALIDATION
# --------------------------------------------------------------------------- #
def validate_spot(spot):
    issues = []
    df = spot.sort_values("Datetime").reset_index(drop=True)
    dup = int(df["Datetime"].duplicated().sum())
    if dup:
        issues.append(("CRITICAL", f"DUPLICATE_TIMESTAMPS: {dup}"))
    ts = df["Datetime"]
    same = ts.dt.date.values[1:] == ts.dt.date.values[:-1]
    gaps = ts.diff().dropna()
    bad = int((gaps[same] != pd.Timedelta(minutes=5)).sum())
    if bad:
        issues.append(("WARNING", f"IRREGULAR_5M_INTERVALS_INTRADAY: {bad}"))
    out_of_order = int((gaps.dropna() < pd.Timedelta(0)).sum())
    if out_of_order:
        issues.append(("CRITICAL", f"TIMESTAMPS_OUT_OF_ORDER: {out_of_order}"))
    ohlc_bad = int(((df["High"] < df["Low"]) | (df["High"] < df[["Open", "Close"]].max(axis=1)) |
                    (df["Low"] > df[["Open", "Close"]].min(axis=1))).sum())
    if ohlc_bad:
        issues.append(("CRITICAL", f"INVALID_OHLC_ROWS: {ohlc_bad}"))
    for col in ("EMA_9", "VWAP"):
        miss = int(df[col].isna().sum())
        if miss:
            years = sorted(df.loc[df[col].isna(), "Datetime"].dt.year.unique())
            sev = "CRITICAL" if miss > len(df) * 0.05 else "WARNING"
            issues.append((sev, f"{col}_MISSING_ROWS: {miss} (years {years[0]}..{years[-1]}) "
                                f"- signals impossible in those years"))
    # VWAP session reset: VWAP at each day's first candle should be close to that candle
    first = df.groupby(df["Datetime"].dt.date).first()
    far = int((first["VWAP"] - first["Close"]).abs().gt(0.01 * first["Close"]).sum())
    if far:
        issues.append(("WARNING", f"VWAP_FIRST_CANDLE_FAR_FROM_CLOSE: {far} days (possible "
                                   f"missing session reset)"))
    return issues


def validate_day_options(day_opt, date):
    if day_opt.empty:
        return [("CRITICAL", f"{date}: EMPTY_NIFTY_OPTIONS")]
    issues = []
    bad = int(((day_opt["High"] < day_opt["Low"]) |
               (day_opt[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)).sum())
    if bad:
        issues.append(("CRITICAL", f"{date}: INVALID_OR_NONPOSITIVE_OPTION_OHLC_ROWS: {bad}"))
    zero = int((day_opt["Open"] == 0).sum())
    if zero:
        issues.append(("WARNING", f"{date}: ZERO_OPEN_CANDLES: {zero} (skipped as fills)"))
    strikes = np.sort(day_opt["strike"].unique())
    if len(strikes) > 1:
        intervals = np.diff(strikes)
        mode = int(pd.Series(intervals).mode().iloc[0])
        if set(intervals) - {mode}:
            issues.append(("WARNING", f"{date}: NONUNIFORM_STRIKE_INTERVALS "
                                      f"(mode {mode}): {sorted(set(intervals))}"))
    return issues


# --------------------------------------------------------------------------- #
# PHASE 12 — AUDIT (22 independent checks; re-derives facts from RAW files)
# --------------------------------------------------------------------------- #
def run_audit(trades, ledger, signals, option_index, spot):
    checks = []
    cache = {}

    def get_day(date):
        if date not in cache:
            cache[date] = load_day(option_index[date], date)
        return cache[date]

    def add(cid, desc, result, failures):
        checks.append({"check_id": cid, "description": desc, "result": result,
                       "n_failures": len(failures),
                       "failures": ";".join(failures[:25])})

    t_all = trades.copy()
    t = trades[trades["status"] == "CLOSED"].copy() if len(trades) else trades
    has_trades = len(t) > 0

    # AUD-01/02/03: signal conditions, independently re-checked
    if len(signals):
        b = signals[signals["direction"] == "BULLISH"]
        fails = [str(r.signal_time) for r in b.itertuples() if not
                 signal_conditions_ok("BULLISH", r.close, r.ema9, r.vwap,
                                      r.prev_close, r.prev_ema9, r.prev_vwap)]
        add("AUD-01", "Completed-candle signal generation produced signal rows", "PASS", [])
        add("AUD-02", f"Bullish conditions per rule {CONFIG['signal_rule']}",
            "PASS" if not fails else "FAIL", fails)
        s_ = signals[signals["direction"] == "BEARISH"]
        fails = [str(r.signal_time) for r in s_.itertuples() if not
                 signal_conditions_ok("BEARISH", r.close, r.ema9, r.vwap,
                                      r.prev_close, r.prev_ema9, r.prev_vwap)]
        add("AUD-03", f"Bearish conditions per rule {CONFIG['signal_rule']}",
            "PASS" if not fails else "FAIL", fails)
    else:
        add("AUD-01", "Completed-candle signal generation", "NOT_TESTABLE", ["no signals"])
        add("AUD-02", "Bullish crossover conditions", "NOT_TESTABLE", ["no signals"])
        add("AUD-03", "Bearish crossover conditions", "NOT_TESTABLE", ["no signals"])

    if not has_trades:
        for cid, desc in [
            ("AUD-04", "Next-candle entry"), ("AUD-05", "ATM contract and expiry"),
            ("AUD-06", "Entry candle OPEN before slippage"), ("AUD-07", "Buy-side slippage"),
            ("AUD-08", "CE SL = signal low"), ("AUD-09", "PE SL = signal high"),
            ("AUD-10", "Spot-based stop trigger"), ("AUD-11", "Exit price valid for event"),
            ("AUD-12", "Sell-side slippage"), ("AUD-13", "No unapproved exits"),
            ("AUD-14", "Intraday closure"), ("AUD-15", "No overlapping positions"),
            ("AUD-16", "No synthetic fills"), ("AUD-17", "No look-ahead"),
            ("AUD-18", "Costs and net P&L"), ("AUD-19", "Lot size for date"),
            ("AUD-22", "Chronological entry/exit order")]:
            add(cid, desc, "NOT_TESTABLE", ["no closed trades"])
    else:
        st, et = pd.to_datetime(t["signal_time"]), pd.to_datetime(t["entry_time"])
        ok = (et - st) >= pd.Timedelta(minutes=5)
        fails = [f"{r.trade_id} sig={r.signal_time} entry={r.entry_time}" for r in
                 t.loc[~ok].itertuples()]
        add("AUD-04", "Entry at/after next candle open (>=5 min after signal candle open)",
            "PASS" if ok.all() else "FAIL", fails)

        fails = []
        for r in t.itertuples():
            day = get_day(r.date)
            sub = day[day["cp"] == r.side]
            td = dt.date.fromisoformat(r.date)
            expiries = sorted({e for e in sub["expiry"].unique() if e >= td})
            if not expiries or expiries[0].isoformat() != r.expiry:
                fails.append(f"{r.trade_id} expiry={r.expiry} expected={expiries[0] if expiries else None}")
                continue
            strikes = np.sort(sub.loc[sub["expiry"] == expiries[0], "strike"].unique())
            d = np.abs(strikes - r.spot_at_entry)
            idx = int(np.argmin(d))
            expected = strikes[idx]
            if idx + 1 < len(strikes) and d[idx + 1] == d[idx]:
                expected = strikes[idx + 1]  # tie -> up
            if int(expected) != int(r.strike):
                fails.append(f"{r.trade_id} strike={r.strike} expected={expected} "
                             f"spot={r.spot_at_entry}")
        add("AUD-05", "ATM strike/expiry re-derived independently from raw file",
            "PASS" if not fails else "FAIL", fails)

        fails = []
        for r in t.itertuples():
            px = open_price_at(get_day(r.date), r.symbol, pd.Timestamp(r.entry_time).to_pydatetime())
            if px is None or abs(px[1] - r.option_entry_raw) > 1e-9 or px[0] != r.entry_time:
                fails.append(f"{r.trade_id} stored_raw={r.option_entry_raw}")
        add("AUD-06", "Entry = actual option OPEN of candle at entry timestamp (pre-slippage)",
            "PASS" if not fails else "FAIL", fails)

        diff = (t["option_entry"] - t["option_entry_raw"] - CONFIG["slippage_points"]).abs()
        fails = [f"{r.trade_id} entry={r.option_entry} raw={r.option_entry_raw}" for r in
                 t.loc[diff > 1e-9].itertuples()]
        add("AUD-07", "Buy-side slippage applied exactly once (+slip)",
            "PASS" if not fails else "FAIL", fails)

        bad = t[(t["side"] == "CE") & (t["sl"] != t["signal_low"])]
        add("AUD-08", "CE SL == signal candle LOW", "PASS" if len(bad) == 0 else "FAIL",
            [f"{r.trade_id} sl={r.sl} low={r.signal_low}" for r in bad.itertuples()])
        bad = t[(t["side"] == "PE") & (t["sl"] != t["signal_high"])]
        add("AUD-09", "PE SL == signal candle HIGH", "PASS" if len(bad) == 0 else "FAIL",
            [f"{r.trade_id} sl={r.sl} high={r.signal_high}" for r in bad.itertuples()])

        # AUD-10: stop trigger is spot-based -> verify stop candle from spot data
        fails = []
        sp_idx = spot.set_index("Datetime")
        for r in t[t["exit_reason"] == "SPOT_SL"].itertuples():
            ds = sp_idx[sp_idx.index.astype(str).str[:10] == r.date]
            win = ds[(ds.index >= pd.Timestamp(r.entry_time).floor("5min")) &
                     (ds.index <= pd.Timestamp(r.exit_time))]
            trig = (win["Low"] <= r.sl).any() if r.side == "CE" else (win["High"] >= r.sl).any()
            if not trig:
                fails.append(f"{r.trade_id} sl={r.sl} no spot breach in window")
        add("AUD-10", "SPOT_SL exits coincide with NIFTY spot breaching the SL",
            "PASS" if not fails else "FAIL", fails)

        fails = []
        for r in t.itertuples():
            day = get_day(r.date)
            if r.exit_reason == "SPOT_SL":
                px = next_valid_open(day, r.symbol, pd.Timestamp(r.exit_time).to_pydatetime())
            elif r.exit_reason == "INTRADAY_SQUARE_OFF":
                so = dt.datetime.combine(dt.date.fromisoformat(r.date),
                                         dt.time(*map(int, CONFIG["square_off_time"].split(":"))))
                px = open_price_at(day, r.symbol, so) or next_valid_open(day, r.symbol, so)
            else:
                px = None
            if px is None or px[0] != r.exit_time or abs(px[1] - r.option_exit_raw) > 1e-9:
                fails.append(f"{r.trade_id} exit_raw={r.option_exit_raw}")
        add("AUD-11", "Exit price is the actual executable option price for the exit event",
            "PASS" if not fails else "FAIL", fails)

        diff = (t["option_exit_raw"] - t["option_exit"] - CONFIG["slippage_points"]).abs()
        fails = [f"{r.trade_id} exit={r.option_exit} raw={r.option_exit_raw}" for r in
                 t.loc[diff > 1e-9].itertuples()]
        add("AUD-12", "Sell-side slippage applied exactly once (-slip)",
            "PASS" if not fails else "FAIL", fails)

        bad = t[~t["exit_reason"].isin(["SPOT_SL", "INTRADAY_SQUARE_OFF"])]
        add("AUD-13", "Only SPOT_SL / INTRADAY_SQUARE_OFF exits (no target/trailing/indicator)",
            "PASS" if len(bad) == 0 else "FAIL", bad["trade_id"].tolist())

        same_day = pd.to_datetime(t["exit_time"]).dt.date.astype(str) == t["date"]
        add("AUD-14", "Every CLOSED trade exited same session (intraday)",
            "PASS" if bool(same_day.all()) else "FAIL",
            t.loc[~same_day, "trade_id"].tolist())

        tt = t.sort_values(["entry_time", "exit_time"])
        overlap = ((tt["entry_time"].shift(-1) < tt["exit_time"]) &
                   tt["entry_time"].shift(-1).notna()).fillna(False)
        add("AUD-15", "No overlapping/duplicate positions (entry of next >= exit of prev)",
            "PASS" if not overlap.any() else "FAIL", tt.loc[overlap, "trade_id"].tolist())

        bad = t[t["option_entry_raw"].isna() | (t["option_entry_raw"] <= 0) |
                t["option_exit_raw"].isna() | (t["option_exit_raw"] <= 0)]
        add("AUD-16", "No synthetic fills (all prices >0 and sourced from files)",
            "PASS" if len(bad) == 0 else "FAIL", bad["trade_id"].tolist())

        ok = (pd.to_datetime(t["entry_time"]) - pd.to_datetime(t["signal_time"])) >= \
            pd.Timedelta(minutes=5)
        add("AUD-17", "No look-ahead (entry strictly after signal candle completes)",
            "PASS" if bool(ok.all()) else "FAIL", t.loc[~ok, "trade_id"].tolist())

        c = CONFIG["costs"]
        buy = t["option_entry"] * t["qty"]
        sell = t["option_exit"] * t["qty"]
        expected_costs = (2 * c["brokerage_per_order"] + sell * c["stt_pct"] +
                          (buy + sell) * c["exchange_txn_pct"] +
                          (2 * c["brokerage_per_order"] +
                           (buy + sell) * c["exchange_txn_pct"]) * c["gst_pct"] +
                          buy * c["stamp_duty_pct_buy"])
        ok_costs = (t["total_costs"] - expected_costs).abs() < 1e-6
        ok_net = (t["net_pnl"] - (t["gross_pnl"] - t["total_costs"])).abs() < 1e-6
        ok_gross = (t["gross_pnl"] - (t["option_exit"] - t["option_entry"]) * t["qty"]).abs() < 1e-6
        bad_mask = ~(ok_costs & ok_net & ok_gross)
        add("AUD-18", "Gross/net P&L and transaction costs independently recomputed",
            "PASS" if not bad_mask.any() else "FAIL", t.loc[bad_mask, "trade_id"].tolist())

        expected_lot = t["date"].map(lot_size_for)
        bad = t[t["lot_size"] != expected_lot]
        add("AUD-19", "Lot size matches historical schedule for trade date",
            "PASS" if len(bad) == 0 else "FAIL",
            [f"{r.trade_id} lot={r.lot_size}" for r in bad.itertuples()])

        ok_order = (pd.to_datetime(t["exit_time"]) >= pd.to_datetime(t["entry_time"])
                    ).fillna(False)
        add("AUD-22", "Chronological order: exit timestamp >= entry timestamp",
            "PASS" if bool(ok_order.all()) else "FAIL", t.loc[~ok_order, "trade_id"].tolist())

    # AUD-20/21: ledger coverage — independent of engine internals
    sig_keys = set(signals["signal_key"]) if len(signals) else set()
    led_keys = set((pd.to_datetime(ledger["signal_time"]).astype(str) + "|" +
                    ledger["direction"])) if len(ledger) else set()
    led_all = ((pd.to_datetime(ledger["signal_time"]).astype(str) + "|" +
                ledger["direction"])) if len(ledger) else pd.Series(dtype=str)
    dups = int(led_all.duplicated().sum())
    missing = sig_keys - led_keys
    extra = led_keys - sig_keys
    count_ok = len(ledger) == len(signals)
    add("AUD-20", "Signal ledger covers every qualifying signal exactly once "
                  f"(signals={len(signals)} ledger_rows={len(ledger)})",
        "PASS" if (not missing and not extra and dups == 0 and count_ok) else "FAIL",
        sorted(missing | extra) + ([f"duplicates={dups}"] if dups else []) +
        ([] if count_ok else [f"row_count_mismatch {len(ledger)}!={len(signals)}"]))
    n_exec_led = int((ledger["status"] == "EXECUTED").sum()) if len(ledger) else 0
    n_exec_tr = int((trades["status"].isin(["CLOSED", "UNRESOLVED"])).sum()) if len(trades) else 0
    extra = ledger[(ledger["status"] == "EXECUTED") & (~ledger["trade_id"].isin(
        trades["trade_id"] if len(trades) else []))]
    ok21 = (n_exec_led == n_exec_tr) and len(extra) == 0
    add("AUD-21", "No missing/discarded trades (ledger EXECUTED count == trade count)",
        "PASS" if ok21 else "FAIL",
        [] if ok21 else [f"ledger_exec={n_exec_led} trades={n_exec_tr} unmatched={len(extra)}"])

    return pd.DataFrame(checks)


# --------------------------------------------------------------------------- #
# PHASE 9 — PERFORMANCE REPORT (realized = CLOSED trades only)
# --------------------------------------------------------------------------- #
def _max_consec(vals):
    best = cur = 0
    for v in vals:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def build_report(trades, signals, ledger, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    closed = trades[trades["status"] == "CLOSED"].copy()
    unresolved = trades[trades["status"] == "UNRESOLVED"].copy()
    rep = {
        "quantity_assumption": "1 lot per trade (historical NIFTY lot schedule)",
        "capital_assumption": "capital_allocated = option_entry x qty (per-trade)",
        "total_bullish_signals": int((signals["direction"] == "BULLISH").sum()) if len(signals) else 0,
        "total_bearish_signals": int((signals["direction"] == "BEARISH").sum()) if len(signals) else 0,
        "signals_by_status": ledger["status"].value_counts().to_dict() if len(ledger) else {},
        "ce_trades": int((trades["side"] == "CE").sum()) if len(trades) else 0,
        "pe_trades": int((trades["side"] == "PE").sum()) if len(trades) else 0,
        "closed_trades": len(closed),
        "unresolved_trades": len(unresolved),
        "unresolved_trade_ids": unresolved["trade_id"].tolist(),
    }
    if len(unresolved):
        rep["unresolved_detail"] = unresolved[["trade_id", "date", "side", "symbol",
                                               "exit_reason", "exit_trigger_time",
                                               "warnings"]].to_dict("records")

    if len(closed):
        closed = closed.sort_values("exit_time")
        wins = closed["net_pnl"] > 0
        ce = closed[closed["side"] == "CE"]
        pe = closed[closed["side"] == "PE"]
        gw, gl = closed.loc[wins, "net_pnl"].sum(), -closed.loc[~wins, "net_pnl"].sum()
        eq = closed.set_index(pd.to_datetime(closed["exit_time"]))["net_pnl"].cumsum()
        eq0 = pd.concat([pd.Series([0.0], index=[pd.to_datetime(CONFIG["start_date"])]), eq])
        dd = eq0 - eq0.cummax()
        rep.update({
            "win_rate_pct": round(wins.mean() * 100, 2),
            "win_rate_CE_pct": round((ce["net_pnl"] > 0).mean() * 100, 2) if len(ce) else None,
            "win_rate_PE_pct": round((pe["net_pnl"] > 0).mean() * 100, 2) if len(pe) else None,
            "gross_pnl": round(closed["gross_pnl"].sum(), 2),
            "net_pnl": round(closed["net_pnl"].sum(), 2),
            "total_costs": round(closed["total_costs"].sum(), 2),
            "avg_win": round(closed.loc[wins, "net_pnl"].mean(), 2) if wins.any() else 0.0,
            "avg_loss": round(closed.loc[~wins, "net_pnl"].mean(), 2) if (~wins).any() else 0.0,
            "profit_factor": (round(gw / gl, 3) if gl > 0 else
                              ("INFINITE_NO_LOSING_TRADES" if gw > 0 else "UNDEFINED_NO_GROSS")),
            "max_drawdown": round(float(dd.min()), 2),
            "max_consec_wins": _max_consec(wins.tolist()),
            "max_consec_losses": _max_consec((~wins).tolist()),
            "avg_holding_minutes": round(closed["holding_minutes"].mean(), 1),
            "avg_capital_utilized": round(closed["capital_allocated"].mean(), 2),
            "by_exit_reason": closed.groupby("exit_reason")["net_pnl"].agg(
                ["count", "sum", "mean"]).round(2).to_dict("index"),
            "by_signal_hour": closed.assign(
                hour=pd.to_datetime(closed["signal_time"]).dt.hour).groupby("hour")[
                "net_pnl"].agg(["count", "sum"]).round(2).to_dict("index"),
            "by_expiry": closed.groupby("expiry")["net_pnl"].agg(
                ["count", "sum"]).round(2).to_dict("index"),
            "daily_pnl": closed.groupby("date")["net_pnl"].sum().round(2).to_dict(),
            "monthly_pnl": closed.assign(
                m=pd.to_datetime(closed["date"]).dt.to_period("M").astype(str)).groupby("m")[
                "net_pnl"].sum().round(2).to_dict(),
        })
        eq0.to_csv(os.path.join(outdir, "equity_curve.csv"))
        fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        ax[0].plot(eq0.index, eq0.values)
        ax[0].set_title("Equity curve (cumulative net P&L, Rs) - CLOSED trades only")
        ax[1].fill_between(dd.index, dd.values, 0, color="red", alpha=0.5)
        ax[1].set_title("Drawdown (baseline equity 0 included)")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "equity_drawdown.png"), dpi=120)
        plt.close(fig)
    else:
        rep["win_rate_pct"] = None
        rep["net_pnl"] = None
        rep["profit_factor"] = None
        rep["max_drawdown"] = None
    return rep


# --------------------------------------------------------------------------- #
# SIGNAL-ONLY MODE
# --------------------------------------------------------------------------- #
def build_signal_export(spot, signals):
    """Signal-only export frame with next-candle spot reference (no options)."""
    if not len(signals):
        return pd.DataFrame(columns=[
            "signal_id", "signal_datetime", "signal_type", "spot_open", "spot_high",
            "spot_low", "spot_close", "previous_close", "ema9", "vwap",
            "previous_ema9", "previous_vwap", "next_candle_datetime",
            "next_candle_spot_open", "signal_candle_low", "signal_candle_high",
            "validation_status"])
    spot_idx = spot.set_index("Datetime")
    rows = []
    for n, r in enumerate(signals.itertuples(index=False), 1):
        sig_ts = pd.Timestamp(r.signal_time)
        nxt = spot_idx[spot_idx.index > sig_ts]
        if len(nxt) and str(nxt.index[0])[:10] == r.date:
            next_ts, next_open = nxt.index[0], float(nxt.iloc[0]["Open"])
            nxt_ok = True
        else:
            next_ts, next_open, nxt_ok = pd.NaT, np.nan, False
        ok_cond = signal_conditions_ok(r.direction, r.close, r.ema9, r.vwap,
                                       r.prev_close, r.prev_ema9, r.prev_vwap)
        status = "VALID" if ok_cond else "CONDITION_MISMATCH"
        if not nxt_ok:
            status += ";NEXT_CANDLE_UNAVAILABLE"
        rows.append({
            "signal_id": f"S{n:06d}", "signal_datetime": sig_ts,
            "signal_type": "BUY_CE" if r.direction == "BULLISH" else "BUY_PE",
            "spot_open": r.open, "spot_high": r.high, "spot_low": r.low,
            "spot_close": r.close, "previous_close": r.prev_close,
            "ema9": r.ema9, "vwap": r.vwap,
            "previous_ema9": r.prev_ema9, "previous_vwap": r.prev_vwap,
            "next_candle_datetime": next_ts,
            "next_candle_spot_open": next_open if nxt_ok else np.nan,
            "signal_candle_low": r.low, "signal_candle_high": r.high,
            "validation_status": status,
        })
    return pd.DataFrame(rows)


def run_signals_only(spot, signals, spot_issues, outdir):
    sigdir = os.path.join(outdir, "signals_only")
    os.makedirs(sigdir, exist_ok=True)
    exp = build_signal_export(spot, signals)
    exp.to_csv(os.path.join(sigdir, "signals.csv"), index=False)
    try:
        exp.to_excel(os.path.join(sigdir, "signals.xlsx"), index=False)
        xlsx = "signals.xlsx"
    except Exception as ex:
        xlsx = f"xlsx export skipped ({ex})"
    nb = int((exp["signal_type"] == "BUY_CE").sum()) if len(exp) else 0
    ns = int((exp["signal_type"] == "BUY_PE").sum()) if len(exp) else 0
    nxt_missing = int(exp["validation_status"].str.contains("NEXT_CANDLE_UNAVAILABLE").sum()) if len(exp) else 0
    n_bad = int(exp["validation_status"].str.contains("CONDITION_MISMATCH").sum()) if len(exp) else 0
    missing_ind = int((~np.isfinite(spot["EMA_9"])) | (~np.isfinite(spot["VWAP"])).sum()) \
        if False else int(((~np.isfinite(spot["EMA_9"])) | (~np.isfinite(spot["VWAP"]))).sum())
    n_dup = int(spot["Datetime"].duplicated().sum())
    ohlc_bad = int(((spot["High"] < spot["Low"]) | (spot["High"] < spot[["Open", "Close"]].max(axis=1)) |
                    (spot["Low"] > spot[["Open", "Close"]].min(axis=1))).sum())
    summary = [
        "SIGNAL-ONLY RUN SUMMARY",
        "=======================",
        f"signal rule:         {CONFIG['signal_rule']}",
        f"date range:          {CONFIG['start_date']} .. {CONFIG['end_date']}",
        f"spot candles:        {len(spot)}",
        f"duplicate timestamps:{n_dup:>8}",
        f"invalid OHLC rows:   {ohlc_bad:>8}",
        f"rows missing EMA9/VWAP (skipped, not filled): {missing_ind}",
        f"BUY_CE signals:      {nb:>8}",
        f"BUY_PE signals:      {ns:>8}",
        f"total signals:       {len(exp):>8}",
        f"signals w/o next-candle reference: {nxt_missing}",
        f"signals failing condition re-check: {n_bad}",
        f"validation errors:   {sum(1 for s, _ in spot_issues if s == 'CRITICAL')}",
        f"validation warnings: {sum(1 for s, _ in spot_issues if s == 'WARNING')}",
        "",
        "No option data was loaded; no entries/exits/P&L were simulated.",
    ]
    with open(os.path.join(sigdir, "signal_summary.txt"), "w") as f:
        f.write("\n".join(summary) + "\n")
    pd.set_option("display.width", 220)
    if len(exp):
        cols = ["signal_id", "signal_datetime", "signal_type", "spot_close",
                "previous_close", "ema9", "vwap", "next_candle_datetime",
                "next_candle_spot_open"]
        print("\n--- first 20 signals ---")
        print(exp[cols].head(20).to_string(index=False))
        print("\n--- last 20 signals ---")
        print(exp[cols].tail(20).to_string(index=False))
    else:
        print("\nNO SIGNALS generated for the configured period.")
    print("\n" + "\n".join(summary))
    print(f"\nOutputs: {sigdir}/signals.csv, {sigdir}/{xlsx}, "
          f"{sigdir}/signal_summary.txt")
    return sigdir


# --------------------------------------------------------------------------- #
# MAIN
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--limit-days", type=int, default=None)
    ap.add_argument("--rebuild-index", action="store_true")
    ap.add_argument("--signals-only", action="store_true",
                    help="generate and export signals only; never touch option data")
    ap.add_argument("--backtest", action="store_true",
                    help="run the full options backtest (default if no mode given)")
    args = ap.parse_args()
    if args.start:
        CONFIG["start_date"] = args.start
    if args.end:
        CONFIG["end_date"] = args.end
    if args.rebuild_index and os.path.exists(INDEX_CACHE):
        os.remove(INDEX_CACHE)
    outdir = CONFIG["output_dir"]
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()

    print("Loading spot data...", flush=True)
    if not os.path.exists(CONFIG["spot_parquet"]):
        sys.exit("ERROR: spot_5m.parquet not found. Convert the xlsx first (see README).")
    spot = pd.read_parquet(CONFIG["spot_parquet"])
    spot["Datetime"] = pd.to_datetime(spot["Datetime"])
    # chronological order check
    if not spot["Datetime"].is_monotonic_increasing:
        print("  WARNING: timestamps out of order - sorting chronologically", flush=True)
        spot = spot.sort_values("Datetime")
    spot = spot[(spot["Datetime"].dt.date.astype(str) >= CONFIG["start_date"]) &
                (spot["Datetime"].dt.date.astype(str) <= CONFIG["end_date"])].reset_index(drop=True)
    print(f"  {len(spot)} candles {spot['Datetime'].iloc[0]} .. {spot['Datetime'].iloc[-1]}",
          flush=True)

    print("Validating spot data...", flush=True)
    spot_issues = validate_spot(spot)

    print("Generating signals...", flush=True)
    signals = generate_signals(spot)
    nb = int((signals["direction"] == "BULLISH").sum()) if len(signals) else 0
    ns = int((signals["direction"] == "BEARISH").sum()) if len(signals) else 0
    print(f"  {len(signals)} signals ({nb} bullish, {ns} bearish)", flush=True)

    if args.signals_only:
        # strict signal-only path: NO option indexing, NO engine, NO P&L
        run_signals_only(spot, signals, spot_issues, outdir)
        print(f"\nSignals-only run finished in {(time.time() - t0) / 60:.1f} min. "
              f"Backtest pipeline was NOT executed.")
        return

    signals.to_csv(os.path.join(outdir, "all_signals.csv"), index=False)
    if args.limit_days:
        days = sorted(signals["date"].unique())[: args.limit_days]
        signals = signals[signals["date"].isin(days)].reset_index(drop=True)

    print("Running engine...", flush=True)
    trades, ledger = run_engine(spot, signals, in_range)
    print(f"  {len(trades)} trades ({int((trades['status'] == 'CLOSED').sum()) if len(trades) else 0} closed, "
          f"{int((trades['status'] == 'UNRESOLVED').sum()) if len(trades) else 0} unresolved), "
          f"{len(ledger)} ledger rows", flush=True)

    print("Validating option data for signal days...", flush=True)
    opt_issues = []
    for d in sorted(signals["date"].unique()):
        p = in_range.get(d)
        if not p:
            opt_issues.append(("CRITICAL", f"{d}: MISSING_OPTION_FILE"))
            continue
        try:
            opt_issues += validate_day_options(load_day(p, d), d)
        except Exception as ex:
            opt_issues.append(("CRITICAL", f"{d}: LOAD_ERROR {ex}"))
    with open(os.path.join(outdir, "data_quality_report.txt"), "w") as f:
        f.write("SPOT DATA ISSUES\n================\n")
        f.write("\n".join(f"[{s}] {m}" for s, m in spot_issues) if spot_issues else "none")
        f.write("\n\nOPTION DATA ISSUES (signal days)\n================================\n")
        f.write("\n".join(f"[{s}] {m}" for s, m in opt_issues) if opt_issues else "none")
        f.write("\n")
    print(f"  {len(opt_issues)} option-day issues logged", flush=True)

    print("Writing ledgers...", flush=True)
    trades.to_csv(os.path.join(outdir, "trade_ledger.csv"), index=False)
    ledger.to_csv(os.path.join(outdir, "signal_ledger.csv"), index=False)

    print("Performance report...", flush=True)
    rep = build_report(trades, signals, ledger, outdir)
    with open(os.path.join(outdir, "performance_report.json"), "w") as f:
        json.dump(rep, f, indent=2, default=str)

    print("Audit checks...", flush=True)
    audit = run_audit(trades, ledger, signals, in_range, spot)
    audit.to_csv(os.path.join(outdir, "audit_report.csv"), index=False)

    nfail = int((audit["result"] == "FAIL").sum())
    nnt = int((audit["result"] == "NOT_TESTABLE").sum())
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Outputs in ./{outdir}/\n")
    print("=== KEY RESULTS ===")
    for k in ("total_bullish_signals", "total_bearish_signals", "signals_by_status",
              "ce_trades", "pe_trades", "closed_trades", "unresolved_trades",
              "win_rate_pct", "win_rate_CE_pct", "win_rate_PE_pct",
              "net_pnl", "gross_pnl", "total_costs", "profit_factor",
              "max_drawdown", "max_consec_wins", "max_consec_losses",
              "avg_holding_minutes"):
        if k in rep:
            print(f"  {k}: {rep[k]}")
    print(f"  audit: {len(audit) - nfail - nnt} PASS, {nfail} FAIL, {nnt} NOT_TESTABLE")
    for _, r in audit[audit["result"] == "FAIL"].iterrows():
        print(f"  FAIL {r['check_id']}: {r['description']} (n={r['n_failures']}) -> {r['failures'][:180]}")
    if nfail:
        print("\nWARNING: critical audit failures present - results NOT validated.")


if __name__ == "__main__":
    main()
