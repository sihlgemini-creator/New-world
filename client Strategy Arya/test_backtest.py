# -*- coding: utf-8 -*-
"""Unit tests for nifty_ema9_vwap_backtest (synthetic fixtures only).

Run:  python test_backtest.py     (or: python -m pytest test_backtest.py -q)
"""
import datetime as dt
import sys

import numpy as np
import pandas as pd

import nifty_ema9_vwap_backtest as bt

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok  {name}")
    else:
        FAIL += 1
        print(f" FAIL {name}  {detail}")


# ---------------------------------------------------------------- ticker ----
def test_tickers():
    p = bt.parse_ticker("NIFTY06FEB2522450PE.NFO")
    check("ticker valid PE", p == (dt.date(2025, 2, 6), 22450, "PE"), str(p))
    p = bt.parse_ticker("NIFTY30JAN2524150CE.NFO")
    check("ticker valid CE", p == (dt.date(2025, 1, 30), 24150, "CE"), str(p))
    check("ticker BANKNIFTY rejected", bt.parse_ticker("BANKNIFTY30JAN2548500CE.NFO") is None)
    check("ticker FINNIFTY rejected", bt.parse_ticker("FINNIFTY27FEB2523500CE.NFO") is None)
    check("ticker bad month rejected", bt.parse_ticker("NIFTY06XYZ2522450PE.NFO") is None)
    check("ticker no suffix rejected", bt.parse_ticker("NIFTY06FEB2522450PE") is None)
    check("ticker empty rejected", bt.parse_ticker("") is None)
    m = bt.FILE_RE.search("GFDLNFO_OPTIONS_06012025.csv")
    check("filename OPTIONS parsed", m and m.groups() == ("06", "01", "2025"))
    m = bt.FILE_RE.search("GFDLNFO_BACKADJUSTED_06012021.csv")
    check("filename BACKADJUSTED parsed", m and m.groups() == ("06", "01", "2021"))
    check("filename other rejected", bt.FILE_RE.search("GFDLNFO_FOO_06012025.csv") is None)


# ------------------------------------------------------------- ATM select ----
def _day_opt(minutes=None):
    rows = []
    expiries = [dt.date(2025, 1, 30), dt.date(2025, 2, 6)]
    minutes = range(20, 60) if minutes is None else minutes
    for ex in expiries:
        for strike in (22400, 22450, 22500):
            for cp in ("CE", "PE"):
                sym = f"NIFTY{ex.strftime('%d%b%y').upper()}{strike}{cp}.NFO"
                for minute in minutes:
                    rows.append({"Ticker": sym, "Time": f"09:{minute}:59",
                                 "Open": 100.0, "High": 110, "Low": 90, "Close": 105,
                                 "expiry": ex, "strike": strike, "cp": cp,
                                 "ts": dt.datetime(2025, 1, 6, 9, minute, 59)})
    return pd.DataFrame(rows)


def test_atm():
    day = _day_opt()
    sym, strike, expiry, err = bt.select_atm(day, "CE", 22470, "2025-01-06")
    check("ATM nearest strike", strike == 22450, str(strike))
    check("ATM nearest expiry", expiry == "2025-01-30", str(expiry))
    sym2, strike2, _, _ = bt.select_atm(day, "PE", 22475, "2025-01-06")
    check("ATM equidistant -> UP", strike2 == 22500, str(strike2))
    sym3, strike3, _, _ = bt.select_atm(day, "CE", 100.0, "2025-01-06")
    check("ATM far spot -> boundary strike", strike3 == 22400, str(strike3))
    _, _, _, err = bt.select_atm(day, "CE", 22450, "2025-03-01")
    check("ATM no valid expiry", err == "NO_VALID_EXPIRY", str(err))
    _, _, _, err = bt.select_atm(pd.DataFrame(), "CE", 22450, "2025-01-06")
    check("ATM empty data", err == "NO_OPTION_DATA", str(err))


# --------------------------------------------------------------- entries ----
def _signal(direction="BULLISH", low=100.0, high=120.0):
    return {"direction": direction, "signal_time": dt.datetime(2025, 1, 6, 9, 15),
            "open": 100, "high": high, "low": low, "close": 110,
            "ema9": 105, "vwap": 106, "prev_close": 100, "prev_ema9": 105,
            "prev_vwap": 106, "_entry_i": 1}


def _entry_candle(open_=110.0, low=108.0, high=115.0):
    return {"Open": open_, "High": high, "Low": low, "Close": 112}


def test_entry():
    day = _day_opt()
    ts = dt.datetime(2025, 1, 6, 9, 20)
    last = dt.datetime(2025, 1, 6, 15, 0)
    trade, pos = bt._try_enter(_signal(), _entry_candle(), ts, day, "2025-01-06", last)
    check("entry executed", trade is not None)
    if trade:
        check("entry raw open price", trade["option_entry_raw"] == 100.0, str(trade["option_entry_raw"]))
        check("entry slippage added", trade["option_entry"] == 101.0, str(trade["option_entry"]))
        check("CE SL = signal low", trade["sl"] == 100.0, str(trade["sl"]))
        check("entry lot 25 (2025-01, post Nov-2024 revision)",
              trade["lot_size"] == 25, str(trade["lot_size"]))
    # gap beyond SL -> invalid
    trade, skip = bt._try_enter(_signal(), _entry_candle(open_=99.0), ts, day, "2025-01-06", last)
    check("entry gap beyond SL invalid", trade is None and skip["status"] == "INVALID", str(skip))
    # entry after cutoff -> skipped
    trade, skip = bt._try_enter(_signal(), _entry_candle(), dt.datetime(2025, 1, 6, 15, 5),
                                day, "2025-01-06", last)
    check("entry after cutoff skipped", trade is None and skip["reason"] == "ENTRY_AFTER_LAST_ENTRY_TIME")
    # contract exists but no candle at entry minute
    day2 = _day_opt(minutes=range(25, 60))
    trade, skip = bt._try_enter(_signal(), _entry_candle(), ts, day2, "2025-01-06", last)
    check("missing entry candle skipped", trade is None and
          skip["reason"] in ("CONTRACT_NOT_AVAILABLE_AT_ENTRY", "NO_VALID_ENTRY_OPEN"), str(skip))
    # PE SL = signal high
    trade, _ = bt._try_enter(_signal("BEARISH"), _entry_candle(), ts, day, "2025-01-06", last)
    check("PE SL = signal high", trade and trade["sl"] == 120.0, str(trade and trade["sl"]))


# ----------------------------------------------------------------- exits ----
def test_exits():
    day = _day_opt()
    ts = dt.datetime(2025, 1, 6, 9, 20)
    so = dt.datetime(2025, 1, 6, 15, 15)
    candles = [_entry_candle(open_=110, low=108, high=115),
               {"Open": 101, "High": 116, "Low": 99, "Close": 100},  # SL breach
               {"Open": 100, "High": 101, "Low": 98, "Close": 99}]
    # intrabar SL on candle after entry
    pos = {"side": "CE", "sl": 100.0, "symbol": "NIFTY30JAN2522450CE.NFO",
           "entry_i": 1, "_entry_ts": ts}
    out = bt._check_exit(pos, candles, 1, dt.datetime(2025, 1, 6, 9, 25), day, so)
    check("intrabar SL detected", out and out["reason"] == "SPOT_SL" and not out["unresolved"])
    check("intrabar flagged conservative", out and "CONSERVATIVE_INTRABAR_SL" in out["warning"])
    # SL during the ENTRY candle
    candles2 = [{"Open": 110, "High": 115, "Low": 99, "Close": 100}]  # low < SL=100
    out = bt._check_exit(pos, candles2, 0, ts, day, so)
    check("entry-candle SL detected", out and out["reason"] == "SPOT_SL" and not out.get("unresolved"), str(out))
    # gap-through
    candles3 = [{"Open": 95, "High": 96, "Low": 94, "Close": 95}]
    out = bt._check_exit(pos, candles3, 0, dt.datetime(2025, 1, 6, 9, 25), day, so)
    check("gap-through detected", out and "GAP_THROUGH_SL" in out["warning"], str(out))
    # PE mirror
    posP = {"side": "PE", "sl": 120.0, "symbol": "NIFTY30JAN2522450PE.NFO",
            "entry_i": 1, "_entry_ts": ts}
    candlesP = [{"Open": 121, "High": 122, "Low": 119, "Close": 120}]
    out = bt._check_exit(posP, candlesP, 0, dt.datetime(2025, 1, 6, 9, 25), day, so)
    check("PE gap-through detected", out and "GAP_THROUGH_SL" in out["warning"], str(out))
    # square-off
    candles4 = [{"Open": 110, "High": 112, "Low": 109, "Close": 111}]
    out = bt._check_exit(pos, candles4, 0, dt.datetime(2025, 1, 6, 15, 15), day, so)
    check("square-off at 15:15", out and out["reason"] == "INTRADAY_SQUARE_OFF", str(out))
    # no executable price -> unresolved, NO fallback
    day_empty = day.iloc[0:0]
    candles5 = [{"Open": 95, "High": 96, "Low": 94, "Close": 95}]
    out = bt._check_exit(pos, candles5, 0, dt.datetime(2025, 1, 6, 9, 25), day_empty, so)
    check("missing exit price -> unresolved", out and out.get("unresolved") is True, str(out))
    # zero price never used
    dayz = day.copy()
    dayz.loc[:, "Open"] = 0.0
    out = bt._check_exit(pos, candles, 1, dt.datetime(2025, 1, 6, 9, 25), dayz, so)
    check("zero prices -> unresolved (no synthetic fill)",
          out and out.get("unresolved") is True, str(out))
    # SL and square-off same candle -> SL first
    candles6 = [{"Open": 95, "High": 130, "Low": 94, "Close": 100}]
    out = bt._check_exit(pos, candles6, 0, dt.datetime(2025, 1, 6, 15, 15), day, so)
    check("same-candle SL+SQ -> SL first",
          out and out["reason"] == "SPOT_SL" and "CONFLICT_SL_SQ_SAME_CANDLE" in out["warning"],
          str(out))


# ------------------------------------------------------------ accounting ----
def test_accounting():
    trade = {"qty": 75, "option_entry": 101.0, "option_entry_raw": 100.0,
             "date": "2025-01-06", "entry_time": dt.datetime(2025, 1, 6, 9, 20)}
    bt._finalize_trade(trade, {"reason": "SPOT_SL", "unresolved": False,
                               "exit_ts": dt.datetime(2025, 1, 6, 10, 0),
                               "raw_px": 80.0, "warning": ""})
    c = bt.CONFIG["costs"]
    buy = 101 * 75
    sell = 79 * 75
    gross = (79 - 101) * 75
    exp_costs = (40 + sell * 0.001 + (buy + sell) * 0.0005 +
                 (40 + (buy + sell) * 0.0005) * 0.18 + buy * 0.0003)
    check("gross pnl", abs(trade["gross_pnl"] - gross) < 1e-6, str(trade["gross_pnl"]))
    check("net = gross - costs", abs(trade["net_pnl"] - (gross - exp_costs)) < 1e-6,
          f"{trade['net_pnl']} vs {gross - exp_costs}")
    check("sell slippage", trade["option_exit"] == 79.0, str(trade["option_exit"]))
    check("status CLOSED", trade["status"] == "CLOSED")
    check("holding minutes", trade["holding_minutes"] == 40.0, str(trade["holding_minutes"]))
    # unresolved keeps NaN pnl
    t2 = {"qty": 75, "option_entry": 101.0, "option_entry_raw": 100.0,
          "date": "2025-01-06", "entry_time": dt.datetime(2025, 1, 6, 9, 20)}
    bt._finalize_trade(t2, {"reason": "SPOT_SL", "unresolved": True,
                            "trigger_ts": dt.datetime(2025, 1, 6, 10, 0), "warning": "X"})
    check("unresolved has NaN pnl", pd.isna(t2["net_pnl"]) and t2["status"] == "UNRESOLVED")
    # lot sizes
    check("lot 75 in 2024", bt.lot_size_for("2024-11-20") == 75)
    check("lot 25 in 2024-11-21", bt.lot_size_for("2024-11-21") == 25)
    # drawdown baseline
    eq = pd.Series([100.0, 50.0, 80.0], index=pd.to_datetime(
        ["2025-01-01", "2025-01-02", "2025-01-03"]))
    eq0 = pd.concat([pd.Series([0.0], index=[pd.to_datetime("2024-12-31")]), eq])
    dd = eq0 - eq0.cummax()
    check("drawdown includes zero baseline", dd.min() == -50.0, str(dd.min()))
    check("max consec helper", bt._max_consec([True, True, False, True]) == 2)


# --------------------------------------------------------- signals & misc ----
def test_signals():
    base = dt.datetime(2025, 1, 6, 9, 15)
    rows = []
    # prev below both, current above both -> BULLISH at candle 2
    specs = [(100, 105, 106, 104), (100, 105, 106, 104), (110, 108, 109, 107)]
    for i, (c, e, v, o) in enumerate(specs):
        rows.append({"Datetime": base + dt.timedelta(minutes=5 * i), "Open": o,
                     "High": max(o, c) + 1, "Low": min(o, c) - 1, "Close": c,
                     "Volume": 0, "EMA_9": e, "VWAP": v})
    spot = pd.DataFrame(rows)
    sig = bt.generate_signals(spot, rule="CROSSOVER")
    check("one bullish signal", len(sig) == 1 and sig.iloc[0]["direction"] == "BULLISH",
          str(len(sig)))
    check("signal at 09:25", str(sig.iloc[0]["signal_time"]).endswith("09:25:00"))
    # bearish reverse
    rows2 = []
    specs2 = [(110, 105, 106, 104), (110, 105, 106, 104), (100, 102, 103, 101)]
    for i, (c, e, v, o) in enumerate(specs2):
        rows2.append({"Datetime": base + dt.timedelta(minutes=5 * i), "Open": o,
                      "High": max(o, c) + 1, "Low": min(o, c) - 1, "Close": c,
                      "Volume": 0, "EMA_9": e, "VWAP": v})
    sig2 = bt.generate_signals(pd.DataFrame(rows2), rule="CROSSOVER")
    check("one bearish signal", len(sig2) == 1 and sig2.iloc[0]["direction"] == "BEARISH")
    # no cross-day signals: strong cross on the day's first candle must be ignored
    rows3 = rows.copy()
    rows3[0]["Datetime"] = dt.datetime(2025, 1, 3, 15, 25)  # prev day last candle
    rows3[1]["Datetime"] = dt.datetime(2025, 1, 6, 9, 15)
    rows3[2]["Datetime"] = dt.datetime(2025, 1, 6, 9, 20)
    sig3 = bt.generate_signals(pd.DataFrame(rows3), rule="CROSSOVER")
    # the 09:15 candle must NOT signal (prev candle = prior session), but the
    # 09:20 candle is a genuine fresh crossover and must still signal
    check("first candle of session suppressed",
          len(sig3) == 1 and str(sig3.iloc[0]["signal_time"]).endswith("09:20:00"),
          str(sig3["signal_time"].tolist() if len(sig3) else []))
    # empty spot
    empty = pd.DataFrame(columns=["Datetime", "Open", "High", "Low", "Close",
                                  "Volume", "EMA_9", "VWAP"])
    sige = bt.generate_signals(empty)
    check("empty spot -> no signals, no crash", len(sige) == 0)


def test_engine_integration():
    """Full synthetic day: signal -> entry -> SL; then new signal while open."""
    date = "2025-01-06"
    base = dt.datetime(2025, 1, 6, 9, 15)
    rows = []
    closes = [(100, 105, 106, 104), (100, 105, 106, 104), (110, 108, 109, 107),
              (95, 100, 101, 96), (96, 99, 100, 97)]
    for i, (c, e, v, o) in enumerate(closes):
        rows.append({"Datetime": base + dt.timedelta(minutes=5 * i), "Open": o,
                     "High": max(o, c, 120) if i == 3 else max(o, c) + 1,
                     "Low": min(o, c) - 5 if i == 3 else min(o, c) - 1,
                     "Close": c, "Volume": 0, "EMA_9": e, "VWAP": v})
    spot = pd.DataFrame(rows)
    sig = bt.generate_signals(spot, rule="CROSSOVER")
    day = _day_opt()
    trades, ledger = bt.run_engine(spot, sig, {date: None}) \
        if False else (None, None)
    # run_engine needs an option file path; use a temp CSV
    import tempfile, os
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "opt.csv")
    day_out = day.copy()
    day_out["Date"] = "06/01/2025"
    day_out[["Ticker", "Date", "Time", "Open", "High", "Low", "Close"]].to_csv(
        path, index=False)
    trades, ledger = bt.run_engine(spot, sig, {date: path})
    check("engine produced trades", len(trades) >= 1, str(len(trades)))
    if len(trades):
        t0 = trades.iloc[0]
        check("first trade closed by SL or SQ", t0["status"] in ("CLOSED", "UNRESOLVED"),
              str(t0["status"]))
        check("exit same day (no overnight)",
              pd.isna(t0["exit_time"]) or str(t0["exit_time"])[:10] == date)
    check("ledger covers all signals", len(ledger) >= len(sig), f"{len(ledger)} vs {len(sig)}")
    execs = ledger[ledger["status"] == "EXECUTED"]
    check("ledger EXECUTED == trades", len(execs) == len(trades),
          f"{len(execs)} vs {len(trades)}")


# ------------------------------------------------------- signals-only mode ----
def test_signals_only():
    base = dt.datetime(2025, 1, 6, 9, 15)
    specs = [(100, 105, 106, 104), (100, 105, 106, 104), (110, 108, 109, 107),
             (111, 109, 110, 108)]
    rows = []
    for i, (c, e, v, o) in enumerate(specs):
        rows.append({"Datetime": base + dt.timedelta(minutes=5 * i), "Open": o,
                     "High": max(o, c) + 1, "Low": min(o, c) - 1, "Close": c,
                     "Volume": 0, "EMA_9": e, "VWAP": v})
    spot = pd.DataFrame(rows)
    sig = bt.generate_signals(spot, rule="CROSSOVER")
    check("one fresh crossover signals (no repeats)", len(sig) == 1, str(len(sig)))
    old_rule = bt.CONFIG["signal_rule"]; bt.CONFIG["signal_rule"] = "CROSSOVER"
    exp = bt.build_signal_export(spot, sig)
    bt.CONFIG["signal_rule"] = old_rule
    check("export row count", len(exp) == 1, str(len(exp)))
    if len(exp):
        r = exp.iloc[0]
        check("signal_id format", r["signal_id"] == "S000001", r["signal_id"])
        check("signal_type BUY_CE", r["signal_type"] == "BUY_CE")
        check("validation VALID", r["validation_status"] == "VALID", r["validation_status"])
        check("next candle ref present", pd.notna(r["next_candle_spot_open"]),
              str(r["next_candle_spot_open"]))
        check("signal low/high cols", r["signal_candle_low"] <= r["signal_candle_high"])
    # missing next candle -> kept, flagged (drop the 4th candle)
    spot2 = spot[spot["Datetime"] <= base + dt.timedelta(minutes=10)]
    sig2 = bt.generate_signals(spot2, rule="CROSSOVER")
    old_rule = bt.CONFIG["signal_rule"]
    bt.CONFIG["signal_rule"] = "CROSSOVER"
    exp2 = bt.build_signal_export(spot2, sig2)
    bt.CONFIG["signal_rule"] = old_rule
    check("signal kept without next candle", len(exp2) == 1, str(len(exp2)))
    check("next ref flagged unavailable",
          "NEXT_CANDLE_UNAVAILABLE" in exp2.iloc[0]["validation_status"],
          exp2.iloc[0]["validation_status"])
    check("no invented next price", pd.isna(exp2.iloc[0]["next_candle_spot_open"]))
    # only EMA9 crossed -> no signal
    rows3 = []
    for i, (c, e, v, o) in enumerate([(100, 105, 90, 104), (100, 105, 90, 104),
                                      (110, 108, 90, 107)]):
        rows3.append({"Datetime": base + dt.timedelta(minutes=5 * i), "Open": o,
                      "High": max(o, c) + 1, "Low": min(o, c) - 1, "Close": c,
                      "Volume": 0, "EMA_9": e, "VWAP": v})
    check("EMA9-only cross -> no signal", len(bt.generate_signals(pd.DataFrame(rows3), rule="CROSSOVER")) == 0)
    # only VWAP crossed -> no signal
    rows4 = []
    for i, (c, e, v, o) in enumerate([(100, 90, 106, 104), (100, 90, 106, 104),
                                      (110, 95, 109, 107)]):
        rows4.append({"Datetime": base + dt.timedelta(minutes=5 * i), "Open": o,
                      "High": max(o, c) + 1, "Low": min(o, c) - 1, "Close": c,
                      "Volume": 0, "EMA_9": e, "VWAP": v})
    check("VWAP-only cross -> no signal", len(bt.generate_signals(pd.DataFrame(rows4), rule="CROSSOVER")) == 0)
    # missing indicator -> no signal, no crash
    rows5 = [dict(r) for r in rows]
    rows5[2]["VWAP"] = np.nan
    check("NaN VWAP -> no signal", len(bt.generate_signals(pd.DataFrame(rows5), rule="CROSSOVER")) == 0)
    # infinite indicator -> no signal
    rows6 = [dict(r) for r in rows]
    rows6[2]["EMA_9"] = np.inf
    check("inf EMA9 -> no signal", len(bt.generate_signals(pd.DataFrame(rows6), rule="CROSSOVER")) == 0)
    # chronological ordering of export
    check("export chronological",
          list(exp["signal_datetime"]) == sorted(exp["signal_datetime"]))
    # empty input
    exp_e = bt.build_signal_export(pd.DataFrame(columns=["Datetime", "Open", "High",
                                                         "Low", "Close", "Volume",
                                                         "EMA_9", "VWAP"]),
                                   bt.generate_signals(pd.DataFrame(
                                       columns=["Datetime", "Open", "High", "Low",
                                                "Close", "Volume", "EMA_9", "VWAP"])))
    check("empty input -> empty export, no crash", len(exp_e) == 0)


# -------------------------------------------------------- continuation rule ----
def test_continuation_rule():
    base = dt.datetime(2025, 1, 6, 9, 15)
    # candles: 1 below both, 2 below both, 3 above both, 4 above both, 5 below both
    specs = [(100, 105, 106, 104), (98, 104, 105, 99), (110, 108, 109, 107),
             (112, 110, 111, 109), (95, 100, 101, 96)]
    rows = []
    for i, (c, e, v, o) in enumerate(specs):
        rows.append({"Datetime": base + dt.timedelta(minutes=5 * i), "Open": o,
                     "High": max(o, c) + 1, "Low": min(o, c) - 1, "Close": c,
                     "Volume": 0, "EMA_9": e, "VWAP": v})
    spot = pd.DataFrame(rows)
    sig = bt.generate_signals(spot, rule="CONTINUATION")
    dirs = [(str(r["signal_time"])[11:16], r["direction"]) for _, r in sig.iterrows()]
    check("continuation signals on every qualifying candle (first candle eligible)",
          dirs == [("09:15", "BEARISH"), ("09:20", "BEARISH"), ("09:25", "BULLISH"),
                   ("09:30", "BULLISH"), ("09:35", "BEARISH")], str(dirs))
    check("condition helper PE", bt.signal_conditions_ok(
        "BEARISH", 100, 105, 106, 999, 0, 0, rule="CONTINUATION") is True)
    check("condition helper CE", bt.signal_conditions_ok(
        "BULLISH", 110, 105, 106, 0, 999, 999, rule="CONTINUATION") is True)
    check("condition helper rejects mixed", bt.signal_conditions_ok(
        "BEARISH", 106, 105, 106, 0, 0, 0, rule="CONTINUATION") is False)
    # engine: first signal of the day enters; later signals skipped POSITION_OPEN
    import tempfile, os
    day = _day_opt()
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "opt.csv")
    dd = day.copy()
    dd["Date"] = "06/01/2025"
    dd[["Ticker", "Date", "Time", "Open", "High", "Low", "Close"]].to_csv(path, index=False)
    sig_full = bt.generate_signals(spot, rule="CONTINUATION")
    trades, ledger = bt.run_engine(spot, sig_full, {"2025-01-06": path})
    check("continuation engine traded", len(trades) >= 1, str(len(trades)))
    statuses = ledger["status"].value_counts().to_dict()
    check("no duplicate EXECUTED rows for one position", statuses.get("EXECUTED", 0) == len(trades),
          str(statuses))
    check("every signal disposition recorded", statuses.get("QUALIFIED", 0) == 0, str(statuses))
    execs = ledger[ledger["status"] == "EXECUTED"]
    check("continuation ledger EXECUTED == trades", len(execs) == len(trades),
          f"{len(execs)} vs {len(trades)}")


if __name__ == "__main__":
    for fn in [test_tickers, test_atm, test_entry, test_exits, test_accounting,
               test_signals, test_engine_integration, test_signals_only,
               test_continuation_rule]:
        print(f"\n== {fn.__name__} ==")
        fn()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
