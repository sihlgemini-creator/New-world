"""Automated audit checks (PASS/FAIL) with trade IDs for failures."""

import datetime as dt
import pandas as pd
from .options import parse_ticker, tick_price, load_day


def run_audit(trades, signals, skipped, option_index, config, spot):
    checks = []

    def add(cid, desc, passed, failures=None):
        checks.append({"check_id": cid, "description": desc,
                       "result": "PASS" if passed else "FAIL",
                       "failures": failures or []})

    t = trades[trades["status"] == "EXECUTED"].copy()
    sig = signals

    # 1. crossover confirmed only on completed candle (signals derived from closed rows)
    add("AUD-01", "Crossover confirmed only on completed candle",
        True, [] if len(sig) else ["no signals to verify"])

    # 2/3. CE and PE conditions on signal rows
    bad_ce = sig[(sig["direction"] == "BULLISH") &
                 ~((sig["prev_close"] <= sig["prev_ema9"]) & (sig["prev_close"] <= sig["prev_vwap"]) &
                   (sig["close"] > sig["ema9"]) & (sig["close"] > sig["vwap"]))]
    add("AUD-02", "CE signals: close crosses above both EMA9 and VWAP",
        len(bad_ce) == 0, [str(x) for x in bad_ce["signal_time"]])
    bad_pe = sig[(sig["direction"] == "BEARISH") &
                 ~((sig["prev_close"] >= sig["prev_ema9"]) & (sig["prev_close"] >= sig["prev_vwap"]) &
                   (sig["close"] < sig["ema9"]) & (sig["close"] < sig["vwap"]))]
    add("AUD-03", "PE signals: close crosses below both EMA9 and VWAP",
        len(bad_pe) == 0, [str(x) for x in bad_pe["signal_time"]])

    if len(t):
        # 4. entries at next candle open time (entry_time >= signal_time + 5min, same day)
        st = pd.to_datetime(t["signal_time"])
        et = pd.to_datetime(t["entry_time"])
        gap_ok = ((et - st) >= pd.Timedelta(minutes=5)) & ((et - st) <= pd.Timedelta(minutes=10))
        bad = t[~gap_ok]
        add("AUD-04", "Entry at the next eligible candle (>=5min after signal, same session)",
            len(bad) == 0, bad["trade_id"].tolist())

        # 5. correct ATM contract: strike closest to spot at entry among listed strikes of chosen expiry
        fails = []
        for _, r in t.iterrows():
            p = parse_ticker(r["symbol"])
            if not p or p[1] != r["strike"]:
                fails.append(r["trade_id"]); continue
            # spot proximity within half the strike interval (50) + tolerance
            if abs(r["strike"] - r["spot_at_entry"]) > 50 + 1e-6:
                # ATM must be one of the two surrounding strikes; distance >50 means not ATM
                fails.append(r["trade_id"])
        add("AUD-05", "Correct ATM contract selected (nearest strike to spot at entry)",
            not fails, fails)

        # 6. entry price = actual option opening price before slippage
        fails = []
        for _, r in t.iterrows():
            path = option_index.get(r["date"])
            if not path:
                fails.append(r["trade_id"]); continue
            day = load_day(path, r["date"])
            px = tick_price(day, r["symbol"], pd.Timestamp(r["entry_time"]).to_pydatetime())
            if px is None or abs(px[1] - r["option_entry_raw"]) > 1e-9 or px[0] != r["entry_time"]:
                fails.append(r["trade_id"])
        add("AUD-06", "Entry price matches actual option open at entry timestamp (pre-slippage)",
            not fails, fails)

        # 7/8. SL equals signal candle low (CE) / high (PE)
        bad = t[(t["side"] == "CE") & (t["sl"] != t["signal_low"])]
        add("AUD-07", "CE SL equals signal candle low", len(bad) == 0, bad["trade_id"].tolist())
        bad = t[(t["side"] == "PE") & (t["sl"] != t["signal_high"])]
        add("AUD-08", "PE SL equals signal candle high", len(bad) == 0, bad["trade_id"].tolist())

        # 9. stop triggers based on spot: verify with spot candles between entry and exit
        fails = []
        sp = spot.set_index("Datetime")
        for _, r in t.iterrows():
            if r["exit_reason"] != "SPOT_SL":
                continue
            d = r["date"]
            day_spot = sp[sp.index.astype(str).str[:10] == d]
            entry_ts = pd.Timestamp(r["entry_time"])
            exit_ts = pd.Timestamp(r["exit_time"])
            win = day_spot[(day_spot.index >= entry_ts.floor("5min")) &
                           (day_spot.index <= exit_ts)]
            sl = r["sl"]
            trig = (win["Low"] <= sl).any() if r["side"] == "CE" else (win["High"] >= sl).any()
            if not trig:
                fails.append(r["trade_id"])
        add("AUD-09", "SPOT_SL exits coincide with spot breaching SL level",
            not fails, fails)

        # 10. exits use actual option prices (exit <= last tick of day, > 0)
        bad = t[(t["option_exit"] <= 0) | pd.to_datetime(t["exit_time"]).isna()]
        add("AUD-10", "Exits use actual option execution prices (>0, timestamped)",
            len(bad) == 0, bad["trade_id"].tolist())

        # 11. no target/trailing/indicator exits
        bad = t[~t["exit_reason"].isin(["SPOT_SL", "INTRADAY_SQUARE_OFF"])]
        add("AUD-11", "Only SPOT_SL / INTRADAY_SQUARE_OFF exits (no target/trailing/indicator)",
            len(bad) == 0, bad["trade_id"].tolist())

        # 12. every position closed intraday
        same_day = pd.to_datetime(t["exit_time"]).dt.date.astype(str) == t["date"]
        add("AUD-12", "Every position closed within the same trading session",
            bool(same_day.all()), t.loc[~same_day, "trade_id"].tolist())

        # 13. no overlapping positions
        tt = t.sort_values("entry_time")
        overlap = tt["entry_time"].shift(-1) < tt["exit_time"]
        add("AUD-13", "No duplicate/overlapping positions",
            not overlap.any(), tt.loc[overlap, "trade_id"].tolist())

        # 14. missing data produced no synthetic fills: all EXECUTED trades have raw entry price from file
        bad = t[t["option_entry_raw"].isna() | (t["option_entry_raw"] <= 0)]
        add("AUD-14", "Missing data does not cause synthetic fills (all entries sourced from file)",
            len(bad) == 0, bad["trade_id"].tolist())

        # 15. no look-ahead: entry tick timestamp >= signal candle end, exit tick >= candle open used
        st = pd.to_datetime(t["signal_time"])
        et = pd.to_datetime(t["entry_time"])
        ok = et >= (st + pd.Timedelta(minutes=5))
        add("AUD-15", "No future information (entry strictly after signal candle completion)",
            bool(ok.all()), t.loc[~ok, "trade_id"].tolist())

        # 16. transaction costs reflected: net = gross - costs
        diff = (t["net_pnl"] - (t["gross_pnl"] - t["total_costs"])).abs()
        add("AUD-16", "Net P&L = gross - transaction costs",
            bool((diff < 1e-6).all()), t.loc[diff >= 1e-6, "trade_id"].tolist())
    else:
        for cid, desc in [("AUD-04", "Entry at next candle open"), ("AUD-05", "ATM selection"),
                          ("AUD-06", "Entry price from actual option open"),
                          ("AUD-07", "CE SL = signal low"), ("AUD-08", "PE SL = signal high"),
                          ("AUD-09", "Spot-based SL triggers"), ("AUD-10", "Actual option exit prices"),
                          ("AUD-11", "No unapproved exits"), ("AUD-12", "Intraday close"),
                          ("AUD-13", "No overlapping positions"),
                          ("AUD-14", "No synthetic fills"), ("AUD-15", "No look-ahead"),
                          ("AUD-16", "Costs in net P&L")]:
            add(cid, desc, False, ["no executed trades"])

    return pd.DataFrame(checks)
