"""Event-driven backtest engine.

Spot 5-min candles drive signal generation and the spot-based stop-loss.
Option 1-minute ticks provide entry/exit fills. One position at a time,
no overnight holding, square-off at configured time (default 15:15 IST).

Documented conservative intrabar assumption (5-min spot, 1-min options):
when a spot candle breaches the SL intrabar, the exit uses the FIRST option
tick at or after that candle's open time. This never fabricates a price and
never uses future information; affected trades carry warning CONSERVATIVE_INTRABAR_SL.
When SL and square-off fall on the same candle, the SL is applied first
(never choosing the more profitable outcome); flagged CONFLICT_SL_SQ_SAME_CANDLE.
"""

import datetime as dt
import pandas as pd

from .options import load_day, select_atm, tick_price
from . import lot_size_for


def run(spot, signals, option_index, config):
    trades = []
    skipped = []
    spot = spot.reset_index(drop=True)
    trade_counter = [0]

    for date, day_sigs in signals.groupby("date"):
        day_spot = spot[spot["Datetime"].astype(str).str[:10] == date]
        if day_spot.empty:
            continue
        day_spot = day_spot.sort_values("Datetime").reset_index(drop=True)
        opt_path = option_index.get(date)
        day_opt = None
        if opt_path:
            try:
                day_opt = load_day(opt_path, date)
            except Exception as ex:  # unreadable file -> skip day, no synthetic fills
                for _, s in day_sigs.iterrows():
                    skipped.append({**s.to_dict(), "status": "SKIPPED",
                                    "reason": f"OPTION_FILE_ERROR:{ex}"})
                continue
        if day_opt is None or day_opt.empty:
            reason = "NO_OPTION_DATA_FILE" if opt_path is None else "EMPTY_OPTION_FILE"
            for _, s in day_sigs.iterrows():
                skipped.append({**s.to_dict(), "status": "SKIPPED", "reason": reason})
            continue

        so_h, so_m = map(int, config["square_off_time"].split(":"))
        so_ts = dt.datetime.combine(dt.date.fromisoformat(date), dt.time(so_h, so_m))
        le_h, le_m = map(int, config["last_entry_time"].split(":"))
        last_entry_ts = dt.datetime.combine(dt.date.fromisoformat(date), dt.time(le_h, le_m))

        candles = day_spot.to_dict("records")
        n = len(candles)
        position = None
        pending = {}  # signal_time -> list of signal dicts
        for _, s in day_sigs.iterrows():
            pending.setdefault(s["signal_time"], []).append(s.to_dict())

        for i in range(1, n):
            cur = candles[i]
            ts = cur["Datetime"]
            if not isinstance(ts, dt.datetime):
                ts = pd.Timestamp(ts).to_pydatetime()

            if position is not None:
                out = _check_exit(position, cur, ts, day_opt, so_ts, config)
                if out is not None:
                    reason, exit_ts, exit_px, warn = out
                    _close_trade(trades[-1], exit_ts, exit_px, reason, config, warn)
                    position = None
            if position is not None:
                continue

            sigs = pending.pop(candles[i - 1]["Datetime"], [])
            if len(sigs) > 1:
                # bullish + bearish on same timestamp: flag conflict, do not trade
                for s in sigs:
                    skipped.append({**s, "status": "INVALID",
                                    "reason": "CONFLICT_BULLISH_BEARISH_SAME_TIMESTAMP"})
                continue
            for s in sigs:
                res = _try_enter(s, cur, ts, day_opt, config, date,
                                 last_entry_ts, trade_counter)
                if res["status"] == "EXECUTED":
                    trades.append(res["trade"])
                    position = res["position"]
                    break
                skipped.append({**s, "status": res["status"], "reason": res["reason"]})

        if position is not None:  # should never happen; no synthetic fills
            trades[-1]["status"] = "INVALID"
            trades[-1]["warnings"] = (
                trades[-1].get("warnings", "") + ";POSITION_OPEN_AT_EOD").strip(";")
            position = None

    for i, t in enumerate(trades, 1):
        t["trade_id"] = f"T{i:05d}"
    return pd.DataFrame(trades), pd.DataFrame(skipped)


def _check_exit(position, candle, ts, day_opt, so_ts, config):
    sl = position["sl"]
    slip = config["slippage_points"]
    is_ce = position["side"] == "CE"
    hit = (candle["Open"] <= sl) if is_ce else (candle["Open"] >= sl)
    intrabar = (candle["Low"] <= sl) if is_ce else (candle["High"] >= sl)
    same_sq = ts >= so_ts
    if hit or intrabar:
        px = tick_price(day_opt, position["symbol"], ts)
        warn = "CONSERVATIVE_INTRABAR_SL"
        if px is None:
            sub = day_opt[day_opt["Ticker"] == position["symbol"]].sort_values("ts")
            if sub.empty:
                return None
            r = sub.iloc[-1]
            px = (r["ts"], float(r["Close"]))
            warn = "SL_TICK_FALLBACK_LAST_TICK"
        if same_sq:
            warn += ";CONFLICT_SL_SQ_SAME_CANDLE"
        return "SPOT_SL", px[0], max(px[1] - slip, 0.0), warn
    if ts >= so_ts:
        px = tick_price(day_opt, position["symbol"], so_ts)
        if px is None:
            sub = day_opt[day_opt["Ticker"] == position["symbol"]].sort_values("ts")
            if sub.empty:
                return None
            r = sub.iloc[-1]
            return ("INTRADAY_SQUARE_OFF", r["ts"], max(float(r["Close"]) - slip, 0.0),
                    "SQ_OFF_FALLBACK_LAST_TICK")
        return "INTRADAY_SQUARE_OFF", px[0], max(px[1] - slip, 0.0), ""
    return None


def _try_enter(s, candle, ts, day_opt, config, date, last_entry_ts, trade_counter):
    side = "CE" if s["direction"] == "BULLISH" else "PE"
    if ts > last_entry_ts:
        return {"status": "SKIPPED", "reason": "ENTRY_AFTER_LAST_ENTRY_TIME"}
    sl = s["low"] if side == "CE" else s["high"]
    spot_open = candle["Open"]
    if side == "CE" and spot_open < sl:
        return {"status": "INVALID", "reason": "ENTRY_GAP_BEYOND_SIGNAL_SL"}
    if side == "PE" and spot_open > sl:
        return {"status": "INVALID", "reason": "ENTRY_GAP_BEYOND_SIGNAL_SL"}

    sel, err = select_atm(day_opt, side, spot_open, date, config["expiry_rule"])
    if sel is None:
        return {"status": "SKIPPED", "reason": f"ATM_SELECTION_FAILED:{err}"}
    symbol, strike, expiry = sel
    entry = tick_price(day_opt, symbol, ts)
    if entry is None:
        return {"status": "SKIPPED", "reason": "NO_OPTION_TICK_FOR_ENTRY"}
    entry_ts, entry_px = entry
    slip = config["slippage_points"]
    entry_px_exec = entry_px + slip

    lot = lot_size_for(config, date)
    trade_counter[0] += 1
    trade = {
        "trade_id": f"TMP{trade_counter[0]}",
        "date": date,
        "direction": s["direction"],
        "side": side,
        "signal_time": s["signal_time"],
        "signal_open": s["open"], "signal_high": s["high"], "signal_low": s["low"],
        "signal_close": s["close"], "signal_ema9": s["ema9"], "signal_vwap": s["vwap"],
        "prev_close": s["prev_close"], "prev_ema9": s["prev_ema9"],
        "prev_vwap": s["prev_vwap"],
        "strike": strike, "expiry": expiry, "symbol": symbol,
        "entry_time": entry_ts, "spot_at_entry": spot_open,
        "option_entry_raw": entry_px, "option_entry": entry_px_exec,
        "sl": sl, "qty": lot, "lot_size": lot,
        "status": "OPEN", "warnings": "",
    }
    position = {"side": side, "sl": sl, "symbol": symbol}
    return {"status": "EXECUTED", "trade": trade, "position": position}


def _close_trade(trade, exit_ts, exit_px, reason, config, warn):
    qty = trade["qty"]
    buy_val = trade["option_entry"] * qty
    sell_val = exit_px * qty
    gross = sell_val - buy_val
    c = config["costs"]
    brokerage = 2 * c["brokerage_per_order"]
    stt = sell_val * c["stt_pct"]
    txn = (buy_val + sell_val) * c["exchange_txn_pct"]
    gst = (brokerage + txn) * c["gst_pct"]
    stamp = buy_val * c["stamp_duty_pct_buy"]
    costs = brokerage + stt + txn + gst + stamp
    entry_ts = pd.Timestamp(trade["entry_time"]).to_pydatetime()
    trade.update({
        "exit_time": exit_ts, "exit_reason": reason, "option_exit": exit_px,
        "gross_pnl": gross, "total_costs": costs, "net_pnl": gross - costs,
        "brokerage": brokerage, "stt": stt, "txn_charges": txn,
        "gst": gst, "stamp_duty": stamp,
        "holding_minutes": (exit_ts - entry_ts).total_seconds() / 60,
        "capital_allocated": buy_val,
        "return_pct": (gross - costs) / buy_val * 100 if buy_val else None,
        "status": "EXECUTED",
        "warnings": warn,
    })
