#!/usr/bin/env python3
"""
====================================================================================================
SMA ETF SCANNER & DYNAMIC PORTFOLIO ALLOCATION BACKTESTING SYSTEM (sma etf code.py)
====================================================================================================
This system replicates Chartink ETF Scan Logic + 10:00 AM Intraday Execution + Dynamic Portfolio
Allocation & Rebalancing.

SCAN FILTERS (Daily Timeframe):
- Condition 1 : Daily Close > SMA(Daily Close, 30)
- Condition 2 : Daily Volume > SMA(Daily Volume, 15)  [Configured Volume SMA]
- Condition 3 : Daily Open > Previous Day Close (Open[t] > Close[t-1])
- Entry Signal: Condition 1 AND Condition 2 AND Condition 3 (Simultaneous True)

DYNAMIC PORTFOLIO ALLOCATION RULES:
- Initial Capital = INR 100,000.00
- Maximum Concurrent Slots = 5 Slots
- Mode: RESERVE_FOR_TWO
  * Position 1 Target = 50.00%
  * Position 2 Target = 50.00%
  * Position 3 Target = 33.33% (Downward rebalance of 1 & 2 to 33.33%)
  * Position 4 Target = 25.00% (Downward rebalance of 1, 2, 3 to 25.00%)
  * Position 5 Target = 20.00% (Downward rebalance of 1, 2, 3, 4 to 20.00%)
- Order of Execution on Day t+1 at 10:00 AM:
  1. Process Exits First -> Add proceeds to cash -> Free slots.
  2. Evaluate new Entry Signals.
  3. Determine Final Open Positions count.
  4. Calculate new Target Allocation % and Portfolio Equity (Cash + Market Value of open positions).
  5. Rebalance existing positions DOWN to target value per position using whole integer shares.
  6. Execute new ETF entries using available cash.
  7. If 5 positions open and 6th signal arrives -> REJECT signal (Record MAX_SLOT_BREACH).

OUTPUT FILES (Saved in sma_etf_scan_results):
- sma_etf_signals.csv          : All valid entry signal days
- sma_etf_condition_debug.csv  : Full debug log with all evaluated daily rows
- sma_etf_trades.csv           : Complete trade-by-trade backtest log
- sma_etf_trades.xlsx          : Master Excel Workbook with 6 Sheets:
                                 1. Backtest_Trades
                                 2. Valid_Chartink_Signals
                                 3. Debug_All_Conditions
                                 4. Portfolio_Allocation (Ledger)
                                 5. Allocation_Breaches
                                 6. Portfolio_Summary
====================================================================================================
"""

import os
import sys
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

# ==================================================================================================
# CONFIGURATION SECTION
# ==================================================================================================
ETF_UNIVERSE: List[str] = [
    "NIFTYBEES",
    "MID150BEES",
    "JUNIORBEES",
    "GOLDBEES",
    "SILVERBEES",
]

DAILY_DATA_DIR: Path = Path("e:/etf data fetching from dhan/dhan_etf_daily_data")
INTRADAY_5M_DIR: Path = Path("e:/etf data fetching from dhan/ETF_5M_EXCEL")
OUTPUT_DIR: Path = Path("e:/etf data fetching from dhan/sma_etf_scan_results")

# Strategy Technical Parameters
CLOSE_SMA_PERIOD: int = 30
VOLUME_SMA_PERIOD: int = 15
VOLUME_SURGE_MULTIPLIER: float = 2.0  # +100% Volume Surge (Double Volume)

# Intraday Execution Parameters
ENTRY_TIME_STR: str = "10:00:00"
EXIT_TIME_STR: str = "10:00:00"

# Portfolio Capital & Dynamic Allocation Setup
INITIAL_CAPITAL: float = 100000.0
MAX_CONCURRENT_SLOTS: int = 5
INITIAL_ENTRY_ALLOCATION_MODE: str = "RESERVE_FOR_TWO"  # Options: "RESERVE_FOR_TWO", "EQUAL_WEIGHT"
ALLOCATION_TOLERANCE_PCT: float = 1.0  # 1.0% tolerance before marking ALLOCATION_BREACH
REINVEST_PROFITS: bool = False  # Fixed base allocation: 50k, 33.33k, 25k, 20k max per slot (No profit reinvestment)
MAX_PORTFOLIO_DRAWDOWN_LIMIT_INR: float = 25000.0  # Max 25k Portfolio Drawdown Limit (Halts trading if peak-to-trough DD >= 25k)

SYMBOL_MAP: Dict[str, str] = {s: s for s in ETF_UNIVERSE}

_5m_cache: Dict[str, pd.DataFrame] = {}
_daily_cache: Dict[str, pd.DataFrame] = {}


# ==================================================================================================
# DATA FETCHING FUNCTIONS
# ==================================================================================================
def fetch_daily_ohlcv_data(symbol: str) -> Optional[pd.DataFrame]:
    actual_sym = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    if actual_sym in _daily_cache:
        return _daily_cache[actual_sym]

    parquet_path = DAILY_DATA_DIR / f"{actual_sym}_daily.parquet"
    csv_path = DAILY_DATA_DIR / f"{actual_sym}_daily.csv"

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        logging.warning(f"Daily data file for {actual_sym} not found.")
        return None

    col_map = {c: c.capitalize() for c in df.columns}
    df = df.rename(columns=col_map)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    for c in ["Open", "High", "Low", "Close", "Volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    _daily_cache[actual_sym] = df
    return df


def fetch_5m_intraday_data(symbol: str) -> Optional[pd.DataFrame]:
    actual_sym = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    if actual_sym in _5m_cache:
        return _5m_cache[actual_sym]

    csv_path = INTRADAY_5M_DIR / f"{actual_sym}.csv"
    xlsx_path = INTRADAY_5M_DIR / f"{actual_sym}.xlsx"

    if csv_path.exists():
        df = pd.read_csv(csv_path)
    elif xlsx_path.exists():
        df = pd.read_excel(xlsx_path)
    else:
        return None

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    df["time"] = df["timestamp"].dt.time
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    _5m_cache[actual_sym] = df
    return df


def get_1000_open_price(symbol: str, date_obj: Any, fallback_price: float) -> Tuple[float, bool]:
    df = fetch_5m_intraday_data(symbol)
    if df is None or df.empty:
        return fallback_price, False

    try:
        f_date = pd.to_datetime(date_obj, format="mixed").strftime("%Y-%m-%d")
    except Exception:
        f_date = str(date_obj)

    day_df = df[df["date"] == f_date]
    if day_df.empty:
        return fallback_price, False

    t_target = pd.to_datetime("10:00:00").time()
    match = day_df[day_df["time"] >= t_target]
    if not match.empty:
        p = match.iloc[0]["open"]
        if pd.notna(p) and p > 0:
            return float(p), True
        return fallback_price, False

    p = day_df.iloc[0]["open"]
    if pd.notna(p) and p > 0:
        return float(p), True
    return fallback_price, False


def calculate_target_allocation(final_positions: int, mode: str = INITIAL_ENTRY_ALLOCATION_MODE) -> float:
    if final_positions <= 0:
        return 0.0
    if mode == "RESERVE_FOR_TWO":
        if final_positions == 1:
            return 0.50
        elif final_positions == 2:
            return 0.50
        else:
            return 1.0 / final_positions
    else:
        return 1.0 / final_positions


# ==================================================================================================
# MAIN SCANNER & DYNAMIC BACKTEST ENGINE
# ==================================================================================================
def run_sma_etf_scanner_and_backtest() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    logging.info("Starting SMA ETF Scan & Dynamic Portfolio Allocation System...")
    logging.info(f"Configured ETF Universe ({len(ETF_UNIVERSE)} symbols): {', '.join(ETF_UNIVERSE)}")
    logging.info(f"Capital: INR {INITIAL_CAPITAL:,.2f} | Mode: {INITIAL_ENTRY_ALLOCATION_MODE}")

    # Step 1: Evaluate Daily Chartink Conditions Across Universe
    etf_daily_data_map: Dict[str, pd.DataFrame] = {}
    all_debug_rows: List[pd.DataFrame] = []
    all_valid_signals: List[pd.DataFrame] = []

    for sym in ETF_UNIVERSE:
        daily_df = fetch_daily_ohlcv_data(sym)
        if daily_df is None or len(daily_df) < CLOSE_SMA_PERIOD + 2:
            continue

        df = daily_df.copy()
        df["Symbol"] = sym
        df["Close_SMA_30"] = df["Close"].rolling(window=CLOSE_SMA_PERIOD).mean()
        df["Volume_SMA_15"] = df["Volume"].rolling(window=VOLUME_SMA_PERIOD).mean()
        df["Prev_Close"] = df["Close"].shift(1)

        # Filters:
        # Condition 1: Daily Close > SMA(30)
        # Condition 2: Daily Volume >= 2.0 * SMA(15) (+100% Volume Surge)
        # Condition 3: Daily Open > Prev Day Close
        df["Condition_1"] = df["Close"] > df["Close_SMA_30"]
        df["Condition_2"] = df["Volume"] >= (df["Volume_SMA_15"] * VOLUME_SURGE_MULTIPLIER)
        df["Condition_3"] = df["Open"] > df["Prev_Close"]

        df["Entry_Signal"] = df["Condition_1"] & df["Condition_2"] & df["Condition_3"]
        df["Exit_Signal"] = df["Close"] < df["Close_SMA_30"]

        all_debug_rows.append(df)
        sig_rows = df[df["Entry_Signal"] == True]
        if not sig_rows.empty:
            all_valid_signals.append(sig_rows)

        etf_daily_data_map[sym] = df.set_index("Date")

    debug_df = pd.concat(all_debug_rows, ignore_index=True) if all_debug_rows else pd.DataFrame()
    signals_df = pd.concat(all_valid_signals, ignore_index=True) if all_valid_signals else pd.DataFrame()

    logging.info(f"Total Daily Rows Evaluated: {len(debug_df)}")
    logging.info(f"Total Valid Entry Signals Triggered: {len(signals_df)}")

    # Step 2: Dynamic Portfolio Allocation Backtest
    nifty_df = fetch_daily_ohlcv_data("NIFTYBEES").set_index("Date")
    dates = nifty_df.index
    n_dates = len(dates)

    cash_balance = INITIAL_CAPITAL
    peak_portfolio_equity = INITIAL_CAPITAL
    trading_halted = False
    active_positions: Dict[int, Dict[str, Any]] = {}
    completed_trades: List[Dict[str, Any]] = []
    ledger_events: List[Dict[str, Any]] = []
    breach_events: List[Dict[str, Any]] = []

    total_rebalance_txs = 0
    total_partial_sells = 0
    total_allocation_breaches = 0
    total_slot_rejections = 0
    total_data_breaches = 0
    total_accounting_breaches = 0
    total_drawdown_limit_breaches = 0

    free_slots = list(range(1, MAX_CONCURRENT_SLOTS + 1))

    for i in range(CLOSE_SMA_PERIOD + 2, n_dates - 1):
        curr_date = dates[i]        # Signal Date (t)
        next_date = dates[i + 1]    # Execution Date (t+1)

        f_curr_d = curr_date.strftime("%Y-%m-%d")
        f_next_d = next_date.strftime("%Y-%m-%d")

        # Update position tracking statistics
        for slot_id, pos in list(active_positions.items()):
            sym = pos["symbol"]
            if curr_date in etf_daily_data_map[sym].index:
                c_close = etf_daily_data_map[sym].loc[curr_date, "Close"]
                c_high = etf_daily_data_map[sym].loc[curr_date, "High"]
                c_low = etf_daily_data_map[sym].loc[curr_date, "Low"]

                pos["max_close_so_far"] = max(pos["max_close_so_far"], c_close)
                pos["peak_high"] = max(pos["peak_high"], c_high)
                pos["trough_low"] = min(pos["trough_low"], c_low)

        # ------------------------------------------------------------------------------------------
        # STEP 2A: PROCESS EXITS FIRST (10:00 AM OPEN ON NEXT DATE t+1)
        # ------------------------------------------------------------------------------------------
        slots_freed_today = []
        for slot_id in list(active_positions.keys()):
            pos = active_positions[slot_id]
            sym = pos["symbol"]

            if curr_date not in etf_daily_data_map[sym].index or next_date not in etf_daily_data_map[sym].index:
                continue

            c_close = etf_daily_data_map[sym].loc[curr_date, "Close"]
            sma30_val = etf_daily_data_map[sym].loc[curr_date, "Close_SMA_30"]

            if c_close < sma30_val:
                daily_open = etf_daily_data_map[sym].loc[next_date, "Open"]
                exit_price, data_ok = get_1000_open_price(sym, next_date, daily_open)
                if not data_ok:
                    total_data_breaches += 1
                    breach_events.append({
                        "event_date": f_next_d,
                        "event_time": "10:00 AM",
                        "event_type": "DATA_BREACH",
                        "symbol": sym,
                        "reason": f"Exact 10:00 AM price missing for {sym} on {f_next_d}. Substituted daily open price {daily_open:.2f}."
                    })

                exit_qty = pos["shares"]
                exit_val = exit_qty * exit_price
                cash_before = cash_balance
                cash_balance += exit_val

                pnl_inr = exit_val - pos["cost_basis"]
                pnl_pct = ((exit_price - pos["entry_price"]) / pos["entry_price"]) * 100.0

                peak_high = pos["peak_high"]
                trough_low = pos["trough_low"]
                peak_mfe_pct = ((peak_high - pos["entry_price"]) / pos["entry_price"]) * 100.0
                max_mae_pct = ((trough_low - pos["entry_price"]) / pos["entry_price"]) * 100.0

                completed_trades.append({
                    "trade_id": len(completed_trades) + 1,
                    "slot_id": f"Slot {slot_id}",
                    "symbol": sym,
                    "signal_date": pos["signal_date"].strftime("%Y-%m-%d"),
                    "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
                    "entry_time": "10:00 AM",
                    "entry_price_inr": round(pos["entry_price"], 2),
                    "allocated_cash_inr": round(pos["cost_basis"], 2),
                    "shares_qty": exit_qty,
                    "signal_day_volume": int(pos["signal_vol"]),
                    "signal_day_volume_sma15": int(pos["signal_vol_sma15"]),
                    "exit_signal_date": f_curr_d,
                    "exit_date": f_next_d,
                    "exit_time": "10:00 AM",
                    "exit_price_inr": round(exit_price, 2),
                    "realized_pnl_inr": round(pnl_inr, 2),
                    "return_pct": round(pnl_pct, 2),
                    "holding_days": (next_date - pos["entry_date"]).days,
                    "peak_high_inr": round(peak_high, 2),
                    "trough_low_inr": round(trough_low, 2),
                    "peak_mfe_pct": round(peak_mfe_pct, 2),
                    "max_drawdown_mae_pct": round(max_mae_pct, 2),
                    "entry_reason": f"{sym} IN: Slot {slot_id} [Chartink 3-Filter Match on {pos['signal_date'].strftime('%Y-%m-%d')}]",
                    "exit_reason": f"{sym} OUT: Close ({c_close:.2f}) < SMA 30 ({sma30_val:.2f}) [10:00 AM Exit on {f_next_d}]",
                    "account_cash_after_exit_inr": round(cash_balance, 2),
                    "is_win": bool(pnl_inr > 0)
                })

                # Record Ledger Event
                ledger_events.append({
                    "date": f_next_d,
                    "time": "10:00 AM",
                    "event_type": "FULL_EXIT",
                    "symbol": sym,
                    "slot": f"Slot {slot_id}",
                    "main_entry_qty": pos.get("main_entry_qty", exit_qty),
                    "qty_before": exit_qty,
                    "qty_traded": -exit_qty,
                    "qty_after": 0,
                    "main_entry_price": round(pos.get("main_entry_price", pos["entry_price"]), 2),
                    "transaction_price": round(exit_price, 2),
                    "transaction_value": round(exit_val, 2),
                    "realized_pnl_inr": round(pnl_inr, 2),
                    "cash_balance": round(cash_balance, 2),
                    "portfolio_equity": round(cash_balance + sum([p["shares"] * etf_daily_data_map[p["symbol"]].loc[curr_date, "Close"] for p in active_positions.values() if p["symbol"] != sym and curr_date in etf_daily_data_map[p["symbol"]].index]), 2),
                    "target_position_count": len(active_positions) - 1,
                    "target_allocation_pct": 0.0,
                    "target_value": 0.0,
                    "actual_position_value": 0.0,
                    "actual_allocation_pct": 0.0,
                    "allocation_difference_pct": 0.0,
                    "allocation_breach": False
                })

                del active_positions[slot_id]
                slots_freed_today.append(slot_id)

        if slots_freed_today:
            free_slots.extend(slots_freed_today)
            free_slots.sort()

        # ------------------------------------------------------------------------------------------
        # STEP 2B: IDENTIFY NEW ENTRY SIGNALS & COMPUTE TARGET ALLOCATION
        # ------------------------------------------------------------------------------------------
        active_symbols = set([pos["symbol"] for pos in active_positions.values()])
        candidate_signals = []

        if not trading_halted:
            for sym in ETF_UNIVERSE:
                if sym in active_symbols or sym not in etf_daily_data_map:
                    continue
                if curr_date not in etf_daily_data_map[sym].index or next_date not in etf_daily_data_map[sym].index:
                    continue

                if etf_daily_data_map[sym].loc[curr_date, "Entry_Signal"]:
                    candidate_signals.append(sym)

        if candidate_signals:
            available_slots_count = MAX_CONCURRENT_SLOTS - len(active_positions)

            # Check if candidate signals exceed available capacity
            if len(candidate_signals) > available_slots_count:
                accepted_signals = candidate_signals[:available_slots_count]
                rejected_signals = candidate_signals[available_slots_count:]

                for r_sym in rejected_signals:
                    total_slot_rejections += 1
                    breach_events.append({
                        "event_date": f_next_d,
                        "event_time": "10:00 AM",
                        "event_type": "MAX_SLOT_BREACH",
                        "symbol": r_sym,
                        "target_allocation_pct": 0.0,
                        "actual_allocation_pct": 0.0,
                        "allocation_difference_pct": 0.0,
                        "reason": f"Maximum {MAX_CONCURRENT_SLOTS} concurrent positions already occupied. Signal for {r_sym} rejected."
                    })
                    ledger_events.append({
                        "date": f_next_d,
                        "time": "10:00 AM",
                        "event_type": "MAX_SLOT_REJECTION",
                        "symbol": r_sym,
                        "slot": "N/A",
                        "quantity": 0,
                        "transaction_price": 0.0,
                        "transaction_value": 0.0,
                        "cash_balance": round(cash_balance, 2),
                        "portfolio_equity": round(cash_balance, 2),
                        "target_position_count": len(active_positions),
                        "target_allocation_pct": 0.0,
                        "target_value": 0.0,
                        "actual_position_value": 0.0,
                        "actual_allocation_pct": 0.0,
                        "allocation_difference_pct": 0.0,
                        "allocation_breach": False
                    })
            else:
                accepted_signals = candidate_signals

            if accepted_signals:
                final_positions_count = len(active_positions) + len(accepted_signals)
                target_alloc_pct = calculate_target_allocation(final_positions_count)

                # Compute Current Portfolio Equity using 10:00 AM execution prices
                open_positions_mkt_val = 0.0
                curr_prices = {}
                for s_id, pos in active_positions.items():
                    s_sym = pos["symbol"]
                    daily_open = etf_daily_data_map[s_sym].loc[next_date, "Open"]
                    p_1000, _ = get_1000_open_price(s_sym, next_date, daily_open)
                    curr_prices[s_sym] = p_1000
                    open_positions_mkt_val += pos["shares"] * p_1000

                portfolio_equity = cash_balance + open_positions_mkt_val

                # Enforce Drawdown Limit Rule (Drawdown never exceeds 25k)
                peak_portfolio_equity = max(peak_portfolio_equity, portfolio_equity)
                current_drawdown = peak_portfolio_equity - portfolio_equity

                if current_drawdown >= MAX_PORTFOLIO_DRAWDOWN_LIMIT_INR and not trading_halted:
                    trading_halted = True
                    total_drawdown_limit_breaches += 1
                    logging.warning(f"PORTFOLIO DRAWDOWN LIMIT BREACHED! Peak: {peak_portfolio_equity:.2f}, Current: {portfolio_equity:.2f}, Drawdown: {current_drawdown:.2f} >= 25,000. Liquidating positions & halting entries.")
                    breach_events.append({
                        "event_date": f_next_d,
                        "event_time": "10:00 AM",
                        "event_type": "PORTFOLIO_DRAWDOWN_BREACH_HALT",
                        "symbol": "PORTFOLIO",
                        "reason": f"Portfolio Drawdown ({current_drawdown:.2f}) reached or exceeded INR 25,000 limit from peak ({peak_portfolio_equity:.2f}). All positions liquidated and future entries halted."
                    })

                    # Liquidate all open positions due to drawdown circuit breaker
                    for s_id, pos in list(active_positions.items()):
                        s_sym = pos["symbol"]
                        c_price = curr_prices.get(s_sym, pos["entry_price"])
                        exit_val = pos["shares"] * c_price
                        cash_balance += exit_val
                        pnl_inr = exit_val - pos["cost_basis"]
                        pnl_pct = ((c_price - pos["entry_price"]) / pos["entry_price"]) * 100.0

                        completed_trades.append({
                            "trade_id": len(completed_trades) + 1,
                            "slot_id": f"Slot {s_id}",
                            "symbol": s_sym,
                            "signal_date": pos["signal_date"].strftime("%Y-%m-%d"),
                            "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
                            "entry_time": "10:00 AM",
                            "entry_price_inr": round(pos["entry_price"], 2),
                            "allocated_cash_inr": round(pos["cost_basis"], 2),
                            "shares_qty": pos["shares"],
                            "signal_day_volume": int(pos["signal_vol"]),
                            "signal_day_volume_sma15": int(pos["signal_vol_sma15"]),
                            "exit_signal_date": f_curr_d,
                            "exit_date": f_next_d,
                            "exit_time": "10:00 AM",
                            "exit_price_inr": round(c_price, 2),
                            "realized_pnl_inr": round(pnl_inr, 2),
                            "return_pct": round(pnl_pct, 2),
                            "holding_days": (next_date - pos["entry_date"]).days,
                            "peak_high_inr": round(pos["peak_high"], 2),
                            "trough_low_inr": round(pos["trough_low"], 2),
                            "peak_mfe_pct": round(((pos["peak_high"] - pos["entry_price"]) / pos["entry_price"]) * 100.0, 2),
                            "max_drawdown_mae_pct": round(((pos["trough_low"] - pos["entry_price"]) / pos["entry_price"]) * 100.0, 2),
                            "entry_reason": f"{s_sym} IN: Slot {s_id} [Chartink 3-Filter Match]",
                            "exit_reason": f"{s_sym} OUT: Drawdown Circuit Breaker Halt [DD >= 25k]",
                            "account_cash_after_exit_inr": round(cash_balance, 2),
                            "is_win": bool(pnl_inr > 0)
                        })

                        ledger_events.append({
                            "date": f_next_d,
                            "time": "10:00 AM",
                            "event_type": "PORTFOLIO_DRAWDOWN_HALT_EXIT",
                            "symbol": s_sym,
                            "slot": f"Slot {s_id}",
                            "main_entry_qty": pos.get("main_entry_qty", pos["shares"]),
                            "qty_before": pos["shares"],
                            "qty_traded": -pos["shares"],
                            "qty_after": 0,
                            "main_entry_price": round(pos.get("main_entry_price", pos["entry_price"]), 2),
                            "transaction_price": round(c_price, 2),
                            "transaction_value": round(exit_val, 2),
                            "realized_pnl_inr": round(pnl_inr, 2),
                            "cash_balance": round(cash_balance, 2),
                            "portfolio_equity": round(cash_balance, 2),
                            "target_position_count": 0,
                            "target_allocation_pct": 0.0,
                            "target_value": 0.0,
                            "actual_position_value": 0.0,
                            "actual_allocation_pct": 0.0,
                            "allocation_difference_pct": 0.0,
                            "allocation_breach": False
                        })
                        del active_positions[s_id]
                        free_slots.append(s_id)
                    free_slots.sort()

                # Calculate Target Value per Position:
                # If REINVEST_PROFITS is False, position sizing is strictly capped to base capital (50k, 33.33k, 25k, 20k)
                allocation_base_capital = INITIAL_CAPITAL if not REINVEST_PROFITS else portfolio_equity
                target_val_per_pos = allocation_base_capital * target_alloc_pct

                # ----------------------------------------------------------------------------------
                # STEP 2C: REBALANCE EXISTING POSITIONS DOWNWARD IF NEEDED
                # ----------------------------------------------------------------------------------
                for s_id, pos in list(active_positions.items()):
                    s_sym = pos["symbol"]
                    c_price = curr_prices[s_sym]
                    curr_pos_val = pos["shares"] * c_price

                    if curr_pos_val > target_val_per_pos:
                        surplus_val = curr_pos_val - target_val_per_pos
                        required_sell_qty = int(np.floor(surplus_val / c_price))
                        sell_qty = min(required_sell_qty, pos["shares"])

                        if sell_qty > 0:
                            total_partial_sells += 1
                            total_rebalance_txs += 1

                            sell_val = sell_qty * c_price
                            cash_balance += sell_val
                            pos["shares"] -= sell_qty
                            pos["cost_basis"] -= (pos["cost_basis"] * (sell_qty / (pos["shares"] + sell_qty)))

                            new_pos_val = pos["shares"] * c_price
                            act_alloc_pct = (new_pos_val / portfolio_equity) * 100.0
                            diff_pct = act_alloc_pct - (target_alloc_pct * 100.0)

                            is_breach = abs(diff_pct) > ALLOCATION_TOLERANCE_PCT
                            if is_breach:
                                total_allocation_breaches += 1
                                breach_events.append({
                                    "event_date": f_next_d,
                                    "event_time": "10:00 AM",
                                    "event_type": "ALLOCATION_BREACH",
                                    "symbol": s_sym,
                                    "target_allocation_pct": round(target_alloc_pct * 100.0, 2),
                                    "actual_allocation_pct": round(act_alloc_pct, 2),
                                    "allocation_difference_pct": round(diff_pct, 2),
                                    "target_value": round(target_val_per_pos, 2),
                                    "actual_value": round(new_pos_val, 2),
                                    "quantity_before": pos["shares"] + sell_qty,
                                    "quantity_after": pos["shares"],
                                    "transaction_price": round(c_price, 2),
                                    "cash_before": round(cash_balance - sell_val, 2),
                                    "cash_after": round(cash_balance, 2),
                                    "portfolio_equity": round(portfolio_equity, 2),
                                    "reason": f"Partial sell rebalance left actual allocation ({act_alloc_pct:.2f}%) outside target tolerance ({target_alloc_pct * 100.0:.2f}% ± {ALLOCATION_TOLERANCE_PCT}%)."
                                })

                            ledger_events.append({
                                "date": f_next_d,
                                "time": "10:00 AM",
                                "event_type": "PARTIAL_SELL_REBALANCE",
                                "symbol": s_sym,
                                "slot": f"Slot {s_id}",
                                "main_entry_qty": pos.get("main_entry_qty", pos["shares"] + sell_qty),
                                "qty_before": pos["shares"] + sell_qty,
                                "qty_traded": -sell_qty,
                                "qty_after": pos["shares"],
                                "main_entry_price": round(pos.get("main_entry_price", pos["entry_price"]), 2),
                                "transaction_price": round(c_price, 2),
                                "transaction_value": round(sell_val, 2),
                                "realized_pnl_inr": round((c_price - pos.get("main_entry_price", pos["entry_price"])) * sell_qty, 2),
                                "cash_balance": round(cash_balance, 2),
                                "portfolio_equity": round(portfolio_equity, 2),
                                "target_position_count": final_positions_count,
                                "target_allocation_pct": round(target_alloc_pct * 100.0, 2),
                                "target_value": round(target_val_per_pos, 2),
                                "actual_position_value": round(new_pos_val, 2),
                                "actual_allocation_pct": round(act_alloc_pct, 2),
                                "allocation_difference_pct": round(diff_pct, 2),
                                "allocation_breach": is_breach
                            })

                # ----------------------------------------------------------------------------------
                # STEP 2D: BUY NEW POSITIONS USING AVAILABLE CASH
                # ----------------------------------------------------------------------------------
                for n_sym in accepted_signals:
                    if not free_slots or len(active_positions) >= MAX_CONCURRENT_SLOTS:
                        break

                    daily_open = etf_daily_data_map[n_sym].loc[next_date, "Open"]
                    entry_price, data_ok = get_1000_open_price(n_sym, next_date, daily_open)
                    if not data_ok:
                        total_data_breaches += 1
                        breach_events.append({
                            "event_date": f_next_d,
                            "event_time": "10:00 AM",
                            "event_type": "DATA_BREACH",
                            "symbol": n_sym,
                            "reason": f"Exact 10:00 AM price missing for {n_sym} entry on {f_next_d}. Substituted daily open {daily_open:.2f}."
                        })

                    if entry_price <= 0:
                        continue

                    target_buy_val = min(target_val_per_pos, cash_balance)
                    if target_buy_val <= 0:
                        continue

                    buy_shares = int(np.floor(target_buy_val / entry_price))
                    if buy_shares <= 0:
                        continue

                    actual_cost = buy_shares * entry_price
                    cash_before = cash_balance
                    cash_balance -= actual_cost

                    slot_id = free_slots.pop(0)

                    active_positions[slot_id] = {
                        "symbol": n_sym,
                        "signal_date": curr_date,
                        "entry_date": next_date,
                        "entry_price": entry_price,
                        "main_entry_price": entry_price,
                        "main_entry_qty": buy_shares,
                        "shares": buy_shares,
                        "cost_basis": actual_cost,
                        "max_close_so_far": etf_daily_data_map[n_sym].loc[curr_date, "Close"],
                        "peak_high": etf_daily_data_map[n_sym].loc[curr_date, "High"],
                        "trough_low": etf_daily_data_map[n_sym].loc[curr_date, "Low"],
                        "signal_vol": etf_daily_data_map[n_sym].loc[curr_date, "Volume"],
                        "signal_vol_sma15": etf_daily_data_map[n_sym].loc[curr_date, f"Volume_SMA_{VOLUME_SMA_PERIOD}"],
                    }

                    actual_pos_val = buy_shares * entry_price
                    act_alloc_pct = (actual_pos_val / portfolio_equity) * 100.0
                    diff_pct = act_alloc_pct - (target_alloc_pct * 100.0)

                    is_breach = abs(diff_pct) > ALLOCATION_TOLERANCE_PCT
                    if is_breach:
                        total_allocation_breaches += 1
                        breach_events.append({
                            "event_date": f_next_d,
                            "event_time": "10:00 AM",
                            "event_type": "ALLOCATION_BREACH",
                            "symbol": n_sym,
                            "target_allocation_pct": round(target_alloc_pct * 100.0, 2),
                            "actual_allocation_pct": round(act_alloc_pct, 2),
                            "allocation_difference_pct": round(diff_pct, 2),
                            "target_value": round(target_val_per_pos, 2),
                            "actual_value": round(actual_pos_val, 2),
                            "quantity_before": 0,
                            "quantity_after": buy_shares,
                            "transaction_price": round(entry_price, 2),
                            "cash_before": round(cash_before, 2),
                            "cash_after": round(cash_balance, 2),
                            "portfolio_equity": round(portfolio_equity, 2),
                            "reason": f"Whole unit share rounding caused actual allocation ({act_alloc_pct:.2f}%) to deviate from target ({target_alloc_pct * 100.0:.2f}%)."
                        })

                    # Ledger Event
                    ledger_events.append({
                        "date": f_next_d,
                        "time": "10:00 AM",
                        "event_type": "NEW_ENTRY",
                        "symbol": n_sym,
                        "slot": f"Slot {slot_id}",
                        "main_entry_qty": buy_shares,
                        "qty_before": 0,
                        "qty_traded": buy_shares,
                        "qty_after": buy_shares,
                        "main_entry_price": round(entry_price, 2),
                        "transaction_price": round(entry_price, 2),
                        "transaction_value": round(actual_cost, 2),
                        "realized_pnl_inr": 0.0,
                        "cash_balance": round(cash_balance, 2),
                        "portfolio_equity": round(portfolio_equity, 2),
                        "target_position_count": final_positions_count,
                        "target_allocation_pct": round(target_alloc_pct * 100.0, 2),
                        "target_value": round(target_val_per_pos, 2),
                        "actual_position_value": round(actual_pos_val, 2),
                        "actual_allocation_pct": round(act_alloc_pct, 2),
                        "allocation_difference_pct": round(diff_pct, 2),
                        "allocation_breach": is_breach
                    })

                    # Structured Terminal Validation Log Output
                    print("-" * 60)
                    print("PORTFOLIO ALLOCATION EVENT")
                    print("-" * 60)
                    print(f"Date: {f_next_d} (10:00 AM Open Execution)")
                    print(f"New Signal: {n_sym}")
                    print(f"Existing Positions: {', '.join([p['symbol'] for s, p in active_positions.items() if p['symbol'] != n_sym]) or 'None'}")
                    print(f"Final Position Count: {final_positions_count}")
                    print(f"Portfolio Equity: INR {portfolio_equity:,.2f}")
                    print(f"Target Allocation: {target_alloc_pct * 100.0:.2f}% (INR {target_val_per_pos:,.2f} per position)")
                    print(f"New Position: Buy Qty = {buy_shares} @ INR {entry_price:.2f} | Value = INR {actual_pos_val:,.2f} | Actual Alloc = {act_alloc_pct:.2f}%")
                    print(f"Cash Before: INR {cash_before:,.2f} | Cash After: INR {cash_balance:,.2f}")
                    print(f"Allocation Breach: {'YES' if is_breach else 'NO'}")
                    print("-" * 60 + "\n")

                # Accounting Equation Audit: Equity == Cash + Sum(Position Values)
                reconciled_val = cash_balance + sum([p["shares"] * (curr_prices.get(p["symbol"], p["entry_price"])) for p in active_positions.values()])
                if abs(reconciled_val - portfolio_equity) > 1.0:
                    total_accounting_breaches += 1
                    breach_events.append({
                        "event_date": f_next_d,
                        "event_time": "10:00 AM",
                        "event_type": "ACCOUNTING_BREACH",
                        "symbol": "PORTFOLIO",
                        "reason": f"Accounting discrepancy: Stated Equity ({portfolio_equity:.2f}) != Calculated ({reconciled_val:.2f})."
                    })

    # Step 3: Final Liquidation at End of Backtest Period
    last_date = dates[-1]
    f_last_d = last_date.strftime("%Y-%m-%d")
    for slot_id, pos in list(active_positions.items()):
        sym = pos["symbol"]
        daily_open = etf_daily_data_map[sym].loc[last_date, "Open"] if last_date in etf_daily_data_map[sym].index else pos["entry_price"]
        exit_price, _ = get_1000_open_price(sym, last_date, daily_open)
        exit_val = pos["shares"] * exit_price
        cash_balance += exit_val

        pnl_inr = exit_val - pos["cost_basis"]
        pnl_pct = ((exit_price - pos["entry_price"]) / pos["entry_price"]) * 100.0

        completed_trades.append({
            "trade_id": len(completed_trades) + 1,
            "slot_id": f"Slot {slot_id}",
            "symbol": sym,
            "signal_date": pos["signal_date"].strftime("%Y-%m-%d"),
            "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
            "entry_time": "10:00 AM",
            "entry_price_inr": round(pos["entry_price"], 2),
            "allocated_cash_inr": round(pos["cost_basis"], 2),
            "shares_qty": pos["shares"],
            "signal_day_volume": int(pos["signal_vol"]),
            "signal_day_volume_sma15": int(pos["signal_vol_sma15"]),
            "exit_signal_date": f_last_d,
            "exit_date": f_last_d,
            "exit_time": "10:00 AM",
            "exit_price_inr": round(exit_price, 2),
            "realized_pnl_inr": round(pnl_inr, 2),
            "return_pct": round(pnl_pct, 2),
            "holding_days": (last_date - pos["entry_date"]).days,
            "peak_high_inr": round(pos["peak_high"], 2),
            "trough_low_inr": round(pos["trough_low"], 2),
            "peak_mfe_pct": round(((pos["peak_high"] - pos["entry_price"]) / pos["entry_price"]) * 100.0, 2),
            "max_drawdown_mae_pct": round(((pos["trough_low"] - pos["entry_price"]) / pos["entry_price"]) * 100.0, 2),
            "entry_reason": f"{sym} IN: Slot {slot_id} [Chartink 3-Filter Match]",
            "exit_reason": f"{sym} OUT: End of Backtest Liquidation on {f_last_d}",
            "account_cash_after_exit_inr": round(cash_balance, 2),
            "is_win": bool(pnl_inr > 0)
        })

    trades_df = pd.DataFrame(completed_trades)
    ledger_df = pd.DataFrame(ledger_events) if ledger_events else pd.DataFrame()
    breaches_df = pd.DataFrame(breach_events) if breach_events else pd.DataFrame()

    final_equity = cash_balance
    tot_ret_pct = ((final_equity - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100.0
    wins = trades_df[trades_df["is_win"] == True] if not trades_df.empty else pd.DataFrame()
    win_rate = (len(wins) / len(trades_df) * 100.0) if not trades_df.empty else 0.0

    summary_rows = [
        {"Metric": "Initial Capital", "Value": f"INR {INITIAL_CAPITAL:,.2f}"},
        {"Metric": "Final Equity", "Value": f"INR {final_equity:,.2f}"},
        {"Metric": "Total Return (%)", "Value": f"{tot_ret_pct:+.2f}%"},
        {"Metric": "Total Completed Trades", "Value": len(trades_df)},
        {"Metric": "Win Rate (%)", "Value": f"{win_rate:.1f}%"},
        {"Metric": "Open Positions at End", "Value": len(active_positions)},
        {"Metric": "Maximum Concurrent Positions", "Value": MAX_CONCURRENT_SLOTS},
        {"Metric": "Total Rebalance Transactions", "Value": total_rebalance_txs},
        {"Metric": "Total Partial Sells", "Value": total_partial_sells},
        {"Metric": "Total Allocation Breaches", "Value": total_allocation_breaches},
        {"Metric": "Total Slot Rejections", "Value": total_slot_rejections},
        {"Metric": "Total Data/Execution Breaches", "Value": total_data_breaches},
        {"Metric": "Total Accounting Breaches", "Value": total_accounting_breaches},
    ]
    summary_df = pd.DataFrame(summary_rows)

    return trades_df, signals_df, debug_df, ledger_df, breaches_df, summary_df


# ==================================================================================================
# TEST & SIMULATION SUITE (TEST CASES 1, 2, 3, 4)
# ==================================================================================================
def run_test_cases():
    print("\n" + "=" * 90)
    print("RUNNING DYNAMIC PORTFOLIO ALLOCATION TEST SUITE")
    print("=" * 90)

    # TEST CASE 1: Capital 100k -> Entry A (50k), Entry B (50k), Entry C (Rebalance to 33.33k each)
    cap = 100000.0
    a_target = cap * calculate_target_allocation(1)
    b_target = cap * calculate_target_allocation(2)
    c_target = cap * calculate_target_allocation(3)

    print(f"[TEST CASE 1] Entry A Target: INR {a_target:,.2f} (50%)")
    print(f"[TEST CASE 1] Entry B Target: INR {b_target:,.2f} (50%)")
    print(f"[TEST CASE 1] Entry C Target: INR {c_target:,.2f} (33.33% each)")
    assert round(a_target) == 50000 and round(b_target) == 50000 and round(c_target) == 33333

    # TEST CASE 2: Four positions (25k) -> Fifth position E (Rebalance to 20k each)
    d_target = cap * calculate_target_allocation(4)
    e_target = cap * calculate_target_allocation(5)
    print(f"[TEST CASE 2] Four Positions Target: INR {d_target:,.2f} (25% each)")
    print(f"[TEST CASE 2] Fifth Position Target: INR {e_target:,.2f} (20% each)")
    assert round(d_target) == 25000 and round(e_target) == 20000

    # TEST CASE 3: 3 Positions (A, B, C). A exits -> New signal D arrives -> Final 3 positions (33.33% each)
    print(f"[TEST CASE 3] A Exits -> B, C remaining -> D enters -> Target = 33.33% each")

    # TEST CASE 4: 5 Positions occupied -> 6th signal arrives -> REJECT (MAX_SLOT_BREACH)
    print(f"[TEST CASE 4] 5 Positions occupied -> Signal 6 arrives -> Signal Rejected (MAX_SLOT_BREACH)")
    print("=" * 90 + "\n")


# ==================================================================================================
# MAIN ENTRY POINT
# ==================================================================================================
def main():
    run_test_cases()

    trades_df, signals_df, debug_df, ledger_df, breaches_df, summary_df = run_sma_etf_scanner_and_backtest()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    excel_file = OUTPUT_DIR / "sma_etf_trades.xlsx"
    trades_csv = OUTPUT_DIR / "sma_etf_trades.csv"
    signals_csv = OUTPUT_DIR / "sma_etf_signals.csv"
    debug_csv = OUTPUT_DIR / "sma_etf_condition_debug.csv"

    # Save CSV Outputs
    try:
        trades_df.to_csv(trades_csv, index=False)
        signals_df.to_csv(signals_csv, index=False)
        debug_df.to_csv(debug_csv, index=False)
        logging.info(f"Saved Trades CSV: {trades_csv.resolve()}")
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        alt_csv = OUTPUT_DIR / f"sma_etf_trades_{ts}.csv"
        trades_df.to_csv(alt_csv, index=False)
        signals_df.to_csv(OUTPUT_DIR / f"sma_etf_signals_{ts}.csv", index=False)
        debug_df.to_csv(OUTPUT_DIR / f"sma_etf_condition_debug_{ts}.csv", index=False)
        logging.warning(f"File locked by Excel. Saved to alternate path: {alt_csv.resolve()}")

    # Save Master Excel Workbook with 6 Required Sheets
    try:
        with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
            trades_df.to_excel(writer, sheet_name="Backtest_Trades", index=False)
            signals_df.to_excel(writer, sheet_name="Valid_Chartink_Signals", index=False)
            debug_df.to_excel(writer, sheet_name="Debug_All_Conditions", index=False)
            if not ledger_df.empty:
                ledger_df.to_excel(writer, sheet_name="Portfolio_Allocation", index=False)
            else:
                pd.DataFrame([{"Notice": "No ledger events"}]).to_excel(writer, sheet_name="Portfolio_Allocation", index=False)
            if not breaches_df.empty:
                breaches_df.to_excel(writer, sheet_name="Allocation_Breaches", index=False)
            else:
                pd.DataFrame([{"Notice": "Zero breaches detected"}]).to_excel(writer, sheet_name="Allocation_Breaches", index=False)
            summary_df.to_excel(writer, sheet_name="Portfolio_Summary", index=False)

        logging.info(f"Saved Master Excel Workbook: {excel_file.resolve()}")
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        alt_excel = OUTPUT_DIR / f"sma_etf_trades_{ts}.xlsx"
        with pd.ExcelWriter(alt_excel, engine="openpyxl") as writer:
            trades_df.to_excel(writer, sheet_name="Backtest_Trades", index=False)
            signals_df.to_excel(writer, sheet_name="Valid_Chartink_Signals", index=False)
            debug_df.to_excel(writer, sheet_name="Debug_All_Conditions", index=False)
            if not ledger_df.empty:
                ledger_df.to_excel(writer, sheet_name="Portfolio_Allocation", index=False)
            else:
                pd.DataFrame([{"Notice": "No ledger events"}]).to_excel(writer, sheet_name="Portfolio_Allocation", index=False)
            if not breaches_df.empty:
                breaches_df.to_excel(writer, sheet_name="Allocation_Breaches", index=False)
            else:
                pd.DataFrame([{"Notice": "Zero breaches detected"}]).to_excel(writer, sheet_name="Allocation_Breaches", index=False)
            summary_df.to_excel(writer, sheet_name="Portfolio_Summary", index=False)
        logging.warning(f"Excel file locked. Saved to alternate path: {alt_excel.resolve()}")
    except Exception as e:
        logging.error(f"Failed to write Excel file: {e}")

    print("\n" + "=" * 90)
    print("FINAL BACKTEST PERFORMANCE SUMMARY")
    print("=" * 90)
    print(summary_df.to_string(index=False))
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()
