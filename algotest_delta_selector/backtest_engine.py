"""
backtest_engine.py
──────────────────
Backtest simulation engine for NIFTY Credit Spreads (2021 - 2026).
Implements 1-minute resolution options price monitoring and monotonic
step-based Dynamic Trailing Stop-Loss (TSL) & Take-Profit (TP) profit protection.
"""

import os
import math
import time
import datetime
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import pandas as pd
import numpy as np

import config

logger = logging.getLogger("backtest_engine")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")


# ── NIFTY Historical Exchange Lot Size Helper ──────────────────────────────────
def get_nifty_lot_size(trade_date: datetime.date) -> int:
    """Returns official NSE NIFTY lot size for given date."""
    if trade_date < datetime.date(2021, 7, 1):
        return 75
    elif trade_date < datetime.date(2024, 4, 26):
        return 50
    elif trade_date < datetime.date(2024, 11, 20):
        return 25
    else:
        return 75


# ── CSV Indexing & Cache Manager ───────────────────────────────────────────────
class OptionsDataReader:
    def __init__(self, data_root: str = config.OPTIONS_DATA_ROOT):
        self.data_root = Path(data_root)
        self.date_to_csv: Dict[str, str] = {}
        self.file_cache: Dict[str, Optional[pd.DataFrame]] = {}
        self._build_index()

    def _build_index(self):
        logger.info(f"Indexing options data directory: {self.data_root}")
        t0 = time.time()
        all_csvs = list(self.data_root.rglob("*.csv"))
        for p in all_csvs:
            name = p.name
            if name.endswith(".csv") and len(name) >= 12:
                d_str = name[:-4][-8:]
                if d_str.isdigit():
                    self.date_to_csv[d_str] = str(p)
        logger.info(f"Mapped {len(self.date_to_csv)} trading dates in {time.time() - t0:.2f}s")

    def get_day_df(self, date_obj: datetime.date) -> Optional[pd.DataFrame]:
        d_str = date_obj.strftime("%d%m%Y")
        if d_str in self.file_cache:
            return self.file_cache[d_str]

        csv_file = self.date_to_csv.get(d_str)
        if not csv_file or not os.path.exists(csv_file):
            self.file_cache[d_str] = None
            return None

        try:
            df = pd.read_csv(csv_file)
            df.columns = [c.strip() for c in df.columns]

            if 'Ticker' in df.columns:
                df['Ticker'] = df['Ticker'].astype(str).str.strip()

            # Robust Datetime parsing with dayfirst=True
            if 'Date' in df.columns and 'Time' in df.columns:
                date_str = df['Date'].astype(str).str.strip()
                time_str = df['Time'].astype(str).str.strip()
                df['Datetime'] = pd.to_datetime(date_str + ' ' + time_str, dayfirst=True, errors='coerce')
            elif 'Date' in df.columns:
                df['Datetime'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')

            # Drop duplicate tick bars per ticker/datetime
            df = df.dropna(subset=['Datetime']).drop_duplicates(subset=['Datetime', 'Ticker'], keep='first')

            self.file_cache[d_str] = df
            return df
        except Exception as exc:
            logger.warning(f"Failed reading CSV {csv_file}: {exc}")
            self.file_cache[d_str] = None
            return None


# ── Monotonic Dynamic TSL & TP State Machine ──────────────────────────────────
class DynamicTSLState:
    """
    Monotonic Dynamic TSL & TP State Machine.
    Invariants:
    1. highest_profit_reached = max(prev_highest, current_pnl)
    2. tsl_active activates when highest_profit_reached >= ₹2,000
    3. active_locked_profit = max(prev_locked, floor(highest_profit_reached / 100) * 100 - 1900)
    4. active_locked_profit NEVER decreases.
    5. At ₹3,000 profit -> Book Max Profit (TP).
    """

    def __init__(
        self,
        max_plan_profit: float = config.MAX_PLAN_PROFIT,
        activation_profit: float = config.TSL_ACTIVATION_PROFIT,
        step: float = config.TSL_STEP,
        offset: float = config.TSL_OFFSET,
    ):
        self.max_plan_profit = max_plan_profit
        self.activation_profit = activation_profit
        self.step = step
        self.offset = offset

        self.highest_profit_reached: float = 0.0
        self.tsl_active: bool = False
        self.active_locked_profit: float = 0.0
        self.exit_triggered: bool = False
        self.exit_reason: Optional[str] = None

    def process_pnl(self, current_net_pnl: float) -> Tuple[bool, float, float, bool, Optional[str]]:
        """
        Processes 1-minute net P&L and updates state.
        Returns: (tsl_active, active_locked_profit, highest_profit_reached, exit_triggered, exit_reason)
        """
        if self.exit_triggered:
            return self.tsl_active, self.active_locked_profit, self.highest_profit_reached, True, self.exit_reason

        # 1. Update highest profit reached
        if current_net_pnl > self.highest_profit_reached:
            self.highest_profit_reached = current_net_pnl

        # 2. TSL Activation & Monotonic Step Locking
        if self.highest_profit_reached >= self.activation_profit:
            self.tsl_active = True
            level_lock = math.floor(self.highest_profit_reached / self.step) * self.step - self.offset
            if level_lock > self.active_locked_profit:
                self.active_locked_profit = level_lock

        # 3. Check Exit Conditions
        # Condition A: Max Profit TP (Target ₹3,000)
        if current_net_pnl >= self.max_plan_profit or self.highest_profit_reached >= self.max_plan_profit:
            self.exit_triggered = True
            self.exit_reason = "MAX_PROFIT_TP"
            return self.tsl_active, self.active_locked_profit, self.highest_profit_reached, True, self.exit_reason

        # Condition B: Active TSL Hit (Current P&L <= Active Locked Profit)
        if self.tsl_active and current_net_pnl <= self.active_locked_profit:
            self.exit_triggered = True
            self.exit_reason = f"TSL_HIT (Locked: Rs {self.active_locked_profit:,.0f})"
            return self.tsl_active, self.active_locked_profit, self.highest_profit_reached, True, self.exit_reason

        return self.tsl_active, self.active_locked_profit, self.highest_profit_reached, False, None


# ── Trade Simulator Engine ─────────────────────────────────────────────────────
def run_trade_simulation(
    trade_row: pd.Series,
    next_trade_entry: Optional[pd.Timestamp],
    reader: OptionsDataReader,
    use_dynamic_lot_size: bool = True,
    transaction_cost: float = config.TRANSACTION_COST_PER_SPREAD,
    bar_trace_list: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Simulates a single credit spread trade minute-by-minute from entry to exit.
    """
    entry_dt = pd.to_datetime(trade_row['confirmation_time'])
    signal_dir = str(trade_row['signal_direction']).strip().upper()
    opt_type = str(trade_row['option_type']).strip().upper()
    status = str(trade_row['status']).strip().upper()

    exp_dt = pd.to_datetime(trade_row['expiry_070']) if pd.notna(trade_row.get('expiry_070')) else None
    exp_str_val = exp_dt.strftime('%d %b').upper() if exp_dt is not None else ""

    strike_070 = float(trade_row['strike_070']) if pd.notna(trade_row['strike_070']) else 0.0
    strike_030 = float(trade_row['strike_030']) if pd.notna(trade_row['strike_030']) else 0.0
    premium_070_entry = float(trade_row['premium_070']) if pd.notna(trade_row['premium_070']) else 0.0
    premium_030_entry = float(trade_row['premium_030']) if pd.notna(trade_row['premium_030']) else 0.0

    # Determine lot size
    lot_size = get_nifty_lot_size(entry_dt.date()) if use_dynamic_lot_size else config.NIFTY_LOT_SIZE
    lots = config.LOTS_PER_TRADE
    total_qty = lot_size * lots

    # Net credit per share & total ₹ credit
    entry_net_credit_per_share = premium_070_entry - premium_030_entry
    initial_net_credit_rupees = entry_net_credit_per_share * total_qty

    base_result = {
        'trade_id': entry_dt.strftime('%Y%m%d_%H%M%S'),
        'confirmation_time': entry_dt,
        'signal_direction': signal_dir,
        'option_type': opt_type,
        'selected_expiry': trade_row.get('selected_expiry', exp_str_val),
        'expiry_date': exp_dt,
        'strike_070': strike_070,
        'premium_070_entry': premium_070_entry,
        'delta_070': trade_row.get('delta_070', np.nan),
        'strike_030': strike_030,
        'premium_030_entry': premium_030_entry,
        'delta_030': trade_row.get('delta_030', np.nan),
        'entry_net_credit_per_share': entry_net_credit_per_share,
        'initial_net_credit_rupees': initial_net_credit_rupees,
        'lot_size': lot_size,
        'lots': lots,
        'total_qty': total_qty,
        'status': status,
    }

    if status != 'OK' or strike_070 <= 0 or strike_030 <= 0 or exp_dt is None:
        base_result.update({
            'exit_timestamp': entry_dt,
            'exit_reason': f"SKIPPED ({status})" if status != 'OK' else "INVALID_STRIKE",
            'highest_profit_reached': 0.0,
            'tsl_activated': False,
            'active_locked_profit': 0.0,
            'exit_premium_070': premium_070_entry,
            'exit_premium_030': premium_030_entry,
            'exit_net_spread': entry_net_credit_per_share,
            'gross_pnl': 0.0,
            'transaction_costs': 0.0,
            'net_pnl': 0.0,
            'trade_duration_minutes': 0,
            'bars_held': 0,
        })
        return base_result

    # Format Option Tickers
    exp_str = exp_dt.strftime('%d%b%y').upper()
    t070 = f"NIFTY{exp_str}{int(strike_070)}{opt_type}.NFO"
    t030 = f"NIFTY{exp_str}{int(strike_030)}{opt_type}.NFO"

    tsl = DynamicTSLState()
    cur_date = entry_dt.date()
    end_date = exp_dt.date()

    exit_found = False
    last_valid_p070 = premium_070_entry
    last_valid_p030 = premium_030_entry
    last_bar_time = entry_dt
    bars_held = 0

    while cur_date <= end_date and not exit_found:
        df_day = reader.get_day_df(cur_date)
        if df_day is not None and not df_day.empty and 'Datetime' in df_day.columns:
            sub = df_day[df_day['Ticker'].isin([t070, t030])]
            if not sub.empty:
                # Pivot daily minute bars
                piv = sub.pivot_table(index='Datetime', columns='Ticker', values='Close', aggfunc='first').sort_index()
                piv = piv[piv.index >= entry_dt]
                if next_trade_entry is not None:
                    piv = piv[piv.index <= next_trade_entry]

                if t070 in piv.columns and t030 in piv.columns and not piv.empty:
                    # Forward-fill any missing single-leg ticks
                    piv = piv[[t070, t030]].ffill().dropna()

                    if not piv.empty:
                        # Process EVERY 1-minute bar sequentially using persistent DynamicTSLState
                        for bar_time, bar_row in piv.iterrows():
                            p070 = float(bar_row[t070])
                            p030 = float(bar_row[t030])
                            last_valid_p070 = p070
                            last_valid_p030 = p030
                            last_bar_time = bar_time
                            bars_held += 1

                            current_net_spread = p070 - p030
                            gross_pnl = (entry_net_credit_per_share - current_net_spread) * total_qty
                            net_pnl = gross_pnl - transaction_cost

                            # Single Source of Truth: tsl.process_pnl()
                            tsl_active, locked_profit, highest_pnl, exit_trig, exit_reason = tsl.process_pnl(net_pnl)

                            # Optional Bar Trace
                            if bar_trace_list is not None and (bars_held <= 10 or exit_trig or tsl_active):
                                bar_trace_list.append({
                                    'trade_id': base_result['trade_id'],
                                    'timestamp': bar_time,
                                    'premium_070': p070,
                                    'premium_030': p030,
                                    'net_spread': current_net_spread,
                                    'gross_pnl': gross_pnl,
                                    'net_pnl': net_pnl,
                                    'highest_pnl': highest_pnl,
                                    'tsl_active': tsl_active,
                                    'locked_profit': locked_profit,
                                    'exit_triggered': exit_trig,
                                    'exit_reason': exit_reason,
                                })

                            if exit_trig:
                                exit_found = True
                                base_result.update({
                                    'exit_timestamp': bar_time,
                                    'exit_reason': exit_reason,
                                    'highest_profit_reached': highest_pnl,
                                    'tsl_activated': tsl_active,
                                    'active_locked_profit': locked_profit,
                                    'exit_premium_070': p070,
                                    'exit_premium_030': p030,
                                    'exit_net_spread': current_net_spread,
                                    'gross_pnl': gross_pnl,
                                    'transaction_costs': transaction_cost,
                                    'net_pnl': net_pnl,
                                    'trade_duration_minutes': int((bar_time - entry_dt).total_seconds() / 60.0),
                                    'bars_held': bars_held,
                                })
                                break

        cur_date += datetime.timedelta(days=1)

    # If trade reached end of option bars / expiry without TSL/TP hit
    if not exit_found:
        current_net_spread = last_valid_p070 - last_valid_p030
        gross_pnl = (entry_net_credit_per_share - current_net_spread) * total_qty
        net_pnl = gross_pnl - transaction_cost

        # Preserve persistent state accumulated across all trading days
        tsl_active = tsl.tsl_active
        locked_profit = tsl.active_locked_profit
        highest_pnl = tsl.highest_profit_reached

        exit_reason = "EXPIRY_EXIT" if last_bar_time.date() >= exp_dt.date() else "SIGNAL_SWITCH"

        base_result.update({
            'exit_timestamp': last_bar_time,
            'exit_reason': exit_reason,
            'highest_profit_reached': highest_pnl,
            'tsl_activated': tsl_active,
            'active_locked_profit': locked_profit,
            'exit_premium_070': last_valid_p070,
            'exit_premium_030': last_valid_p030,
            'exit_net_spread': current_net_spread,
            'gross_pnl': gross_pnl,
            'transaction_costs': transaction_cost,
            'net_pnl': net_pnl,
            'trade_duration_minutes': int((last_bar_time - entry_dt).total_seconds() / 60.0),
            'bars_held': bars_held,
        })

    return base_result


# ── Full Dataset Simulation Controller ─────────────────────────────────────────
def run_full_backtest(
    input_excel: str = config.BACKTEST_INPUT_FILE,
    data_root: str = config.OPTIONS_DATA_ROOT,
    collect_bar_trace: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Executes full 2021-2026 backtest on all 1,008 input trade signals.
    """
    logger.info(f"Loading input trades file: {input_excel}")
    df_trades = pd.read_excel(input_excel)
    reader = OptionsDataReader(data_root)

    trade_results = []
    bar_traces = []

    total_count = len(df_trades)
    logger.info(f"Starting simulation of {total_count} trades...")
    t0 = time.time()

    for idx in range(total_count):
        row = df_trades.iloc[idx]
        next_entry = pd.to_datetime(df_trades.iloc[idx + 1]['confirmation_time']) if idx + 1 < total_count else None

        res = run_trade_simulation(
            trade_row=row,
            next_trade_entry=next_entry,
            reader=reader,
            bar_trace_list=bar_traces if collect_bar_trace else None
        )
        trade_results.append(res)

        if (idx + 1) % 100 == 0 or (idx + 1) == total_count:
            logger.info(f"Processed {idx + 1}/{total_count} trades ({(idx + 1)/total_count*100:.1f}%) in {time.time() - t0:.2f}s")

    df_results = pd.DataFrame(trade_results)
    df_traces = pd.DataFrame(bar_traces) if bar_traces else pd.DataFrame()

    # Calculate overall KPIs
    valid_results = df_results[df_results['status'] == 'OK']
    total_trades = len(valid_results)
    winning_trades = len(valid_results[valid_results['net_pnl'] > 0])
    losing_trades = len(valid_results[valid_results['net_pnl'] < 0])
    win_rate = (winning_trades / total_trades * 100.0) if total_trades > 0 else 0.0

    total_net_pnl = valid_results['net_pnl'].sum()
    total_gross_pnl = valid_results['gross_pnl'].sum()
    total_tx_costs = valid_results['transaction_costs'].sum()

    gross_profit = valid_results[valid_results['net_pnl'] > 0]['net_pnl'].sum()
    gross_loss = abs(valid_results[valid_results['net_pnl'] < 0]['net_pnl'].sum())
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.nan

    avg_pnl = valid_results['net_pnl'].mean()
    max_win = valid_results['net_pnl'].max()
    max_loss = valid_results['net_pnl'].min()

    # Cumulative equity curve & Max Drawdown
    valid_results['cum_pnl'] = valid_results['net_pnl'].cumsum()
    valid_results['peak_pnl'] = valid_results['cum_pnl'].cummax()
    valid_results['drawdown'] = valid_results['cum_pnl'] - valid_results['peak_pnl']
    max_drawdown_rs = abs(valid_results['drawdown'].min()) if not valid_results.empty else 0.0

    tsl_activated_count = len(valid_results[valid_results['tsl_activated'] == True])
    tsl_activation_rate = (tsl_activated_count / total_trades * 100.0) if total_trades > 0 else 0.0

    kpis = {
        'total_input_trades': total_count,
        'valid_simulated_trades': total_trades,
        'winning_trades': winning_trades,
        'losing_trades': losing_trades,
        'win_rate_percent': win_rate,
        'total_gross_pnl_rs': total_gross_pnl,
        'total_transaction_costs_rs': total_tx_costs,
        'total_net_pnl_rs': total_net_pnl,
        'profit_factor': profit_factor,
        'avg_trade_net_pnl_rs': avg_pnl,
        'max_single_win_rs': max_win,
        'max_single_loss_rs': max_loss,
        'max_drawdown_rs': max_drawdown_rs,
        'tsl_activated_count': tsl_activated_count,
        'tsl_activation_rate_percent': tsl_activation_rate,
        'exit_reasons_breakdown': valid_results['exit_reason'].value_counts().to_dict(),
    }

    logger.info(f"Backtest completed! Total Net PnL: Rs {total_net_pnl:,.2f} | Win Rate: {win_rate:.1f}% | Profit Factor: {profit_factor:.2f}")
    return df_results, df_traces, kpis
