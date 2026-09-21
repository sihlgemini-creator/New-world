"""
run_backtest.py
───────────────
Parallelized execution runner for 5-Year NIFTY Credit Spread Backtest (2021 - 2026)
incorporating reference code multiprocessing architecture and executive Excel output.
"""

import sys
import os
import time
import logging
import pandas as pd
import numpy as np
from multiprocessing import Pool, cpu_count

import config
from backtest_engine_ref import build_options_path_cache, process_single_trade
from excel_report_writer import save_backtest_report

logger = logging.getLogger("run_backtest")


def main():
    print("=" * 80)
    print("      NIFTY CREDIT SPREAD 5-YEAR BACKTESTER (2021 - 2026)")
    print("      Dynamic Monotonic TSL & Max Profit TP Profit Protection")
    print("=" * 80)

    input_file  = config.BACKTEST_INPUT_FILE
    output_file = config.BACKTEST_OUTPUT_FILE
    data_root   = config.OPTIONS_DATA_ROOT

    print(f"Input Signals File : {input_file}")
    print(f"Option 1-Min Data  : {data_root}")
    print(f"Output Report File : {output_file}")
    print("-" * 80)

    # 1. Pre-index options folder paths
    options_cache = build_options_path_cache(data_root)

    # 2. Load input trade signals
    print(f"\nLoading trades from: {input_file}...", flush=True)
    df_trades = pd.read_excel(input_file)
    print(f"Total input trade signals: {len(df_trades)}", flush=True)

    df_trades['confirmation_time'] = pd.to_datetime(df_trades['confirmation_time'])
    df_trades = df_trades.sort_values('confirmation_time').reset_index(drop=True)

    # Prepare multiprocessing trade tasks
    trade_tasks = []
    total_len = len(df_trades)
    for i in range(total_len):
        row = df_trades.iloc[i].to_dict()
        next_ts = df_trades.iloc[i+1]['confirmation_time'] if i < total_len - 1 else None
        row['next_entry_ts'] = next_ts
        trade_tasks.append((row, options_cache))

    num_workers = max(1, cpu_count())
    print(f"\nRunning parallel simulation across {num_workers} CPU worker processes...", flush=True)

    t0 = time.time()
    results = []
    with Pool(processes=num_workers) as pool:
        for idx, res in enumerate(pool.imap_unordered(process_single_trade, trade_tasks, chunksize=5), start=1):
            if res is not None:
                results.append(res)
            if idx % 20 == 0 or idx == total_len:
                elapsed = time.time() - t0
                rate = idx / elapsed if elapsed > 0 else 0
                print(f"Processed {idx:4d}/{total_len} trades ({idx/total_len*100:5.1f}%) in {elapsed:6.2f}s ({rate:.1f} trades/s)", flush=True)
    t1 = time.time()

    print(f"\nCompleted simulation of {len(results)} trades in {t1 - t0:.2f} seconds!", flush=True)
    if not results:
        print("[ERROR] No trade results produced!")
        return

    df_results = pd.DataFrame(results)

    # Calculate overall KPIs
    valid_results = df_results[df_results['Status'] == 'OK']
    total_trades = len(valid_results)
    winning_trades = len(valid_results[valid_results['Trade_PnL_Rupees'] > 0])
    losing_trades = len(valid_results[valid_results['Trade_PnL_Rupees'] < 0])
    win_rate = (winning_trades / total_trades * 100.0) if total_trades > 0 else 0.0

    total_net_pnl = valid_results['Trade_PnL_Rupees'].sum()
    total_gross_pnl = valid_results['Gross_PnL_Rupees'].sum()
    total_tx_costs = valid_results['Transaction_Costs'].sum()

    gross_profit = valid_results[valid_results['Trade_PnL_Rupees'] > 0]['Trade_PnL_Rupees'].sum()
    gross_loss = abs(valid_results[valid_results['Trade_PnL_Rupees'] < 0]['Trade_PnL_Rupees'].sum())
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.nan

    avg_pnl = valid_results['Trade_PnL_Rupees'].mean()
    max_win = valid_results['Trade_PnL_Rupees'].max()
    max_loss = valid_results['Trade_PnL_Rupees'].min()

    # Cumulative equity curve & Max Drawdown
    valid_results['cum_pnl'] = valid_results['Trade_PnL_Rupees'].cumsum()
    valid_results['peak_pnl'] = valid_results['cum_pnl'].cummax()
    valid_results['drawdown'] = valid_results['cum_pnl'] - valid_results['peak_pnl']
    max_drawdown_rs = abs(valid_results['drawdown'].min()) if not valid_results.empty else 0.0

    tsl_activated_count = len(valid_results[valid_results['TSL_Activated'] == True])
    tsl_activation_rate = (tsl_activated_count / total_trades * 100.0) if total_trades > 0 else 0.0

    kpis = {
        'total_input_trades': len(df_trades),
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
        'exit_reasons_breakdown': valid_results['Exit_Type'].value_counts().to_dict(),
    }

    # Format column names for excel_report_writer compatibility
    df_results['confirmation_time'] = df_results['Signal_Time']
    df_results['net_pnl'] = df_results['Trade_PnL_Rupees']
    df_results['status'] = df_results['Status']

    # Save Excel Report
    save_backtest_report(
        df_results=df_results,
        kpis=kpis,
        output_path=output_file
    )

    # Print Executive Summary
    print("\n" + "=" * 80)
    print("                      BACKTEST PERFORMANCE SUMMARY")
    print("=" * 80)
    print(f"Total Input Signals      : {kpis['total_input_trades']:,}")
    print(f"Valid Trades Simulated   : {kpis['valid_simulated_trades']:,}")
    print(f"Winning Trades           : {kpis['winning_trades']:,}")
    print(f"Losing Trades            : {kpis['losing_trades']:,}")
    print(f"Win Rate (%)             : {kpis['win_rate_percent']:.2f}%")
    print(f"Total Net P&L (Rs)       : Rs {kpis['total_net_pnl_rs']:,.2f}")
    print(f"Total Gross P&L (Rs)     : Rs {kpis['total_gross_pnl_rs']:,.2f}")
    print(f"Total Transaction Costs  : Rs {kpis['total_transaction_costs_rs']:,.2f}")
    print(f"Profit Factor            : {kpis['profit_factor']:.2f}")
    print(f"Average Trade Net P&L    : Rs {kpis['avg_trade_net_pnl_rs']:,.2f}")
    print(f"Max Single Win (Rs)      : Rs {kpis['max_single_win_rs']:,.2f}")
    print(f"Max Single Loss (Rs)     : Rs {kpis['max_single_loss_rs']:,.2f}")
    print(f"Max Drawdown (Rs)        : Rs {kpis['max_drawdown_rs']:,.2f}")
    print(f"TSL Activated Count      : {kpis['tsl_activated_count']:,} ({kpis['tsl_activation_rate_percent']:.1f}%)")
    print(f"Simulation Time          : {t1 - t0:.2f} seconds")
    print("-" * 80)

    print("\n[Exit Reasons Breakdown]:")
    for reason, count in kpis['exit_reasons_breakdown'].items():
        pct = (count / kpis['valid_simulated_trades'] * 100.0) if kpis['valid_simulated_trades'] > 0 else 0.0
        print(f"  • {reason:<35s}: {count:5d} trades ({pct:5.1f}%)")

    # Yearly Performance Matrix
    if not valid_results.empty:
        valid_results['Year'] = pd.to_datetime(valid_results['Signal_Time']).dt.year
        yearly = valid_results.groupby('Year').agg(
            Trades=('Status', 'count'),
            Net_PnL=('Trade_PnL_Rupees', 'sum'),
            Win_Rate=('Trade_PnL_Rupees', lambda x: (x > 0).mean() * 100.0)
        ).reset_index()

        print("\n[Yearly Performance Matrix]:")
        print(f"{'Year':<8s} | {'Trades':<8s} | {'Net P&L (Rs)':<16s} | {'Win Rate %':<10s}")
        print("-" * 52)
        for _, y in yearly.iterrows():
            print(f"{int(y['Year']):<8d} | {int(y['Trades']):<8d} | Rs {y['Net_PnL']:12,.2f} | {y['Win_Rate']:8.2f}%")

    print("\n" + "=" * 80)
    print(f"SUCCESS! Complete backtest report saved to:\n  {output_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()
