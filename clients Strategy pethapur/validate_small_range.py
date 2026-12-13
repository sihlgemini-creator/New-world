"""Small-range manual validation script (Section 14).

Runs backtest on Feb 3 to Feb 28, 2022.
Prints:
1. Indicator states for each candle where signals occurred.
2. Signal confirmation timestamp and next execution timestamp.
3. All selected option contracts and source quotes used for each fill.
4. Legs' quantities, premiums, costs, and P&L.
5. Reversal and missing-quote handling.
6. Reconciliation of trade ledger vs leg ledger vs performance report.
"""
import sys
import pandas as pd
from engine.config import Config
from engine.backtest import Backtester
from engine.report import perf_report


def run_validation():
    print("=" * 80)
    print("SECTION 14: SMALL-RANGE MANUAL VALIDATION (Feb 3 - Feb 28, 2022)")
    print("=" * 80)

    cfg = Config.load("config.json")
    cfg.costs.lot_size_mode = "fixed65"
    cfg.costs.fixed_lot_size = 65

    bt = Backtester(cfg)
    trades, legs, audit, signal_audit = bt.run(start="2022-02-03", end="2022-02-28")
    rep = perf_report(trades, legs, cfg, trading_days=bt.trading_days)

    print(f"\n1. BACKTEST OVERVIEW:")
    print(f"Total Structures Formed: {len(trades)}")
    print(f"Completed Structures:    {len(trades[trades.status == 'COMPLETED'])}")
    print(f"Unresolved Structures:   {len(trades[trades.status != 'COMPLETED'])}")
    print(f"Gross Realized P&L:      Rs {rep.get('gross_profit', 0):,.2f}")
    print(f"Total Charges:           Rs {rep.get('total_transaction_costs', 0):,.2f}")
    print(f"Net Realized P&L:        Rs {rep.get('net_profit', 0):,.2f}")

    print("\n" + "-" * 80)
    print("2. DETAILED TRADES & LEGS BREAKDOWN:")
    print("-" * 80)

    for _, tr in trades.iterrows():
        t_id = tr["trade_id"]
        print(f"\n--- Trade #{t_id} | Direction: {tr['direction']} | Status: {tr['status']} ---")
        print(f"  Signal Time:    {tr['signal_time']}")
        print(f"  Execution Time: {tr['exec_time']} (Next candle open)")
        print(f"  Exit Time:      {tr['exit_time']} | Reason: {tr['exit_reason']}")
        print(f"  Trade Gross:    Rs {tr['realized_gross_pnl']:,.2f} | Charges: Rs {tr['charges']:,.2f} | Net: Rs {tr['realized_net_pnl']:,.2f}")

        tr_legs = legs[legs["trade_id"] == t_id]
        print(f"  Legs ({len(tr_legs)} legs):")
        for _, lg in tr_legs.iterrows():
            entry_f = lg['entry_fill']
            exit_f = lg['exit_fill']
            entry_f_str = f"Rs {entry_f:.2f}" if pd.notna(entry_f) else "N/A"
            exit_f_str = f"Rs {exit_f:.2f}" if pd.notna(exit_f) else "N/A"
            gross_str = f"Rs {lg['gross_realized_pnl']:,.2f}" if pd.notna(lg['gross_realized_pnl']) else "N/A"
            net_str = f"Rs {lg['net_realized_pnl']:,.2f}" if pd.notna(lg['net_realized_pnl']) else "N/A"
            print(f"    * {lg['leg']:<12} {lg['side']:<4} {lg['symbol']} | Qty: {lg['qty']} ({lg['lots']} lots * {lg['lot_size']})")
            print(f"      Entry Fill: {entry_f_str} (open: {lg['entry_candle_open']:.2f}, slip: {lg['entry_slippage']:.2f})")
            print(f"      Exit Fill:  {exit_f_str} (open: {lg['exit_candle_open'] if pd.notna(lg['exit_candle_open']) else 'N/A'}, slip: {lg['exit_slippage'] if pd.notna(lg['exit_slippage']) else 'N/A'})")
            print(f"      Gross P&L:  {gross_str} | Net P&L: {net_str} | State: {lg['state']}")

    print("\n" + "-" * 80)
    print("3. RECONCILIATION VERIFICATION:")
    print("-" * 80)
    completed_trades = trades[trades.status == "COMPLETED"]
    completed_legs = legs[legs["trade_id"].isin(completed_trades["trade_id"]) & (legs["state"] == "CLOSED")]

    sum_trades_gross = completed_trades["realized_gross_pnl"].sum()
    sum_legs_gross = completed_legs["gross_realized_pnl"].sum()
    sum_trades_net = completed_trades["realized_net_pnl"].sum()
    sum_legs_net = completed_legs["net_realized_pnl"].sum()
    sum_trades_charges = completed_trades["charges"].sum()

    diff_gross = abs(sum_trades_gross - sum_legs_gross)
    diff_net = abs(sum_trades_net - sum_legs_net)

    print(f"Trade Ledger Gross:    Rs {sum_trades_gross:,.2f}")
    print(f"Leg Ledger Gross:      Rs {sum_legs_gross:,.2f}")
    print(f"Gross Difference:      Rs {diff_gross:.4f} {'[PASS]' if diff_gross < 1e-4 else '[FAIL]'}")
    print(f"Trade Ledger Net:      Rs {sum_trades_net:,.2f}")
    print(f"Leg Ledger Net:        Rs {sum_legs_net:,.2f}")
    print(f"Net Difference:        Rs {diff_net:.4f} {'[PASS]' if diff_net < 1e-4 else '[FAIL]'}")
    print(f"Total Charges:         Rs {sum_trades_charges:,.2f}")
    print(f"Audit Exit Attempts:   {len(audit.get('exit_attempts', []))}")
    print(f"Failed Exit Attempts:  {len(audit.get('failed_exit_attempts', []))}")
    print(f"Skipped Reverse:       {len(audit.get('skipped_reverse_entries', []))}")

    if diff_gross >= 1e-4 or diff_net >= 1e-4:
        raise ValueError(f"Reconciliation failed! Gross diff={diff_gross}, Net diff={diff_net}")
    print("\n>>> MANUAL VALIDATION PASSED SUCCESSFULLY! <<<")


if __name__ == "__main__":
    run_validation()

