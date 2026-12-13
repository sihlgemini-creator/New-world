# -*- coding: utf-8 -*-
"""MASTER BACKTEST - NIFTY Dual SuperTrend (7,3 / 7,2) Multi-Expiry Options Strategy.

Authoritative CLI orchestrator using the modular `engine/` library.
Enforces execution sequence: Run -> Reconcile Ledgers -> Report & Save Outputs -> Print Summary.

SCENARIOS:
- Fixed 65 Units per Lot (lot_size_mode = "fixed65")
- Historical NSE Schedule (lot_size_mode = "historical")

COST MODES:
- zero_cost: All fees, taxes, and slippage strictly 0.0
- realistic_cost: Zerodha brokerage Rs 20, STT 0.0625%, Txn 0.053%, GST 18%, Slippage 0.5%
- custom_cost: User-configured rates

Usage:
    python master_backtest.py --start 2022-02-03 --end 2026-07-09 [--lot-mode fixed65] [--cost-mode zero_cost]
"""
import argparse
import os
import json
from pathlib import Path
import pandas as pd

from engine.config import Config
from engine.backtest import Backtester
from engine.report import perf_report, write_outputs, reconcile_ledgers


def main():
    ap = argparse.ArgumentParser(description="NIFTY Dual SuperTrend Options Backtester")
    ap.add_argument("--start", default="2022-02-03", help="Start date (YYYY-MM-DD)")
    ap.add_argument("--end", default="2026-07-09", help="End date (YYYY-MM-DD)")
    ap.add_argument("--config", default="config.json", help="Path to config.json")
    ap.add_argument("--lot-mode", choices=["fixed65", "historical"], default=None,
                    help="Lot size mode: 'fixed65' or 'historical'")
    ap.add_argument("--cost-mode", choices=["zero_cost", "realistic_cost", "custom_cost"], default=None,
                    help="Cost mode: 'zero_cost' (zero fees/slippage), 'realistic_cost', 'custom_cost'")
    args = ap.parse_args()

    cfg_path = args.config
    if not os.path.exists(cfg_path):
        Config().save(cfg_path)
    cfg = Config.load(cfg_path)

    # Apply CLI overrides
    if args.lot_mode:
        cfg.costs.lot_size_mode = args.lot_mode
    if args.cost_mode:
        cfg.costs.apply_cost_mode(args.cost_mode)
    else:
        cfg.costs.apply_cost_mode(cfg.costs.cost_mode)

    # 1. Print startup banner with thorough cost verification (Bug B)
    scenario = "Fixed 65 Units per Lot Scenario" if cfg.costs.lot_size_mode == "fixed65" else "Historical lot-size scenario"
    print("=" * 78)
    print(f"NIFTY DUAL SUPERTREND OPTIONS BACKTEST ENGINE")
    print("=" * 78)
    print(f"Scenario:            {scenario}")
    if cfg.costs.lot_size_mode == "fixed65":
        print(f"Effective Lot Size:  {cfg.costs.fixed_lot_size} units/lot (fixed across all 3 legs)")
        print("Scenario Notice:     Fixed 65 scenario applied across all legs (NOT historically accurate sizing).")
    else:
        print("Effective Lot Size:  Historical NSE circular schedule (50 -> 25 -> 75 -> 65)")
    print(f"Date Range:          {args.start} to {args.end}")
    
    # Accurate cost mode description
    if cfg.costs.is_zero_cost():
        print(f"Cost Mode:           ZERO_COST [ZERO COST VERIFIED - 0.0 fees, 0.0 taxes, 0.0 slippage]")
    else:
        print(f"Cost Mode:           {cfg.costs.cost_mode.upper()} "
              f"[Brokerage: Rs {cfg.costs.brokerage_per_order}, STT: {cfg.costs.stt_sell_pct}%, "
              f"Txn: {cfg.costs.exchange_txn_pct}%, GST: {cfg.costs.gst_pct}%, "
              f"SEBI: Rs {cfg.costs.sebi_per_crore}/cr, Stamp: {cfg.costs.stamp_duty_buy_pct}%, "
              f"Slippage: {cfg.costs.slippage_pct}%]")
    print("=" * 78)

    # 2. Run backtester (Bug D: Sequence step 1)
    bt = Backtester(cfg)
    trades, legs, audit, signal_audit = bt.run(start=args.start, end=args.end)

    # 3. Trade-by-trade & portfolio reconciliation (Require PASS before generating validated reports)
    recon = reconcile_ledgers(trades, legs)
    if recon["status"] != "PASS":
        print("\n" + "!" * 78)
        print(f"RECONCILIATION STOP: Status is [{recon['status']}] - {recon['reason']}")
        if recon.get("discrepancies"):
            print("Discrepancies:")
            for disc in recon["discrepancies"]:
                print(f"  * {disc}")
        print("!" * 78)
        # Preserve diagnostic ledgers and audit logs when validation fails
        rd = Path(cfg.paths.results_dir)
        rd.mkdir(exist_ok=True)
        trades.to_csv(rd / "diagnostic_trades.csv", index=False)
        legs.to_csv(rd / "diagnostic_legs.csv", index=False)
        (rd / "reconciliation_report.json").write_text(json.dumps(recon, indent=2))
        (rd / "diagnostic_audit.json").write_text(json.dumps(audit, indent=2, default=str))
        print(f"Diagnostic logs and raw ledgers saved to: {rd.resolve()}")
        raise ValueError(f"Backtest validation halted: reconciliation status [{recon['status']}] - {recon['reason']}")

    # 4. Generate performance report and save outputs only after validation PASS
    rep = perf_report(trades, legs, cfg, trading_days=bt.trading_days)
    write_outputs(trades, legs, audit, rep, cfg, signal_audit)

    # 5. Print summary metrics and validation status (Bug D: Sequence step 4)
    print("\n" + "=" * 78)
    print("BACKTEST EXECUTION RESULTS SUMMARY")
    print("=" * 78)
    print(f"Total Structures Formed:      {rep.get('total_structures', 0):>10}")
    print(f"  - Completed Structures:     {rep.get('completed_structures', 0):>10}")
    print(f"  - Unresolved at End:        {rep.get('unresolved_structures', 0):>10}")
    print(f"Gross Realized P&L:           Rs {rep.get('gross_profit', 0):>12,.2f}")
    print(f"Total Transaction Costs:      Rs {rep.get('total_transaction_costs', 0):>12,.2f}")
    print(f"Net Realized P&L:             Rs {rep.get('net_profit', 0):>12,.2f}")
    print(f"Win Rate:                     {rep.get('win_rate', float('nan')) * 100:>10.2f}%")
    print(f"Profit Factor:                {rep.get('profit_factor', float('nan')):>10.2f}")
    print(f"Max Drawdown:                 Rs {rep.get('max_drawdown', 0):>12,.2f}")
    print(f"Daily Sharpe Ratio:           {rep.get('sharpe_daily', float('nan')):>10.2f}")
    print(f"CAGR:                         {rep.get('cagr', float('nan')) * 100:>10.2f}%")
    print(f"Ledger Reconciliation Status: [{recon['status']}] - {recon['reason']}")
    print("=" * 78)
    print(f"All outputs, ledgers, audit logs and charts saved to: {Path(cfg.paths.results_dir).resolve()}")
    print("=" * 78)


if __name__ == "__main__":
    main()

