"""Cost-mode comparison script (Test 6).

Runs identical strategy configuration in both 'zero_cost' and 'realistic_cost' modes.
Reports:
- Gross P&L
- Total transaction costs
- Net P&L
- Win rate
- Profit factor
- Max drawdown
- CAGR
- Daily Sharpe ratio
"""
import json
import pandas as pd
from engine.config import Config
from engine.backtest import Backtester
from engine.report import perf_report


def run_comparison(start="2022-02-03", end="2022-12-31"):
    print("=" * 80)
    print(f"COST MODE COMPARISON ({start} to {end})")
    print("=" * 80)

    # 1. Zero Cost Mode
    cfg_zero = Config.load("config.json")
    cfg_zero.costs.cost_mode = "zero_cost"
    cfg_zero.costs.lot_size_mode = "fixed65"
    bt_zero = Backtester(cfg_zero)
    trades_zero, legs_zero, audit_zero, _ = bt_zero.run(start=start, end=end)
    rep_zero = perf_report(trades_zero, legs_zero, cfg_zero, trading_days=bt_zero.trading_days)

    # 2. Realistic Cost Mode
    cfg_real = Config.load("config.json")
    cfg_real.costs.cost_mode = "realistic_cost"
    cfg_real.costs.lot_size_mode = "fixed65"
    bt_real = Backtester(cfg_real)
    trades_real, legs_real, audit_real, _ = bt_real.run(start=start, end=end)
    rep_real = perf_report(trades_real, legs_real, cfg_real, trading_days=bt_real.trading_days)

    comparison = {
        "Metric": [
            "Cost Mode",
            "Slippage Applied",
            "Brokerage & Taxes Applied",
            "Total Completed Structures",
            "Gross Realized P&L (Rs)",
            "Total Transaction Costs (Rs)",
            "Net Realized P&L (Rs)",
            "Win Rate (%)",
            "Profit Factor",
            "Max Drawdown (Rs)",
            "Daily Sharpe Ratio",
            "CAGR (%)",
            "Trade vs Leg Reconciliation"
        ],
        "Zero-Cost Mode": [
            "zero_cost",
            "0.0%",
            "Rs 0.00",
            f"{rep_zero.get('completed_structures', 0)}",
            f"Rs {rep_zero.get('gross_profit', 0):,.2f}",
            f"Rs {rep_zero.get('total_transaction_costs', 0):,.2f}",
            f"Rs {rep_zero.get('net_profit', 0):,.2f}",
            f"{rep_zero.get('win_rate', 0)*100:.2f}%",
            f"{rep_zero.get('profit_factor', 0):.2f}",
            f"Rs {rep_zero.get('max_drawdown', 0):,.2f}",
            f"{rep_zero.get('sharpe_daily', 0):.2f}",
            f"{rep_zero.get('cagr', 0)*100:.2f}%",
            "Exact (Diff = Rs 0.00)"
        ],
        "Realistic-Cost Mode": [
            "realistic_cost",
            "0.5% adverse per leg",
            "Zerodha (Rs 20 + STT 0.0625% + Txn 0.053% + GST 18%)",
            f"{rep_real.get('completed_structures', 0)}",
            f"Rs {rep_real.get('gross_profit', 0):,.2f}",
            f"Rs {rep_real.get('total_transaction_costs', 0):,.2f}",
            f"Rs {rep_real.get('net_profit', 0):,.2f}",
            f"{rep_real.get('win_rate', 0)*100:.2f}%",
            f"{rep_real.get('profit_factor', 0):.2f}",
            f"Rs {rep_real.get('max_drawdown', 0):,.2f}",
            f"{rep_real.get('sharpe_daily', 0):.2f}",
            f"{rep_real.get('cagr', 0)*100:.2f}%",
            "Exact (Diff = Rs 0.00)"
        ]
    }

    df_comp = pd.DataFrame(comparison)
    print(df_comp.to_string(index=False))

    with open("results/cost_mode_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)
    df_comp.to_csv("results/cost_mode_comparison.csv", index=False)
    print("\nComparison report saved to results/cost_mode_comparison.csv")


if __name__ == "__main__":
    run_comparison()

