"""Run the full backtest: python run_backtest.py [--start YYYY-MM-DD] [--end YYYY-MM-DD]"""
import argparse

from engine.config import Config
from engine.backtest import Backtester
from engine.report import perf_report, write_outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-02-03")
    ap.add_argument("--end", default=None)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--lot-mode", choices=["fixed65", "historical"], default=None)
    ap.add_argument("--cost-mode", choices=["zero_cost", "realistic_cost", "custom_cost"], default=None)
    args = ap.parse_args()

    cfg_path = args.config
    import os
    if not os.path.exists(cfg_path):
        Config().save(cfg_path)  # create defaults only if missing; never overwrite user settings
    cfg = Config.load(cfg_path)
    if args.lot_mode:
        cfg.costs.lot_size_mode = args.lot_mode
    if args.cost_mode:
        cfg.costs.cost_mode = args.cost_mode
    bt = Backtester(cfg)
    trades, legs, audit, signal_audit = bt.run(start=args.start, end=args.end)
    rep = perf_report(trades, legs, cfg, trading_days=bt.trading_days)
    write_outputs(trades, legs, audit, rep, cfg, signal_audit)
    scenario = "Fixed 65 Units per Lot Scenario" if cfg.costs.lot_size_mode == "fixed65" else "Historical lot-size scenario"
    print(f"SCENARIO: {scenario} (not historically accurate sizing)" if cfg.costs.lot_size_mode == "fixed65" else f"SCENARIO: {scenario}")
    print(f"structures={rep.get('total_structures', 0)} closed={rep.get('closed_structures', 0)} "
          f"gross={rep.get('gross_profit', 0):.0f} net={rep.get('net_profit', 0):.0f} "
          f"win_rate={rep.get('win_rate', float('nan')):.2%} PF={rep.get('profit_factor', float('nan')):.2f} "
          f"maxDD={rep.get('max_drawdown', 0):.0f}")
    print("outputs in", cfg.paths.results_dir)


if __name__ == "__main__":
    main()
