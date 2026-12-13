"""Single-combo run: SHORT leg TP 70% + SL 100%, 2024-2026 only.

Exit rule: if the short (SELL) leg's candle CLOSE drops 70% from entry
(<= 30% of entry premium) the whole structure exits at that close (SHORT_TP);
if the close doubles (100% SL) it exits (SHORT_SL); otherwise the
dual-SuperTrend exit applies as usual.

Usage: python run_tp70_2024_2026.py [--tp 0.70] [--sl 1.0] [--start 2024-01-01] [--end 2026-12-31]
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from engine.config import Config
from engine.backtest import Backtester
from engine.report import perf_report

ap = argparse.ArgumentParser()
ap.add_argument("--tp", type=float, default=0.70)
ap.add_argument("--sl", type=float, default=1.0)
ap.add_argument("--start", default="2024-01-01")
ap.add_argument("--end", default="2026-12-31")
ap.add_argument("--config", default="config.json")
args = ap.parse_args()

cfg = Config.load(args.config)
cfg.strategy.tp_sl_leg = "short"
cfg.strategy.leg_tp_pct = args.tp
cfg.strategy.leg_sl_pct = args.sl

bt = Backtester(cfg)
trades, legs, audit, signal_audit = bt.run(start=args.start, end=args.end)
rep = perf_report(trades, legs, cfg, trading_days=bt.trading_days)

tag = f"tp{int(args.tp*100)}_sl{int(args.sl*100)}_{args.start[:4]}_{(args.end or 'end')[:4]}"
out = Path(cfg.paths.results_dir) / tag
out.mkdir(parents=True, exist_ok=True)
trades.to_csv(out / "trade_ledger.csv", index=False)
legs.to_csv(out / "leg_ledger.csv", index=False)

closed = trades[trades.status.isin(["COMPLETED", "CLOSED"])]
wins = closed[closed.realized_net_pnl > 0]
losses = closed[closed.realized_net_pnl <= 0]
avg_w = rep.get("avg_winner", 0.0)
avg_l = abs(rep.get("avg_loser", 0.0))
row = {
    "combo": f"short_tp{int(args.tp*100)}_sl{int(args.sl*100)}",
    "period": f"{args.start}..{args.end}",
    "tp_sl_leg": "short", "leg_tp_pct": args.tp, "leg_sl_pct": args.sl,
    "structures": rep.get("total_structures", 0),
    "closed": rep.get("closed_structures", 0),
    "gross_pnl": rep.get("gross_profit", 0.0),
    "net_pnl": rep.get("net_profit", 0.0),
    "net_expectancy": rep.get("net_expectancy_per_structure"),
    "winners": rep.get("winners", 0),
    "losers": rep.get("losers", 0),
    "win_rate": rep.get("win_rate"),
    "accuracy_pct": rep.get("win_rate"),
    "profit_factor": rep.get("profit_factor"),
    "avg_winner": avg_w,
    "avg_loser": rep.get("avg_loser", 0.0),
    "risk_reward": avg_w / avg_l if avg_l > 0 else float("inf"),
    "largest_win": rep.get("largest_win", 0.0),
    "largest_loss": rep.get("largest_loss", 0.0),
    "max_consec_wins": rep.get("max_consecutive_wins", 0),
    "max_consec_losses": rep.get("max_consecutive_losses", 0),
    "max_drawdown": rep.get("max_drawdown", 0.0),
    "sharpe_daily": rep.get("sharpe_daily"),
    "cagr": rep.get("cagr"),
    "monthly": rep.get("monthly"),
    "yearly": rep.get("yearly"),
    "exit_reason_mix": closed.exit_reason.value_counts().to_dict(),
}
(out / "summary.json").write_text(json.dumps(row, indent=2, default=str))
print(json.dumps({k: v for k, v in row.items() if k != "monthly"}, indent=2, default=str))
print("outputs in", out)
