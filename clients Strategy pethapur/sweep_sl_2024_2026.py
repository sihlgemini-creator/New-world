"""Sweep SL level with TP70 fixed (short leg, close-based), 2024-2026.

Runs tp70 with short_sl_pct in {1.0, 1.1, 1.2, 1.3, 1.4, 1.5} and writes
results/sl_sweep_2024_2026/comparison.csv plus per-SL ledgers.
"""
import argparse
import copy
import json
from pathlib import Path

import pandas as pd

from engine.config import Config
from engine.backtest import Backtester
from engine.report import perf_report

ap = argparse.ArgumentParser()
ap.add_argument("--start", default="2024-01-01")
ap.add_argument("--end", default="2026-12-31")
ap.add_argument("--tp", type=float, default=0.70)
ap.add_argument("--config", default="config.json")
args = ap.parse_args()

cfg0 = Config.load(args.config)
out = Path(cfg0.paths.results_dir) / "sl_sweep_2024_2026"
out.mkdir(parents=True, exist_ok=True)

rows = []
for sl in [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]:
    cfg = copy.deepcopy(cfg0)
    cfg.strategy.tp_sl_leg = "short"
    cfg.strategy.leg_tp_pct = args.tp
    cfg.strategy.leg_sl_pct = sl
    bt = Backtester(cfg)
    trades, legs, audit, sig = bt.run(start=args.start, end=args.end)
    rep = perf_report(trades, legs, cfg, trading_days=bt.trading_days)
    tag = f"tp70_sl{int(sl*100)}"
    trades.to_csv(out / f"trade_ledger_{tag}.csv", index=False)
    legs.to_csv(out / f"leg_ledger_{tag}.csv", index=False)
    closed = trades[trades.status.isin(["COMPLETED", "CLOSED"])]
    avg_w = rep.get("avg_winner", 0.0)
    avg_l = abs(rep.get("avg_loser", 0.0))
    rows.append({
        "combo": tag, "leg_tp_pct": args.tp, "leg_sl_pct": sl,
        "closed": rep.get("closed_structures", 0),
        "net_pnl": rep.get("net_profit", 0.0),
        "net_expectancy": rep.get("net_expectancy_per_structure"),
        "winners": rep.get("winners", 0), "losers": rep.get("losers", 0),
        "win_rate": rep.get("win_rate"),
        "profit_factor": rep.get("profit_factor"),
        "avg_winner": avg_w, "avg_loser": rep.get("avg_loser", 0.0),
        "risk_reward": avg_w / avg_l if avg_l > 0 else float("inf"),
        "largest_loss": rep.get("largest_loss", 0.0),
        "max_drawdown": rep.get("max_drawdown", 0.0),
        "sharpe_daily": rep.get("sharpe_daily"),
        "exit_reason_mix": closed.exit_reason.value_counts().to_dict(),
    })
    r = rows[-1]
    print(f"[{tag}] net={r['net_pnl']:.0f} win={r['win_rate']:.2%} PF={r['profit_factor']:.2f} "
          f"RR={r['risk_reward']:.2f} maxDD={r['max_drawdown']:.0f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)

(out / "comparison.json").write_text(json.dumps(rows, indent=2, default=str))
print("\n=== SL SWEEP (TP70 fixed, 2024-2026) ===")
df = pd.DataFrame(rows)
print(df[["combo", "closed", "net_pnl", "win_rate", "profit_factor",
          "risk_reward", "largest_loss", "max_drawdown"]].to_string(index=False))
print("outputs in", out)
