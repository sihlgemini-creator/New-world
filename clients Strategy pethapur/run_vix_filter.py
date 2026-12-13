"""TP70 + SL100 with VIX 13-15 entry filter, 2024-2026, vs unfiltered.

Skips opening any new structure when India VIX at the execution candle is
within [13, 15]. Writes results/vix_filter_13_15/ with ledgers + summary,
and prints filtered vs unfiltered (results/tp70_2024_2026) side by side.
"""
import json
from pathlib import Path

import pandas as pd

from engine.config import Config
from engine.backtest import Backtester
from engine.report import perf_report

cfg = Config.load("config.json")
cfg.strategy.tp_sl_leg = "short"
cfg.strategy.leg_tp_pct = 0.70
cfg.strategy.leg_sl_pct = 1.0
cfg.strategy.vix_csv = "INDIA VIX_minute.csv"
cfg.strategy.vix_block_min = 13.0
cfg.strategy.vix_block_max = 15.0

bt = Backtester(cfg)
trades, legs, audit, sig = bt.run(start="2024-01-01", end="2026-12-31")
rep = perf_report(trades, legs, cfg, trading_days=bt.trading_days)

out = Path(cfg.paths.results_dir) / "vix_filter_13_15"
out.mkdir(parents=True, exist_ok=True)
trades.to_csv(out / "trade_ledger.csv", index=False)
legs.to_csv(out / "leg_ledger.csv", index=False)
pd.DataFrame(audit["skipped_structures"]).to_csv(out / "skipped_by_vix.csv", index=False)

closed = trades[trades.status.isin(["COMPLETED", "CLOSED"])]
avg_w = rep.get("avg_winner", 0.0)
avg_l = abs(rep.get("avg_loser", 0.0))
summary = {
    "combo": "tp70_sl100 + VIX 13-15 entry filter",
    "period": "2024-01-01..2026-12-31",
    "closed": rep.get("closed_structures", 0),
    "skipped_by_vix_filter": len(audit["skipped_structures"]),
    "net_pnl": rep.get("net_profit", 0.0),
    "win_rate": rep.get("win_rate"),
    "profit_factor": rep.get("profit_factor"),
    "risk_reward": avg_w / avg_l if avg_l > 0 else None,
    "avg_winner": avg_w, "avg_loser": rep.get("avg_loser", 0.0),
    "largest_loss": rep.get("largest_loss", 0.0),
    "max_drawdown": rep.get("max_drawdown", 0.0),
    "sharpe_daily": rep.get("sharpe_daily"),
    "yearly": rep.get("yearly"),
    "exit_reason_mix": closed.exit_reason.value_counts().to_dict(),
}
(out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

base = pd.read_csv(r"results/tp70_2024_2026/trade_ledger.csv")
base = base[base.status.isin(["COMPLETED", "CLOSED"])]
print("=== WITHOUT filter (TP70/SL100) ===")
print(f"trades={len(base)}  net={base.realized_net_pnl.sum():.0f}  "
      f"win={(base.realized_net_pnl > 0).mean():.2%}  "
      f"avgW={base[base.realized_net_pnl>0].realized_net_pnl.mean():.0f}  "
      f"avgL={base[base.realized_net_pnl<=0].realized_net_pnl.mean():.0f}")
print("\n=== WITH VIX 13-15 entry filter ===")
print(json.dumps(summary, indent=2, default=str))
print("\noutputs in", out)
