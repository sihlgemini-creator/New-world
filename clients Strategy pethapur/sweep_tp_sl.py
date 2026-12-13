"""Sweep per-leg TP/SL combos and compare PnL, accuracy, win rate, RR.

Runs the dual-SuperTrend backtest under several TP/SL settings applied to ONE
leg of the 3-leg structure (default: the short/SELL leg) and writes a
side-by-side comparison:

  results/tp_sl_sweep/<leg>/comparison.csv / .json   - metrics per combo
  results/tp_sl_sweep/<leg>/leg_ledger_<combo>.csv   - per-leg ledger per combo
  results/tp_sl_sweep/<leg>/trade_ledger_<combo>.csv - per-structure ledger

Combos: baseline (ST exit only), SL-only (100%), TP 50/60/70/80% + 100% SL.
TP/SL are close-based on the chosen leg's entry premium E: SELL leg TP when
close <= E*(1-TP), SL when close >= E*(1+SL) (2xE = 100% SL); BUY legs
(hedge / next_expiry) the inverse. On hit the whole structure exits at that
candle's close; otherwise the ST exit applies as usual.

Usage: python sweep_tp_sl.py [--leg short|hedge|next_expiry]
         [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--config config.json]
       Run with --leg for each leg to find which leg's TP/SL helps most.
"""
import argparse
import copy
import json
from pathlib import Path

import pandas as pd

from engine.config import Config
from engine.backtest import Backtester
from engine.report import perf_report

COMBOS = [
    ("baseline_st_only", None, None),
    ("sl_only_100", None, 1.0),
    ("tp50_sl100", 0.50, 1.0),
    ("tp60_sl100", 0.60, 1.0),
    ("tp70_sl100", 0.70, 1.0),
    ("tp80_sl100", 0.80, 1.0),
]


def run_combo(cfg, name, tp, sl, leg, start, end, out_dir):
    cfg = copy.deepcopy(cfg)
    cfg.strategy.tp_sl_leg = leg
    cfg.strategy.leg_tp_pct = tp
    cfg.strategy.leg_sl_pct = sl
    bt = Backtester(cfg)
    trades, legs, audit, signal_audit = bt.run(start=start, end=end)
    rep = perf_report(trades, legs, cfg, trading_days=bt.trading_days)

    legs.to_csv(out_dir / f"leg_ledger_{name}.csv", index=False)
    trades.to_csv(out_dir / f"trade_ledger_{name}.csv", index=False)

    closed = trades[trades.status.isin(["COMPLETED", "CLOSED"])]
    wins = closed[closed.realized_net_pnl > 0]
    losses = closed[closed.realized_net_pnl <= 0]
    avg_w = rep.get("avg_winner", 0.0)
    avg_l = abs(rep.get("avg_loser", 0.0))
    rr = avg_w / avg_l if avg_l > 0 else float("inf")
    exit_mix = closed.exit_reason.value_counts().to_dict() if len(closed) else {}
    row = {
        "combo": name,
        "tp_sl_leg": leg,
        "leg_tp_pct": tp,
        "leg_sl_pct": sl,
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
        "risk_reward": rr,
        "largest_win": rep.get("largest_win", 0.0),
        "largest_loss": rep.get("largest_loss", 0.0),
        "max_consec_wins": rep.get("max_consecutive_wins", 0),
        "max_consec_losses": rep.get("max_consecutive_losses", 0),
        "max_drawdown": rep.get("max_drawdown", 0.0),
        "sharpe_daily": rep.get("sharpe_daily"),
        "cagr": rep.get("cagr"),
        "exit_reason_mix": json.dumps(exit_mix),
    }
    print(f"[{leg}/{name}] net={row['net_pnl']:.0f} win_rate={row['win_rate']:.2%} "
          f"PF={row['profit_factor']:.2f} RR={rr:.2f} maxDD={row['max_drawdown']:.0f}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", default="short",
                    choices=["short", "hedge", "next_expiry"])
    ap.add_argument("--start", default="2022-02-03")
    ap.add_argument("--end", default=None)
    ap.add_argument("--config", default="config.json")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    out_dir = Path(cfg.paths.results_dir) / "tp_sl_sweep" / args.leg
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [run_combo(cfg, name, tp, sl, args.leg, args.start, args.end, out_dir)
            for name, tp, sl in COMBOS]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "comparison.csv", index=False)
    (out_dir / "comparison.json").write_text(
        json.dumps(rows, indent=2, default=str))
    print(f"\n=== COMPARISON (leg={args.leg}) ===")
    show = ["combo", "closed", "net_pnl", "win_rate", "profit_factor",
            "risk_reward", "max_drawdown", "net_expectancy"]
    print(df[show].to_string(index=False))
    print("outputs in", out_dir)


if __name__ == "__main__":
    main()
