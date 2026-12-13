"""Main backtest runner.

Usage: python run_backtest.py [--start 2019-01-01] [--end 2026-10-09]
"""

import argparse
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest import load_config  # noqa: E402
from backtest.data_index import index_option_files  # noqa: E402
from backtest.signals import generate_signals  # noqa: E402
from backtest.engine import run  # noqa: E402
from backtest.validate import validate_spot, validate_day_options  # noqa: E402
from backtest.reports import build_report  # noqa: E402
from backtest.audit import run_audit  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--limit-days", type=int, default=None,
                    help="process at most N signal days (smoke test)")
    args = ap.parse_args()

    t0 = time.time()
    cfg = load_config()
    if args.start:
        cfg["start_date"] = args.start
    if args.end:
        cfg["end_date"] = args.end
    outdir = cfg["output_dir"]
    os.makedirs(outdir, exist_ok=True)

    print("Loading spot data...")
    spot = pd.read_parquet(cfg["spot_parquet"])
    spot["Datetime"] = pd.to_datetime(spot["Datetime"])
    spot = spot[(spot["Datetime"].dt.date.astype(str) >= cfg["start_date"]) &
                (spot["Datetime"].dt.date.astype(str) <= cfg["end_date"])].reset_index(drop=True)
    print(f"  {len(spot)} spot candles {spot['Datetime'].iloc[0]} .. {spot['Datetime'].iloc[-1]}")

    print("Validating spot data...")
    spot_issues = validate_spot(spot)
    with open(os.path.join(outdir, "data_quality_report.txt"), "w") as f:
        f.write("SPOT DATA ISSUES\n================\n")
        f.write("\n".join(spot_issues) if spot_issues else "none")
        f.write("\n\nOPTION DATA ISSUES (per traded day)\n===================================\n")

    print("Indexing option files (first run walks the directory)...")
    option_index = index_option_files(cfg["option_data_root"])
    in_range = {d: p for d, p in option_index.items()
                if cfg["start_date"] <= d <= cfg["end_date"]}
    print(f"  {len(in_range)} option day-files in range")

    print("Generating signals...")
    signals = generate_signals(spot)
    signals = signals[(signals["date"] >= cfg["start_date"]) &
                      (signals["date"] <= cfg["end_date"])].reset_index(drop=True)
    print(f"  {len(signals)} signals "
          f"({(signals['direction'] == 'BULLISH').sum()} bullish, "
          f"{(signals['direction'] == 'BEARISH').sum()} bearish)")
    signals.to_csv(os.path.join(outdir, "all_signals.csv"), index=False)

    if args.limit_days:
        days = sorted(signals["date"].unique())[: args.limit_days]
        signals = signals[signals["date"].isin(days)].reset_index(drop=True)
        print(f"  limit-days: {len(signals)} signals on {len(days)} days")

    print("Running backtest engine...")
    trades, skipped = run(spot, signals, in_range, cfg)
    print(f"  {len(trades)} trades executed, {len(skipped)} signals skipped/invalid")

    print("Validating option data for traded days...")
    from backtest.options import load_day
    opt_issues = []
    for d in sorted(set(trades["date"].tolist() + list(signals["date"].unique()))):
        p = in_range.get(d)
        if not p:
            opt_issues.append(f"{d}: MISSING_OPTION_FILE")
            continue
        try:
            opt_issues += validate_day_options(load_day(p, d), d)
        except Exception as ex:
            opt_issues.append(f"{d}: LOAD_ERROR {ex}")
    with open(os.path.join(outdir, "data_quality_report.txt"), "a") as f:
        f.write("\n".join(opt_issues) if opt_issues else "none")
        f.write("\n")
    print(f"  {len(opt_issues)} option-day issues (see data_quality_report.txt)")

    print("Writing ledgers...")
    trades.to_csv(os.path.join(outdir, "trade_ledger.csv"), index=False)
    skipped.to_csv(os.path.join(outdir, "signal_ledger.csv"), index=False)

    print("Building performance report...")
    rep = build_report(trades, signals, skipped, outdir)
    with open(os.path.join(outdir, "performance_report.json"), "w") as f:
        json.dump(rep, f, indent=2, default=str)

    print("Running audit checks...")
    audit = run_audit(trades, signals, skipped, in_range, cfg, spot)
    audit.to_csv(os.path.join(outdir, "audit_report.csv"), index=False)

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Outputs in ./{outdir}/")
    print("\n=== KEY RESULTS ===")
    for k in ("total_bullish_signals", "total_bearish_signals", "ce_trades",
              "pe_trades", "skipped_signals", "win_rate_pct", "net_pnl",
              "profit_factor", "max_drawdown", "max_consec_wins",
              "max_consec_losses"):
        if k in rep:
            print(f"  {k}: {rep[k]}")
    nfail = (audit["result"] == "FAIL").sum()
    print(f"  audit: {len(audit) - nfail}/{len(audit)} PASS")
    if nfail:
        print("  FAILED CHECKS:")
        for _, r in audit[audit["result"] == "FAIL"].iterrows():
            print(f"    {r['check_id']} {r['description']}: {r['failures'][:5]}")


if __name__ == "__main__":
    main()
