"""FULL-HISTORY evaluation mode (no TRAIN/VAL/OOS splits).

Evaluates the ALREADY-SELECTED configuration over the entire dataset as a
single split. This is NOT a re-optimization: the config below was chosen by
the train/validation/OOS procedure in run_vi_pipeline.py and is applied
verbatim here.

All causal rules stay intact: entry only on a real next-bar break (gap fills
at the signal bar's open), swing SL from bars strictly before the signal bar,
ATR at the creation bar, conservative same-candle SL+TP -> loss, time exit at
max_hold_bars, INVALID_SL / RISK_TOO_LARGE handling. The only unresolved
trades are those still open at the very end of the dataset (reported as
OPEN_AT_END and excluded from metrics).

Preflight assertions: all split-agnostic checks (1-8, 12-14) run; the
split-containment checks (9-11) are skipped because one split covers
everything.

Outputs: trades_full.csv + a FULL HISTORY section appended to final_report.md.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

import run_vi_pipeline as pipe
import vi_backtest as bt

# The config selected by the split pipeline (frozen; do not re-optimize here).
CHOSEN = dict(vi_type="T3", quality=65, body_eff=0.50, trend="20_50",
              retest="touch", sl_mode="swing", rr=1.25)

OUT_DIR = pipe.OUT_DIR


def main() -> None:
    print("[full] loading bars + rebuilding stages (same code path as pipeline)")
    bars = pipe.load_bars()
    zones, zq, qstats, cand, lifecycle, corrected, final_signals = \
        pipe.build_stages(bars, verbose=True)

    print("[full] preflight assertions (split-agnostic checks; 9-11 skipped)")
    cfg = bt.BacktestConfig()
    bt.preflight_assertions(final_signals, bars, zq, cfg,
                            skip_split_checks=True)
    print("      all applicable assertions PASSED")

    print(f"[full] applying frozen config: {CHOSEN}")
    sel = (
        np.isin(final_signals["vi_type"],
                list(bt.VI_TYPE_SETS[CHOSEN["vi_type"]]))
        & (final_signals["quality_score"] >= CHOSEN["quality"])
        & (final_signals["rej_body_efficiency"] >= CHOSEN["body_eff"])
        & bt._retest_mask(final_signals, CHOSEN["retest"], cfg)
    )
    if CHOSEN["trend"] != "OFF":
        sel &= final_signals[f"trend_{CHOSEN['trend']}"].to_numpy(dtype=bool)
    sig = final_signals.loc[sel].copy()
    tcfg = bt.BacktestConfig(sl_mode=CHOSEN["sl_mode"], rr=float(CHOSEN["rr"]),
                             max_risk_pct=cfg.max_risk_pct,
                             rej_clv_long_min=cfg.rej_clv_long_min,
                             rej_clv_short_max=cfg.rej_clv_short_max)
    trades = bt.simulate_trades(sig, bars, tcfg, single_split=True)
    # honest naming: with one split, SPLIT_END == still open at data end
    trades.loc[trades["trade_status"] == "SPLIT_END", "trade_status"] = \
        "OPEN_AT_END"
    trades["split"] = "FULL"
    trades.to_csv(os.path.join(OUT_DIR, "trades_full.csv"), index=False)

    # metrics over resolved trades
    m = bt.compute_metrics(trades)
    resolved = trades[trades["trade_status"].isin(bt.RESOLVED)]
    excl = {
        "OPEN_AT_END": int((trades["trade_status"] == "OPEN_AT_END").sum()),
        "INVALID_SL": int((trades["trade_status"] == "INVALID_SL").sum()),
        "RISK_TOO_LARGE": int((trades["trade_status"] == "RISK_TOO_LARGE").sum()),
    }
    gap_fills = int(trades["gap_filled"].sum())
    first_sig = int(trades["signal_bar"].min())
    last_exit = int(resolved["exit_bar"].max())
    d0 = bars["datetime"].iloc[first_sig]
    d1 = bars["datetime"].iloc[last_exit]

    line = (
        f"trades={m['total_trades']} win_rate={m['win_rate']:.3f} "
        f"avg_winner={m['avg_winner_r']:.3f}R avg_loser={m['avg_loser_r']:.3f}R "
        f"realized_RR={m['avg_rr_realized']:.3f} "
        f"expectancy={m['expectancy_r']:+.3f}R PF={m['profit_factor']:.2f} "
        f"netR={m['net_r']:+.2f} maxDD={m['max_drawdown_r']:.2f}R "
        f"max_consec_losses={m['max_consec_losses']}")
    print("\n==================== FULL HISTORY ====================")
    print(f"config={CHOSEN}")
    print(f"signals={len(sig)} unique_zones={sig['zone_id'].nunique()}")
    print(line)
    print(f"long_win_rate={m['win_rate_bullish']:.3f} "
          f"short_win_rate={m['win_rate_bearish']:.3f} | "
          + " ".join(f"{t}_wr={m[f'win_rate_{t}']:.3f}(n={m[f'trades_{t}']})"
                     for t in ("Type1", "Type2", "Type3")))
    print(f"excluded: {excl} gap_fills={gap_fills}")
    print(f"date range: {d0} .. {d1}")

    section = []
    section.append("\n## FULL HISTORY evaluation (single split, whole dataset)\n")
    section.append("**WARNING: these numbers are IN-SAMPLE for this "
                   "configuration** (the config was selected on TRAIN/VAL of "
                   "this same dataset). They describe how the rule behaved "
                   "across the full period but are **less trustworthy than "
                   "the OOS numbers** in section 11.\n")
    section.append(f"- Config (frozen from split pipeline): `{CHOSEN}`\n"
                   f"- Signals: {len(sig)} (unique zones: "
                   f"{sig['zone_id'].nunique()}); trades resolved: "
                   f"{m['total_trades']}\n"
                   f"- Date range covered: {d0} .. {d1}\n"
                   f"- trades={m['total_trades']} win_rate={m['win_rate']:.3f} "
                   f"avg_winner={m['avg_winner_r']:.3f}R "
                   f"avg_loser={m['avg_loser_r']:.3f}R "
                   f"realized_RR={m['avg_rr_realized']:.3f} "
                   f"expectancy={m['expectancy_r']:+.3f}R "
                   f"PF={m['profit_factor']:.2f} netR={m['net_r']:+.2f} "
                   f"maxDD={m['max_drawdown_r']:.2f}R "
                   f"max_consec_losses={m['max_consec_losses']}\n"
                   f"- long_win_rate={m['win_rate_bullish']:.3f} "
                   f"short_win_rate={m['win_rate_bearish']:.3f}\n"
                   + "".join(f"- {t} win_rate={m[f'win_rate_{t}']:.3f} "
                             f"(trades={m[f'trades_{t}']})\n"
                             for t in ("Type1", "Type2", "Type3")))
    section.append(f"- Excluded: OPEN_AT_END (still open at dataset end)="
                   f"{excl['OPEN_AT_END']}, INVALID_SL={excl['INVALID_SL']}, "
                   f"RISK_TOO_LARGE={excl['RISK_TOO_LARGE']}, "
                   f"gap_fills={gap_fills} (filled at signal-bar open)\n")
    section.append("- Trade file: `trades_full.csv`. SIGNAL QUALITY BACKTEST "
                   "— NOT PORTFOLIO SIMULATION.\n")

    with open(os.path.join(OUT_DIR, "final_report.md"), "a",
              encoding="utf-8") as f:
        f.write("\n".join(section))
    print(f"      appended FULL HISTORY section to final_report.md; "
          f"wrote {os.path.join(OUT_DIR, 'trades_full.csv')}")


if __name__ == "__main__":
    main()
