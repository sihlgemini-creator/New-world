#!/usr/bin/env python3
"""
generate_trades_tvstyle.py

Generates the trade output Excel using TradingView-style candles (no separate
session-truncated tail candle; the last 20M candle is 14:55 covering 14:55-15:30,
the last 10M candle is 15:15 covering 15:15-15:30) with the current strategy
settings ST(12, 2.25), confirm window 5.
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import pandas as pd

BASE = Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location("strategy20", BASE / "20m_strategy.py")
strategy20 = importlib.util.module_from_spec(spec)
sys.modules["strategy20"] = strategy20
spec.loader.exec_module(strategy20)

from nifty_resample_engine import load_stitched_1m
from tv_lastcandle_compare import build_candles_tv

OUT = BASE / "nifty_fvg_supertrend_output_tvstyle.xlsx"


def main() -> None:
    cfg = strategy20.Config()
    df_1m = load_stitched_1m(cfg.input_csv)
    c10_df = build_candles_tv(df_1m, 10)
    c20_df = build_candles_tv(df_1m, 20)

    engine = strategy20.StrategyEngine(cfg)
    all_events: List[strategy20.StrategySignalEvent] = []

    timeline: List[Tuple[datetime, int, str, strategy20.CandleData]] = []
    for ts, r in c10_df.iterrows():
        timeline.append((r["bucket_end"], 2, "10M",
                         strategy20.CandleData(ts, r["bucket_end"], r["open"], r["high"], r["low"], r["close"])))
    for ts, r in c20_df.iterrows():
        timeline.append((r["bucket_end"], 1, "20M",
                         strategy20.CandleData(ts, r["bucket_end"], r["open"], r["high"], r["low"], r["close"])))
    timeline.sort(key=lambda x: (x[0], x[1]))

    for comp_time, prio, tf, candle in timeline:
        if tf == "20M":
            all_events.extend(engine.process_20m_candle(candle))
        else:
            all_events.extend(engine.process_10m_candle(candle))
    if timeline:
        all_events.extend(engine.finalize(timeline[-1][0]))

    raw_rows, conf_rows = [], []
    for evt in all_events:
        raw_rows.append({
            "signal_time": evt.signal_time, "signal_direction": evt.signal_direction,
            "signal_open": evt.signal_open, "signal_high": evt.signal_high,
            "signal_low": evt.signal_low, "signal_close": evt.signal_close,
            "is_alternating_valid": (evt.rejection_reason != strategy20.R_SAME_SIDE),
            "ignored_reason": evt.rejection_reason if evt.decision == "REJECTED" else "",
        })
        conf_rows.append({
            "signal_time": evt.signal_time, "signal_direction": evt.signal_direction,
            "decision": evt.decision, "execution_type": evt.execution_type,
            "confirmation_time": evt.confirmation_time, "execution_time": evt.execution_time,
            "rejection_reason": evt.rejection_reason,
            "signal_open": evt.signal_open, "signal_high": evt.signal_high,
            "signal_low": evt.signal_low, "signal_close": evt.signal_close,
            "st10_color": evt.supertrend_color, "htf_color": evt.htf_supertrend_color,
            "htf_timeframe_min": evt.htf_timeframe_min,
            "confirmation_candles": evt.confirmation_candles,
        })

    strategy20.save_output(pd.DataFrame(raw_rows), pd.DataFrame(conf_rows), OUT)
    conf = pd.DataFrame(conf_rows)
    print(f"Saved: {OUT}")
    print(f"Raw signal rows: {len(raw_rows)}")
    print(conf["decision"].value_counts().to_string())


if __name__ == "__main__":
    main()
