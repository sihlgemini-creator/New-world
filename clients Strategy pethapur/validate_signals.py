"""Manual validation of the first N qualifying signals against source data.

For each signal shows: signal candle, both SuperTrend directions,
next eligible execution candle, selected contracts and entry premiums.
Usage: python validate_signals.py [n]
"""
import sys

import pandas as pd

from engine.config import Config
from engine.data_loader import load_st_file, merge_st, generate_signals
from engine.backtest import Backtester


def main(n=20, start="2022-02-03"):
    cfg = Config.load("config.json")
    a = load_st_file(cfg.paths.st_a)
    b = load_st_file(cfg.paths.st_b)
    audit = {"missing_timestamps": [], "ohlc_mismatch": {}, "invalid_trend_rows": 0}
    merged = merge_st(a, b, audit)
    sigs = generate_signals(merged, audit)
    sigs = sigs[sigs.kind.notna()]
    sigs = sigs[sigs.exec_time >= pd.Timestamp(start)].head(n)

    bt = Backtester(cfg)
    rows = []
    for _, s in sigs.iterrows():
        candle = merged[merged.time == s.signal_time].iloc[0]
        legs, reason = bt._select_legs(s.kind, s.exec_time)
        rows.append({
            "signal_candle": s.signal_time, "known_at": s.signal_known_time,
            "exec_candle_open": s.exec_time,
            "stA": "G" if s.dir_a == 1 else "R", "stB": "G" if s.dir_b == 1 else "R",
            "candle_close": candle.close,
            "legs": ("" if legs is None else
                     " | ".join(f"{nm}:{sd} {ot} {int(st)} {str(ex.date())} @Rs{px:.1f}(tgt{tgt})"
                                for (nm, ot, sd, ex, st, lots, px, dev), tgt in
                                zip(legs, [cfg.strategy.short_target, cfg.strategy.hedge_target,
                                           cfg.strategy.next_expiry_target]))) or f"SKIPPED: {reason}",
        })
    out = pd.DataFrame(rows)
    pd.set_option("display.max_colwidth", 200, "display.width", 250)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
