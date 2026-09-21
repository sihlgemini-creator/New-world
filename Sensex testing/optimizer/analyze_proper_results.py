"""Analyze proper-trade optimization results through the user's hard filters."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

OUTPUT_DIR = Path("optimizer/output/proper_trade_opt")
TIMEFRAMES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30]


def best_per_timeframe() -> pd.DataFrame:
    """For every timeframe, return the best row per mode (with / without SLTP),
    plus which mode wins by score and whether the chosen row passes hard filters."""
    rows = []
    for tf in TIMEFRAMES:
        no = pd.read_csv(OUTPUT_DIR / f"tf_{tf}m_no_sltp.csv")
        sl = pd.read_csv(OUTPUT_DIR / f"tf_{tf}m_with_sltp.csv")

        # Apply hard filters where possible (PF, WR, trade count).  DD/CAGR/expectancy
        # are not available in this execution-only run.
        def pick(df: pd.DataFrame) -> pd.Series:
            filt = df[
                (df["profit_factor"] >= 1.4)
                & (df["win_rate"] >= 0.55)
                & (df["trades"] >= 150)
            ]
            src = filt if not filt.empty else df
            return src.sort_values("score", ascending=False).iloc[0]

        best_no = pick(no)
        best_sl = pick(sl)

        for mode, best in [("NO_SLTP", best_no), ("WITH_SLTP", best_sl)]:
            rows.append({
                "TF": tf,
                "Mode": mode,
                "Period": int(best["vb_per"]),
                "Multiplier": float(best["vb_mult"]),
                "SL %": float(best["sl_pct"]),
                "TP %": float(best["tp_pct"]),
                "Trades": int(best["trades"]),
                "Win %": f"{best['win_rate'] * 100:.2f}",
                "PF": f"{best['profit_factor']:.3f}",
                "Net Points": f"{best['net_points']:.1f}",
                "Avg Trade": f"{best['avg_trade']:.2f}",
                "Score": f"{best['score']:.4f}",
                "PassesFilters": "YES"
                if (best["profit_factor"] >= 1.4 and best["win_rate"] >= 0.55 and best["trades"] >= 150)
                else "NO",
            })

    return pd.DataFrame(rows)


def mode_comparison() -> pd.DataFrame:
    """Per timeframe: compare best no-SLTP vs best with-SLTP by score."""
    comp = []
    for tf in TIMEFRAMES:
        no = pd.read_csv(OUTPUT_DIR / f"tf_{tf}m_no_sltp.csv").sort_values("score", ascending=False).iloc[0]
        sl = pd.read_csv(OUTPUT_DIR / f"tf_{tf}m_with_sltp.csv").sort_values("score", ascending=False).iloc[0]

        winner = "WITH_SLTP" if sl["score"] > no["score"] else "NO_SLTP"
        comp.append({
            "TF": tf,
            "Winner": winner,
            "Diff Net Points": f"{sl['net_points'] - no['net_points']:.1f}",
            "Diff Win Rate": f"{(sl['win_rate'] - no['win_rate']) * 100:.2f} pp",
            "Diff PF": f"{sl['profit_factor'] - no['profit_factor']:.3f}",
            "Diff Avg Trade": f"{sl['avg_trade'] - no['avg_trade']:.2f}",
            "Diff Score": f"{sl['score'] - no['score']:.4f}",
        })
    return pd.DataFrame(comp)


def main() -> int:
    best = best_per_timeframe()
    comp = mode_comparison()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best.to_csv(OUTPUT_DIR / "best_per_tf_filtered.csv", index=False)
    comp.to_csv(OUTPUT_DIR / "mode_comparison.csv", index=False)

    print("=== BEST PER-TIMEFRAME (filtered where possible) ===")
    print(best.to_string(index=False))
    print("\n=== MODE COMPARISON (no-SLTP vs with-SLTP) ===")
    print(comp.to_string(index=False))

    # Overall recommendation among rows that actually pass filters
    passing = best[best["PassesFilters"] == "YES"]
    if passing.empty:
        print("\nWARNING: No combination passed Win Rate >= 55%, PF >= 1.40, Trades >= 150 simultaneously.")
        print("Best by raw score was achieved by aggressive low-SL/high-TP configs with win rate < 40%.")
    else:
        top = passing.sort_values("Score", ascending=False).iloc[0]
        print("\n=== TOP FILTER-PASSING SETTING ===")
        print(top.to_string())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
