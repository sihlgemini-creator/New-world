"""
ORB window-length optimization: which opening-range timeframe works best?

Keeps all strategy rules from orb_signals.py (1-min close entries, TP/SL,
daily trade limits) and sweeps only the ORB window length.
"""

import pandas as pd
import orb_signals as m

ORB_MINUTES_LIST = [3, 5, 10, 15, 20, 30, 45, 60]


def metrics(trades_df, daily_df):
    total = len(trades_df)
    wins = (trades_df["pnl"] > 0).sum()
    gross_w = trades_df.loc[trades_df["pnl"] > 0, "pnl"].sum()
    gross_l = -trades_df.loc[trades_df["pnl"] < 0, "pnl"].sum()
    equity = trades_df["pnl"].cumsum()
    max_dd = (equity.cummax() - equity).max()
    return {
        "trades": total,
        "win_rate_%": round(wins / total * 100, 1) if total else 0,
        "net_pnl_pts": round(trades_df["pnl"].sum(), 1),
        "avg_pnl": round(trades_df["pnl"].mean(), 2) if total else 0,
        "profit_factor": round(gross_w / gross_l, 2) if gross_l > 0 else float("inf"),
        "max_dd_pts": round(max_dd, 1),
        "pnl_per_day": round(trades_df["pnl"].sum() / len(daily_df), 2) if len(daily_df) else 0,
        "trades_per_day": round(total / len(daily_df), 2) if len(daily_df) else 0,
    }


def main():
    df = m.load_spot(m.DATA_1M)
    rows = []
    for n in ORB_MINUTES_LIST:
        end_h, end_m = divmod(9 * 60 + 15 + n, 60)
        m.ORB_END = f"{end_h:02d}:{end_m:02d}"
        trades_df, daily_df, skipped = m.run_backtest(df)
        if trades_df.empty:
            print(f"ORB {n} min: no trades")
            continue
        met = metrics(trades_df, daily_df)
        met["orb_minutes"] = n
        met["days_skipped"] = len(skipped)
        rows.append(met)
        print(f"ORB {n:>2} min done: {met['trades']} trades, "
              f"net {met['net_pnl_pts']} pts, PF {met['profit_factor']}")

    res = pd.DataFrame(rows).set_index("orb_minutes")[
        ["trades", "trades_per_day", "win_rate_%", "net_pnl_pts", "pnl_per_day",
         "avg_pnl", "profit_factor", "max_dd_pts", "days_skipped"]]
    res.to_csv("orb_timeframe_optimization.csv")
    print("\n=== ORB timeframe optimization (2024-01 to 2026-10, TP40/SL20, pts) ===")
    print(res.to_string())
    best = res["net_pnl_pts"].idxmax()
    best_pf = res[res["trades"] >= 300]["profit_factor"].idxmax()
    print(f"\nBest by net P&L:       {best} min ORB")
    print(f"Best by profit factor: {best_pf} min ORB (min 300 trades)")
    print("Wrote orb_timeframe_optimization.csv")


if __name__ == "__main__":
    main()
