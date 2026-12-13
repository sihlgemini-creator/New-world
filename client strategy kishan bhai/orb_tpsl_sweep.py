"""
TP/SL combination sweep for the 3-minute ORB (percent-based, on NIFTY spot).

TP grid: 0.2% - 2.0% of spot. SL grid: 0.15% - 1.0%.
All other rules from orb_signals.py unchanged.
"""

import pandas as pd
import orb_signals as m

TP_PCTS = [0.002, 0.0035, 0.005, 0.0075, 0.01, 0.015, 0.02]
SL_PCTS = [0.0015, 0.0025, 0.004, 0.006, 0.01]

YEARS = (pd.Timestamp("2026-10-31") - pd.Timestamp("2024-01-01")).days / 365.25


def metrics(trades_df, daily_df):
    total = len(trades_df)
    wins = (trades_df["pnl"] > 0).sum()
    gross_w = trades_df.loc[trades_df["pnl"] > 0, "pnl"].sum()
    gross_l = -trades_df.loc[trades_df["pnl"] < 0, "pnl"].sum()
    equity = trades_df["pnl"].cumsum()
    max_dd = (equity.cummax() - equity).max()
    net = trades_df["pnl"].sum()
    avg_spot = 23500.0  # rough NIFTY average over 2024-26, for % conversion
    return {
        "trades": total,
        "win_rate_%": round(wins / total * 100, 1),
        "net_pnl_pts": round(net, 0),
        "ret_%_per_yr": round(net / YEARS / avg_spot * 100, 1),
        "profit_factor": round(gross_w / gross_l, 2) if gross_l > 0 else float("inf"),
        "max_dd_pts": round(max_dd, 0),
        "avg_pnl": round(trades_df["pnl"].mean(), 1),
    }


def main():
    df = m.load_spot(m.DATA_1M)
    m.ORB_END = "09:18"  # 3-min ORB (winner of the timeframe sweep)
    rows = []
    for tp in TP_PCTS:
        for sl in SL_PCTS:
            m.TP_PCT, m.SL_PCT = tp, sl
            trades_df, daily_df, _ = m.run_backtest(df)
            if trades_df.empty:
                continue
            met = metrics(trades_df, daily_df)
            met["tp_%"] = tp * 100
            met["sl_%"] = sl * 100
            rows.append(met)
            print(f"TP {tp*100:4.2f}%  SL {sl*100:4.2f}%  -> "
                  f"{met['trades']} tr, WR {met['win_rate_%']}%, "
                  f"net {met['net_pnl_pts']} pts, PF {met['profit_factor']}", flush=True)

    res = pd.DataFrame(rows).set_index(["tp_%", "sl_%"])
    res = res[["trades", "win_rate_%", "net_pnl_pts", "ret_%_per_yr",
               "profit_factor", "max_dd_pts", "avg_pnl"]]
    res.to_csv("orb_tpsl_sweep_3min.csv")
    print("\n=== Full grid (3-min ORB, 2024-01 to 2026-10) ===")
    print(res.to_string())
    print("\nBest by net P&L:\n", res.sort_values("net_pnl_pts", ascending=False).head(5).to_string())
    print("\nBest by profit factor (min 800 trades):\n",
          res[res["trades"] >= 800].sort_values("profit_factor", ascending=False).head(5).to_string())
    print("\nWrote orb_tpsl_sweep_3min.csv")


if __name__ == "__main__":
    main()
