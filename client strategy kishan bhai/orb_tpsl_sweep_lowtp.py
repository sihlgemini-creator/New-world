"""
TP/SL sweep #2 for the 3-minute ORB: LOW TP / HIGH SL combos (SL > TP).

TP grid: 0.10% - 0.40% of spot. SL grid: 0.50% - 2.00%.
High win-rate style: small targets, wide stops.
All other rules from orb_signals.py unchanged.
"""

import pandas as pd
import orb_signals as m

TP_PCTS = [0.001, 0.0015, 0.002, 0.003, 0.004]
SL_PCTS = [0.005, 0.0075, 0.01, 0.015, 0.02]

YEARS = (pd.Timestamp("2026-10-31") - pd.Timestamp("2024-01-01")).days / 365.25


def metrics(trades_df, daily_df):
    total = len(trades_df)
    wins = (trades_df["pnl"] > 0).sum()
    gross_w = trades_df.loc[trades_df["pnl"] > 0, "pnl"].sum()
    gross_l = -trades_df.loc[trades_df["pnl"] < 0, "pnl"].sum()
    equity = trades_df["pnl"].cumsum()
    max_dd = (equity.cummax() - equity).max()
    net = trades_df["pnl"].sum()
    avg_spot = 23500.0
    return {
        "trades": total,
        "win_rate_%": round(wins / total * 100, 1),
        "net_pnl_pts": round(net, 0),
        "ret_%_per_yr": round(net / YEARS / avg_spot * 100, 1),
        "profit_factor": round(gross_w / gross_l, 2) if gross_l > 0 else float("inf"),
        "max_dd_pts": round(max_dd, 0),
        "avg_pnl": round(trades_df["pnl"].mean(), 2),
    }


def main():
    df = m.load_spot(m.DATA_1M)
    m.ORB_END = "09:18"  # 3-min ORB
    rows = []
    for tp in TP_PCTS:
        for sl in SL_PCTS:
            if sl <= tp:
                continue  # this sweep is strictly low-TP / high-SL
            m.TP_PCT, m.SL_PCT = tp, sl
            trades_df, daily_df, _ = m.run_backtest(df)
            if trades_df.empty:
                continue
            met = metrics(trades_df, daily_df)
            met["tp_%"] = round(tp * 100, 2)
            met["sl_%"] = round(sl * 100, 2)
            rows.append(met)
            print(f"TP {tp*100:4.2f}%  SL {sl*100:4.2f}%  -> "
                  f"{met['trades']} tr, WR {met['win_rate_%']}%, "
                  f"net {met['net_pnl_pts']} pts, PF {met['profit_factor']}", flush=True)

    res = pd.DataFrame(rows)
    res = res[["tp_%", "sl_%", "trades", "win_rate_%", "net_pnl_pts",
               "ret_%_per_yr", "profit_factor", "max_dd_pts", "avg_pnl"]]
    res = res.sort_values("net_pnl_pts", ascending=False)
    res.to_csv("orb_tpsl_sweep_lowtp_highsl.csv", index=False)
    print("\n=== LOW TP / HIGH SL grid (3-min ORB), sorted by net P&L ===")
    print(res.to_string(index=False))
    print("\nWrote orb_tpsl_sweep_lowtp_highsl.csv")


if __name__ == "__main__":
    main()
