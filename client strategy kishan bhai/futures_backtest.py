"""Backtest: trade NIFTY futures on signals (buy on BUY, reverse on opposite signal).

For each config signal file, enter at the future's open at Trade_Entry_Time,
exit at the next opposite signal's entry-time future open. Records per-trade
futures OHLC at entry/exit, MFE/MAE during holding, PnL, win rate and RR.
"""
import pandas as pd

FUT_FILE = "NSE_NIFTY1!, 30 (1).csv"
CONFIGS = {
    "config1_240M_30M": "signals_config1_240M_30M.csv",
    "config2_30M_30M": "signals_config2_30M_30M.csv",
}

fut = pd.read_csv(FUT_FILE)
fut["time"] = pd.to_datetime(fut["time"]).dt.tz_localize(None)
fut = fut.set_index("time").sort_index()


def run(sig_file, name):
    sig = pd.read_csv(sig_file)
    sig["entry_time"] = pd.to_datetime(sig["Trade_Entry_Time_Next_Candle_Open"])

    trades = []
    pos = None  # dict with side, entry info
    for _, s in sig.iterrows():
        t = s["entry_time"]
        if t not in fut.index:
            continue
        bar = fut.loc[t]
        side = s["Signal_Type"]
        if pos is None:
            pos = {"side": side, "entry_time": t, "entry_open": bar["open"],
                   "entry_high": bar["high"], "entry_low": bar["low"],
                   "sig_id": s["Signal_ID"]}
        elif side != pos["side"]:
            # exit current at this bar open, then reverse
            exit_open = bar["open"]
            hold = fut.loc[pos["entry_time"]:t]
            if pos["side"] == "BUY":
                pnl = exit_open - pos["entry_open"]
                mfe = hold["high"].max() - pos["entry_open"]
                mae = hold["low"].min() - pos["entry_open"]
            else:
                pnl = pos["entry_open"] - exit_open
                mfe = pos["entry_open"] - hold["low"].min()
                mae = pos["entry_open"] - hold["high"].max()
            trades.append({
                "Side": pos["side"], "Entry_Time": pos["entry_time"],
                "Fut_Entry_Open": pos["entry_open"], "Fut_Entry_High": pos["entry_high"],
                "Fut_Entry_Low": pos["entry_low"],
                "Exit_Time": t, "Fut_Exit_Open": exit_open,
                "Fut_Exit_High": bar["high"], "Fut_Exit_Low": bar["low"],
                "PnL_Points": round(pnl, 2), "MFE_Points": round(mfe, 2),
                "MAE_Points": round(mae, 2),
                "Holding_Candles": len(hold),
                "Win": pnl > 0,
            })
            pos = {"side": side, "entry_time": t, "entry_open": bar["open"],
                   "entry_high": bar["high"], "entry_low": bar["low"],
                   "sig_id": s["Signal_ID"]}

    df = pd.DataFrame(trades)
    out = f"futures_trades_{name}.csv"
    df.to_csv(out, index=False)

    wins = df[df["Win"]]["PnL_Points"]
    losses = df[~df["Win"]]["PnL_Points"]
    summary = {
        "config": name,
        "total_trades": len(df),
        "wins": len(wins), "losses": len(losses),
        "accuracy_%": round(100 * len(wins) / len(df), 2) if len(df) else 0,
        "total_pnl_points": round(df["PnL_Points"].sum(), 2),
        "avg_win": round(wins.mean(), 2) if len(wins) else 0,
        "avg_loss": round(losses.mean(), 2) if len(losses) else 0,
        "RR_ratio": round(abs(wins.mean() / losses.mean()), 2) if len(wins) and len(losses) else None,
        "profit_factor": round(wins.sum() / abs(losses.sum()), 2) if len(losses) and losses.sum() != 0 else None,
        "max_win": round(df["PnL_Points"].max(), 2) if len(df) else 0,
        "max_loss": round(df["PnL_Points"].min(), 2) if len(df) else 0,
    }
    return summary


summaries = [run(f, n) for n, f in CONFIGS.items()]
sdf = pd.DataFrame(summaries)
sdf.to_csv("futures_backtest_summary.csv", index=False)
print(sdf.to_string(index=False))
