import pandas as pd
import numpy as np
from pathlib import Path

base = Path("E:/strategy testing/XAUUSD_Hawkes_Two_Phase_Optimization/ALL_TIMEFRAMES_FINAL")
timeframes = ["1m","2m","3m","4m","5m","6m","7m","8m","9m","10m","11m","12m","13m","14m","15m"]

trades_all = []
for tf in timeframes:
    f = base / tf / "FINAL_TRADES.csv"
    if f.exists():
        df = pd.read_csv(f)
        df["timeframe"] = tf
        trades_all.append(df)

trades = pd.concat(trades_all, ignore_index=True)
trades["is_win"] = trades["trade_result"] == "WIN"
trades["signal_datetime"] = pd.to_datetime(trades["signal_datetime"])
trades["hour"] = trades["signal_datetime"].dt.hour

rows = []
for tf in timeframes:
    dft = trades[trades["timeframe"] == tf]
    if len(dft) == 0:
        continue
    
    base_wr = dft["is_win"].mean()
    base_n = len(dft)
    
    # BUY only
    buy = dft[dft["direction"] == "BUY"]
    buy_wr = buy["is_win"].mean() if len(buy) else 0
    
    # SELL only
    sell = dft[dft["direction"] == "SELL"]
    sell_wr = sell["is_win"].mean() if len(sell) else 0
    
    # BUY + strength 3.0
    buy_s3 = buy[buy["signal_strength"] == 3.0]
    buy_s3_wr = buy_s3["is_win"].mean() if len(buy_s3) else 0
    
    # BUY + event score 2 (breakout only)
    buy_e2 = buy[buy["bullish_event_score"] == 2]
    buy_e2_wr = buy_e2["is_win"].mean() if len(buy_e2) else 0
    
    # BUY + event score 3 (breakout + momentum)
    buy_e3 = buy[buy["bullish_event_score"] == 3]
    buy_e3_wr = buy_e3["is_win"].mean() if len(buy_e3) else 0
    
    # Best hour
    hour_stats = []
    for h in sorted(dft["hour"].unique()):
        dh = dft[dft["hour"] == h]
        if len(dh) >= 50:
            hour_stats.append((h, len(dh), dh["is_win"].mean()))
    best_hour = max(hour_stats, key=lambda x: x[2]) if hour_stats else (None, 0, 0)
    
    rows.append({
        "timeframe": tf,
        "base_trades": base_n,
        "base_wr": base_wr,
        "buy_wr": buy_wr,
        "sell_wr": sell_wr,
        "buy_s3_wr": buy_s3_wr,
        "buy_s3_trades": len(buy_s3),
        "buy_e2_wr": buy_e2_wr,
        "buy_e2_trades": len(buy_e2),
        "buy_e3_wr": buy_e3_wr,
        "buy_e3_trades": len(buy_e3),
        "best_hour": best_hour[0],
        "best_hour_trades": best_hour[1],
        "best_hour_wr": best_hour[2],
        "buy_sell_wr_gap": buy_wr - sell_wr,
    })

per_tf = pd.DataFrame(rows)
per_tf = per_tf.sort_values("base_wr", ascending=False)
out_path = Path("E:/strategy testing/win_rate_per_timeframe.csv")
per_tf.to_csv(out_path, index=False)
print(f"Saved: {out_path}")
print(per_tf.to_string(index=False))
