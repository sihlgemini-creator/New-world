import pandas as pd
import numpy as np
from pathlib import Path
import json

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
trades["is_buy"] = trades["direction"] == "BUY"
trades["is_sell"] = trades["direction"] == "SELL"

def summarize(df, name):
    n = len(df)
    if n == 0:
        return None
    wins = df["is_win"].sum()
    return {
        "filter": name,
        "trades": n,
        "win_rate": wins / n,
        "avg_return": df["return_percent"].mean(),
        "median_return": df["return_percent"].median(),
        "profit_factor": df[df["return_percent"] > 0]["return_percent"].sum() / abs(df[df["return_percent"] < 0]["return_percent"].sum()) if abs(df[df["return_percent"] < 0]["return_percent"].sum()) > 0 else np.inf,
        "total_return": df["return_percent"].sum(),
        "max_drawdown": df["return_percent"].min(),
        "buy_pct": df["is_buy"].mean(),
    }

results = []
results.append(summarize(trades, "ALL"))
results.append(summarize(trades[trades["is_buy"]], "BUY_ONLY"))
results.append(summarize(trades[trades["is_sell"]], "SELL_ONLY"))

# Signal strength buckets
bins = [1.5, 2.0, 2.25, 2.50, 2.75, 3.0]
labels = ["1.50-2.00", "2.00-2.25", "2.25-2.50", "2.50-2.75", "2.75-3.00"]
trades["strength_bucket"] = pd.cut(trades["signal_strength"], bins=bins, labels=labels, include_lowest=True, right=False)
for bucket in labels:
    results.append(summarize(trades[trades["strength_bucket"] == bucket], f"STRENGTH_{bucket}"))

# Directional score buckets
trades["abs_directional_score"] = trades["directional_score"].abs()
for min_diff in [1, 2, 3, 4]:
    results.append(summarize(trades[trades["abs_directional_score"] >= min_diff], f"DIRDIFF_GE{min_diff}"))

# Combined: BUY only + high signal strength
results.append(summarize(trades[(trades["is_buy"]) & (trades["signal_strength"] >= 2.75)], "BUY_STRENGTH_GE2.75"))
results.append(summarize(trades[(trades["is_buy"]) & (trades["signal_strength"] == 3.0)], "BUY_STRENGTH_3.0"))
results.append(summarize(trades[(trades["is_sell"]) & (trades["signal_strength"] == 3.0)], "SELL_STRENGTH_3.0"))

# Event score combinations for BUY and SELL separately
for direction, dname in [("BUY", "BUY"), ("SELL", "SELL")]:
    dft = trades[trades["direction"] == direction]
    # Only one event type dominates
    if direction == "BUY":
        mask_breakout_only = (dft["bullish_event_score"] == 2) & (dft["bearish_event_score"] == 0)
        mask_momentum_only = (dft["bullish_event_score"] == 1) & (dft["directional_score"] == 1)
        mask_large_only = (dft["bullish_event_score"] == 1) & (dft["directional_score"] == 1)  # same as momentum? no, large_return = 1, momentum = 1
        # Better: specific combinations
        mask_breakout = dft["bullish_event_score"] >= 2
        mask_breakout_momentum = (dft["bullish_event_score"] >= 2) & (dft["bullish_event_score"] % 2 == 1)  # breakout + momentum
    else:
        mask_breakout = dft["bearish_event_score"] >= 2
        mask_breakout_momentum = (dft["bearish_event_score"] >= 2) & (dft["bearish_event_score"] % 2 == 1)

# Let's do simpler event combination analysis using bullish/bearish event scores
for direction in ["BUY", "SELL"]:
    dft = trades[trades["direction"] == direction]
    if direction == "BUY":
        score_col = "bullish_event_score"
    else:
        score_col = "bearish_event_score"
    for score in sorted(dft[score_col].unique()):
        results.append(summarize(dft[dft[score_col] == score], f"{direction}_EVENTSCORE_{int(score)}"))

# Time of day analysis
trades["signal_datetime"] = pd.to_datetime(trades["signal_datetime"])
trades["hour"] = trades["signal_datetime"].dt.hour
for hour in sorted(trades["hour"].unique()):
    results.append(summarize(trades[trades["hour"] == hour], f"HOUR_{hour}"))

# Day of week
trades["dow"] = trades["signal_datetime"].dt.day_name()
for dow in ["Monday","Tuesday","Wednesday","Thursday","Friday"]:
    results.append(summarize(trades[trades["dow"] == dow], f"DOW_{dow}"))

# Save results
results_df = pd.DataFrame([r for r in results if r is not None])
results_df = results_df.sort_values("win_rate", ascending=False)
out_path = Path("E:/strategy testing/win_rate_analysis.csv")
results_df.to_csv(out_path, index=False)
print(f"Saved: {out_path}")
print("\n=== TOP 20 FILTERS BY WIN RATE ===")
print(results_df.head(20).to_string(index=False))
print("\n=== SIGNAL STRENGTH BUCKETS ===")
print(results_df[results_df["filter"].str.startswith("STRENGTH_")].to_string(index=False))
print("\n=== EVENT SCORE ANALYSIS ===")
print(results_df[results_df["filter"].str.contains("EVENTSCORE")].to_string(index=False))
print("\n=== BEST HOURS (top 10) ===")
print(results_df[results_df["filter"].str.startswith("HOUR_")].head(10).to_string(index=False))
