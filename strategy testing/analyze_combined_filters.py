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

def summarize(df, name):
    n = len(df)
    if n < 100:
        return None
    wins = df["is_win"].sum()
    return {
        "filter": name,
        "trades": n,
        "win_rate": wins / n,
        "avg_return": df["return_percent"].mean(),
        "profit_factor": df[df["return_percent"] > 0]["return_percent"].sum() / abs(df[df["return_percent"] < 0]["return_percent"].sum()) if abs(df[df["return_percent"] < 0]["return_percent"].sum()) > 0 else np.inf,
        "total_return": df["return_percent"].sum(),
    }

results = []

# 2m specific filters
df2 = trades[trades["timeframe"] == "2m"]
results.append(summarize(df2, "2m_BASE"))
results.append(summarize(df2[df2["direction"] == "BUY"], "2m_BUY_ONLY"))
results.append(summarize(df2[(df2["direction"] == "BUY") & (df2["signal_strength"] == 3.0)], "2m_BUY_STRENGTH3"))
results.append(summarize(df2[(df2["direction"] == "BUY") & (df2["bullish_event_score"] == 3)], "2m_BUY_BREAKOUT+MOMENTUM"))
results.append(summarize(df2[(df2["direction"] == "BUY") & (df2["bullish_event_score"] == 2)], "2m_BUY_BREAKOUT_ONLY"))
results.append(summarize(df2[(df2["direction"] == "BUY") & (df2["hour"] == 21)], "2m_BUY_HOUR21"))
results.append(summarize(df2[(df2["direction"] == "BUY") & (df2["hour"].isin([7,8,9,10,14,20,21]))], "2m_BUY_GOOD_HOURS"))
results.append(summarize(df2[(df2["direction"] == "BUY") & (df2["bullish_event_score"] == 3) & (df2["signal_strength"] == 3.0)], "2m_BUY_E3_S3"))
results.append(summarize(df2[(df2["direction"] == "BUY") & (df2["bullish_event_score"] == 3) & (df2["hour"].isin([7,8,9,10,14,20,21]))], "2m_BUY_E3_GOODHOURS"))

# All timeframes combined filters
results.append(summarize(trades[trades["direction"] == "BUY"], "ALL_BUY_ONLY"))
results.append(summarize(trades[(trades["direction"] == "BUY") & (trades["signal_strength"] == 3.0)], "ALL_BUY_STRENGTH3"))
results.append(summarize(trades[(trades["direction"] == "BUY") & (trades["signal_strength"] >= 2.75)], "ALL_BUY_STRENGTH_GE2.75"))
results.append(summarize(trades[(trades["direction"] == "BUY") & (trades["hour"].isin([7,8,9,10,14,20]))], "ALL_BUY_GOOD_HOURS"))
results.append(summarize(trades[(trades["direction"] == "BUY") & (trades["bullish_event_score"] == 3)], "ALL_BUY_E3_BREAKOUT+MOMENTUM"))

# Per-timeframe best simple filter (BUY only)
for tf in timeframes:
    dft = trades[trades["timeframe"] == tf]
    results.append(summarize(dft[dft["direction"] == "BUY"], f"{tf}_BUY_ONLY"))

results_df = pd.DataFrame([r for r in results if r is not None])
results_df = results_df.sort_values("win_rate", ascending=False)
out_path = Path("E:/strategy testing/win_rate_combined_filters.csv")
results_df.to_csv(out_path, index=False)
print(f"Saved: {out_path}")
print(results_df.head(30).to_string(index=False))
