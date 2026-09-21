"""Standalone Hawkes intensity backtest over completed 15m candles.

Runs the exact batch math of HawkesIntensityModel._batch_compute
(hawkes_intensity_model.py — source of truth for the Hawkes layer) on a
15m OHLC Excel database, and writes the same Backtest_Signals sheet format
as backtest_hawkes_NIFTY_2021_2026_Dashboard_LATEST.xlsx so the existing
merge_*.py scripts can consume it directly.

Parameters (unchanged from the provided implementation):
    k=1.5, vol_multiplier=1.5, rolling_window=20, decay=0.8,
    norm_window=200, vol_mean_window=300
"""
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Provided parameters / weights / thresholds (identical to hawkes_intensity_model.py)
# ---------------------------------------------------------------------------
EVENT_WEIGHTS = {
    "large_return": 1.0,
    "volatility_spike": 1.0,
    "breakout": 2.0,
    "breakdown": 2.0,
    "momentum_burst": 1.0,
}

K = 1.5
VOL_MULTIPLIER = 1.5
ROLLING_WINDOW = 20
DECAY = 0.8
NORM_WINDOW = 200
VOL_MEAN_WINDOW = 300

STANDARD_MAX_INTENSITY_SCORE = 5
STANDARD_MIN_HAWKES = 3.9
STANDARD_MIN_NORMALIZED = 0.28
BULLBEAR_MIN_HAWKES = 8.0
BULLBEAR_MAX_HAWKES = 10.0


def run_backtest(df: pd.DataFrame) -> pd.DataFrame:
    """Exact replica of HawkesIntensityModel._batch_compute."""
    out = df.copy()
    out["log_return"] = np.log(out["close"] / out["close"].shift(1))
    out["rolling_vol"] = out["log_return"].rolling(window=ROLLING_WINDOW).std()
    rolling_max = out["close"].rolling(window=ROLLING_WINDOW).max()
    rolling_min = out["close"].rolling(window=ROLLING_WINDOW).min()
    out["vol_mean"] = out["rolling_vol"].rolling(window=VOL_MEAN_WINDOW).mean().bfill()

    out["large_return"] = (out["log_return"].abs() > K * out["rolling_vol"]).astype(int)
    out["volatility_spike"] = (out["rolling_vol"] > out["vol_mean"] * VOL_MULTIPLIER).astype(int)
    out["breakout"] = (out["close"] > rolling_max.shift(1)).astype(int)
    out["breakdown"] = (out["close"] < rolling_min.shift(1)).astype(int)
    pos_burst = (out["log_return"] > 0) & (out["log_return"].shift(1) > 0) & (out["log_return"].shift(2) > 0)
    neg_burst = (out["log_return"] < 0) & (out["log_return"].shift(1) < 0) & (out["log_return"].shift(2) < 0)
    out["momentum_burst"] = (pos_burst | neg_burst).astype(int)
    for col in EVENT_WEIGHTS:
        out[col] = out[col].fillna(0).astype(int)
    out["intensity_score"] = sum(w * out[name] for name, w in EVENT_WEIGHTS.items())

    hawkes = np.zeros(len(out))
    scores = out["intensity_score"].values
    for t in range(1, len(out)):
        hawkes[t] = DECAY * hawkes[t - 1] + scores[t]
    out["hawkes_intensity"] = hawkes

    roll_min = out["hawkes_intensity"].rolling(window=NORM_WINDOW).min()
    roll_max = out["hawkes_intensity"].rolling(window=NORM_WINDOW).max()
    out["normalized_intensity"] = ((out["hawkes_intensity"] - roll_min) / (roll_max - roll_min)).fillna(0)

    # Strategy flags (identical thresholds to the model)
    out["standard_filter_pass"] = (
        (out["intensity_score"] <= STANDARD_MAX_INTENSITY_SCORE)
        & (out["hawkes_intensity"] > STANDARD_MIN_HAWKES)
        & (out["normalized_intensity"] > STANDARD_MIN_NORMALIZED)
    ).astype(int)
    out["bullbear_filter_pass"] = (
        (out["hawkes_intensity"] >= BULLBEAR_MIN_HAWKES)
        & (out["hawkes_intensity"] <= BULLBEAR_MAX_HAWKES)
    ).astype(int)
    return out


def main():
    input_path = r"e:\imp files\15m_database.xlsx"
    output_path = r"e:\imp files\15m_database_HAWKES_BACKTEST.xlsx"

    print(f"Loading 15m candles from: {input_path}...")
    df = pd.read_excel(input_path, sheet_name="Sheet1")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = (df.sort_values("datetime")
            .drop_duplicates("datetime", keep="last")
            .reset_index(drop=True))
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"])
    print(f"Loaded {len(df):,} candles ({df['datetime'].iloc[0]} -> {df['datetime'].iloc[-1]})")

    print("Running Hawkes batch backtest (k=1.5, vol_mult=1.5, window=20, decay=0.8, norm=200, vol_mean=300)...")
    out = run_backtest(df)

    # Match the dashboard column layout: Datetime, date, time, OHLCV, then features
    out = out.rename(columns={"datetime": "Datetime"})
    out["date"] = out["Datetime"].dt.date
    out["time"] = out["Datetime"].dt.strftime("%H:%M")
    cols = ["Datetime", "date", "time", "open", "high", "low", "close", "volume",
            "log_return", "rolling_vol", "vol_mean",
            "large_return", "volatility_spike", "breakout", "breakdown", "momentum_burst",
            "intensity_score", "hawkes_intensity", "normalized_intensity",
            "standard_filter_pass", "bullbear_filter_pass"]
    out = out[cols]

    n = len(out)
    print("\n--- Backtest summary ---")
    print(f"Candles processed          : {n:,}")
    for col in EVENT_WEIGHTS:
        print(f"  {col:<20}: {int(out[col].sum()):>6,} candles ({out[col].mean()*100:5.2f}%)")
    print(f"intensity_score mean/max   : {out['intensity_score'].mean():.2f} / {out['intensity_score'].max():.0f}")
    print(f"hawkes_intensity min/max   : {out['hawkes_intensity'].min():.3f} / {out['hawkes_intensity'].max():.3f}")
    print(f"standard_filter_pass       : {int(out['standard_filter_pass'].sum()):,} candles ({out['standard_filter_pass'].mean()*100:.2f}%)")
    print(f"bullbear_filter_pass       : {int(out['bullbear_filter_pass'].sum()):,} candles ({out['bullbear_filter_pass'].mean()*100:.2f}%)")

    print(f"\nSaving output to: {output_path}...")
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        out.to_excel(writer, sheet_name="Backtest_Signals", index=False)
    print("Done! Hawkes backtest completed successfully.")


if __name__ == "__main__":
    main()
