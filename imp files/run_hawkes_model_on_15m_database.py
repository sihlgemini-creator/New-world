"""Run the real HawkesIntensityModel (hawkes_intensity_model.py) over the
15m_database.xlsx candle history, persisting every completed candle's state
through the model's own update() path (batch warmup -> hawkes_candle_state
SQLite table), then export the stored states to Excel and cross-check them
against the standalone batch backtest output.
"""
import sqlite3
from pathlib import Path

import pandas as pd

from hawkes_intensity_model import HawkesIntensityModel

INPUT_PATH = Path(r"e:\imp files\15m_database.xlsx")
DB_PATH = Path(r"e:\imp files\hawkes_state_15m_database.db")
OUTPUT_PATH = Path(r"e:\imp files\15m_database_HAWKES_BACKTEST_FROM_MODEL.xlsx")
REFERENCE_PATH = Path(r"e:\imp files\15m_database_HAWKES_BACKTEST.xlsx")


def main():
    print(f"Loading 15m candles from: {INPUT_PATH}...")
    df = pd.read_excel(INPUT_PATH, sheet_name="Sheet1")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").drop_duplicates("datetime", keep="last").reset_index(drop=True)
    latest = df["datetime"].iloc[-1]
    print(f"Loaded {len(df):,} candles ({df['datetime'].iloc[0]} -> {latest})")

    if DB_PATH.exists():
        DB_PATH.unlink()  # force a clean full-history batch run

    model = HawkesIntensityModel(DB_PATH)
    print("Running HawkesIntensityModel.update() over the full history...")
    row = model.update(df, latest)
    print(f"update() returned state for {row['timestamp']}: "
          f"score={row['intensity_score']:.0f} hawkes={row['hawkes_intensity']:.4f} "
          f"norm={row['normalized_intensity']:.4f} "
          f"standard_pass={row['standard_filter_pass']} bullbear_pass={row['bullbear_filter_pass']}")

    with sqlite3.connect(str(DB_PATH)) as conn:
        state = pd.read_sql("SELECT * FROM hawkes_candle_state ORDER BY timestamp", conn)
    print(f"\nPersisted {len(state):,} candle states in {DB_PATH.name}")

    state["Datetime"] = pd.to_datetime(state["timestamp"])
    out = state.drop(columns=["timestamp"]).merge(
        df[["datetime", "open", "high", "low", "volume"]],
        left_on="Datetime", right_on="datetime", how="left",
    ).drop(columns=["datetime"])
    out["date"] = out["Datetime"].dt.date
    out["time"] = out["Datetime"].dt.strftime("%H:%M")
    cols = ["Datetime", "date", "time", "open", "high", "low", "close", "volume",
            "rolling_vol", "large_return", "volatility_spike", "breakout", "breakdown",
            "momentum_burst", "intensity_score", "hawkes_intensity", "normalized_intensity",
            "standard_filter_pass", "bullbear_filter_pass"]
    out = out[cols]
    print(f"standard_filter_pass : {int(out['standard_filter_pass'].sum()):,} candles "
          f"({out['standard_filter_pass'].mean() * 100:.2f}%)")
    print(f"bullbear_filter_pass : {int(out['bullbear_filter_pass'].sum()):,} candles "
          f"({out['bullbear_filter_pass'].mean() * 100:.2f}%)")

    print(f"\nSaving Excel export to: {OUTPUT_PATH}...")
    with pd.ExcelWriter(OUTPUT_PATH, engine="openpyxl") as writer:
        out.to_excel(writer, sheet_name="Backtest_Signals", index=False)

    if REFERENCE_PATH.exists():
        print("\nCross-checking model output vs standalone batch backtest...")
        ref = pd.read_excel(REFERENCE_PATH, sheet_name="Backtest_Signals")
        ref["Datetime"] = pd.to_datetime(ref["Datetime"])
        chk = out.merge(ref, on="Datetime", suffixes=("_model", "_batch"))
        ok = True
        for col in ["intensity_score", "hawkes_intensity", "normalized_intensity",
                    "standard_filter_pass", "bullbear_filter_pass",
                    "large_return", "volatility_spike", "breakout", "breakdown", "momentum_burst"]:
            a, b = chk[f"{col}_model"], chk[f"{col}_batch"]
            match = (a - b).abs().max() < 1e-9
            ok &= match
            print(f"  {col:<22}: {'IDENTICAL' if match else 'MISMATCH'}")
        print("RESULT:", "ALL COLUMNS IDENTICAL" if ok else "DIFFERENCES FOUND")

    print("\nDone!")


if __name__ == "__main__":
    main()
