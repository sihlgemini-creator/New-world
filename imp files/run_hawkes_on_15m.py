"""Run HawkesIntensityModel on 15m_database.xlsx and dump the full candle state."""
from pathlib import Path

import pandas as pd

from hawkes_intensity_model import HawkesIntensityModel

XLSX = Path("15m_database.xlsx")
OUT_XLSX = Path("15m_database_HAWKES_MODEL_OUTPUT.xlsx")
DB = Path("hawkes_run_15m_database.db")

if DB.exists():
    DB.unlink()

df = pd.read_excel(XLSX)
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").drop_duplicates("datetime", keep="last")
df = df[df["symbol"] == "NIFTY"].reset_index(drop=True)

model = HawkesIntensityModel(DB)
last_ts = df["datetime"].iloc[-1]
state = model.update(df[["datetime", "close"]], last_ts)
print("Final candle state:", state)

with __import__("sqlite3").connect(str(DB)) as conn:
    out = pd.read_sql("SELECT * FROM hawkes_candle_state ORDER BY timestamp", conn)

print(f"\nRows: {len(out)} | {out['timestamp'].iloc[0]} -> {out['timestamp'].iloc[-1]}")
print("\nEvent counts:")
for c in ["large_return", "volatility_spike", "breakout", "breakdown", "momentum_burst"]:
    print(f"  {c:18s}: {int(out[c].sum())}")
print("\nFilter pass counts:")
print(f"  standard_filter_pass: {int(out['standard_filter_pass'].sum())} ({out['standard_filter_pass'].mean()*100:.1f}%)")
print(f"  bullbear_filter_pass: {int(out['bullbear_filter_pass'].sum())} ({out['bullbear_filter_pass'].mean()*100:.1f}%)")
print("\nintensity_score distribution:")
print(out["intensity_score"].value_counts().sort_index().to_string())
print("\nhawkes_intensity stats:")
print(out["hawkes_intensity"].describe().to_string())
print("\nnormalized_intensity stats:")
print(out["normalized_intensity"].describe().to_string())

out.to_excel(OUT_XLSX, index=False)
print(f"\nSaved -> {OUT_XLSX}")
