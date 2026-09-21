import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("d:/Ta-lib universal backtest/v2_exhaustive_research")
sys.path.insert(0, str(ROOT))

from v2 import config, data

d1 = data.load_1m()
d1_dt = pd.read_parquet(config.DATA / "nifty_1m.parquet")["datetime"]
if getattr(config, "START_DATE", None):
    d1_dt = d1_dt[d1_dt >= pd.to_datetime(config.START_DATE)].reset_index(drop=True)

print("=" * 80)
print("TIMING & TIMESTAMP CAUSALITY VERIFICATION TEST (1m to 20m)")
print("=" * 80)

all_tf_passed = True
results = []

for tf in range(1, 21):
    tdf = data.load_tf(tf)
    emap = data.tf_entry_map(tf)

    n_check = min(50, len(tdf))
    tf_ok = True
    examples = []

    for i in range(n_check):
        c_dt = tdf["datetime"].iloc[i]
        bar_idx = emap[i]

        if bar_idx < 0:
            continue

        entry_dt = d1_dt.iloc[bar_idx]

        c_start_min = c_dt.hour * 60 + c_dt.minute
        c_close_min = c_start_min + tf
        entry_min = entry_dt.hour * 60 + entry_dt.minute

        if entry_dt.date() == c_dt.date():
            is_causal = (entry_min >= c_close_min) and (entry_min - c_close_min <= 1)
            is_not_inside = entry_min >= c_close_min
            if not (is_causal and is_not_inside):
                tf_ok = False
                all_tf_passed = False
        else:
            is_causal = entry_min >= 9 * 60 + 15
            if not is_causal:
                tf_ok = False
                all_tf_passed = False

        if i < 2:
            c_close_dt = c_dt + pd.Timedelta(minutes=tf)
            c_start_s = c_dt.strftime("%H:%M")
            c_close_s = c_close_dt.strftime("%H:%M")
            entry_s = entry_dt.strftime("%H:%M")
            examples.append(f"Candle[{c_start_s}-{c_close_s}] -> Entry 1m Bar [{entry_s}]")

    results.append(
        {
            "timeframe": f"{tf:2d}m",
            "status": "PASS" if tf_ok else "FAIL",
            "example_1": examples[0] if len(examples) > 0 else "",
            "example_2": examples[1] if len(examples) > 1 else "",
        }
    )

df_res = pd.DataFrame(results)
print(df_res[["timeframe", "status", "example_1", "example_2"]].to_string(index=False))

# Concrete 20m 10:15 test case
tdf_20 = data.load_tf(20)
emap_20 = data.tf_entry_map(20)

match_1015 = tdf_20[tdf_20["datetime"].dt.strftime("%H:%M") == "10:15"]
if not match_1015.empty:
    idx_1015 = match_1015.index[0]
    c_1015_dt = tdf_20["datetime"].iloc[idx_1015]
    entry_bar_1015 = emap_20[idx_1015]
    entry_1015_dt = d1_dt.iloc[entry_bar_1015]
    print("\n" + "=" * 80)
    print("CONCRETE 20-MINUTE TEST CASE (10:15):")
    print(f"  Signal Candle Start : {c_1015_dt} (10:15:00)")
    print(f"  Signal Candle Closes: {c_1015_dt + pd.Timedelta(minutes=20)} (10:35:00)")
    print(f"  Executable Entry Bar: {entry_1015_dt} (10:35:00 1m Bar OPEN)")
    is_match = entry_1015_dt.strftime("%H:%M") == "10:35"
    print(f"  Exact Match Check   : {'PASS' if is_match else 'FAIL'}")
    print("=" * 80)

print(f"\nOVERALL TIMING TEST STATUS: {'PASS' if all_tf_passed else 'FAIL'}")
