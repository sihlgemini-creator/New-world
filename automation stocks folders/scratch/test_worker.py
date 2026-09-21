import sys
from pathlib import Path
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hmm_cache_builder import load_stock_data, train_hmm_and_predict, build_cache_for_stock

symbol = "AARTIIND"
print(f"Testing worker for symbol: {symbol}")

# Test 1: Load 1h stock data
t0 = time.time()
df_1h = load_stock_data(symbol, "1h")
print(f"Load 1h data time: {time.time() - t0:.2f}s")
if df_1h is not None:
    print(f"  1h rows: {len(df_1h)}")
    print(f"  Columns: {df_1h.columns.tolist()}")
else:
    print("  Failed to load 1h data!")

# Test 2: Load 30m stock data
t0 = time.time()
df_30m = load_stock_data(symbol, "30m")
print(f"Load 30m data time: {time.time() - t0:.2f}s")
if df_30m is not None:
    print(f"  30m rows: {len(df_30m)}")
    print(f"  Columns: {df_30m.columns.tolist()}")
else:
    print("  Failed to load 30m data!")

# Test 3: Run HMM cache build for 1h
if df_1h is not None:
    print("\nRunning HMM training for 1h (this fits HMM at each step)...")
    t0 = time.time()
    success = build_cache_for_stock(symbol, "1h")
    print(f"HMM 1h build success: {success}, time: {time.time() - t0:.2f}s")

# Test 4: Run HMM cache build for 30m
if df_30m is not None:
    print("\nRunning HMM training for 30m...")
    t0 = time.time()
    success = build_cache_for_stock(symbol, "30m")
    print(f"HMM 30m build success: {success}, time: {time.time() - t0:.2f}s")
