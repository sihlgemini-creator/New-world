import subprocess
import sys
import os
import time

# List of timeframes to test
timeframes = ["30m", "45m", "1h", "2h", "3h", "4h", "75m", "90m", "105m", "150m", "40m"]

print("="*80)
print("Running single-timeframe regime model for all timeframes")
print("="*80)

for tf in timeframes:
    start_msg = "[" + time.strftime("%H:%M:%S") + "] Starting timeframe: " + tf
    print("")
    print(start_msg)
    try:
        result = subprocess.run(
            [sys.executable, "single_timeframe_regime.py", tf],
            cwd=r"E:/automation stocks folders/models code",
            check=True
        )
        done_msg = "[" + time.strftime("%H:%M:%S") + "] Completed timeframe: " + tf
        print(done_msg)
    except subprocess.CalledProcessError as e:
        err_msg = "[" + time.strftime("%H:%M:%S") + "] ERROR running " + tf + ": " + str(e)
        print(err_msg)
    except Exception as e:
        err_msg = "[" + time.strftime("%H:%M:%S") + "] EXCEPTION running " + tf + ": " + str(e)
        print(err_msg)

print("")
print("="*80)
print("All timeframes processed")
print("="*80)
