from pathlib import Path

market_data_dir = Path(r"e:\automation stocks folders\market_data")
for tf in ["30m", "1h"]:
    tf_dir = market_data_dir / tf
    if tf_dir.exists():
        files = list(tf_dir.glob("*"))
        print(f"Timeframe '{tf}' directory '{tf_dir}' has {len(files)} files.")
        if len(files) > 0:
            print("  First 5 files:", [f.name for f in files[:5]])
    else:
        print(f"Timeframe '{tf}' directory does not exist.")
