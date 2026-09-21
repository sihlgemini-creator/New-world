from pathlib import Path

base_dir = Path(r"e:\automation stocks folders\data\output_converted")
for sub in ["5m", "30m", "1h", "15m"]:
    d = base_dir / sub
    if d.exists():
        files = list(d.glob("*.parquet"))
        print(f"Directory '{sub}' has {len(files)} parquet files.")
        if len(files) > 0:
            print("  Sample files:", [f.name for f in files[:5]])
    else:
        print(f"Directory '{sub}' does not exist.")
