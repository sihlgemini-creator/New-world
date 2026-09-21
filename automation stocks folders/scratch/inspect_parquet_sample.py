import pandas as pd
from pathlib import Path

p = Path(r"e:\automation stocks folders\data\output_converted\30m\AARTIIND_30m.parquet")
print("File exists:", p.exists())
if p.exists():
    df = pd.read_parquet(p)
    print("Columns:", df.columns.tolist())
    print("Index name:", df.index.name)
    print("Row count:", len(df))
    print("Sample data:")
    print(df.head(5))
