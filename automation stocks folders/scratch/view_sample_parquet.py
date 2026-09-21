import pandas as pd
import os

path = os.path.join("market_data", "1h", "LUPIN.parquet")
if os.path.exists(path):
    df = pd.read_parquet(path)
    print("Columns:", df.columns)
    print("Index name:", df.index.name)
    print("First 20 rows:")
    print(df.head(20))
    print("\nLast 10 rows:")
    print(df.tail(10))
    print("\nTimestamps for a specific day (e.g. 2026-07-20 or first day):")
    first_day = df.index[0].normalize()
    print(df[df.index.normalize() == first_day])
else:
    print("Path does not exist:", path)
