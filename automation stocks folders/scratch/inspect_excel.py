import pandas as pd
from pathlib import Path

file_path = Path(r"e:\automation stocks folders\dev_backtest_results_from_2026_01_01.xlsx")
xl = pd.ExcelFile(file_path)
print("Sheet names:", xl.sheet_names)

for sheet in xl.sheet_names:
    print(f"\nSheet: {sheet}")
    df = pd.read_excel(file_path, sheet_name=sheet)
    print("Columns:", df.columns.tolist())
    print("Row count:", len(df))
    print("Sample:")
    print(df.head(2))
