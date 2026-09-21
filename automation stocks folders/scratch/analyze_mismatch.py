import sys
import os
from pathlib import Path
import duckdb

# Add parent directory to path
parent = Path(__file__).resolve().parent.parent
if str(parent) not in sys.path:
    sys.path.insert(0, str(parent))

from data_validator.config import ValidationConfig

config = ValidationConfig('validation_folders_config.json')
holidays_str = ", ".join(f"'{h}'" for h in config.holidays)

conn = duckdb.connect(r'e:\automation stocks folders\new data\5m.db', read_only=True)

print("=== Analyzing Holiday Candles inside database (datetime >= 2021-01-01) ===")
query_holiday = f"""
    SELECT CAST(datetime AS DATE) AS holiday_date, COUNT(*) AS row_count
    FROM ohlcv
    WHERE datetime >= '2021-01-01' 
      AND CAST(datetime AS DATE) IN ({holidays_str})
    GROUP BY holiday_date
    ORDER BY row_count DESC
    LIMIT 10
"""
holidays_found = conn.execute(query_holiday).fetchall()
print("Top 10 holiday dates with rows present in database:")
for r in holidays_found:
    print(f"  Date: {r[0]}, Number of Rows: {r[1]} (expected 0, since it is a configured holiday)")

print("\n=== Analyzing Weekend Candles inside database (datetime >= 2021-01-01) ===")
query_weekend = """
    SELECT EXTRACT(dow FROM datetime) AS day_of_week, COUNT(*) AS row_count
    FROM ohlcv
    WHERE datetime >= '2021-01-01'
      AND EXTRACT(dow FROM datetime) IN (0, 6) -- 0 is Sunday, 6 is Saturday
    GROUP BY day_of_week
"""
weekends_found = conn.execute(query_weekend).fetchall()
print("Weekend rows present in database (Sunday=0, Saturday=6):")
for r in weekends_found:
    print(f"  Day of Week: {int(r[0])}, Number of Rows: {r[1]} (expected 0, since weekends are not allowed)")

print("\n=== Analyzing Timestamp Grid Misalignments (datetime >= 2021-01-01) ===")
# Misaligned means: minute is not a multiple of 5, OR second != 0, OR time is outside 09:15 to 15:30
query_misaligned = """
    SELECT datetime, open, high, low, close, volume
    FROM ohlcv
    WHERE datetime >= '2021-01-01'
      AND (
         (EXTRACT(minute FROM datetime) % 5 != 0)
         OR (EXTRACT(second FROM datetime) != 0)
         OR (CAST(datetime AS TIME) < TIME '09:15:00')
         OR (CAST(datetime AS TIME) >= TIME '15:30:00')
      )
    LIMIT 10
"""
misaligned = conn.execute(query_misaligned).fetchall()
print("Example of off-grid misaligned candles:")
for r in misaligned:
    print(f"  Timestamp: {r[0]} | Price: {r[4]} | Volume: {r[5]}")

conn.close()
