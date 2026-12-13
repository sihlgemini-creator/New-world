import duckdb
import pandas as pd
from datetime import datetime

# Trade 1061: Date 2026-10-01, EntryTimestamp 2026-10-01 15:06:00, Signal BUY
# BUY signal -> Bullish -> Bull Put Spread: Sell PE (~20-25 delta), Buy PE (lower strike, ~10 delta or 200 pts OTM)
# Let's inspect the option chain on 2026-10-01 at 15:06:00 from duckdb_greeks/nifty_options_greeks_2026.duckdb

con = duckdb.connect('duckdb_greeks/nifty_options_greeks_2026.duckdb', read_only=True)
q = """
SELECT timestamp, expiry, strike, option_type, open, high, low, close, delta, spot, iv
FROM nifty_options
WHERE timestamp >= '2026-10-01 15:05:00' AND timestamp <= '2026-10-01 15:07:00'
  AND option_type = 'PE'
ORDER BY expiry, strike
"""
df = con.execute(q).fetchdf()
print(f"Total rows on 2026-10-01 15:05-15:07: {len(df)}")
print("Available expiries:", df['expiry'].unique())
if not df.empty:
    sample_exp = df['expiry'].iloc[0]
    print(f"Sample chain for expiry {sample_exp} at 15:06:")
    sub = df[(df['expiry'] == sample_exp) & (df['timestamp'] == '2026-10-01 15:06:00')]
    print(sub[['strike', 'delta', 'open', 'close', 'spot']].to_string())

con.close()
