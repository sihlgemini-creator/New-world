import os
import re
import datetime
import pandas as pd
from engine.expiry_engine import ExpiryEngine

ee = ExpiryEngine()
rx = re.compile(r'GFDLNFO_(OPTIONS|BACKADJUSTED)_(\d{2})(\d{2})(\d{4})\.csv', re.IGNORECASE)
holidays = ee.holidays

def get_expiry(d):
    target = 3 if d <= datetime.date(2025, 9, 1) else 1
    scheduled = d + datetime.timedelta(days=target - d.weekday())
    return holidays.get(scheduled, scheduled)

# Let's inspect one sample file
sample_file = r"Option data/2019/MAR-2019/GFDLNFO_OPTIONS_28032019.csv"
run_date = datetime.date(2019, 3, 28)

df = pd.read_csv(sample_file)
print(f"Original rows: {len(df)}")

# Filter Nifty only
df_nifty = df[df['Ticker'].str.startswith('NIFTY')].copy()
print(f"NIFTY rows: {len(df_nifty)}")

# Parse expiry and filter 0DTE only
parsed_expiries = df_nifty['Ticker'].apply(ee.parse_expiry_from_ticker)
df_0dte = df_nifty[parsed_expiries == run_date]
print(f"NIFTY 0DTE rows: {len(df_0dte)}")

# Let's see the unique tickers
print(f"Unique 0DTE tickers: {df_0dte['Ticker'].nunique()}")
