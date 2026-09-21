import os
import re
import datetime
import pandas as pd
import time

filepath = r"Option data/2019/MAR-2019/GFDLNFO_OPTIONS_28032019.csv"

# Original parser
def original_parser(filepath):
    df = pd.read_csv(filepath, low_memory=False)
    df['Ticker'] = df['Ticker'].astype(str).str.strip()
    df['Time'] = df['Time'].astype(str).str.strip()
    lookup = {}
    for row in df.itertuples(index=False):
        ticker = row.Ticker
        time_str = row.Time
        if ticker not in lookup:
            lookup[ticker] = {}
        try:
            open_px = float(row.Open)
        except:
            open_px = float(row.Close)
        try:
            high_px = float(row.High)
        except:
            high_px = float(row.Close)
        try:
            low_px = float(row.Low)
        except:
            low_px = float(row.Close)
        try:
            close_px = float(row.Close)
        except:
            close_px = 0.0

        lookup[ticker][time_str] = {
            'Open': open_px,
            'High': high_px,
            'Low': low_px,
            'Close': close_px
        }
    return lookup

# Optimized parser
def optimized_parser(filepath):
    filename = os.path.basename(filepath)
    m = re.search(r'(\d{2})(\d{2})(\d{4})', filename)
    if not m:
        return {}
    day = int(m.group(1))
    month = int(m.group(2))
    year = int(m.group(3))
    run_date = datetime.date(year, month, day)
    
    yy = run_date.year % 100
    mmm = run_date.strftime('%b').upper()
    dd = run_date.day
    
    weekly_str = f"{dd:02d}{mmm}{yy:02d}"
    monthly_str = f"{yy:02d}{mmm}"
    
    lookup = {}
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        header_line = f.readline()
        if not header_line:
            return {}
        header = [h.strip() for h in header_line.strip().split(',')]
        try:
            ticker_idx = header.index('Ticker')
            time_idx = header.index('Time')
            open_idx = header.index('Open')
            high_idx = header.index('High')
            low_idx = header.index('Low')
            close_idx = header.index('Close')
        except ValueError:
            return {}
            
        for line in f:
            # Fast check
            if 'NIFTY' in line and (weekly_str in line or monthly_str in line):
                row = [x.strip() for x in line.split(',')]
                if len(row) != len(header):
                    continue
                ticker = row[ticker_idx]
                # Double check NIFTY prefix and 0DTE matching
                if not ticker.startswith('NIFTY'):
                    continue
                if weekly_str not in ticker and monthly_str not in ticker:
                    continue
                    
                time_str = row[time_idx]
                if ticker not in lookup:
                    lookup[ticker] = {}
                    
                try:
                    close_px = float(row[close_idx])
                except:
                    close_px = 0.0
                try:
                    open_px = float(row[open_idx])
                except:
                    open_px = close_px
                try:
                    high_px = float(row[high_idx])
                except:
                    high_px = close_px
                try:
                    low_px = float(row[low_idx])
                except:
                    low_px = close_px

                lookup[ticker][time_str] = {
                    'Open': open_px,
                    'High': high_px,
                    'Low': low_px,
                    'Close': close_px
                }
    return lookup

# Benchmark
t0 = time.time()
l_orig = original_parser(filepath)
t1 = time.time()
print(f"Original parser took: {t1-t0:.4f} seconds. Total keys: {len(l_orig)}")

t0 = time.time()
l_opt = optimized_parser(filepath)
t1 = time.time()
print(f"Optimized parser took: {t1-t0:.4f} seconds. Total keys: {len(l_opt)}")

# Check correctness
mismatch_count = 0
for ticker in l_opt:
    if ticker not in l_orig:
        print(f"Ticker {ticker} in optimized but not in original!")
        mismatch_count += 1
        continue
    for time_str in l_opt[ticker]:
        if time_str not in l_orig[ticker]:
            print(f"Time {time_str} for ticker {ticker} in optimized but not in original!")
            mismatch_count += 1
            continue
        v_opt = l_opt[ticker][time_str]
        v_orig = l_orig[ticker][time_str]
        if v_opt != v_orig:
            print(f"Value mismatch for {ticker} at {time_str}: Opt={v_opt} | Orig={v_orig}")
            mismatch_count += 1

print(f"Correctness check completed. Mismatch count: {mismatch_count}")
