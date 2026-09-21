import os
import sys
import time
import pytz
import subprocess
import duckdb
from datetime import datetime, timedelta
from tabulate import tabulate

# Add parent directory to path to ensure importing config works
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from run_pipeline import run_script, display_latest_valid_stocks

def get_next_market_slot():
    """
    Returns the localized datetime of the next 4H candle completion slot:
      - Slot 1: 13:15:30 IST (End of 09:15 -> 13:15 candle + 30s delay)
      - Slot 2: 15:30:30 IST (End of 13:15 -> 15:30 candle + 30s delay)
    If the next slot falls on a weekend, moves to Monday 13:15:30.
    """
    tz = pytz.timezone("Asia/Kolkata")
    now = datetime.now(tz)
    
    current_date = now.date()
    slot_1 = tz.localize(datetime.combine(current_date, datetime.min.time().replace(hour=13, minute=15, second=30)))
    slot_2 = tz.localize(datetime.combine(current_date, datetime.min.time().replace(hour=15, minute=30, second=30)))
    
    weekday = now.weekday()
    
    # If weekend (Saturday=5, Sunday=6)
    if weekday >= 5:
        days_to_monday = 7 - weekday
        monday_date = (now + timedelta(days=days_to_monday)).date()
        return tz.localize(datetime.combine(monday_date, datetime.min.time().replace(hour=13, minute=15, second=30)))
        
    if now < slot_1:
        return slot_1
    elif now < slot_2:
        return slot_2
    else:
        # Move to next trading day (Friday goes to Monday)
        days_to_add = 3 if weekday == 4 else 1
        next_date = (now + timedelta(days=days_to_add)).date()
        return tz.localize(datetime.combine(next_date, datetime.min.time().replace(hour=13, minute=15, second=30)))

def sleep_until(target_dt):
    tz = pytz.timezone("Asia/Kolkata")
    
    while True:
        now = datetime.now(tz)
        remaining = (target_dt - now).total_seconds()
        
        if remaining <= 0:
            break
            
        # Display progress every 30 seconds
        print(f"[Daemon] Sleeping. Remaining: {round(remaining, 1)}s. Next slot: {target_dt.strftime('%Y-%m-%d %H:%M:%S')} IST", end="\r")
        time.sleep(min(10.0, remaining))
    print() # New line after carriage return loop

def main():
    print("=" * 80)
    print("  LIVE NIFTY 500 MARKET DAEMON STARTED")
    print("  Timezone: Asia/Kolkata (IST)")
    print("  Press Ctrl+C to terminate.")
    print("=" * 80)
    
    # Prompt user on startup to run an immediate catch-up cycle
    ans = input("Would you like to run an initial catch-up cycle right now? (y/n) [default: y]: ").strip().lower()
    if ans not in ['n', 'no']:
        print("\n[Daemon] Executing initial startup catch-up cycle...")
        # 1. Fetch
        run_script("fetcher.py", ["--mode", "backfill"])
        # 2. Convert
        run_script("converter.py")
        # 3. Scan
        run_script(
            os.path.join("codes", "chartink_volatility_scanner one time frame only 4hour.py"),
            extra_env={
                "SCAN_HISTORICAL": "False",
                "SCAN_DATE": "",
                "PERSIST_NON_LIVE_RESULTS": "True"
            }
        )
        # 4. HMM Filter
        run_script(
            os.path.join("codes", "live_markov_regime_engine.py"),
            extra_env={
                "MARKOV_RUN_MODE": "FORCE_LATEST",
                "PERSIST_NON_LIVE_RESULTS": "True"
            }
        )
        # 5. Summary
        display_latest_valid_stocks()
        
    print("\n[Daemon] Entering scheduled loop...")
    
    try:
        while True:
            next_slot = get_next_market_slot()
            sleep_until(next_slot)
            
            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Slot reached! Executing live strategy pipeline...")
            
            # Run the sequential pipeline
            # 1. Fetch catch-up (this will fetch latest live 15m candles from yfinance)
            run_script("fetcher.py", ["--mode", "backfill"])
            # 2. Convert to 4H
            run_script("converter.py")
            # 3. Volatility Scanner
            run_script(
                os.path.join("codes", "chartink_volatility_scanner one time frame only 4hour.py"),
                extra_env={
                    "SCAN_HISTORICAL": "False",
                    "SCAN_DATE": "",
                    "PERSIST_NON_LIVE_RESULTS": "True"
                }
            )
            # 4. Markov Engine
            run_script(
                os.path.join("codes", "live_markov_regime_engine.py"),
                extra_env={
                    "MARKOV_RUN_MODE": "FORCE_LATEST",
                    "PERSIST_NON_LIVE_RESULTS": "True"
                }
            )
            # 5. Display output
            display_latest_valid_stocks()
            
            # Wait a few seconds to avoid double trigger
            time.sleep(5)
            
    except KeyboardInterrupt:
        print("\nShutting down Nifty 500 Market Daemon gracefully...")

if __name__ == "__main__":
    main()
