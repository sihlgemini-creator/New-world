import os
import argparse
import time
import pytz
import glob
import sys
from datetime import datetime, timedelta
from codes import config, engine

# ─────────────────────────────────────────────────────────────────────────────
# 1. HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def load_symbols_filtered(symbols_arg: str = None) -> list:
    """
    Loads symbols and filters them if a specific list is requested in the CLI.
    Aborts safely if a filter is specified but contains 0 valid symbols.
    """
    all_symbols = engine.load_symbols()
    if symbols_arg:
        filter_list = [s.strip().upper() for s in symbols_arg.split(',') if s.strip()]
        valid_symbols = [s for s in filter_list if s in all_symbols]
        invalid_symbols = [s for s in filter_list if s not in all_symbols]
        if invalid_symbols:
            print(f"Warning: The following requested symbols are not in the official Nifty 500 list: {invalid_symbols}")
        if not valid_symbols:
            print(f"Error: No valid symbols found in requested filter list: {filter_list}")
            sys.exit(1)
        print(f"Filtering run to {len(valid_symbols)} specified symbols.")
        return valid_symbols
    return all_symbols

def get_next_slot_delay(timezone_str: str = "Asia/Kolkata") -> tuple:
    """
    Calculates the exact duration in seconds to wait until the next scheduled 15-minute slot.
    Slots are strictly: 09:30:02, 09:45:02, ..., 15:30:02.
    """
    tz = pytz.timezone(timezone_str)
    now_tz = datetime.now(tz)
    weekday = now_tz.weekday()
    now = now_tz.replace(tzinfo=None) # naive datetime matching local time
    
    # Check if weekend (Saturday=5, Sunday=6)
    is_weekend = weekday >= 5
    
    def get_first_slot(date_obj):
        return date_obj.replace(hour=9, minute=30, second=2, microsecond=0)
        
    if is_weekend:
        days_to_monday = 7 - weekday
        next_date = now + timedelta(days=days_to_monday)
        next_slot = get_first_slot(next_date)
        return (next_slot - now).total_seconds(), next_slot
        
    today_first = get_first_slot(now)
    today_last = now.replace(hour=15, minute=30, second=2, microsecond=0)
    
    if now < today_first:
        return (today_first - now).total_seconds(), today_first
        
    if now > today_last:
        days_to_add = 3 if weekday == 4 else 1 # Friday goes to Monday
        next_date = now + timedelta(days=days_to_add)
        next_slot = get_first_slot(next_date)
        return (next_slot - now).total_seconds(), next_slot
        
    # Weekday during live market hours: Find the first slot strictly after now
    slots_minutes = list(range(9 * 60 + 30, 15 * 60 + 30 + 1, 15))
    for m in slots_minutes:
        slot_time = now.replace(hour=m // 60, minute=m % 60, second=2, microsecond=0)
        if slot_time > now:
            return (slot_time - now).total_seconds(), slot_time
            
    # Fallback to next trading day
    days_to_add = 3 if weekday == 4 else 1
    next_date = now + timedelta(days=days_to_add)
    next_slot = get_first_slot(next_date)
    return (next_slot - now).total_seconds(), next_slot

def sleep_with_status(seconds: float, next_slot: datetime):
    """
    Sleeps in small steps to remain responsive to keyboard interrupts.
    """
    print(f"[Fetcher] Sleeping for {round(seconds, 1)} seconds. Next slot at: {next_slot.strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        while seconds > 0:
            sleep_step = min(5.0, seconds)
            time.sleep(sleep_step)
            seconds -= sleep_step
    except KeyboardInterrupt:
        print("\n[Fetcher] Live loop interrupted by user.")
        raise KeyboardInterrupt

def prune_unmapped_parquet_files(symbols_to_keep: list, dry_run: bool = False):
    """
    Deletes explicitly proven legacy master_5m directory,
    and prunes unmapped symbols inside master_15m and 4h directories.
    """
    if not symbols_to_keep or len(symbols_to_keep) < 100:
        print("[Pruner] Safety abort: symbols list is empty or too short (length < 100). Pruning skipped.")
        return
        
    import shutil
    
    # 1. Clean up obsolete legacy master_5m directory
    obsolete_dirs = {"master_5m"}
    for item in os.listdir(config.MARKET_DATA_DIR):
        item_path = os.path.join(config.MARKET_DATA_DIR, item)
        if os.path.isdir(item_path) and item in obsolete_dirs:
            if dry_run:
                print(f"[Pruner Dry-Run] Would delete obsolete legacy directory: {item}")
            else:
                try:
                    shutil.rmtree(item_path)
                    print(f"[Pruner] Deleted obsolete legacy directory: {item}")
                except Exception as e:
                    print(f"[Pruner] Error deleting directory {item}: {e}")

    # 2. Clean up any unmapped stocks inside master_15m and 4h folders
    symbols_upper = {s.upper() for s in symbols_to_keep}
    pruned_count = 0
    
    # master_15m
    if os.path.exists(config.MASTER_15M_DIR):
        files = glob.glob(os.path.join(config.MASTER_15M_DIR, "*.parquet"))
        for f in files:
            sym = os.path.basename(f).replace(".parquet", "").upper()
            if sym not in symbols_upper:
                if dry_run:
                    print(f"[Pruner Dry-Run] Would delete unmapped master file: {os.path.basename(f)}")
                    pruned_count += 1
                else:
                    try:
                        os.remove(f)
                        print(f"[Pruner] Deleted unmapped master file: {os.path.basename(f)}")
                        pruned_count += 1
                    except Exception as e:
                        print(f"[Pruner] Error deleting {f}: {e}")
                    
    # 4h
    tf_4h_dir = os.path.join(config.MARKET_DATA_DIR, "4h")
    if os.path.exists(tf_4h_dir):
        files = glob.glob(os.path.join(tf_4h_dir, "*.parquet"))
        for f in files:
            sym = os.path.basename(f).replace(".parquet", "").upper()
            if sym not in symbols_upper:
                if dry_run:
                    print(f"[Pruner Dry-Run] Would delete unmapped 4h file: {os.path.basename(f)}")
                    pruned_count += 1
                else:
                    try:
                        os.remove(f)
                        print(f"[Pruner] Deleted unmapped 4h file: {os.path.basename(f)}")
                        pruned_count += 1
                    except Exception as e:
                        print(f"[Pruner] Error deleting {f}: {e}")
                    
    if pruned_count > 0:
        if dry_run:
            print(f"[Pruner Dry-Run] Dry-run finished. Would delete {pruned_count} unmapped files.")
        else:
            print(f"[Pruner] Cleanup finished. Deleted {pruned_count} unmapped files.")
    else:
        print("[Pruner] Cleanup finished. No unmapped files found.")

# ─────────────────────────────────────────────────────────────────────────────
# 2. MAIN ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Continuous Live Nifty 500 15m yfinance Data Fetcher")
    parser.add_argument(
        "--mode",
        choices=["backfill", "live"],
        help="Execution mode: 'backfill' (initial 60-day load), or 'live' (continuous loop)"
    )
    parser.add_argument(
        "--symbols",
        help="Comma-separated list of symbols to process (e.g. RELIANCE,TCS). If omitted, processes all Nifty 500 stocks."
    )
    parser.add_argument(
        "--prune-dry-run",
        action="store_true",
        help="Run the obsolete folder pruner in dry-run mode without deleting anything"
    )
    args = parser.parse_args()
    
    print("=" * 80)
    print("  LIVE NIFTY 500 15M DATA FETCHING DAEMON")
    print("=" * 80)
    
    state = engine.load_state()
    symbols = load_symbols_filtered(args.symbols)
    
    # Run pruner to clean up legacy data on startup
    if not args.symbols:
        prune_unmapped_parquet_files(symbols, dry_run=args.prune_dry_run)
    
    # Determine mode if not explicitly passed
    mode = args.mode
    if not mode:
        if not state.get("backfill_completed", False):
            print("No state found indicating backfill is complete. Defaulting to: BACKFILL MODE")
            mode = "backfill"
        else:
            print("Initial backfill is already completed. Defaulting to: LIVE MODE")
            mode = "live"
            
    if mode == "backfill":
        is_completed = state.get("backfill_completed", False)
        period = "7d" if is_completed else "60d"
        if is_completed:
            print(f"\n[MODE] Catch-up (Backfill completed): Downloading latest 7-day 15m history for {len(symbols)} symbols...")
        else:
            print(f"\n[MODE] Backfill: Downloading initial 60-day 15m history for {len(symbols)} symbols...")
            
        results = engine.run_cycle(symbols, period=period, state_tracker=state)
        
        success_count = sum(1 for r in results if r['Status'] == "SUCCESS")
        failed_count = sum(1 for r in results if r['Status'] == "FAILED")
        print(f"Backfill finished. Success: {success_count}, Failed: {failed_count}.")
        
        if not args.symbols and not is_completed:
            state["backfill_completed"] = (failed_count == 0)
            engine.save_state(state)
            
    elif mode == "live":
        print("\n[MODE] Live: Continuous NSE 15-minute fetching loop.")
        print(f"Candle Close Delay: {config.CANDLE_CLOSE_DELAY_SECONDS} seconds")
        print(f"TimeZone: {config.TIMEZONE}")
        print("Press Ctrl+C to terminate the fetcher.\n")
        
        try:
            while True:
                # Calculate sleep duration to align with next scheduled 15-minute slot
                delay, next_slot = get_next_slot_delay(timezone_str=config.TIMEZONE)
                
                # Sleep display
                sleep_with_status(delay, next_slot)
                
                # The cycle close time is next_slot - 2 seconds (e.g. 09:30:00 for 09:30:02 slot)
                cycle_close_time = next_slot - timedelta(seconds=2)
                
                # Execute single-attempt cycle
                res_dict = engine.run_live_cycle(symbols, cycle_close_time, state)
                
                # Log fetch cycle stats
                if isinstance(res_dict, dict):
                    updated = len(res_dict.get("updated_symbols", []))
                    unchanged = len(res_dict.get("unchanged_symbols", []))
                    failed = len(res_dict.get("failed_symbols", []))
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] Fetch cycle complete. Updated: {updated}, Unchanged: {unchanged}, Failed: {failed}")
                else:
                    print("[Engine Error] Contract violation: run_live_cycle did not return a dictionary!")
                
        except KeyboardInterrupt:
            print("\nShutting down Nifty 500 Data Fetcher gracefully...")

if __name__ == "__main__":
    main()
