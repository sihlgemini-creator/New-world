import os
import sys
import argparse
import time
import pytz
from datetime import datetime, timedelta
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from codes import config
from codes.resampler import resample_session_anchored, validate_resampled_data
from codes.engine import load_symbols, load_stock_data, get_quoted_table_name

# ─────────────────────────────────────────────────────────────────────────────
# 1. HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def load_symbols_filtered(symbols_arg: str = None) -> list:
    """
    Loads symbols and filters them if a specific list is requested in the CLI.
    Aborts safely if a filter is specified but contains 0 valid symbols.
    """
    all_symbols = load_symbols()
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

def convert_single_stock(sym: str) -> dict:
    """
    Resamples a single stock's master 15m data into the 4h timeframe.
    Returns status dictionary.
    """
    status = "SUCCESS"
    error_msg = ""
    master_rows = 0
    tf_row_counts = {}
    latest_time_str = "N/A"
    latest_4h_time_str = "N/A"
    df_resampled = pd.DataFrame()
    
    try:
        tf_name = config.TARGET_TF_NAME
        tf_mins = config.TARGET_TF_MINUTES
        
        df_master = load_stock_data(sym, '15m')
        if df_master.empty:
            raise FileNotFoundError(f"Master 15m data not found in SQL database for {sym}")
            
        master_rows = len(df_master)
        latest_time_str = df_master.index[-1].strftime('%Y-%m-%d %H:%M:%S')
        
        df_resampled = resample_session_anchored(
            df_master,
            timeframe_minutes=tf_mins,
            market_open=config.MARKET_OPEN,
            market_close=config.MARKET_CLOSE,
            partial_bar_mode=config.END_OF_DAY_PARTIAL_BAR_MODE
        )
        
        # Validate resampled columns and boundaries
        try:
            validate_resampled_data(df_resampled, tf_mins)
        except Exception as val_err:
            raise ValueError(f"Validation failed for timeframe {tf_name}: {val_err}")
            
        if not df_resampled.empty:
            latest_4h_time_str = df_resampled.index[-1].strftime('%Y-%m-%d %H:%M:%S')
            
    except Exception as e:
        status = "FAILED"
        error_msg = str(e)
        
    return {
        'Symbol': sym,
        'Master_15m_Rows': master_rows,
        'Latest_15m_Time': latest_time_str,
        'Latest_4h_Time': latest_4h_time_str,
        'Status': status,
        'Error': error_msg,
        'Timeframe_Rows': tf_row_counts,
        'df_resampled': df_resampled if status == "SUCCESS" else None
    }

def generate_conversion_reports(results: list, report_mode: str = "full"):
    """
    Compiles conversion_report.csv and updates failed_symbols.csv for conversion-stage errors.
    Supports report_mode="full" (overwrite) and report_mode="incremental" (update matching symbols).
    """
    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    
    # 1. Update failed_symbols.csv
    failed_path = os.path.join(config.REPORTS_DIR, "failed_symbols.csv")
    
    # Load existing failures if any, to avoid clearing fetch failures
    existing_failures = []
    if os.path.exists(failed_path):
        try:
            df_existing = pd.read_csv(failed_path)
            existing_failures = df_existing.to_dict('records')
        except Exception as e:
            print(f"[Warning] Failed to read failed_symbols.csv at {failed_path}: {e}")
            
    # Filter out older conversion failures, keeping fetching failures
    if report_mode == "incremental":
        current_symbols = {r['Symbol'].upper() for r in results}
        new_failures = [
            f for f in existing_failures 
            if not (f.get('Stage') == 'Conversion' and str(f.get('Symbol', '')).upper() in current_symbols)
        ]
    else:
        new_failures = [f for f in existing_failures if f.get('Stage') != 'Conversion']
    
    for r in results:
        if r['Status'] == "FAILED":
            new_failures.append({
                'Symbol': r['Symbol'],
                'Stage': 'Conversion',
                'Error_Message': r['Error'],
                'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            })
            
    df_failed = pd.DataFrame(new_failures)
    if df_failed.empty:
        df_failed = pd.DataFrame(columns=['Symbol', 'Stage', 'Error_Message', 'Timestamp'])
    df_failed.to_csv(failed_path, index=False)
    
    # 2. Compile conversion_report.csv
    conversion_path = os.path.join(config.REPORTS_DIR, "conversion_report.csv")
    cols = ['Symbol', 'Master_15m_Rows', '4h_Rows', 'Latest_15m_Time', 'Latest_4h_Time', 'Status', 'Error', 'Conversion_Timestamp']
    
    existing_conversion_rows = []
    if report_mode == "incremental" and os.path.exists(conversion_path):
        try:
            df_existing = pd.read_csv(conversion_path)
            for c in cols:
                if c not in df_existing.columns:
                    df_existing[c] = "N/A"
            existing_conversion_rows = df_existing.to_dict('records')
        except Exception as e:
            print(f"[Warning] Failed to read conversion_report.csv at {conversion_path}: {e}")
            
    # Build dict of new conversion rows
    new_rows_dict = {}
    for r in results:
        new_rows_dict[r['Symbol'].upper()] = {
            'Symbol': r['Symbol'],
            'Master_15m_Rows': r['Master_15m_Rows'],
            '4h_Rows': r['Timeframe_Rows'].get('4h', 0),
            'Latest_15m_Time': r['Latest_15m_Time'],
            'Latest_4h_Time': r.get('Latest_4h_Time', 'N/A'),
            'Status': r['Status'],
            'Error': r['Error'],
            'Conversion_Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
    combined_rows = []
    # If incremental, filter out existing records that are being updated
    for row in existing_conversion_rows:
        sym_upper = str(row.get('Symbol', '')).upper().strip()
        if sym_upper not in new_rows_dict:
            combined_rows.append(row)
            
    # Append the newly updated rows
    combined_rows.extend(new_rows_dict.values())
    
    df_conversion = pd.DataFrame(combined_rows)
    if not df_conversion.empty:
        df_conversion['Symbol'] = df_conversion['Symbol'].astype(str).str.strip()
        df_conversion = df_conversion.drop_duplicates(subset=['Symbol'], keep='last')
        df_conversion = df_conversion[cols]
        df_conversion.sort_values(by='Symbol', inplace=True)
    else:
        df_conversion = pd.DataFrame(columns=cols)
        
    df_conversion.to_csv(conversion_path, index=False)
    print(f"[Converter] Reports compiled at: {config.REPORTS_DIR}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. RUN MODES
# ─────────────────────────────────────────────────────────────────────────────
TARGET_TF_NAME = config.TARGET_TF_NAME
TARGET_TF_MINUTES = config.TARGET_TF_MINUTES

convert_single_stock_to_4h = convert_single_stock

def convert_symbols_to_4h(symbols: list, report_mode: str = "full") -> list:
    """
    Runs 4h conversion for symbols list and writes to DuckDB.
    Processes in batches of 50.
    """
    if not symbols:
        print("[Converter] No symbols to convert.")
        return []
    print(f"Starting timeframe conversion for {len(symbols)} symbols in batches of 50...")
    results = []
    
    # Batch processing
    batch_size = 50
    batches = [symbols[i:i + batch_size] for i in range(0, len(symbols), batch_size)]
    import duckdb
    # Initialize schema and close connection so it does not conflict with read_only connections in thread pool
    temp_conn = duckdb.connect(config.SQL_DATABASE_PATH)
    try:
        temp_conn.execute("CREATE SCHEMA IF NOT EXISTS tf_4h;")
    finally:
        temp_conn.close()
    
    for b_idx, batch in enumerate(batches):
        print(f"Converting batch {b_idx + 1}/{len(batches)} ({len(batch)} symbols)...")
        batch_results = []
        
        with ThreadPoolExecutor(max_workers=config.MAX_CONVERSION_WORKERS) as executor:
            futures = {executor.submit(convert_single_stock, sym): sym for sym in batch}
            for future in tqdm(as_completed(futures), total=len(batch), desc=f"Batch {b_idx+1} Resample"):
                sym = futures[future]
                try:
                    res = future.result()
                    batch_results.append(res)
                except Exception as e:
                    print(f"Unexpected worker crash converting {sym}: {e}")
                    batch_results.append({
                        'Symbol': sym,
                        'Master_15m_Rows': 0,
                        'Latest_15m_Time': "N/A",
                        'Latest_4h_Time': "N/A",
                        'Status': "FAILED",
                        'Error': f"Worker exception: {e}",
                        'Timeframe_Rows': {},
                        'df_resampled': None
                    })
                    
        # Sequential writing (Controlled Writer)
        conn = duckdb.connect(config.SQL_DATABASE_PATH)
        try:
            for res in batch_results:
                sym = res['Symbol']
                status = res['Status']
                df_resampled = res.get('df_resampled')
                
                if status == "SUCCESS" and df_resampled is not None and not df_resampled.empty:
                    t4h_table = get_quoted_table_name(config.TARGET_4H_SCHEMA, sym)
                    conn.execute("BEGIN TRANSACTION;")
                    try:
                        # Create table
                        conn.execute(f"CREATE TABLE IF NOT EXISTS {t4h_table} (Datetime TIMESTAMP PRIMARY KEY, Open DOUBLE, High DOUBLE, Low DOUBLE, Close DOUBLE, Volume DOUBLE);")
                        # Truncate
                        conn.execute(f"DELETE FROM {t4h_table};")
                        # Insert
                        df_resampled_reset = df_resampled.reset_index()
                        conn.execute(f"INSERT INTO {t4h_table} SELECT Datetime, Open, High, Low, Close, Volume FROM df_resampled_reset;")
                        
                        # Update metadata row
                        last_4h_conv = datetime.now()
                        lat_4h_ts = df_resampled.index[-1]
                        r_cnt_4h = len(df_resampled)
                        
                        m15_table_name = sym
                        t4h_table_name = sym
                        
                        conn.execute("""
                            INSERT INTO system_metadata.stock_tables (
                                symbol, master_15m_table, tf_4h_table, last_15m_update, last_4h_conversion,
                                "15m_row_count", "4h_row_count", latest_15m_timestamp, latest_4h_timestamp,
                                status_15m, last_error_15m, status_4h, last_error_4h
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT (symbol) DO UPDATE SET
                                tf_4h_table = EXCLUDED.tf_4h_table,
                                last_4h_conversion = EXCLUDED.last_4h_conversion,
                                "4h_row_count" = EXCLUDED."4h_row_count",
                                latest_4h_timestamp = EXCLUDED.latest_4h_timestamp,
                                status_4h = EXCLUDED.status_4h,
                                last_error_4h = EXCLUDED.last_error_4h;
                        """, [
                            sym, m15_table_name, t4h_table_name, None, last_4h_conv,
                            0, r_cnt_4h, None, lat_4h_ts,
                            "N/A", "", "SUCCESS", ""
                        ])
                        
                        conn.execute("COMMIT;")
                        res['Timeframe_Rows'] = {'4h': r_cnt_4h}
                    except Exception as e:
                        try:
                            conn.execute("ROLLBACK;")
                        except Exception:
                            pass
                        res['Status'] = "FAILED"
                        res['Error'] = f"SQL write exception: {e}"
                        res['Timeframe_Rows'] = {}
                        try:
                            conn.execute("""
                                INSERT INTO system_metadata.stock_tables (
                                    symbol, status_4h, last_error_4h
                                ) VALUES (?, ?, ?)
                                ON CONFLICT (symbol) DO UPDATE SET
                                    status_4h = EXCLUDED.status_4h,
                                    last_error_4h = EXCLUDED.last_error_4h;
                            """, [sym, "FAILED", f"SQL write exception: {e}"])
                        except Exception:
                            pass
                        
                res.pop('df_resampled', None)
                results.append(res)
        finally:
            conn.close()
            
    generate_reports_summary(results)
    generate_conversion_reports(results, report_mode=report_mode)
    return results

def get_next_conversion_slot(timezone_str: str = "Asia/Kolkata") -> tuple:
    """
    Calculates the next scheduled 4h completion time based on session boundaries.
    Daily completion slots:
      - 13:15:00 (End of Bar 1: 09:15 -> 13:15)
      - 15:30:00 (End of Bar 2/Session Close: 13:15 -> 15:30)
    Returns: (sleep_seconds, next_slot_datetime)
    """
    tz = pytz.timezone(timezone_str)
    now_tz = datetime.now(tz)
    weekday = now_tz.weekday()
    now = now_tz.replace(tzinfo=None) # Naive local time
    
    # Hour/minute of session close
    close_h, close_m = map(int, config.MARKET_CLOSE.split(":"))
    
    def get_slots_for_date(d):
        slots = []
        # Bar 1 completion (13:15:00)
        s1 = d.replace(hour=13, minute=15, second=0, microsecond=0)
        slots.append(s1)
        # Bar 2/EOD Close completion (15:30:00)
        if config.END_OF_DAY_PARTIAL_BAR_MODE == "KEEP":
            s2 = d.replace(hour=close_h, minute=close_m, second=0, microsecond=0)
            slots.append(s2)
        return sorted(slots)
        
    # Check weekend (Saturday=5, Sunday=6)
    if weekday >= 5:
        days_to_monday = 7 - weekday
        next_date = now + timedelta(days=days_to_monday)
        slots = get_slots_for_date(next_date)
        next_slot = slots[0]
        run_time = next_slot + timedelta(seconds=config.CONVERSION_DELAY_SECONDS)
        return (run_time - now).total_seconds(), run_time
        
    # Weekday: Check today's remaining slots
    today_slots = get_slots_for_date(now)
    for slot in today_slots:
        # COMPARE AGAINST EXECUTION TIME (slot + safe delay) to resolve scheduler delay bug!
        execution_time = slot + timedelta(seconds=config.CONVERSION_DELAY_SECONDS)
        if execution_time > now:
            return (execution_time - now).total_seconds(), slot
            
    # All slots passed for today. Sleep until next trading day (Friday goes to Monday)
    days_to_add = 3 if weekday == 4 else 1
    next_date = now + timedelta(days=days_to_add)
    slots = get_slots_for_date(next_date)
    next_slot = slots[0]
    run_time = next_slot + timedelta(seconds=config.CONVERSION_DELAY_SECONDS)
    return (run_time - now).total_seconds(), run_time

def sleep_until_next_conversion(seconds: float, next_slot: datetime):
    """
    Sleeps in small steps to remain responsive to keyboard interrupts.
    """
    target_time = next_slot + timedelta(seconds=config.CONVERSION_DELAY_SECONDS)
    print(f"[Converter] Sleeping for {round(seconds, 1)} seconds. Next conversion slot at: {next_slot.strftime('%H:%M:%S')} (Execution at {target_time.strftime('%H:%M:%S')})")
    
    try:
        while seconds > 0:
            sleep_step = min(5.0, seconds)
            time.sleep(sleep_step)
            seconds -= sleep_step
    except KeyboardInterrupt:
        print("\n[Converter] Live loop interrupted by user.")
        raise KeyboardInterrupt

def run_once(symbols: list):
    """
    Executes a single timeframe conversion cycle for all symbols.
    """
    convert_symbols_to_4h(symbols, report_mode="full")

def run_live(symbols: list):
    """
    Continuous loop that sleeps until actual 4h resampler completion times
    and triggers all-stocks conversion.
    """
    print(f"Starting live timeframe converter loop.")
    print(f"Timezone: {config.TIMEZONE}")
    print(f"Safe Conversion Delay: {config.CONVERSION_DELAY_SECONDS} seconds")
    print("Press Ctrl+C to terminate the converter.\n")
    
    try:
        while True:
            # Calculate sleep duration to align with next actual 4h completion time + delay
            delay, next_slot = get_next_conversion_slot(timezone_str=config.TIMEZONE)
            
            # Sleep until slot
            sleep_until_next_conversion(delay, next_slot)
            
            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Waking up for scheduled 4h conversion cycle. TimeSlot: {next_slot.strftime('%H:%M:%S')}")
            # Convert ALL symbols once (full overwrite of 4h files and rebuild report)
            convert_symbols_to_4h(symbols, report_mode="full")
            
    except KeyboardInterrupt:
        print("\nShutting down Nifty 500 Timeframe Converter gracefully...")

def generate_reports_summary(results: list):
    success = sum(1 for r in results if r['Status'] == "SUCCESS")
    failed = sum(1 for r in results if r['Status'] == "FAILED")
    print(f"Conversion summary: SUCCESS: {success}, FAILED: {failed}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. CLI ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Live Nifty 500 Timeframe Converter Engine")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run continuously in live clock schedule loop"
    )
    parser.add_argument(
        "--symbols",
        help="Comma-separated list of symbols to process (e.g. RELIANCE,TCS). If omitted, processes all Nifty 500 stocks."
    )
    args = parser.parse_args()
    
    print("=" * 80)
    print("  LIVE NIFTY 500 TIMEFRAME CONVERTER ENGINE")
    print("=" * 80)
    
    symbols = load_symbols_filtered(args.symbols)
    
    if args.live:
        run_live(symbols)
    else:
        run_once(symbols)

if __name__ == "__main__":
    main()
