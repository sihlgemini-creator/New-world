import argparse
import datetime
import logging
import sys
import time as _time
import json
import os
import re
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright, BrowserContext, Page

# ── Local modules ─────────────────────────────────────────────────────────────
from expiry_utils    import get_expiry_date
from excel_handler   import load_confirm_sheet, save_output
from login           import login_algotest
from navigation      import navigate_to_simulator, set_date_and_time, select_expiry_tab, get_selected_expiry_label
from delta_scraper   import scrape_option_chain
from strike_selector import select_strikes_by_delta, log_selection_summary
import config

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
INPUT_FILE  = config.INPUT_FILE
OUTPUT_FILE = config.OUTPUT_FILE
LOG_FILE    = config.LOG_FILE
SHOTS_DIR   = BASE_DIR / 'screenshots'
CHECKPOINT_FILE = config.CHECKPOINT_FILE
USER_DATA_DIR   = config.USER_DATA_DIR

ALGOTEST_PHONE    = config.ALGOTEST_PHONE
ALGOTEST_PASSWORD = config.ALGOTEST_PASSWORD

RETRY_PER_ROW     = config.RETRY_PER_ROW
HEADLESS          = config.HEADLESS

# ── Logging Setup ─────────────────────────────────────────────────────────────

def setup_logging():
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

    Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
    fmt = '%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s'
    handlers = [
        logging.FileHandler(str(LOG_FILE), encoding='utf-8'),
        logging.StreamHandler(sys.stdout),
    ]
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)


# ── Checkpoint Logic ──────────────────────────────────────────────────────────

def load_processed_ids(checkpoint_file: str):
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, 'r') as f:
                return set(json.load(f))
        except:
            return set()
    return set()

def save_processed_id(row_id: str, checkpoint_file: str):
    processed = list(load_processed_ids(checkpoint_file))
    processed.append(row_id)
    with open(checkpoint_file, 'w') as f:
        json.dump(processed, f)

# ── Main Pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(input_file: str, output_file: str,
                 phone: str, password: str,
                 test_row: int = None,
                 reset_checkpoint: bool = False,
                 start_date: str = '2025-08-25',
                 checkpoint_file: str = None) -> None:
    logger = logging.getLogger('main')
    
    clean_date = start_date.replace('-', '') if start_date else 'all'
    if output_file == config.OUTPUT_FILE:
        output_file = str(BASE_DIR / f'delta_selected_strikes_ramp_rider_{clean_date}.xlsx')
    if not checkpoint_file or checkpoint_file == config.CHECKPOINT_FILE:
        checkpoint_file = str(BASE_DIR / f'processed_rows_ramp_rider_{clean_date}.json')

    logger.info("=" * 70)
    logger.info("AlgoTest Delta Selector  –  START")
    logger.info(f"Input       : {input_file}")
    logger.info(f"Output      : {output_file}")
    logger.info(f"Checkpoint  : {checkpoint_file}")
    logger.info(f"Start Date  : {start_date}")
    logger.info("=" * 70)

    if reset_checkpoint and os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
        logger.info(f"Checkpoint reset ({checkpoint_file}).")

    # ── Load Excel ────────────────────────────────────────────────────────────
    df = load_confirm_sheet(input_file)
    if df.empty:
        logger.error("No rows loaded from confirm sheet. Exiting.")
        return

    # Filter for trades from start_date onwards
    if start_date:
        df = df[df['confirmation_time'] >= pd.to_datetime(start_date)].reset_index(drop=True)
        logger.info(f"Filtered {len(df)} trades from {start_date} onwards.")

    # Optimization: Sort by date and time to group trades
    # This reduces expensive calendar navigation
    df = df.sort_values(['trade_date', 'trade_time']).reset_index(drop=True)
    
    # Add unique ID for checkpointing
    df['row_id'] = df['confirmation_time'].astype(str) + "_" + df['signal_direction'].astype(str)

    processed_ids = load_processed_ids(checkpoint_file)
    
    # Optionally restrict to a single test row
    if test_row is not None:
        logger.info(f"TEST MODE: processing only row index {test_row}")
        df = df.iloc[[test_row]].reset_index(drop=True)
    else:
        # Resume from checkpoint
        initial_count = len(df)
        df = df[~df['row_id'].isin(processed_ids)].reset_index(drop=True)
        if df.empty:
            logger.info("All rows already processed. Exiting.")
            return
        if len(df) < initial_count:
            logger.info(f"Resuming from checkpoint. {len(df)} rows remaining.")

    logger.info(f"Processing {len(df)} rows...")

    # Load existing results if any (for appending)
    all_results = []
    if os.path.exists(output_file) and test_row is None:
        try:
            all_results = pd.read_excel(output_file).to_dict('records')
            logger.info(f"Loaded {len(all_results)} existing results from output file.")
        except Exception as e:
            logger.warning(f"Could not load existing results: {e}")

    # ── Launch Browser with Persistent Context ────────────────────────────────
    # This keeps you logged in and avoids bot detection
    with sync_playwright() as pw:
        logger.info(f"Launching persistent context in: {USER_DATA_DIR}")
        context = pw.chromium.launch_persistent_context(
            user_data_dir=USER_DATA_DIR,
            headless=HEADLESS,
            slow_mo=100,
            args=['--disable-blink-features=AutomationControlled', '--no-sandbox'],
            viewport={'width': 1600, 'height': 900},
            user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36'
        )
        page = context.pages[0]

        # ── Login ONCE ────────────────────────────────────────────────────────
        logged_in = login_algotest(page, phone=phone, password=password)
        if not logged_in:
            logger.critical("Login failed. Check logs/screenshots. Exiting.")
            context.close()
            return

        logger.info("Login confirmed. Starting row processing...")

        # ── Process Each Row ──────────────────────────────────────────────────
        last_date = None
        try:
            for idx, row in df.iterrows():
                row_num          = idx + 1
                confirmation_ts  = row['confirmation_time']
                signal_direction = row['signal_direction']
                trade_date       = row['trade_date']
                trade_time       = row['trade_time']
                row_id           = row['row_id']

                # Signal mapping requested by user: LONG -> PE, SHORT -> CE
                direction = str(signal_direction).upper().strip()
                if direction in ('LONG', 'BUY', 'PE', 'PUT'):
                    option_type = 'PE'
                elif direction in ('SHORT', 'SELL', 'CE', 'CALL'):
                    option_type = 'CE'
                else:
                    option_type = 'PE'

                logger.info(f"\n{'─'*60}")
                logger.info(f"Row {row_num}/{len(df)}: {confirmation_ts} | {direction} | {option_type}")

                expiry_date, _ = get_expiry_date(trade_date)
                
                base_record = {
                    'confirmation_time': confirmation_ts,
                    'signal_direction':  signal_direction,
                    'expiry':            expiry_date,
                    'target_expiry':     expiry_date,
                    'selected_expiry':   None,
                    'option_type':       option_type,
                }

                # Skip if trade_time is 15:30 or later (market is closed, e.g. 15:35)
                if trade_time >= datetime.time(15, 30):
                    logger.warning(f"Row {row_num}: Skipping trade at {trade_time} (Market closed)")
                    record = {
                        **base_record,
                        'strike_070': None, 'delta_070': None, 'premium_070': None,
                        'strike_070_above_1': None, 'delta_070_above_1': None, 'premium_070_above_1': None,
                        'strike_070_below_1': None, 'delta_070_below_1': None, 'premium_070_below_1': None,
                        'strike_030': None, 'delta_030': None, 'premium_030': None,
                        'expiry_070': None, 'expiry_030': None,
                        'strike_030_above': None, 'delta_030_above': None, 'premium_030_above': None,
                        'strike_030_below': None, 'delta_030_below': None, 'premium_030_below': None,
                        'status': 'SKIPPED',
                        'notes': f'Market closed (time {trade_time})'
                    }
                    all_results.append(record)
                    if test_row is None:
                        save_processed_id(row_id, checkpoint_file)
                        save_output(all_results, output_file)
                    continue

                success = False
                for attempt in range(1, RETRY_PER_ROW + 1):
                    try:
                        # 1. Fast Navigation: Only reload if NOT on simulator or if validation fails
                        if "/simulator" not in page.url:
                            navigate_to_simulator(page)
                        
                        # 2. Date/Time: Skip date picker if same day as last row
                        skip_date = (trade_date == last_date)
                        if not set_date_and_time(page, trade_date, trade_time, skip_calendar=skip_date):
                             # If skip failed, try again with full navigation
                             if skip_date:
                                 logger.warning("Same-day optimization failed. Retrying with full calendar...")
                                 set_date_and_time(page, trade_date, trade_time, skip_calendar=False)
                             else:
                                 raise RuntimeError("Date/time navigation failed.")

                        # 3. Expiry: Select tab
                        expiry_selected_ok = select_expiry_tab(page, expiry_date)
                        selected_expiry_ui = get_selected_expiry_label(page)
                        expected_expiry_text = expiry_date.strftime("%d %b").upper()

                        if not expiry_selected_ok:
                            logger.warning(
                                "Expiry mismatch. expected=%s selected=%s",
                                expected_expiry_text,
                                selected_expiry_ui,
                            )
                            _take_screenshot(page, f"row{row_num}_expiry_mismatch_a{attempt}")
                            continue

                        # 4. Scrape: With internal partial retries
                        chain_rows = []
                        for scrape_retry in range(2):
                            chain_rows = scrape_option_chain(page, option_type, max_retries=1)
                            if chain_rows:
                                break
                            logger.info("Partial retry: Re-scanning visible grid...")
                            page.wait_for_timeout(1000)

                        if not chain_rows:
                            logger.warning(f"No rows found for {option_type} on attempt {attempt}.")
                            _take_screenshot(page, f"row{row_num}_empty_a{attempt}")
                            continue 

                        # 5. Selection
                        sel = select_strikes_by_delta(chain_rows, option_type)
                        log_selection_summary(sel)

                        record = {
                            **base_record,
                            **sel.to_dict(),
                            'selected_expiry': expected_expiry_text,
                            'expiry_070': expiry_date if sel.strike_070 is not None else None,
                            'expiry_030': expiry_date if sel.strike_030 is not None else None,
                            'status': 'OK'
                        }
                        all_results.append(record)
                        
                        if test_row is None:
                            save_processed_id(row_id, checkpoint_file)
                            save_output(all_results, output_file)
                            
                        success = True
                        last_date = trade_date # Track successful state
                        break

                    except Exception as exc:
                        logger.warning(f"Row {row_num} attempt {attempt} failed: {exc}")
                        # Quick refresh to simulator if failed
                        page.goto("https://algotest.in/simulator")
                        page.wait_for_timeout(3000)

                if not success:
                    logger.error(f"Row {row_num} FAILED after all retries.")
                    record = {**base_record, 'status': 'ERROR', 'notes': 'Failed all attempts'}
                    all_results.append(record)
                    if test_row is None:
                        save_processed_id(row_id, checkpoint_file)
                        save_output(all_results, output_file)

                # Avoid rate-limiting
                _time.sleep(config.ROW_PAUSE_SECONDS)

        except KeyboardInterrupt:
            logger.info("Process interrupted by user. Saving progress...")
        finally:
            context.close()
            logger.info("Browser closed.")

    # ── Final Save ────────────────────────────────────────────────────────────
    save_output(all_results, output_file)
    _print_summary(all_results)


def _print_summary(results: list) -> None:
    logger = logging.getLogger('main')
    ok_count  = sum(1 for r in results if r.get('status') == 'OK')
    logger.info("=" * 70)
    logger.info(f"SUMMARY: {len(results)} total | OK={ok_count} | ERR={len(results)-ok_count}")
    logger.info("=" * 70)

def _take_screenshot(page: Page, name: str) -> None:
    try:
        Path(SHOTS_DIR).mkdir(exist_ok=True)
        ts   = _time.strftime('%H%M%S')
        page.screenshot(path=str(Path(SHOTS_DIR) / f"{name}_{ts}.png"))
    except: pass

def main():
    global HEADLESS
    setup_logging()
    parser = argparse.ArgumentParser(description='AlgoTest Delta Selector PRO')
    parser.add_argument('--input',      default=INPUT_FILE)
    parser.add_argument('--output',     default=OUTPUT_FILE)
    parser.add_argument('--start-date', default='2025-08-25', help='Start date filter (YYYY-MM-DD), default 2025-08-25')
    parser.add_argument('--phone',      default=ALGOTEST_PHONE)
    parser.add_argument('--password',   default=ALGOTEST_PASSWORD)
    parser.add_argument('--headless',   action='store_true', default=HEADLESS)
    parser.add_argument('--test-row',   type=int, default=None)
    parser.add_argument('--reset',      action='store_true', help='Reset checkpoint and start from zero')
    args = parser.parse_args()

    HEADLESS = args.headless

    run_pipeline(
        input_file  = args.input,
        output_file = args.output,
        phone       = args.phone,
        password    = args.password,
        test_row    = args.test_row,
        reset_checkpoint = args.reset,
        start_date  = args.start_date
    )

if __name__ == '__main__':
    main()
