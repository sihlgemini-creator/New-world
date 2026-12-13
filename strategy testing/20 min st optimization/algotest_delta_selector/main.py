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

SELL_TARGET = config.TARGET_SELL_DELTA     # 0.35
BUY_TARGET  = config.TARGET_BUY_DELTA      # 0.15
DIR_MAP     = config.DIRECTION_TO_OPTION_TYPE   # BUY -> PE, SELL -> CE

PROCESSING_LOG_XLSX = str(BASE_DIR / 'Processing_Log.xlsx')
SUMMARY_TXT         = str(BASE_DIR / 'Summary_Report.txt')

# Output schema (spec section 8)
OUTPUT_COLUMNS = [
    'Signal_ID', 'Signal_Date', 'Signal_Time', 'Signal_Direction',
    'Confirmation_Time', 'Execution_Time', 'Execution_Type',
    'Signal_Open', 'Signal_High', 'Signal_Low', 'Signal_Close',
    'Underlying', 'Option_Type', 'Expiry_Date', 'Historical_Spot',
    'Selected_Option_Chain_Time',
    'SELL_Strike', 'SELL_Delta', 'SELL_Target_Delta', 'SELL_Delta_Deviation',
    'SELL_Premium', 'SELL_Action',
    'BUY_Strike', 'BUY_Delta', 'BUY_Target_Delta', 'BUY_Delta_Deviation',
    'BUY_Premium', 'BUY_Action',
    'Spread_Credit', 'Strike_Difference', 'Lot_Size', 'Number_Of_Lots',
    'Total_Quantity', 'Processing_Status', 'Error_Message',
]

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

def load_processed_ids():
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, 'r') as f:
                return set(json.load(f))
        except Exception:
            return set()
    return set()

def save_processed_id(row_id):
    processed = list(load_processed_ids())
    processed.append(row_id)
    with open(CHECKPOINT_FILE, 'w') as f:
        json.dump(processed, f)


# ── Page readers ──────────────────────────────────────────────────────────────

def read_lot_size_and_spot(page: Page):
    """Read 'NIFTY (Lot size: 65)' label and the spot value below it."""
    try:
        res = page.evaluate(
            """() => {
                const els = Array.from(document.querySelectorAll('div,span,p,button'));
                for (const el of els) {
                    const t = (el.innerText || '').trim();
                    const m = t.match(/^(NIFTY)[^(]*\\(Lot size:\\s*(\\d+)\\)/i);
                    if (m) {
                        let parent = el.parentElement;
                        let spot = null;
                        if (parent) {
                            const pm = (parent.innerText || '').match(/(\\d{4,6}(?:\\.\\d{1,2})?)/);
                            if (pm) spot = parseFloat(pm[1]);
                        }
                        return { lot: parseInt(m[2], 10), spot };
                    }
                }
                return null;
            }"""
        )
        if res:
            return res.get('lot'), res.get('spot')
    except Exception:
        pass
    return None, None


def read_toolbar_time(page: Page) -> str | None:
    try:
        from navigation import _read_toolbar_state
        state = _read_toolbar_state(page)
        return state.get('timeText')
    except Exception:
        return None


# ── Record builders ───────────────────────────────────────────────────────────

def base_record(row, expiry_date, option_type) -> dict:
    ts = row['confirmation_time']
    rec = {c: None for c in OUTPUT_COLUMNS}
    rec.update({
        'Signal_ID':        f"SIG_{row.name + 1:05d}" if hasattr(row, 'name') else None,
        'Signal_Date':      ts.date().isoformat(),
        'Signal_Time':      ts.strftime('%H:%M:%S'),
        'Signal_Direction': str(row['signal_direction']).upper().strip(),
        'Confirmation_Time': ts,
        'Execution_Time':   ts,          # input file has no execution_time; confirmation_time is the entry
        'Underlying':       'NIFTY',
        'Option_Type':      option_type,
        'Expiry_Date':      expiry_date.isoformat() if expiry_date else None,
        'SELL_Target_Delta': SELL_TARGET,
        'BUY_Target_Delta':  BUY_TARGET,
        'SELL_Action':      'SELL',
        'BUY_Action':       'BUY',
        'Number_Of_Lots':   1,
    })
    return rec


def fill_legs(rec: dict, sel, lot_size, spot, chain_time) -> dict:
    rec['Historical_Spot'] = spot
    rec['Selected_Option_Chain_Time'] = chain_time
    rec['Lot_Size'] = lot_size
    rec['Total_Quantity'] = lot_size if lot_size else None
    if sel.sell_strike is not None:
        rec['SELL_Strike'] = sel.sell_strike
        rec['SELL_Delta'] = sel.sell_delta
        rec['SELL_Delta_Deviation'] = round(abs(abs(sel.sell_delta) - SELL_TARGET), 4)
        rec['SELL_Premium'] = sel.sell_premium
    if sel.buy_strike is not None:
        rec['BUY_Strike'] = sel.buy_strike
        rec['BUY_Delta'] = sel.buy_delta
        rec['BUY_Delta_Deviation'] = round(abs(abs(sel.buy_delta) - BUY_TARGET), 4)
        rec['BUY_Premium'] = sel.buy_premium
    if rec['SELL_Strike'] is not None and rec['BUY_Strike'] is not None:
        rec['Strike_Difference'] = abs(rec['SELL_Strike'] - rec['BUY_Strike'])
    if rec['SELL_Premium'] is not None and rec['BUY_Premium'] is not None:
        rec['Spread_Credit'] = round(rec['SELL_Premium'] - rec['BUY_Premium'], 2)
    return rec


# ── Main Pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(input_file: str, output_file: str,
                 phone: str, password: str,
                 test_row: int = None, limit: int = None,
                 reset_checkpoint: bool = False) -> None:
    logger = logging.getLogger('main')
    logger.info("=" * 70)
    logger.info("AlgoTest Delta Selector (0.35/0.15, BUY->PE / SELL->CE)  –  START")
    logger.info(f"Input  : {input_file}")
    logger.info(f"Output : {output_file}")
    logger.info("=" * 70)

    if reset_checkpoint and os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        logger.info("Checkpoint reset.")

    # ── Load Excel ────────────────────────────────────────────────────────────
    df = load_confirm_sheet(input_file, start_date=getattr(config, 'START_DATE', None))
    if df.empty:
        logger.error("No rows loaded from confirm sheet. Exiting.")
        return

    # Optimization: Sort by date and time to group trades
    # This reduces expensive calendar navigation
    df = df.sort_values(['trade_date', 'trade_time']).reset_index(drop=True)

    # Add unique ID for checkpointing
    df['row_id'] = df['confirmation_time'].astype(str) + "_" + df['signal_direction'].astype(str)

    processed_ids = load_processed_ids()

    # Optionally restrict to a single test row / first N rows
    if test_row is not None:
        logger.info(f"TEST MODE: processing only row index {test_row}")
        df = df.iloc[[test_row]].reset_index(drop=True)
    elif limit is not None:
        logger.info(f"TEST MODE: processing first {limit} rows")
        df = df.head(limit).reset_index(drop=True)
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

                # Signal mapping (new spec): BUY -> PE credit spread, SELL -> CE credit spread
                direction = str(signal_direction).upper().strip()
                option_type = DIR_MAP.get(direction)
                if option_type is None:
                    option_type = 'PE' if ('BUY' in direction or 'LONG' in direction) else 'CE'

                logger.info(f"\n{'─'*60}")
                logger.info(f"Row {row_num}/{len(df)}: {confirmation_ts} | {direction} | {option_type}")

                expiry_date, _ = get_expiry_date(trade_date)

                rec = base_record(row, expiry_date, option_type)

                # Skip if trade_time is 15:30 or later (market is closed)
                if trade_time >= datetime.time(15, 30):
                    logger.warning(f"Row {row_num}: Skipping trade at {trade_time} (Market closed)")
                    rec['Processing_Status'] = 'SKIPPED'
                    rec['Error_Message'] = f'Market closed (time {trade_time})'
                    all_results.append(rec)
                    if test_row is None:
                        save_processed_id(row_id)
                        save_output(all_results, output_file)
                    continue

                success = False
                for attempt in range(1, RETRY_PER_ROW + 1):
                    try:
                        # 1. Fast Navigation: Only reload if NOT on simulator
                        if "/simulator" not in page.url:
                            navigate_to_simulator(page)

                        # 2. Date/Time: Skip date picker if same day as last row
                        skip_date = (trade_date == last_date)
                        if not set_date_and_time(page, trade_date, trade_time, skip_calendar=skip_date):
                            if skip_date:
                                logger.warning("Same-day optimization failed. Retrying with full calendar...")
                                set_date_and_time(page, trade_date, trade_time, skip_calendar=False)
                            else:
                                raise RuntimeError("Date/time navigation failed.")

                        # 3. Expiry: Select tab
                        expiry_selected_ok = select_expiry_tab(page, expiry_date)
                        selected_expiry_ui = get_selected_expiry_label(page)
                        rec['Expiry_Date'] = selected_expiry_ui or rec['Expiry_Date']

                        if not expiry_selected_ok:
                            logger.warning(
                                "Expiry mismatch. expected=%s selected=%s",
                                expiry_date.strftime("%d %b").upper(),
                                selected_expiry_ui,
                            )
                            _take_screenshot(page, f"row{row_num}_expiry_mismatch_a{attempt}")
                            continue

                        # 4. Scrape: nearest-to-target 0.35 / 0.15 rows
                        chain_rows = []
                        for scrape_retry in range(2):
                            chain_rows = scrape_option_chain(
                                page, option_type,
                                sell_target=SELL_TARGET, buy_target=BUY_TARGET,
                                max_retries=1)
                            if chain_rows:
                                break
                            logger.info("Partial retry: Re-scanning visible grid...")
                            page.wait_for_timeout(1000)

                        if not chain_rows or chain_rows[0] is None:
                            logger.warning(f"No rows found for {option_type} on attempt {attempt}.")
                            _take_screenshot(page, f"row{row_num}_empty_a{attempt}")
                            continue

                        # 5. Selection
                        sel = select_strikes_by_delta(chain_rows, option_type,
                                                      SELL_TARGET, BUY_TARGET)
                        log_selection_summary(sel, SELL_TARGET, BUY_TARGET)

                        lot_size, spot = read_lot_size_and_spot(page)
                        chain_time = read_toolbar_time(page)
                        rec = fill_legs(rec, sel, lot_size, spot, chain_time)
                        if sel.notes:
                            rec['Error_Message'] = sel.notes.strip()
                        rec['Processing_Status'] = 'OK' if sel.is_complete() else 'DATA_UNAVAILABLE'
                        all_results.append(rec)

                        if test_row is None:
                            save_processed_id(row_id)
                            save_output(all_results, output_file)

                        success = True
                        last_date = trade_date
                        break

                    except Exception as exc:
                        logger.warning(f"Row {row_num} attempt {attempt} failed: {exc}")
                        page.goto("https://algotest.in/simulator")
                        page.wait_for_timeout(3000)

                if not success:
                    logger.error(f"Row {row_num} FAILED after all retries.")
                    rec['Processing_Status'] = 'ERROR'
                    rec['Error_Message'] = 'Failed all attempts'
                    all_results.append(rec)
                    if test_row is None:
                        save_processed_id(row_id)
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
    _write_reports(all_results, len(df))


def _write_reports(results: list, total_rows: int) -> None:
    logger = logging.getLogger('main')
    res = pd.DataFrame(results) if results else pd.DataFrame(columns=OUTPUT_COLUMNS)

    # Processing log
    try:
        log_cols = [c for c in ['Signal_ID', 'Confirmation_Time', 'Signal_Direction',
                                'Processing_Status', 'Error_Message'] if c in res.columns]
        res[log_cols].to_excel(PROCESSING_LOG_XLSX, index=False)
    except Exception as e:
        logger.warning(f"Could not write processing log: {e}")

    ok   = res[res['Processing_Status'] == 'OK'] if len(res) else res
    err  = res[res['Processing_Status'] == 'ERROR'] if len(res) else res
    unav = res[res['Processing_Status'] == 'DATA_UNAVAILABLE'] if len(res) else res
    skip = res[res['Processing_Status'] == 'SKIPPED'] if len(res) else res

    def avg(col):
        v = pd.to_numeric(ok[col], errors='coerce').dropna().abs() if len(ok) else pd.Series(dtype=float)
        return round(float(v.mean()), 4) if len(v) else None

    lines = [
        "ALGOTEST DELTA SIGNAL PROCESSING - SUMMARY",
        "=" * 50,
        f"Total signals processed this run: {len(res)}",
        f"Total BUY signals:                {int((res['Signal_Direction'] == 'BUY').sum()) if len(res) else 0}",
        f"Total SELL signals:               {int((res['Signal_Direction'] == 'SELL').sum()) if len(res) else 0}",
        f"Successfully processed:           {len(ok)}",
        f"Failed signals:                   {len(err)}",
        f"Unavailable historical chains:    {len(unav)}",
        f"Skipped (market closed):          {len(skip)}",
        f"Average SELL delta:               {avg('SELL_Delta')}",
        f"Average BUY delta:                {avg('BUY_Delta')}",
        f"Average spread credit:            {avg('Spread_Credit')}",
        f"Number of PE spreads (BUY sig):   {int((ok['Option_Type'] == 'PE').sum()) if len(ok) else 0}",
        f"Number of CE spreads (SELL sig):  {int((ok['Option_Type'] == 'CE').sum()) if len(ok) else 0}",
    ]
    Path(SUMMARY_TXT).write_text("\n".join(lines), encoding='utf-8')
    logger.info("\n" + "\n".join(lines))


def _take_screenshot(page: Page, name: str) -> None:
    try:
        Path(SHOTS_DIR).mkdir(exist_ok=True)
        ts   = _time.strftime('%H%M%S')
        page.screenshot(path=str(Path(SHOTS_DIR) / f"{name}_{ts}.png"))
    except Exception:
        pass

def main():
    global HEADLESS
    setup_logging()
    parser = argparse.ArgumentParser(description='AlgoTest Delta Selector (0.35/0.15 spec)')
    parser.add_argument('--input',    default=INPUT_FILE)
    parser.add_argument('--output',   default=OUTPUT_FILE)
    parser.add_argument('--phone',    default=ALGOTEST_PHONE)
    parser.add_argument('--password', default=ALGOTEST_PASSWORD)
    parser.add_argument('--headless', action='store_true', default=HEADLESS)
    parser.add_argument('--test-row', type=int, default=None)
    parser.add_argument('--limit',    type=int, default=None, help='Process only first N rows')
    parser.add_argument('--reset',    action='store_true', help='Reset checkpoint and start from zero')
    args = parser.parse_args()

    HEADLESS = args.headless

    run_pipeline(
        input_file  = args.input,
        output_file = args.output,
        phone       = args.phone,
        password    = args.password,
        test_row    = args.test_row,
        limit       = args.limit,
        reset_checkpoint = args.reset
    )

if __name__ == '__main__':
    main()
