from __future__ import annotations

import logging
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("MergeTradesRegimes")

TRADES_FILE = PROJECT_ROOT / "2019-26 option backtest proper.xlsx"
REGIMES_FILE = PROJECT_ROOT / "nifty_15m_hmm_regimes.xlsx"
OUTPUT_FILE = PROJECT_ROOT / "2019-26 option backtest proper_WITH_REGIMES.xlsx"


def main():
    if not TRADES_FILE.exists():
        log.error(f"Trades file {TRADES_FILE} not found.")
        return
    if not REGIMES_FILE.exists():
        log.error(f"Regimes file {REGIMES_FILE} not found.")
        return

    log.info("Loading HMM Regimes...")
    df_regimes = pd.read_excel(REGIMES_FILE)
    
    # Standardize column names
    df_regimes.columns = [c.strip().lower() for c in df_regimes.columns]
    if 'datetime' not in df_regimes.columns or 'regime' not in df_regimes.columns:
        log.error("Regimes sheet must contain 'datetime' and 'regime' columns.")
        return
        
    df_regimes['datetime'] = pd.to_datetime(df_regimes['datetime'])
    # Sort for merge_asof
    df_regimes.sort_values('datetime', inplace=True)

    log.info(f"Loading workbook: {TRADES_FILE}")
    xl = pd.ExcelFile(TRADES_FILE)
    sheet_names = xl.sheet_names
    
    # We will write all sheets back to a new workbook
    with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
        for sheet_name in sheet_names:
            log.info(f"Processing sheet: {sheet_name}")
            df_trades = xl.parse(sheet_name)
            
            # Check if required columns exist in the sheet
            has_date_time = 'Date' in df_trades.columns and 'EntryTime' in df_trades.columns
            if not has_date_time:
                log.info(f"  Skipping HMM merge for sheet '{sheet_name}' (missing 'Date' or 'EntryTime'). Copying as-is.")
                df_trades.to_excel(writer, sheet_name=sheet_name, index=False)
                continue
                
            # Create a temporary unique index to restore sorting after merge_asof
            df_trades = df_trades.reset_index().rename(columns={'index': '_orig_sort_index'})
            
            # Combine Date and EntryTime
            # Handle possible string/datetime formatting issues
            dates = pd.to_datetime(df_trades['Date']).dt.date.astype(str)
            times = df_trades['EntryTime'].astype(str)
            
            df_trades['_entry_datetime'] = pd.to_datetime(dates + ' ' + times, errors='coerce')
            
            # If entry datetime couldn't be parsed, log warning
            na_count = df_trades['_entry_datetime'].isna().sum()
            if na_count > 0:
                log.warning(f"  Could not parse datetime for {na_count} rows in sheet '{sheet_name}'")
                
            # The latest completed candle available at trade entry time must satisfy:
            # C_start <= entry_datetime - 15 minutes
            df_trades['_lookup_datetime'] = df_trades['_entry_datetime'] - pd.Timedelta(minutes=15)
            
            # Sort trades by lookup datetime for merge_asof
            df_trades.sort_values('_lookup_datetime', inplace=True)
            
            # Perform merge_asof to find latest completed candle start time
            # we only merge the 'regime' column
            df_merged = pd.merge_asof(
                df_trades,
                df_regimes[['datetime', 'regime']],
                left_on='_lookup_datetime',
                right_on='datetime',
                direction='backward'
            )
            
            # Rename the matched datetime column to clear things up if needed (we'll drop it to avoid confusion)
            df_merged.drop(columns=['datetime', '_lookup_datetime', '_entry_datetime'], inplace=True, errors='ignore')
            
            # Restore the original order of trades
            df_merged.sort_values('_orig_sort_index', inplace=True)
            df_merged.drop(columns=['_orig_sort_index'], inplace=True)
            
            # Move the 'regime' column to a convenient place, e.g. right after EntryTime or at the end
            if 'regime' in df_merged.columns:
                # Place right after EntryTime if possible
                cols = list(df_merged.columns)
                if 'EntryTime' in cols:
                    idx = cols.index('EntryTime')
                    cols.remove('regime')
                    cols.insert(idx + 1, 'regime')
                    df_merged = df_merged[cols]
                    
            # Save sheet
            df_merged.to_excel(writer, sheet_name=sheet_name, index=False)
            log.info(f"  Successfully processed and wrote sheet '{sheet_name}' with {len(df_merged)} rows.")

    log.info(f"Saved merged workbook to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
