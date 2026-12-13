"""
excel_handler.py
----------------
Reads the 'confirm' sheet from the input Excel.
Writes the final delta-selected output Excel.
"""

import pandas as pd
import datetime
import time
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_confirm_sheet(excel_path: str, start_date: str = None) -> pd.DataFrame:
    """
    Load the input sheet (prioritising Sheet1 or confirm).
    Expected columns: confirmation_time, signal_direction (or signal)
    Returns a clean DataFrame with proper dtypes.
    """
    logger.info(f"Loading sheet from: {excel_path}")
    try:
        xl = pd.ExcelFile(excel_path)
        sheet_to_use = None
        for s in ['Sheet1', 'confirm', 'Sheet2']:
            if s in xl.sheet_names:
                sheet_to_use = s
                break
        if sheet_to_use is None:
            sheet_to_use = 0
    except Exception:
        sheet_to_use = 0

    logger.info(f"Using sheet: '{sheet_to_use}'")
    df = pd.read_excel(excel_path, sheet_name=sheet_to_use)

    # Normalise column names
    df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]

    if 'signal_direction' not in df.columns and 'signal' in df.columns:
        df['signal_direction'] = df['signal']

    if 'confirmation_time' not in df.columns and 'date' in df.columns and 'time' in df.columns:
        df['confirmation_time'] = pd.to_datetime(df['date'].astype(str) + ' ' + df['time'].astype(str), errors='coerce')
    else:
        df['confirmation_time'] = pd.to_datetime(df['confirmation_time'], errors='coerce')

    df = df.dropna(subset=['confirmation_time', 'signal_direction']).copy()
    df['signal_direction'] = df['signal_direction'].str.strip().str.upper()

    if start_date:
        df = df[df['confirmation_time'] >= pd.to_datetime(start_date)].copy()

    # Derive date/time parts for downstream use
    df['trade_date'] = df['confirmation_time'].dt.date
    df['trade_time'] = df['confirmation_time'].dt.time
    df = df.reset_index(drop=True)

    logger.info(f"Loaded {len(df)} rows. Date range: {df['confirmation_time'].min()} → {df['confirmation_time'].max()}")
    logger.info(f"Directions: {df['signal_direction'].value_counts().to_dict()}")
    return df


def save_output(results: list, output_path: str) -> None:
    """
    Save list of result dicts to Excel with professional formatting.

    Output columns:
      confirmation_time | signal_direction | expiry | target_expiry | selected_expiry | option_type
      strike_040 | delta_040 | premium_040
      strike_020 | delta_020 | premium_020
      status | notes
    """
    if not results:
        logger.warning("No results to save.")
        return

    df = pd.DataFrame(results)

    ordered_cols = [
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
    # Add any extra columns at the end
    extra = [c for c in df.columns if c not in ordered_cols]
    final_cols = [c for c in ordered_cols if c in df.columns] + extra
    df = df[final_cols]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    saved = False
    for save_attempt in range(5):
        try:
            with pd.ExcelWriter(output_path, engine='xlsxwriter') as writer:
                df.to_excel(writer, sheet_name='Delta_Selection', index=False)
                _apply_format(writer, df, 'Delta_Selection')
            logger.info(f"Output saved → {output_path}  ({len(df)} rows)")
            saved = True
            break
        except PermissionError:
            logger.warning(f"Excel file is locked (is {output_path} open in Excel?). Retrying in 1s ({save_attempt+1}/5)...")
            time.sleep(1.0)
        except Exception as e:
            logger.warning(f"Could not save to {output_path}: {e}")
            break

    if not saved:
        fallback_path = str(output_path).replace('.xlsx', '_backup.xlsx')
        try:
            with pd.ExcelWriter(fallback_path, engine='xlsxwriter') as writer:
                df.to_excel(writer, sheet_name='Delta_Selection', index=False)
                _apply_format(writer, df, 'Delta_Selection')
            logger.info(f"Output saved to fallback → {fallback_path}  ({len(df)} rows)")
        except Exception as e:
            logger.error(f"Fallback save also failed: {e}")


def _apply_format(writer, df: pd.DataFrame, sheet_name: str) -> None:
    """Apply professional formatting: bold header, auto-width columns."""
    wb  = writer.book
    ws  = writer.sheets[sheet_name]

    hdr_fmt = wb.add_format({
        'bold': True, 'bg_color': '#1F4E79', 'font_color': '#FFFFFF',
        'border': 1, 'align': 'center', 'valign': 'vcenter',
    })
    ok_fmt  = wb.add_format({'bg_color': '#E2EFDA', 'border': 1})
    err_fmt = wb.add_format({'bg_color': '#FCE4D6', 'border': 1})

    for col_num, col_name in enumerate(df.columns):
        ws.write(0, col_num, col_name, hdr_fmt)
        series = df[col_name].dropna().astype(str)
        col_w  = max(series.map(len).max() if not series.empty else 0, len(col_name)) + 3
        ws.set_column(col_num, col_num, col_w)

    # Colour rows by status
    status_field = 'Processing_Status' if 'Processing_Status' in df.columns else 'status'
    if status_field in df.columns:
        status_col = df.columns.tolist().index(status_field)
        for row_num, val in enumerate(df[status_field], start=1):
            fmt = ok_fmt if str(val).upper() == 'OK' else err_fmt
            ws.set_row(row_num, None, fmt)
