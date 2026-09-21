import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pytz

def resample_session_anchored(
    df: pd.DataFrame,
    timeframe_minutes: int,
    market_open: str = "09:15",
    market_close: str = "15:30",
    partial_bar_mode: str = "KEEP"
) -> pd.DataFrame:
    """
    Resamples a 5-minute OHLCV DataFrame to a higher timeframe, session-anchored at market_open.
    Resets at the beginning of each trading day (no overnight carry-over).
    
    Parameters:
        df: pd.DataFrame with DatetimeIndex (local or naive local to Asia/Kolkata)
        timeframe_minutes: int, duration of target timeframe in minutes
        market_open: str, "HH:MM" session open
        market_close: str, "HH:MM" session close
        partial_bar_mode: str, "KEEP" or "DROP" the shortened EOD partial bar
    """
    if df.empty:
        empty_df = pd.DataFrame(columns=['Open', 'High', 'Low', 'Close', 'Volume', 'Expected_Candle_End', 'Is_Closed'])
        empty_df.index.name = 'Datetime'
        return empty_df

    # Copy and ensure timezone is native local (Asia/Kolkata representation)
    df = df.copy()
    if df.index.tz is not None:
        df.index = df.index.tz_convert('Asia/Kolkata').tz_localize(None)

    # Standardize columns to capitalized form
    col_mapping = {col.lower(): col for col in df.columns}
    for standard_col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        mapped = col_mapping.get(standard_col.lower())
        if mapped and mapped != standard_col:
            df.rename(columns={mapped: standard_col}, inplace=True)
            
    # Check if necessary columns exist
    missing_cols = [c for c in ['Open', 'High', 'Low', 'Close', 'Volume'] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"DataFrame is missing required columns: {missing_cols}")

    # Keep only standard columns
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]

    # Filter weekdays
    df = df[df.index.dayofweek < 5]

    # Filter market hours (excluding 15:30+ candles which are post-market)
    df = df.between_time(market_open, "15:29")
    if df.empty:
        empty_df = pd.DataFrame(columns=['Open', 'High', 'Low', 'Close', 'Volume', 'Expected_Candle_End', 'Is_Closed'])
        empty_df.index.name = 'Datetime'
        return empty_df

    # Extract components for vectorization / grouping
    dates = df.index.normalize()
    hours = df.index.hour
    minutes = df.index.minute

    # Parse market open and close times
    open_h, open_m = map(int, market_open.split(":"))
    close_h, close_m = map(int, market_close.split(":"))
    
    # Calculate minutes since market open
    minutes_since_open = (hours * 60 + minutes) - (open_h * 60 + open_m)
    
    # Calculate bin number for each candle
    bin_number = minutes_since_open // timeframe_minutes

    # Group by trading date and bin number
    grouped = df.groupby([dates, bin_number]).agg(
        Open=('Open', 'first'),
        High=('High', 'max'),
        Low=('Low', 'min'),
        Close=('Close', 'last'),
        Volume=('Volume', 'sum')
    )

    trading_dates = grouped.index.get_level_values(0)
    bin_numbers = grouped.index.get_level_values(1)

    # Vectorized Datetime calculations
    candle_starts = trading_dates + pd.to_timedelta(open_h * 60 + open_m + bin_numbers * timeframe_minutes, unit='m')
    candle_ends = candle_starts + pd.to_timedelta(timeframe_minutes, unit='m')
    session_closes = trading_dates + pd.to_timedelta(close_h * 60 + close_m, unit='m')

    is_partial = candle_ends > session_closes

    if partial_bar_mode == "DROP":
        keep_mask = ~is_partial
        grouped = grouped[keep_mask]
        candle_starts = candle_starts[keep_mask]
        candle_ends = candle_ends[keep_mask]
        session_closes = session_closes[keep_mask]
        is_partial = is_partial[keep_mask]

    expected_candle_ends = np.minimum(candle_ends, session_closes)
    
    kolkata_tz = pytz.timezone('Asia/Kolkata')
    now_local = datetime.now(kolkata_tz).replace(tzinfo=None)
    is_closed = now_local >= expected_candle_ends

    grouped.index = candle_starts
    grouped.index.name = 'Datetime'
    grouped['Expected_Candle_End'] = expected_candle_ends
    grouped['Is_Closed'] = is_closed
    grouped.sort_index(inplace=True)
    
    return grouped

def validate_resampled_data(df: pd.DataFrame, timeframe_minutes: int) -> bool:
    """
    Validates the resampled DataFrame according to quality and mathematical rules.
    Returns True if valid, raises ValueError if invalid.
    """
    if df.empty:
        return True

    # 1. Datetime is sorted
    if not df.index.is_monotonic_increasing:
        raise ValueError("Datetime index is not chronologically sorted.")

    # 2. Datetime is unique (no duplicate index values)
    if not df.index.is_unique:
        raise ValueError("Datetime index contains duplicate timestamps.")

    # 3. Open/High/Low/Close is valid (non-null)
    for col in ['Open', 'High', 'Low', 'Close']:
        if df[col].isnull().any():
            raise ValueError(f"{col} column contains null values.")
        # Ensure price is positive
        if (df[col] <= 0).any():
            raise ValueError(f"{col} column contains zero or negative values.")

    # 4. High/Low validation
    if (df['High'] < df['Open']).any():
        raise ValueError("High is less than Open in one or more candles.")
    if (df['High'] < df['Close']).any():
        raise ValueError("High is less than Close in one or more candles.")
    if (df['Low'] > df['Open']).any():
        raise ValueError("Low is greater than Open in one or more candles.")
    if (df['Low'] > df['Close']).any():
        raise ValueError("Low is greater than Close in one or more candles.")

    # 5. Volume validation
    if df['Volume'].isnull().any():
        raise ValueError("Volume column contains null values.")
    if (df['Volume'] < 0).any():
        raise ValueError("Volume column contains negative values.")

    # 6. Anchoring validation: Every candle starts at a mathematically valid 09:15-anchored boundary.
    for dt in df.index:
        minutes_since_open = (dt.hour * 60 + dt.minute) - (9 * 60 + 15)
        if minutes_since_open < 0:
            raise ValueError(f"Candle start time {dt} is before market open 09:15.")
        if minutes_since_open % timeframe_minutes != 0:
            raise ValueError(f"Candle start time {dt} is not on a valid {timeframe_minutes}-minute boundary from 09:15.")

    return True
