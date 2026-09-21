import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pytz
from typing import List, Union, Set
from data_validator.config import ValidationConfig

def parse_timeframe_to_minutes(tf_str: str) -> int:
    """
    Parses a timeframe string (e.g., '1m', '5m', '1h', '2h', '1d') into minutes.
    """
    tf_str = tf_str.strip().lower()
    if tf_str.endswith("m"):
        return int(tf_str[:-1])
    elif tf_str.endswith("h"):
        return int(tf_str[:-1]) * 60
    elif tf_str.endswith("d"):
        return 1440  # 1 day = 1440 minutes
    else:
        # If just a number, assume minutes
        try:
            return int(tf_str)
        except ValueError:
            raise ValueError(f"Unsupported timeframe format: {tf_str}")

def get_trading_days(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    config: ValidationConfig
) -> List[pd.Timestamp]:
    """
    Returns all expected trading days between start_date and end_date (inclusive),
    filtering out weekends (if configured) and holidays.
    """
    # Normalize start/end dates to strip time component
    start_day = start_date.normalize()
    end_day = end_date.normalize()
    
    # Generate all days in date range
    all_days = pd.date_range(start=start_day, end=end_day, freq="D")
    
    trading_days = []
    holiday_set = {pd.to_datetime(h).normalize() for h in config.holidays}
    
    for day in all_days:
        # Check weekends
        if not config.allow_weekends and day.dayofweek >= 5:
            continue
        # Check holidays
        if day in holiday_set:
            continue
        trading_days.append(day)
        
    return trading_days

def generate_expected_timestamps(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    timeframe: str,
    config: ValidationConfig
) -> pd.DatetimeIndex:
    """
    Generates all expected candle start timestamps for the given date range and timeframe,
    using session boundaries and holiday filters. Optimized using vectorized operations.
    """
    trading_days = get_trading_days(start_date, end_date, config)
    if not trading_days:
        return pd.DatetimeIndex([])

    tf_mins = parse_timeframe_to_minutes(timeframe)
    open_h, open_m = map(int, config.market_open.split(":"))
    close_h, close_m = map(int, config.market_close.split(":"))
    
    if tf_mins >= 1440:  # Daily timeframe
        # Vectorized generation for daily
        trading_days_index = pd.DatetimeIndex(trading_days)
        # Apply hour and minute directly by adding timedelta offset
        offset = pd.to_timedelta(open_h * 60 + open_m, unit="m")
        return trading_days_index + offset
    else:
        # Intraday timeframe
        # Calculate start and end offsets from normalize date
        start_offset = pd.Timedelta(hours=open_h, minutes=open_m)
        close_offset = pd.Timedelta(hours=close_h, minutes=close_m)
        
        # Minutes inside the session
        session_duration_mins = int((close_offset - start_offset).total_seconds() / 60)
        offsets = pd.to_timedelta(np.arange(0, session_duration_mins, tf_mins), unit='m')
        
        # Convert trading days to DatetimeIndex and add start offset
        days_index = pd.DatetimeIndex(trading_days) + start_offset
        
        # Create a grid: add each offset to all days using broadcasting
        grid = days_index.values[:, None] + offsets.values[None, :]
        flat_grid = grid.ravel()
        return pd.DatetimeIndex(flat_grid)

def is_timestamp_on_grid(
    dt: pd.Timestamp,
    timeframe: str,
    config: ValidationConfig
) -> bool:
    """
    Verifies if a specific timestamp falls on the expected grid for the given timeframe.
    """
    # Check if the date is a weekend or holiday
    date_normalized = dt.normalize()
    if not config.allow_weekends and dt.dayofweek >= 5:
        return False
        
    holiday_set = {pd.to_datetime(h).normalize() for h in config.holidays}
    if date_normalized in holiday_set:
        return False
        
    tf_mins = parse_timeframe_to_minutes(timeframe)
    open_h, open_m = map(int, config.market_open.split(":"))
    close_h, close_m = map(int, config.market_close.split(":"))
    
    # Calculate minutes since market open
    minutes_since_open = (dt.hour * 60 + dt.minute) - (open_h * 60 + open_m)
    
    if tf_mins >= 1440:  # Daily
        # Daily candle must be exactly on market open time
        return dt.hour == open_h and dt.minute == open_m
    else:
        # Intraday
        if minutes_since_open < 0:
            return False
            
        # Must be within session hours (before market close)
        session_close_dt = dt.replace(hour=close_h, minute=close_m, second=0, microsecond=0)
        if dt >= session_close_dt:
            return False
            
        # Must be on a multiple of timeframe minutes from open
        return minutes_since_open % tf_mins == 0
