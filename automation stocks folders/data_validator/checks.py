import pandas as pd
import numpy as np
from typing import List, Dict, Any
from data_validator.config import ValidationConfig
from data_validator.calendar import is_timestamp_on_grid, parse_timeframe_to_minutes, generate_expected_timestamps, get_trading_days

def check_duplicates(df: pd.DataFrame, symbol: str, timeframe: str) -> List[Dict[str, Any]]:
    """Detects duplicate timestamps in the DataFrame index."""
    if df.empty:
        return []
    
    dup_mask = df.index.duplicated(keep=False)
    if not dup_mask.any():
        return []
        
    # Get subset of index that has duplicates
    dup_index = df.index[dup_mask]
    counts = dup_index.value_counts()
    
    reports = []
    for ts, count in counts.items():
        reports.append({
            "Stock": symbol,
            "Timeframe": timeframe,
            "Duplicate timestamp": str(ts),
            "Number of duplicates": int(count)
        })
        
    return reports

def check_missing(
    df: pd.DataFrame, 
    symbol: str, 
    timeframe: str, 
    config: ValidationConfig,
    expected_timestamps: pd.DatetimeIndex
) -> List[Dict[str, Any]]:
    """Detects missing candles by comparing actual index with expected calendar index."""
    if expected_timestamps.empty:
        return []
        
    if df.empty:
        # Every expected timestamp is missing
        reports = []
        capping_limit = 1000
        is_capped = len(expected_timestamps) > capping_limit
        ts_to_process = expected_timestamps[:capping_limit] if is_capped else expected_timestamps
        
        for i, ts in enumerate(ts_to_process):
            prev_ts = expected_timestamps[i-1] if i > 0 else "N/A"
            next_ts = expected_timestamps[i+1] if i < len(expected_timestamps)-1 else "N/A"
            reports.append({
                "Stock": symbol,
                "Timeframe": timeframe,
                "Previous candle": str(prev_ts),
                "Missing timestamp": str(ts),
                "Next candle": str(next_ts)
            })
            
        if is_capped:
            reports.append({
                "Stock": symbol,
                "Timeframe": timeframe,
                "Previous candle": "...",
                "Missing timestamp": f"... AND {len(expected_timestamps) - capping_limit} MORE MISSING CANDLES (TRUNCATED FOR REPORT STABILITY)",
                "Next candle": "..."
            })
        return reports

    # Find timestamps present in expected but not in actual
    missing_ts = expected_timestamps.difference(df.index)
    if missing_ts.empty:
        return []
        
    reports = []
    actual_index = df.index.sort_values()
    
    # Cap missing candle reports to prevent memory and CPU footprint bloat
    capping_limit = 1000
    is_capped = len(missing_ts) > capping_limit
    ts_to_process = missing_ts[:capping_limit] if is_capped else missing_ts
    
    for ts in ts_to_process:
        # Search sorted to find adjacent candles in actual dataset
        idx = actual_index.searchsorted(ts)
        prev_ts = actual_index[idx - 1] if idx > 0 else "N/A"
        next_ts = actual_index[idx] if idx < len(actual_index) else "N/A"
        
        reports.append({
            "Stock": symbol,
            "Timeframe": timeframe,
            "Previous candle": str(prev_ts),
            "Missing timestamp": str(ts),
            "Next candle": str(next_ts)
        })
        
    if is_capped:
        reports.append({
            "Stock": symbol,
            "Timeframe": timeframe,
            "Previous candle": "...",
            "Missing timestamp": f"... AND {len(missing_ts) - capping_limit} MORE MISSING CANDLES (TRUNCATED FOR REPORT STABILITY)",
            "Next candle": "..."
        })
        
    return reports

def check_timestamp_order(df: pd.DataFrame, symbol: str, timeframe: str) -> List[Dict[str, Any]]:
    """Verifies that timestamps are strictly increasing (no reversed or unordered rows) using vectorized checks."""
    if len(df) <= 1:
        return []
        
    # Check if index is monotonic increasing (compiled C-speed check)
    if df.index.is_monotonic_increasing:
        return []
        
    reports = []
    idx = df.index
    
    for i in range(1, len(idx)):
        if idx[i] < idx[i-1]:
            reports.append({
                "Stock": symbol,
                "Timeframe": timeframe,
                "Timestamp": str(idx[i]),
                "Previous timestamp": str(idx[i-1]),
                "Error Type": "Reversed Timestamp"
            })
            
    return reports

def check_timeframe_consistency(
    df: pd.DataFrame, 
    symbol: str, 
    timeframe: str, 
    config: ValidationConfig
) -> List[Dict[str, Any]]:
    """Verifies that every timestamp belongs to the correct grid configuration using vectorized checks."""
    if df.empty:
        return []
        
    # 1. Check weekends (if not allowed)
    if not config.allow_weekends:
        is_weekend = df.index.dayofweek >= 5
    else:
        is_weekend = pd.Series(False, index=df.index)
        
    # 2. Check holidays
    holiday_set = {pd.to_datetime(h).normalize() for h in config.holidays}
    is_holiday = df.index.normalize().isin(holiday_set)
    
    # 3. Timeframe grid check
    tf_mins = parse_timeframe_to_minutes(timeframe)
    open_h, open_m = map(int, config.market_open.split(":"))
    close_h, close_m = map(int, config.market_close.split(":"))
    
    # Calculate minutes since open for all rows
    minutes_since_open = (df.index.hour * 60 + df.index.minute) - (open_h * 60 + open_m)
    
    if tf_mins >= 1440:  # Daily
        is_correct_time = (df.index.hour == open_h) & (df.index.minute == open_m)
    else:
        # Intraday
        is_after_open = minutes_since_open >= 0
        is_before_close = (df.index.hour * 60 + df.index.minute) < (close_h * 60 + close_m)
        is_multiple = (minutes_since_open % tf_mins) == 0
        is_correct_time = is_after_open & is_before_close & is_multiple
        
    # Combine conditions: on grid means NOT weekend, NOT holiday, and is_correct_time
    on_grid = (~is_weekend) & (~is_holiday) & is_correct_time
    
    # Get all indices that are NOT on grid
    invalid_mask = ~on_grid
    if not invalid_mask.any():
        return []
        
    failed_rows = df[invalid_mask]
    reports = []
    
    for ts in failed_rows.index:
        reports.append({
            "Stock": symbol,
            "Timeframe": timeframe,
            "Invalid timestamp": str(ts),
            "Error Type": "Incorrect Grid Alignment"
        })
        
    return reports

def check_ohlc_validation(df: pd.DataFrame, symbol: str, timeframe: str) -> List[Dict[str, Any]]:
    """Checks mathematical OHLC relationship constraints and non-zero prices."""
    if df.empty:
        return []
        
    # Standardize column casing for internal checks
    col_mapping = {col.lower(): col for col in df.columns}
    cols = {name: col_mapping.get(name.lower(), name) for name in ["open", "high", "low", "close"]}
    
    # Check if columns exist
    for col_key, col_val in cols.items():
        if col_val not in df.columns:
            # Missing columns handled by NaN/Null check, skip here
            return []
            
    o, h, l, c = df[cols["open"]], df[cols["high"]], df[cols["low"]], df[cols["close"]]
    
    # Vectorized check masks
    mask_high_open = h < o
    mask_high_close = h < c
    mask_high_low = h < l
    mask_low_open = l > o
    mask_low_close = l > c
    
    mask_prices_positive = (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)
    
    combined_mask = mask_high_open | mask_high_close | mask_high_low | mask_low_open | mask_low_close | mask_prices_positive
    
    if not combined_mask.any():
        return []
        
    failed_rows = df[combined_mask]
    reports = []
    
    for ts, row in failed_rows.iterrows():
        errors = []
        op, hi, lo, cl = row[cols["open"]], row[cols["high"]], row[cols["low"]], row[cols["close"]]
        
        if op <= 0 or hi <= 0 or lo <= 0 or cl <= 0:
            errors.append(f"Non-positive price (O:{op}, H:{hi}, L:{lo}, C:{cl})")
        if hi < op:
            errors.append(f"High ({hi}) < Open ({op})")
        if hi < cl:
            errors.append(f"High ({hi}) < Close ({cl})")
        if hi < lo:
            errors.append(f"High ({hi}) < Low ({lo})")
        if lo > op:
            errors.append(f"Low ({lo}) > Open ({op})")
        if lo > cl:
            errors.append(f"Low ({lo}) > Close ({cl})")
            
        reports.append({
            "Stock": symbol,
            "Timeframe": timeframe,
            "Timestamp": str(ts),
            "Open": float(op),
            "High": float(hi),
            "Low": float(lo),
            "Close": float(cl),
            "Error Details": "; ".join(errors)
        })
        
    return reports

def check_volume_validation(df: pd.DataFrame, symbol: str, timeframe: str) -> List[Dict[str, Any]]:
    """Checks volume value constraints (no negative, NaN, Infinite)."""
    if df.empty:
        return []
        
    col_mapping = {col.lower(): col for col in df.columns}
    v_col = col_mapping.get("volume", "Volume")
    
    if v_col not in df.columns:
        return []
        
    v = df[v_col]
    
    # Vectorized checks
    mask_neg = v < 0
    mask_nan = v.isna()
    mask_inf = np.isinf(v)
    
    combined_mask = mask_neg | mask_nan | mask_inf
    
    if not combined_mask.any():
        return []
        
    failed_rows = df[combined_mask]
    reports = []
    
    for ts, row in failed_rows.iterrows():
        val = row[v_col]
        if pd.isna(val):
            err_type = "NaN/Null Volume"
        elif np.isinf(val):
            err_type = "Infinite Volume"
        else:
            err_type = f"Negative Volume ({val})"
            
        reports.append({
            "Stock": symbol,
            "Timeframe": timeframe,
            "Timestamp": str(ts),
            "Volume": float(val) if not pd.isna(val) and not np.isinf(val) else None,
            "Error Type": err_type
        })
        
    return reports

def check_nan_validation(df: pd.DataFrame, symbol: str, timeframe: str) -> List[Dict[str, Any]]:
    """Scans all primary numeric columns for NaN, NULL, or Infinite values."""
    if df.empty:
        return []
        
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    col_mapping = {col.lower(): col for col in df.columns}
    
    reports = []
    
    for req_col in required_cols:
        col_in_df = col_mapping.get(req_col.lower())
        if not col_in_df:
            # Columns completely missing is flagged as NaN error for all indices
            for ts in df.index:
                reports.append({
                    "Stock": symbol,
                    "Timeframe": timeframe,
                    "Timestamp": str(ts),
                    "Column": req_col,
                    "Value": "MISSING",
                    "Error Type": "Column Missing"
                })
            continue
            
        series = df[col_in_df]
        
        # Check NaN and Inf
        mask_nan = series.isna()
        mask_inf = np.isinf(series)
        
        combined_mask = mask_nan | mask_inf
        
        if combined_mask.any():
            failed_rows = df[combined_mask]
            for ts, row in failed_rows.iterrows():
                val = row[col_in_df]
                err_type = "NaN/Null Value" if pd.isna(val) else "Infinite Value"
                reports.append({
                    "Stock": symbol,
                    "Timeframe": timeframe,
                    "Timestamp": str(ts),
                    "Column": req_col,
                    "Value": str(val),
                    "Error Type": err_type
                })
                
    return reports

def check_gap_analysis(
    df: pd.DataFrame, 
    symbol: str, 
    timeframe: str, 
    config: ValidationConfig
) -> List[Dict[str, Any]]:
    """Measures time gaps between consecutive candles and reports larger-than-expected gaps using vectorized logic."""
    if len(df) <= 1:
        return []
        
    # Ensure sorted index Series
    ts_series = pd.Series(df.index).sort_values()
    diffs = ts_series.diff()
    
    tf_mins = parse_timeframe_to_minutes(timeframe)
    expected_delta = pd.Timedelta(minutes=tf_mins)
    
    # Find gaps larger than expected
    gap_mask = diffs > expected_delta
    if not gap_mask.any():
        return []
        
    gap_indices = np.where(gap_mask)[0]
    reports = []
    
    open_h, open_m = map(int, config.market_open.split(":"))
    close_h, close_m = map(int, config.market_close.split(":"))
    open_mins = open_h * 60 + open_m
    close_mins = close_h * 60 + close_m
    
    # Precompute trading days for the entire dataset range
    # Convert list of trading days to a DatetimeIndex for binary search
    t_days = pd.DatetimeIndex(get_trading_days(ts_series.iloc[0], ts_series.iloc[-1], config))
    
    for idx_pos in gap_indices:
        t_curr = ts_series.iloc[idx_pos - 1]
        t_next = ts_series.iloc[idx_pos]
        
        if t_curr.date() == t_next.date():
            # Same day gap
            actual_gap = int((t_next - t_curr).total_seconds() / 60)
            reports.append({
                "Stock": symbol,
                "Timeframe": timeframe,
                "Timestamp": str(t_curr),
                "Next timestamp": str(t_next),
                "Expected gap (min)": tf_mins,
                "Actual gap (min)": actual_gap,
                "Gap Type": "Intraday Session Gap"
            })
        else:
            # Different day check: count expected trading days between d_curr and d_next
            d_curr = t_curr.normalize()
            d_next = t_next.normalize()
            
            # Use binary search to count trading days strictly between d_curr and d_next (exclusive)
            left = t_days.searchsorted(d_curr, side='right')
            right = t_days.searchsorted(d_next, side='left')
            num_missing_days = max(0, right - left)
            
            # Calculate missing candles on d_curr (end of day)
            t_curr_mins = t_curr.hour * 60 + t_curr.minute
            missing_at_end = (close_mins - t_curr_mins) // tf_mins - 1
            missing_at_end = max(0, missing_at_end)
            
            # Calculate missing candles on d_next (start of day)
            t_next_mins = t_next.hour * 60 + t_next.minute
            missing_at_start = (t_next_mins - open_mins) // tf_mins
            missing_at_start = max(0, missing_at_start)
            
            candles_per_day = (close_mins - open_mins) // tf_mins
            total_missing_candles = num_missing_days * candles_per_day + missing_at_end + missing_at_start
            
            if total_missing_candles > 0:
                actual_gap = int((t_next - t_curr).total_seconds() / 60)
                reports.append({
                    "Stock": symbol,
                    "Timeframe": timeframe,
                    "Timestamp": str(t_curr),
                    "Next timestamp": str(t_next),
                    "Expected gap (min)": tf_mins,
                    "Actual gap (min)": actual_gap,
                    "Gap Type": f"Interday Gap ({total_missing_candles} missing candles)"
                })
                
    return reports

def check_weekends(df: pd.DataFrame, symbol: str, timeframe: str, config: ValidationConfig) -> List[Dict[str, Any]]:
    """Checks for invalid weekend candles (Saturday/Sunday)."""
    if config.allow_weekends or df.empty:
        return []
        
    weekend_rows = df[df.index.dayofweek >= 5]
    if weekend_rows.empty:
        return []
        
    reports = []
    for ts in weekend_rows.index:
        reports.append({
            "Stock": symbol,
            "Timeframe": timeframe,
            "Timestamp": str(ts),
            "Error Type": f"Candle on Weekend ({ts.day_name()})"
        })
        
    return reports

def check_holidays(df: pd.DataFrame, symbol: str, timeframe: str, config: ValidationConfig) -> List[Dict[str, Any]]:
    """Checks for invalid holiday candles (matches configured holidays)."""
    if df.empty or not config.holidays:
        return []
        
    holiday_dates = {pd.to_datetime(h).date() for h in config.holidays}
    holiday_rows = df[df.index.normalize().isin([pd.Timestamp(h) for h in holiday_dates])]
    
    if holiday_rows.empty:
        return []
        
    reports = []
    for ts in holiday_rows.index:
        reports.append({
            "Stock": symbol,
            "Timeframe": timeframe,
            "Timestamp": str(ts),
            "Error Type": "Candle on Market Holiday"
        })
        
    return reports
