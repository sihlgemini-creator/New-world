import os
import hashlib
import duckdb
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from data_validator.config import ValidationConfig
from data_validator.calendar import generate_expected_timestamps, parse_timeframe_to_minutes
from data_validator.checks import (
    check_duplicates, check_missing, check_timestamp_order,
    check_timeframe_consistency, check_ohlc_validation,
    check_volume_validation, check_nan_validation,
    check_gap_analysis, check_weekends, check_holidays
)

def load_parquet_data(symbol: str, timeframe: str, config: ValidationConfig) -> pd.DataFrame:
    """Loads stock timeframe data from Parquet file, trying multiple standard directory layouts."""
    subdir = config.get_parquet_subdir(timeframe)
    # Pattern A: market_data/{subdir}/{symbol}.parquet
    path_a = config.parquet_dir / subdir / f"{symbol.upper()}.parquet"
    # Pattern B: market_data/{subdir}/{symbol}_{timeframe}.parquet
    path_b = config.parquet_dir / subdir / f"{symbol.upper()}_{timeframe}.parquet"
    # Pattern C: data/output_converted/{subdir}/{symbol}_{timeframe}.parquet
    path_c = config.base_dir / "data" / "output_converted" / subdir / f"{symbol.upper()}_{timeframe}.parquet"
    # Pattern D: market_data/{subdir}/{symbol}_minute.parquet
    path_d = config.parquet_dir / subdir / f"{symbol.upper()}_minute.parquet"
    
    selected_path = None
    for p in [path_a, path_b, path_c, path_d]:
        if p.exists():
            selected_path = p
            break
            
    if not selected_path:
        return pd.DataFrame()
        
    try:
        df = pd.read_parquet(selected_path)
        if df.empty:
            return pd.DataFrame()
            
        # Standardize columns to capital letters (Open, High, Low, Close, Volume)
        col_mapping = {col.lower(): col for col in df.columns}
        rename_dict = {}
        for std_col in ["Open", "High", "Low", "Close", "Volume"]:
            mapped = col_mapping.get(std_col.lower())
            if mapped and mapped != std_col:
                rename_dict[mapped] = std_col
        if rename_dict:
            df.rename(columns=rename_dict, inplace=True)
            
        # Standardize index
        if not isinstance(df.index, pd.DatetimeIndex):
            # Try to find a column that looks like datetime
            for col in ["datetime", "date", "time", "timestamp", "Datetime"]:
                col_in_df = col_mapping.get(col.lower())
                if col_in_df and col_in_df in df.columns:
                    df.index = pd.to_datetime(df[col_in_df])
                    df.drop(columns=[col_in_df], inplace=True)
                    break
                    
        df.index = pd.to_datetime(df.index)
        df.index.name = "Datetime"
        df.sort_index(inplace=True)
        
        if config.start_date:
            df = df[df.index >= pd.to_datetime(config.start_date)]
        if config.end_date:
            df = df[df.index <= pd.to_datetime(config.end_date)]
            
        # Remove weekends and holidays
        if not config.allow_weekends:
            df = df[df.index.dayofweek < 5]
        if config.holidays:
            holiday_dates = {pd.to_datetime(h).date() for h in config.holidays}
            df = df[~df.index.normalize().isin([pd.Timestamp(d) for d in holiday_dates])]
            
        return df
    except Exception as e:
        # Return empty dataframe on error
        return pd.DataFrame()

def load_duckdb_data(symbol: str, timeframe: str, config: ValidationConfig) -> pd.DataFrame:
    """Loads stock timeframe data from DuckDB tables under read-only connection."""
    if not config.duckdb_path.exists():
        return pd.DataFrame()
        
    conn = None
    try:
        conn = duckdb.connect(str(config.duckdb_path), read_only=True)
        schema = config.get_duckdb_schema(timeframe)
        
        # Check if table exists as individual symbol table
        exists_query = """
            SELECT COUNT(*) 
            FROM information_schema.tables 
            WHERE LOWER(table_schema) = LOWER(?) 
              AND LOWER(table_name) = LOWER(?);
        """
        table_exists = conn.execute(exists_query, [schema, symbol]).fetchone()[0] > 0
        
        if table_exists:
            table_quoted = f'"{schema}"."{symbol.upper()}"'
            query = f"SELECT Datetime, Open, High, Low, Close, Volume FROM {table_quoted} ORDER BY Datetime"
            df = conn.execute(query).df()
        else:
            # Fallback: check if 'ohlcv' table exists in this schema
            ohlcv_exists = conn.execute(exists_query, [schema, "ohlcv"]).fetchone()[0] > 0
            if ohlcv_exists:
                table_quoted = f'"{schema}"."ohlcv"'
                query = f"SELECT datetime as Datetime, open as Open, high as High, low as Low, close as Close, volume as Volume FROM {table_quoted} WHERE LOWER(symbol) = LOWER(?) ORDER BY datetime"
                df = conn.execute(query, [symbol]).df()
            else:
                return pd.DataFrame()
        
        if df.empty:
            return pd.DataFrame()
            
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df.set_index("Datetime", inplace=True)
        df.index.name = "Datetime"
        
        if config.start_date:
            df = df[df.index >= pd.to_datetime(config.start_date)]
        if config.end_date:
            df = df[df.index <= pd.to_datetime(config.end_date)]
            
        # Remove weekends and holidays
        if not config.allow_weekends:
            df = df[df.index.dayofweek < 5]
        if config.holidays:
            holiday_dates = {pd.to_datetime(h).date() for h in config.holidays}
            df = df[~df.index.normalize().isin([pd.Timestamp(d) for d in holiday_dates])]
            
        return df
    except Exception:
        return pd.DataFrame()
    finally:
        if conn:
            conn.close()

def generate_sha256_hash(df: pd.DataFrame) -> str:
    """Generates a deterministic SHA256 checksum of the OHLCV dataset."""
    if df.empty:
        return "0000000000000000000000000000000000000000000000000000000000000000"
        
    df_sorted = df.sort_index()
    # Check required columns
    required = ["Open", "High", "Low", "Close", "Volume"]
    for r in required:
        if r not in df_sorted.columns:
            return "0000000000000000000000000000000000000000000000000000000000000000"
            
    try:
        # Select and format columns to match exactly regardless of float representation details
        df_hash = pd.DataFrame(index=df_sorted.index)
        df_hash["dt"] = df_sorted.index.strftime("%Y-%m-%d %H:%M:%S")
        df_hash["o"] = df_sorted["Open"].round(6).map("{:.6f}".format)
        df_hash["h"] = df_sorted["High"].round(6).map("{:.6f}".format)
        df_hash["l"] = df_sorted["Low"].round(6).map("{:.6f}".format)
        df_hash["c"] = df_sorted["Close"].round(6).map("{:.6f}".format)
        df_hash["v"] = df_sorted["Volume"].round(6).map("{:.6f}".format)
        
        combined = df_hash["dt"] + "," + df_hash["o"] + "," + df_hash["h"] + "," + df_hash["l"] + "," + df_hash["c"] + "," + df_hash["v"]
        all_text = "\n".join(combined.values)
        return hashlib.sha256(all_text.encode("utf-8")).hexdigest()
    except Exception:
        return "0000000000000000000000000000000000000000000000000000000000000000"

def calculate_quality_score(
    df: pd.DataFrame,
    errors: Dict[str, List[Any]],
    config: ValidationConfig
) -> Tuple[float, str]:
    """Calculates the Data Quality Score and returns a score and status category."""
    if df.empty:
        return 0.0, "Corrupted"
        
    score = 100.0
    weights = config.score_weights
    
    # Calculate duplicates deduction
    dup_cnt = len(errors.get("duplicates", []))
    score -= dup_cnt * weights.get("duplicate", 1.0)
    
    # Calculate missing deduction
    missing_cnt = len(errors.get("missing", []))
    score -= missing_cnt * weights.get("missing", 0.5)
    
    # Calculate NaN deduction (count unique rows with nan)
    nan_cnt = len(errors.get("nans", []))
    score -= nan_cnt * weights.get("nan", 2.0)
    
    # Calculate OHLC deduction
    ohlc_cnt = len(errors.get("ohlc", []))
    score -= ohlc_cnt * weights.get("ohlc", 5.0)
    
    # Calculate Timestamp order deduction
    order_cnt = len(errors.get("order", []))
    score -= order_cnt * weights.get("timestamp_order", 10.0)
    
    # Calculate Grid consistency deduction
    grid_cnt = len(errors.get("grid", []))
    score -= grid_cnt * weights.get("timeframe_consistency", 5.0)
    
    # Calculate Weekend deduction
    wk_cnt = len(errors.get("weekends", []))
    score -= wk_cnt * weights.get("weekend", 2.0)
    
    # Calculate Holiday deduction
    hol_cnt = len(errors.get("holidays", []))
    score -= hol_cnt * weights.get("holiday", 2.0)
    
    score = max(0.0, score)
    
    # Classification
    if score >= 98.0:
        status = "Excellent"
    elif score >= 90.0:
        status = "Good"
    elif score >= 70.0:
        status = "Needs Repair"
    else:
        status = "Corrupted"
        
    return score, status

def validate_stock_timeframe_data(
    symbol: str,
    timeframe: str,
    df: pd.DataFrame,
    config: ValidationConfig
) -> Dict[str, Any]:
    """Runs all validation checks on the loaded stock DataFrame."""
    errors = {
        "duplicates": [],
        "missing": [],
        "order": [],
        "grid": [],
        "ohlc": [],
        "volume": [],
        "nans": [],
        "gaps": [],
        "weekends": [],
        "holidays": []
    }
    
    stats = {
        "Total Rows": len(df),
        "First Timestamp": "N/A",
        "Last Timestamp": "N/A",
        "Trading Days": 0,
        "Missing Candles": 0,
        "Duplicate Candles": 0,
        "Invalid Candles": 0,
        "Largest Gap": 0,
        "Average Volume": 0.0
    }
    
    if df.empty:
        return {"errors": errors, "stats": stats, "hash": "0000000000000000000000000000000000000000000000000000000000000000", "score": 0.0, "status": "Corrupted"}
        
    # Standardize column headers casing internally to capital
    col_mapping = {col.lower(): col for col in df.columns}
    v_col = col_mapping.get("volume", "Volume")
    
    # Update date range stats
    stats["First Timestamp"] = str(df.index.min())
    stats["Last Timestamp"] = str(df.index.max())
    stats["Trading Days"] = int(len(np.unique(df.index.normalize())))
    if v_col in df.columns:
        # filter numeric volume to avoid mean error
        v_numeric = df[v_col].dropna()
        v_numeric = v_numeric[~np.isinf(v_numeric)]
        stats["Average Volume"] = float(v_numeric.mean()) if not v_numeric.empty else 0.0
        
    # Generate expected grid
    expected_ts = generate_expected_timestamps(df.index.min(), df.index.max(), timeframe, config)
    
    # 1. Duplicates
    errors["duplicates"] = check_duplicates(df, symbol, timeframe)
    stats["Duplicate Candles"] = len(errors["duplicates"])
    
    # 2. Missing
    errors["missing"] = check_missing(df, symbol, timeframe, config, expected_ts)
    stats["Missing Candles"] = len(errors["missing"])
    
    # 3. Order
    errors["order"] = check_timestamp_order(df, symbol, timeframe)
    
    # 4. Consistency (Grid)
    errors["grid"] = check_timeframe_consistency(df, symbol, timeframe, config)
    
    # 5. OHLC
    errors["ohlc"] = check_ohlc_validation(df, symbol, timeframe)
    
    # 6. Volume
    errors["volume"] = check_volume_validation(df, symbol, timeframe)
    
    # 7. NaN/Null
    errors["nans"] = check_nan_validation(df, symbol, timeframe)
    
    # 8. Gaps
    errors["gaps"] = check_gap_analysis(df, symbol, timeframe, config)
    if errors["gaps"]:
        stats["Largest Gap"] = int(max(g["Actual gap (min)"] for g in errors["gaps"]))
    else:
        stats["Largest Gap"] = parse_timeframe_to_minutes(timeframe)
        
    # 9. Weekends
    errors["weekends"] = check_weekends(df, symbol, timeframe, config)
    
    # 10. Holidays
    errors["holidays"] = check_holidays(df, symbol, timeframe, config)
    
    # Calculate unique invalid rows
    invalid_rows = set()
    for category in ["duplicates", "order", "grid", "ohlc", "volume", "nans", "weekends", "holidays"]:
        for item in errors[category]:
            if "Timestamp" in item:
                invalid_rows.add(item["Timestamp"])
            elif "Duplicate timestamp" in item:
                invalid_rows.add(item["Duplicate timestamp"])
            elif "Invalid timestamp" in item:
                invalid_rows.add(item["Invalid timestamp"])
                
    stats["Invalid Candles"] = len(invalid_rows)
    
    # Hashing
    checksum = generate_sha256_hash(df)
    
    # Scoring
    score, status_str = calculate_quality_score(df, errors, config)
    
    return {
        "errors": errors,
        "stats": stats,
        "hash": checksum,
        "score": score,
        "status": status_str
    }

def cross_compare_datasets(
    symbol: str,
    timeframe: str,
    df_db: pd.DataFrame,
    df_pq: pd.DataFrame
) -> List[Dict[str, Any]]:
    """Compares DuckDB and Parquet datasets for row mismatches, value mismatches, and different row counts."""
    reports = []
    
    db_empty = df_db.empty
    pq_empty = df_pq.empty
    
    if db_empty and pq_empty:
        return []
        
    if db_empty != pq_empty:
        reports.append({
            "Stock": symbol,
            "Timeframe": timeframe,
            "Mismatch Type": "Source Missing",
            "Details": f"DuckDB is {'empty' if db_empty else 'populated'}, Parquet is {'empty' if pq_empty else 'populated'}"
        })
        return reports
        
    # Check row counts
    db_len = len(df_db)
    pq_len = len(df_pq)
    
    if db_len != pq_len:
        reports.append({
            "Stock": symbol,
            "Timeframe": timeframe,
            "Mismatch Type": "Row Count Mismatch",
            "Details": f"DuckDB has {db_len} rows, Parquet has {pq_len} rows"
        })
        
    # Check index timestamps
    db_ts = set(df_db.index)
    pq_ts = set(df_pq.index)
    
    only_db = db_ts - pq_ts
    only_pq = pq_ts - db_ts
    
    if only_db:
        reports.append({
            "Stock": symbol,
            "Timeframe": timeframe,
            "Mismatch Type": "Timestamp Mismatch (DuckDB Only)",
            "Details": f"{len(only_db)} timestamps exist only in DuckDB (sample: {list(only_db)[:3]})"
        })
    if only_pq:
        reports.append({
            "Stock": symbol,
            "Timeframe": timeframe,
            "Mismatch Type": "Timestamp Mismatch (Parquet Only)",
            "Details": f"{len(only_pq)} timestamps exist only in Parquet (sample: {list(only_pq)[:3]})"
        })
        
    # Compare matching rows
    intersect_ts = db_ts.intersection(pq_ts)
    if not intersect_ts:
        return reports
        
    df_db_match = df_db.loc[list(intersect_ts)].sort_index()
    df_pq_match = df_pq.loc[list(intersect_ts)].sort_index()
    
    # Columns to check
    check_cols = ["Open", "High", "Low", "Close", "Volume"]
    
    # Standardize names
    col_mapping_db = {col.lower(): col for col in df_db_match.columns}
    col_mapping_pq = {col.lower(): col for col in df_pq_match.columns}
    
    value_mismatches = 0
    sample_details = []
    
    for ts in df_db_match.index:
        row_db = df_db_match.loc[ts]
        row_pq = df_pq_match.loc[ts]
        
        row_mismatched = False
        mismatched_cols = []
        
        for col in check_cols:
            col_db = col_mapping_db.get(col.lower())
            col_pq = col_mapping_pq.get(col.lower())
            
            if not col_db or not col_pq:
                # Column missing in one of them
                row_mismatched = True
                mismatched_cols.append(col)
                continue
                
            val_db = row_db[col_db]
            val_pq = row_pq[col_pq]
            
            # Handle NaN
            if pd.isna(val_db) != pd.isna(val_pq):
                row_mismatched = True
                mismatched_cols.append(col)
            elif not pd.isna(val_db) and not pd.isna(val_pq):
                if col == "Volume":
                    # Volume check (strict integer or float check)
                    if val_db != val_pq:
                        row_mismatched = True
                        mismatched_cols.append(col)
                else:
                    # Prices float check with threshold
                    if abs(val_db - val_pq) > 1e-6:
                        row_mismatched = True
                        mismatched_cols.append(col)
                        
        if row_mismatched:
            value_mismatches += 1
            if len(sample_details) < 5:  # Keep first 5 sample mismatches
                details_list = []
                for c in mismatched_cols:
                    db_val = row_db[col_mapping_db.get(c.lower())] if col_mapping_db.get(c.lower()) in row_db else "N/A"
                    pq_val = row_pq[col_mapping_pq.get(c.lower())] if col_mapping_pq.get(c.lower()) in row_pq else "N/A"
                    details_list.append(f"{c}: DB={db_val}, PQ={pq_val}")
                sample_details.append(f"{ts} ({', '.join(details_list)})")
                
    if value_mismatches > 0:
        reports.append({
            "Stock": symbol,
            "Timeframe": timeframe,
            "Mismatch Type": "Value Mismatch",
            "Details": f"{value_mismatches} rows have differing values. Sample: {'; '.join(sample_details)}"
        })
        
    return reports

def validate_stock_worker(args: Tuple[str, ValidationConfig]) -> Dict[str, Any]:
    """
    Worker task that validates a single stock across all timeframes.
    Each worker runs inside its own process.
    """
    symbol, config = args
    results = {}
    
    for tf in config.timeframes:
        tf_res = {
            "duckdb": None,
            "parquet": None,
            "comparison": []
        }
        
        df_db = pd.DataFrame()
        df_pq = pd.DataFrame()
        
        # Load and run DuckDB if selected
        if config.data_source in ["duckdb", "both"]:
            df_db = load_duckdb_data(symbol, tf, config)
            tf_res["duckdb"] = validate_stock_timeframe_data(symbol, tf, df_db, config)
            
        # Load and run Parquet if selected
        if config.data_source in ["parquet", "both"]:
            df_pq = load_parquet_data(symbol, tf, config)
            tf_res["parquet"] = validate_stock_timeframe_data(symbol, tf, df_pq, config)
            
        # Run cross-comparison if both selected
        if config.data_source == "both":
            tf_res["comparison"] = cross_compare_datasets(symbol, tf, df_db, df_pq)
            
        results[tf] = tf_res
        
    return {"symbol": symbol, "results": results}

def scan_available_symbols(config: ValidationConfig) -> List[str]:
    """Scans all possible sources to locate the list of symbols to validate."""
    symbols = set()
    
    # Source A: Check config.SYMBOLS_FILE_CSV
    csv_file = config.base_dir / "nifty500_symbols.csv"
    if csv_file.exists():
        try:
            df = pd.read_csv(csv_file)
            if "Symbol" in df.columns:
                symbols.update(df["Symbol"].dropna().astype(str).str.strip().tolist())
        except Exception:
            pass
            
    # Source B: Check config.SYMBOLS_FILE_XLSX
    xlsx_file = config.base_dir / "nifty500_symbols.xlsx"
    if xlsx_file.exists():
        try:
            df = pd.read_excel(xlsx_file)
            if "Symbol" in df.columns:
                symbols.update(df["Symbol"].dropna().astype(str).str.strip().tolist())
        except Exception:
            pass
            
    # Source C: Check Parquet directories
    if config.data_source in ["parquet", "both"]:
        for tf in config.timeframes:
            subdir = config.get_parquet_subdir(tf)
            tf_dir = config.parquet_dir / subdir
            if tf_dir.exists():
                for f in tf_dir.glob("*.parquet"):
                    # Extract symbol (ignoring potential _timeframe suffix)
                    name = f.stem.split("_")[0].upper()
                    if name != "LOGS" and name != "YF_CACHE":
                        symbols.add(name)
                        
    # Source D: Check DuckDB tables
    if config.data_source in ["duckdb", "both"] and config.duckdb_path.exists():
        conn = None
        try:
            conn = duckdb.connect(str(config.duckdb_path), read_only=True)
            for tf in config.timeframes:
                schema = config.get_duckdb_schema(tf)
                # Check if schema exists
                schema_exists = conn.execute("SELECT count(*) FROM information_schema.schemata WHERE schema_name = ?", [schema]).fetchone()[0] > 0
                if schema_exists:
                    tables = conn.execute(f"SELECT table_name FROM information_schema.tables WHERE table_schema = '{schema}'").fetchall()
                    table_names = [t[0].lower() for t in tables]
                    if "ohlcv" in table_names:
                        # Unified table structure
                        distinct_symbols = conn.execute(f"SELECT DISTINCT symbol FROM \"{schema}\".\"ohlcv\"").fetchall()
                        for s in distinct_symbols:
                            if s[0]:
                                symbols.add(s[0].upper())
                    else:
                        # Individual tables structure
                        for t in tables:
                            symbols.add(t[0].upper())
        except Exception:
            pass
        finally:
            if conn:
                conn.close()
                
    return sorted(list(symbols))

def validate_dataset(config: ValidationConfig) -> Dict[str, Any]:
    """Orchestrates the entire validation check dataset-wide using parallel processing."""
    # Locate symbols
    if isinstance(config.symbols, list):
        symbols = [s.upper().strip() for s in config.symbols if s.strip()]
    else:
        print("[Engine] Scanning available symbols in dataset...")
        symbols = scan_available_symbols(config)
        
    if not symbols:
        print("[Error] No symbols could be located. Aborting.")
        return {}
        
    print(f"[Engine] Found {len(symbols)} unique symbols to process.")
    print(f"[Engine] timeframes to validate: {config.timeframes}")
    print(f"[Engine] Data source: {config.data_source}")
    print(f"[Engine] Parallel workers: {os.cpu_count()}")
    
    # Initialize aggregated collections
    results_list = []
    
    # Pack arguments for workers
    worker_tasks = [(sym, config) for sym in symbols]
    
    # Execute in parallel
    from tqdm import tqdm
    print("[Engine] Starting validation workers...")
    
    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(validate_stock_worker, task): task[0] for task in worker_tasks}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Validating Stocks"):
            sym = futures[future]
            try:
                res = future.result()
                results_list.append(res)
            except Exception as e:
                print(f"[Error] Stock {sym} crashed: {e}")
                
    # Consolidate reports
    aggregated = {
        "summary": [],
        "missing": [],
        "duplicates": [],
        "order": [],
        "grid": [],
        "ohlc": [],
        "volume": [],
        "nans": [],
        "gaps": [],
        "weekends": [],
        "holidays": [],
        "comparison": [],
        "hash": [],
        "statistics": []
    }
    
    total_checked_rows = 0
    total_failed_rows = 0
    overall_score_sum = 0.0
    active_scores_count = 0
    
    # Process output format of each worker: {"symbol": symbol, "results": {tf: {duckdb: res, parquet: res, comparison: []}}}
    for item in results_list:
        symbol = item["symbol"]
        results = item["results"]
        
        for tf, tf_res in results.items():
            db_res = tf_res["duckdb"]
            pq_res = tf_res["parquet"]
            comp_res = tf_res["comparison"]
            
            # Cross-comparison results
            if comp_res:
                aggregated["comparison"].extend(comp_res)
                
            # If both are selected, we will report statistics and hashes for both
            sources_to_process = []
            if db_res:
                sources_to_process.append(("DuckDB", db_res))
            if pq_res:
                sources_to_process.append(("Parquet", pq_res))
                
            for source_name, src_res in sources_to_process:
                errs = src_res["errors"]
                stats = src_res["stats"]
                checksum = src_res["hash"]
                score = src_res["score"]
                status = src_res["status"]
                
                # Update global stats
                total_checked_rows += stats["Total Rows"]
                total_failed_rows += stats["Invalid Candles"]
                overall_score_sum += score
                active_scores_count += 1
                
                # Append individual errors to sheets
                aggregated["duplicates"].extend(errs["duplicates"])
                aggregated["missing"].extend(errs["missing"])
                aggregated["order"].extend(errs["order"])
                aggregated["grid"].extend(errs["grid"])
                aggregated["ohlc"].extend(errs["ohlc"])
                aggregated["volume"].extend(errs["volume"])
                aggregated["nans"].extend(errs["nans"])
                aggregated["gaps"].extend(errs["gaps"])
                aggregated["weekends"].extend(errs["weekends"])
                aggregated["holidays"].extend(errs["holidays"])
                
                # Hash records
                aggregated["hash"].append({
                    "Stock": symbol,
                    "Timeframe": tf,
                    "Source": source_name,
                    "SHA256 Hash": checksum
                })
                
                # Statistics sheets
                aggregated["statistics"].append({
                    "Stock": symbol,
                    "Timeframe": tf,
                    "Source": source_name,
                    **stats
                })
                
                # Summary list row
                aggregated["summary"].append({
                    "Stock": symbol,
                    "Timeframe": tf,
                    "Source": source_name,
                    "Rows Checked": stats["Total Rows"],
                    "Rows Passed": stats["Total Rows"] - stats["Invalid Candles"],
                    "Rows Failed": stats["Invalid Candles"],
                    "Missing Candles": stats["Missing Candles"],
                    "Duplicate Candles": stats["Duplicate Candles"],
                    "Gap Count": len(errs["gaps"]),
                    "Quality Score": f"{score:.2f}%",
                    "Status": status
                })
                
    # Global metrics
    rows_passed = total_checked_rows - total_failed_rows
    global_quality_pct = (rows_passed / total_checked_rows * 100.0) if total_checked_rows > 0 else 0.0
    global_score = (overall_score_sum / active_scores_count) if active_scores_count > 0 else 0.0
    
    if global_score >= 98.0:
        global_status = "Excellent"
    elif global_score >= 90.0:
        global_status = "Good"
    elif global_score >= 70.0:
        global_status = "Needs Repair"
    else:
        global_status = "Corrupted"
        
    metrics = {
        "Total Stocks": len(symbols),
        "Total Timeframes Checked": len(config.timeframes),
        "Rows Checked": total_checked_rows,
        "Rows Passed": rows_passed,
        "Rows Failed": total_failed_rows,
        "Quality Percentage": global_quality_pct,
        "Overall Score": global_score,
        "Dataset Status": global_status
    }
    
    return {
        "metrics": metrics,
        "data": aggregated
    }

