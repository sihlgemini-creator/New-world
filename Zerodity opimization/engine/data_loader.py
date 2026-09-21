import os
import glob
import datetime
import pandas as pd
from typing import Optional, Dict
from engine.logger import get_logger

logger = get_logger()

class DataLoader:
    _global_spot_df = None
    _global_filepath_cache = {}
    _global_daily_options_cache = {}
    _global_snapshot_cache = {}

    def __init__(self, spot_data_path: str, options_data_root: str):
        self.spot_data_path = spot_data_path
        self.options_data_root = options_data_root
        
        # Load from class-level global cache if available
        self._spot_df = DataLoader._global_spot_df
        self._filepath_cache = DataLoader._global_filepath_cache

    def load_spot_data(self) -> None:
        """Loads and indexes the spot price CSV into memory."""
        if self._spot_df is not None:
            return

        if DataLoader._global_spot_df is not None:
            self._spot_df = DataLoader._global_spot_df
            return

        if not os.path.exists(self.spot_data_path):
            raise FileNotFoundError(f"Spot data file not found at: {self.spot_data_path}")

        logger.info(f"Loading spot data from {self.spot_data_path}...")
        try:
            if self.spot_data_path.endswith('.xlsx') or self.spot_data_path.endswith('.xls'):
                df = pd.read_excel(self.spot_data_path)
            else:
                df = pd.read_csv(self.spot_data_path)
                cols_lower = [str(c).strip().lower() for c in df.columns]
                if not any(k in cols_lower for k in ['date', 'datetime', 'close']):
                    skip_count = 0
                    try:
                        with open(self.spot_data_path, 'r', encoding='utf-8', errors='ignore') as f:
                            lines = [f.readline() for _ in range(20)]
                        for idx_line, line in enumerate(lines):
                            line_lower = line.lower()
                            if ('date' in line_lower or 'datetime' in line_lower) and 'close' in line_lower:
                                skip_count = idx_line
                                break
                    except Exception:
                        pass
                    if skip_count > 0:
                        df = pd.read_csv(self.spot_data_path, skiprows=skip_count)
            
            # Standardize column names
            df.columns = [str(c).strip().lower() for c in df.columns]
            date_col = 'datetime' if 'datetime' in df.columns else ('date' if 'date' in df.columns else df.columns[0])
            
            # Parse timestamp automatically
            df['timestamp'] = pd.to_datetime(df[date_col], errors='coerce')
            
            df = df.dropna(subset=['timestamp'])
            
            # Ensure numeric prices
            for col in ['open', 'high', 'low', 'close', 'volume']:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            df = df.dropna(subset=['close'])
            df = df.drop_duplicates(subset=['timestamp'])
            df.set_index('timestamp', inplace=True)
            df.sort_index(inplace=True)
            self._spot_df = df
            DataLoader._global_spot_df = df
            logger.info(f"Successfully loaded spot data from {self.spot_data_path}. Row count: {len(df)}")
        except Exception as e:
            logger.error(f"Failed to load spot data: {e}")
            raise

    def get_spot_price(self, ts: datetime.datetime) -> Optional[float]:
        """
        Retrieves the spot close price for the given timestamp.
        Uses pandas index asof lookup to find the latest available price up to the timestamp.
        """
        if self._spot_df is None:
            self.load_spot_data()

        if self._spot_df is None or self._spot_df.empty:
            logger.error("Spot DataFrame is empty or not loaded.")
            return None

        # Standardize search timestamp to minute precision (removing seconds/microseconds if any)
        search_ts = ts.replace(second=0, microsecond=0)
        
        try:
            # Use asof to find the last valid price on or before search_ts
            idx = self._spot_df.index.asof(search_ts)
            if pd.isna(idx):
                logger.warning(f"No spot price available at or before {search_ts}")
                return None
            
            # Allow minor lookback mismatch (e.g. up to 10 minutes)
            time_diff = abs((search_ts - idx).total_seconds())
            if time_diff > 600:
                logger.warning(f"Closest spot price timestamp is {idx}, which is {time_diff}s away from {search_ts}")
                
            price = float(self._spot_df.loc[idx, 'close'])
            logger.debug(f"Spot price lookup for {ts} resolved to {idx}: {price}")
            return price
        except Exception as e:
            logger.error(f"Error looking up spot price for {ts}: {e}")
            return None

    def get_options_filepath(self, date_obj: datetime.date) -> Optional[str]:
        """
        Resolves the file path for the options CSV on the given date.
        Uses path walking and caching to look up the correct file.
        """
        if date_obj in self._filepath_cache:
            return self._filepath_cache[date_obj]

        date_str = date_obj.strftime('%d%m%Y')
        patterns = [f"GFDLNFO_OPTIONS_{date_str}.csv", f"GFDLNFO_BACKADJUSTED_{date_str}.csv"]
        
        # Search first in Option data\<Year> folder
        year_dir = os.path.join(self.options_data_root, str(date_obj.year))
        
        # Handle nested 2022 folder structure and missing folder fallbacks
        dirs_to_search = []
        if os.path.exists(year_dir):
            dirs_to_search.append(year_dir)
        else:
            # Fallback search in general options data root
            dirs_to_search.append(self.options_data_root)

        for root_dir in dirs_to_search:
            for root, _, files in os.walk(root_dir):
                for pattern in patterns:
                    if pattern in files:
                        filepath = os.path.join(root, pattern)
                        self._filepath_cache[date_obj] = filepath
                        logger.debug(f"Resolved options filepath for {date_obj}: {filepath}")
                        return filepath

        logger.warning(f"No options CSV file found for date: {date_obj}")
        return None

    def load_options_snapshot(self, filepath: str, time_str: str) -> pd.DataFrame:
        """
        Loads the daily options file and filters it for the exact time snapshot (e.g. '09:25:59').
        Returns a DataFrame containing the options chain at that time.
        Uses a fast line-by-line search to avoid parsing the whole file.
        """
        cache_key = (filepath, time_str)
        if cache_key in DataLoader._global_snapshot_cache:
            return DataLoader._global_snapshot_cache[cache_key].copy()

        if not os.path.exists(filepath):
            logger.error(f"Options file does not exist: {filepath}")
            return pd.DataFrame()

        try:
            logger.debug(f"Loading options snapshot from {filepath} at {time_str}...")
            
            rows = []
            header = None
            time_idx = -1
            
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                first_line = f.readline()
                if not first_line:
                    logger.error(f"Options CSV file {filepath} is empty.")
                    return pd.DataFrame()
                
                header = [h.strip() for h in first_line.strip().split(',')]
                
                # Check for standard columns
                try:
                    time_idx = header.index('Time')
                except ValueError:
                    logger.error(f"Options CSV file {filepath} does not contain 'Time' column.")
                    return pd.DataFrame()
                
                # Scan lines
                for line in f:
                    if time_str in line:
                        row = [x.strip() for x in line.split(',')]
                        if len(row) == len(header) and row[time_idx] == time_str:
                            rows.append(row)
            
            df = pd.DataFrame(rows, columns=header)
            
            # Basic cleanup of ticker values
            if 'Ticker' in df.columns:
                df['Ticker'] = df['Ticker'].str.strip()
            if 'Time' in df.columns:
                df['Time'] = df['Time'].str.strip()
                
            logger.info(f"Loaded options snapshot. Count of tickers at {time_str}: {len(df)}")
            DataLoader._global_snapshot_cache[cache_key] = df
            return df.copy()
            
        except Exception as e:
            logger.error(f"Error loading options snapshot from {filepath}: {e}")
            return pd.DataFrame()

    def load_daily_options_data(self, filepath: str) -> Dict[str, Dict[str, Dict[str, float]]]:
        """
        Loads the options CSV for the day, filtering for 0DTE NIFTY options, and parses it into a fast lookup structure:
        { Ticker: { Time: { 'Open': float, 'High': float, 'Low': float, 'Close': float } } }
        Uses a class-level global cache to avoid parsing the same files in subsequent trials.
        """
        if filepath in DataLoader._global_daily_options_cache:
            return DataLoader._global_daily_options_cache[filepath]

        if not os.path.exists(filepath):
            logger.error(f"Options file does not exist: {filepath}")
            return {}

        import re
        filename = os.path.basename(filepath)
        m = re.search(r'(\d{2})(\d{2})(\d{4})', filename)
        if not m:
            logger.error(f"Could not parse run date from filename: {filename}")
            return {}
        
        day = int(m.group(1))
        month = int(m.group(2))
        year = int(m.group(3))
        run_date = datetime.date(year, month, day)
        
        yy = run_date.year % 100
        mmm = run_date.strftime('%b').upper()
        dd = run_date.day
        
        weekly_str = f"{dd:02d}{mmm}{yy:02d}"
        monthly_str = f"{yy:02d}{mmm}"

        try:
            logger.info(f"Loading and filtering daily options data from {filepath}...")
            lookup = {}
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                header_line = f.readline()
                if not header_line:
                    logger.error(f"Options CSV file {filepath} is empty.")
                    return {}
                
                header = [h.strip() for h in header_line.strip().split(',')]
                try:
                    ticker_idx = header.index('Ticker')
                    time_idx = header.index('Time')
                    open_idx = header.index('Open')
                    high_idx = header.index('High')
                    low_idx = header.index('Low')
                    close_idx = header.index('Close')
                except ValueError:
                    logger.error(f"Options CSV file {filepath} is missing required columns.")
                    return {}
                
                for line in f:
                    # Fast check to filter out non-NIFTY and non-0DTE rows
                    if 'NIFTY' in line and (weekly_str in line or monthly_str in line):
                        row = [x.strip() for x in line.split(',')]
                        if len(row) != len(header):
                            continue
                        ticker = row[ticker_idx]
                        if not ticker.startswith('NIFTY'):
                            continue
                        if weekly_str not in ticker and monthly_str not in ticker:
                            continue
                        
                        time_str = row[time_idx]
                        if ticker not in lookup:
                            lookup[ticker] = {}
                            
                        try:
                            close_px = float(row[close_idx])
                        except:
                            close_px = 0.0
                        try:
                            open_px = float(row[open_idx])
                        except:
                            open_px = close_px
                        try:
                            high_px = float(row[high_idx])
                        except:
                            high_px = close_px
                        try:
                            low_px = float(row[low_idx])
                        except:
                            low_px = close_px

                        lookup[ticker][time_str] = {
                            'Open': open_px,
                            'High': high_px,
                            'Low': low_px,
                            'Close': close_px
                        }
            
            logger.info(f"Successfully cached daily options data. Unique 0DTE tickers: {len(lookup)}")
            DataLoader._global_daily_options_cache[filepath] = lookup
            return lookup
        except Exception as e:
            logger.error(f"Error loading full options data from {filepath}: {e}")
            return {}

