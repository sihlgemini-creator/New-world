import pandas as pd
import numpy as np
import os
import time
import logging

# Configure Structured Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler("hawkes_backtest_db.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("BacktestHawkesCSV")

class HawkesCSVBacktester:
    """
    Backtesting Engine for Hawkes Intensity using CSV input.
    Adapted from HawkesDBBacktester to read NSE_NIFTY 15M CSV files.
    """
    
    def __init__(self, csv_path, symbol='NIFTY', k=1.5, vol_multiplier=1.5, 
                 rolling_window=20, decay=0.8, warmup_candles=1000,
                 norm_window=200, vol_mean_window=300, 
                 output_dir=r'E:\strategy testing'):
        self.csv_path = csv_path
        self.output_base = os.path.splitext(os.path.basename(self.csv_path))[0]
        self.symbol = symbol
        self.k = k
        self.vol_multiplier = vol_multiplier
        self.rolling_window = rolling_window
        self.decay = decay
        self.warmup_candles = warmup_candles
        self.norm_window = norm_window
        self.vol_mean_window = vol_mean_window
        self.output_dir = output_dir
        
        # Ensure output directory exists
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        # State Variables
        self.data_buffer = pd.DataFrame()
        self.prev_intensity = 0.0
        self.all_processed_rows = []
        
        # Event weights
        self.weights = {
            'large_return': 1.0,
            'volatility_spike': 1.0,
            'breakout': 2.0,
            'breakdown': 2.0,
            'momentum_burst': 1.0
        }

    def load_csv_data(self):
        """Load candles from CSV or Excel file. Supports 'Datetime' single-column and 'date'+'time' formats."""
        logger.info(f"Loading data from {self.csv_path}...")
        if self.csv_path.lower().endswith(('.xlsx', '.xls')):
            df = pd.read_excel(self.csv_path)
        elif self.csv_path.lower().endswith('.db'):
            import sqlite3
            con = sqlite3.connect(self.csv_path)
            df = pd.read_sql_query("SELECT * FROM candles ORDER BY datetime", con)
            con.close()
        else:
            df = pd.read_csv(self.csv_path)
        logger.info(f"Loaded {len(df)} rows.")
        
        # Strip whitespace and lowercase column names first so we can reference them consistently
        df.columns = df.columns.str.strip().str.lower()
        
        if 'datetime' in df.columns and 'time' in df.columns:
            # Datetime is a date string + separate time column (e.g., NIFTY_SPOT_15M_2020_LATEST.csv)
            df['datetime'] = pd.to_datetime(df['datetime'].astype(str) + ' ' + df['time'].astype(str))
            df = df.set_index('datetime').sort_index()
            df = df.drop(columns=['time'], errors='ignore')
        elif 'datetime' in df.columns:
            # Single Datetime column format (e.g., NIFTY_SPOT_15M_2021_LATEST.csv)
            # Supports ISO8601 YYYY-MM-DD HH:MM:SS and DD-MM-YYYY HH:MM.
            # 'mixed' infers per-element; dayfirst is ignored for ISO8601
            # strings, so both formats are handled safely.
            df['datetime'] = pd.to_datetime(df['datetime'], format='mixed', dayfirst=True)
            df = df.set_index('datetime').sort_index()
        elif 'date' in df.columns and 'time' in df.columns:
            # Separate date/time format (e.g., NSE_NIFTY, 15 (1) (1).csv)
            df['datetime'] = pd.to_datetime(df['date'] + ' ' + df['time'], format='%d-%m-%Y %H:%M')
            df = df.set_index('datetime').sort_index()
            # Drop original date/time columns to avoid conflicts during Excel export
            df = df.drop(columns=['date', 'time'], errors='ignore')
        else:
            raise ValueError("CSV must contain either a 'Datetime' column or both 'date' and 'time' columns.")
        
        # Add dummy volume if not present
        if 'volume' not in df.columns:
            df['volume'] = 0
        
        return df

    def initialize_backtest(self, df_full):
        """Initialize state using the first part of the dataframe (Warmup)."""
        logger.info(f"Initializing Warmup Layer ({self.warmup_candles} candles)...")
        
        warmup_len = self.warmup_candles + max(self.rolling_window, self.vol_mean_window, self.norm_window) + 10
        df_warmup = df_full.iloc[:warmup_len].copy()
        
        # 1. Feature Engineering
        df_warmup['log_return'] = np.log(df_warmup['close'] / df_warmup['close'].shift(1))
        df_warmup['rolling_vol'] = df_warmup['log_return'].rolling(window=self.rolling_window).std()
        df_warmup['rolling_max'] = df_warmup['close'].rolling(window=self.rolling_window).max()
        df_warmup['rolling_min'] = df_warmup['close'].rolling(window=self.rolling_window).min()
        
        # 2. Rolling Vol Mean
        df_warmup['vol_mean'] = df_warmup['rolling_vol'].rolling(window=self.vol_mean_window).mean().bfill()
        
        # 3. Event Detection
        df_warmup['large_return'] = (df_warmup['log_return'].abs() > self.k * df_warmup['rolling_vol']).astype(int)
        df_warmup['volatility_spike'] = (df_warmup['rolling_vol'] > df_warmup['vol_mean'] * self.vol_multiplier).astype(int)
        df_warmup['breakout'] = (df_warmup['close'] > df_warmup['rolling_max'].shift(1)).astype(int)
        df_warmup['breakdown'] = (df_warmup['close'] < df_warmup['rolling_min'].shift(1)).astype(int)
        
        # Momentum Burst (3 consecutive)
        pos_burst = (df_warmup['log_return'] > 0) & (df_warmup['log_return'].shift(1) > 0) & (df_warmup['log_return'].shift(2) > 0)
        neg_burst = (df_warmup['log_return'] < 0) & (df_warmup['log_return'].shift(1) < 0) & (df_warmup['log_return'].shift(2) < 0)
        df_warmup['momentum_burst'] = (pos_burst | neg_burst).astype(int)
        
        # Fill NaNs
        event_cols = ['large_return', 'volatility_spike', 'breakout', 'breakdown', 'momentum_burst']
        for col in event_cols:
            df_warmup[col] = df_warmup[col].fillna(0).astype(int)
            
        # 4. Hawkes Intensity Initialization
        df_warmup['intensity_score'] = (
            self.weights['large_return'] * df_warmup['large_return'] +
            self.weights['volatility_spike'] * df_warmup['volatility_spike'] +
            self.weights['breakout'] * df_warmup['breakout'] +
            self.weights['breakdown'] * df_warmup['breakdown'] +
            self.weights['momentum_burst'] * df_warmup['momentum_burst']
        )
        
        hawkes_intensity = np.zeros(len(df_warmup))
        scores = df_warmup['intensity_score'].values
        for t in range(1, len(df_warmup)):
            hawkes_intensity[t] = self.decay * hawkes_intensity[t-1] + scores[t]
        
        df_warmup['hawkes_intensity'] = hawkes_intensity
        
        # 5. Rolling Normalization for history
        df_warmup['rolling_min_intensity'] = df_warmup['hawkes_intensity'].rolling(window=self.norm_window).min()
        df_warmup['rolling_max_intensity'] = df_warmup['hawkes_intensity'].rolling(window=self.norm_window).max()
        df_warmup['normalized_intensity'] = (df_warmup['hawkes_intensity'] - df_warmup['rolling_min_intensity']) / (df_warmup['rolling_max_intensity'] - df_warmup['rolling_min_intensity'])
        df_warmup['normalized_intensity'] = df_warmup['normalized_intensity'].fillna(0)
        
        # Drop temporary columns
        df_warmup = df_warmup.drop(columns=['rolling_min_intensity', 'rolling_max_intensity', 'rolling_max', 'rolling_min'])
        
        # Set final states
        self.prev_intensity = hawkes_intensity[-1]
        self.data_buffer = df_warmup.copy()
        self.all_processed_rows = [df_warmup.iloc[i] for i in range(len(df_warmup))]
        
        logger.info(f"Warmup complete. Final Intensity: {self.prev_intensity:.4f}")
        return warmup_len

    def process_new_candle(self, row):
        """Process a single new candle and update state."""
        prev_row = self.data_buffer.iloc[-1]
        
        # 1. Log Return
        log_ret = np.log(row['close'] / prev_row['close'])
        
        # 2. Update buffer temporarily to calculate rolling stats
        temp_buffer = pd.concat([self.data_buffer, pd.DataFrame([row])])
        
        # 3. Rolling Calculations
        window_closes = temp_buffer['close'].tail(self.rolling_window + 1)
        window_log_returns = np.log(window_closes / window_closes.shift(1)).dropna()
        rolling_vols = window_log_returns.std()
        
        rolling_max = self.data_buffer['close'].tail(self.rolling_window).max()
        rolling_min = self.data_buffer['close'].tail(self.rolling_window).min()
        
        # 4. Rolling Vol Mean logic
        recent_vols = self.data_buffer['rolling_vol'].tail(self.vol_mean_window - 1).values
        vol_mean = np.append(recent_vols, rolling_vols).mean()
        
        # 5. Event Detection
        events = {}
        events['large_return'] = 1 if abs(log_ret) > self.k * rolling_vols else 0
        events['volatility_spike'] = 1 if rolling_vols > vol_mean * self.vol_multiplier else 0
        events['breakout'] = 1 if row['close'] > rolling_max else 0
        events['breakdown'] = 1 if row['close'] < rolling_min else 0
        
        # Momentum Burst
        ret_m1 = np.log(self.data_buffer.iloc[-1]['close'] / self.data_buffer.iloc[-2]['close'])
        ret_m2 = np.log(self.data_buffer.iloc[-2]['close'] / self.data_buffer.iloc[-3]['close'])
        
        events['momentum_burst'] = 1 if (
            (log_ret > 0 and ret_m1 > 0 and ret_m2 > 0) or
            (log_ret < 0 and ret_m1 < 0 and ret_m2 < 0)
        ) else 0
        
        # 6. Intensity Update
        score = sum(self.weights[k] * v for k, v in events.items())
        new_intensity = self.decay * self.prev_intensity + score
        
        # Rolling Normalization
        all_intensities = self.data_buffer['hawkes_intensity'].tail(self.norm_window).values
        if len(all_intensities) > 0:
            min_i, max_i = all_intensities.min(), all_intensities.max()
            norm_intensity = (new_intensity - min_i) / (max_i - min_i) if max_i > min_i else 0
        else:
            norm_intensity = 0

        # 7. Update State
        self.prev_intensity = new_intensity
        
        # Construct summary row
        out_row = row.copy()
        out_row['log_return'] = log_ret
        out_row['rolling_vol'] = rolling_vols
        out_row['vol_mean'] = vol_mean
        for k, v in events.items():
            out_row[k] = v
        out_row['intensity_score'] = score
        out_row['hawkes_intensity'] = new_intensity
        out_row['normalized_intensity'] = norm_intensity
        
        # Maintain Buffer
        self.data_buffer = pd.concat([self.data_buffer, pd.DataFrame([out_row])])
        self.all_processed_rows.append(out_row)
        
        keep_len = max(self.warmup_candles, self.norm_window, self.vol_mean_window) + 50
        if len(self.data_buffer) > keep_len:
            self.data_buffer = self.data_buffer.iloc[-keep_len:]
            
        return out_row

    def save_pretty_excel(self, df_final, output_file):
        """Save to a highly formatted Excel file."""
        temp_file = output_file + ".tmp.xlsx"
        try:
            df_out = df_final.copy()
            
            # IST Conversion
            if df_out.index.tz is None:
                try:
                    df_out.index = df_out.index.tz_localize('Asia/Kolkata')
                except:
                    pass
            else:
                df_out.index = df_out.index.tz_convert('Asia/Kolkata')
            
            df_out.index.name = 'Datetime'
            df_out = df_out.reset_index()
            
            # Strip timezones
            for col in df_out.columns:
                if pd.api.types.is_datetime64_any_dtype(df_out[col]):
                    if getattr(df_out[col].dt, 'tz', None) is not None:
                        df_out[col] = df_out[col].dt.tz_localize(None)
            
            # Drop source date/time columns so the derived ones below don't collide
            df_out = df_out.drop(columns=['date', 'time'], errors='ignore')
            df_out.insert(1, 'date', df_out['Datetime'].dt.strftime('%Y-%m-%d'))
            df_out.insert(2, 'time', df_out['Datetime'].dt.strftime('%H:%M'))
            
            # Reorder
            int_cols = ['intensity_score', 'hawkes_intensity', 'normalized_intensity']
            base_cols = ['Datetime', 'date', 'time', 'open', 'high', 'low', 'close', 'volume']
            other_cols = [c for c in df_out.columns if c not in base_cols and c not in int_cols]
            final_cols = [c for c in base_cols + other_cols + int_cols if c in df_out.columns]
            df_out = df_out[final_cols]

            from openpyxl.styles import Font, PatternFill, Alignment
            with pd.ExcelWriter(temp_file, engine='openpyxl') as writer:
                df_out.to_excel(writer, sheet_name='Backtest_Signals', index=False)
                ws = writer.sheets['Backtest_Signals']
                
                header_fill = PatternFill("solid", fgColor="1F3864")
                header_font = Font(bold=True, color="FFFFFF", name="Arial", size=10)
                breakout_fill = PatternFill("solid", fgColor="C6EFCE")
                breakdown_fill = PatternFill("solid", fgColor="FFC7CE")

                for cell in ws[1]:
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = Alignment(horizontal="center")

                for column_cells in ws.columns:
                    max_length = 0
                    column_letter = column_cells[0].column_letter
                    for cell in column_cells:
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(str(cell.value))
                        except: pass
                    ws.column_dimensions[column_letter].width = min(max_length + 2, 25)

                col_map = {ws.cell(1, c).value: c for c in range(1, ws.max_column + 1)}
                bo_idx = col_map.get('breakout')
                bd_idx = col_map.get('breakdown')

                if bo_idx and bd_idx:
                    for r in range(2, ws.max_row + 1):
                        bo_val = ws.cell(r, bo_idx).value
                        bd_val = ws.cell(r, bd_idx).value
                        if bo_val == 1:
                            for cell in ws[r]: cell.fill = breakout_fill
                        elif bd_val == 1:
                            for cell in ws[r]: cell.fill = breakdown_fill

                ws.freeze_panes = "A2"
            
            # Atomic Swap with Retries & Fallback
            if os.path.exists(output_file):
                success = False
                for attempt in range(5):
                    try:
                        os.remove(output_file)
                        success = True
                        break
                    except PermissionError:
                        logger.warning(f"[LOCK] Dashboard locked: {output_file} is open! (Attempt {attempt+1}/5)")
                        time.sleep(2)
                
                if not success:
                    backup_file = output_file.replace(".xlsx", "_LATEST.xlsx")
                    try:
                        if os.path.exists(backup_file):
                            os.remove(backup_file)
                        os.rename(temp_file, backup_file)
                        logger.info(f"[FALLBACK] Saved updates to fallback copy: {backup_file}")
                    except Exception as backup_err:
                        logger.error(f"Failed to save fallback dashboard: {backup_err}")
                        if os.path.exists(temp_file):
                            try: os.remove(temp_file)
                            except: pass
                    return
                
            os.rename(temp_file, output_file)
            logger.info(f"Backtest Dashboard SUCCESS: {output_file}")
        except Exception as e:
            logger.error(f"Excel write error: {e}")
            if os.path.exists(temp_file):
                try: os.remove(temp_file)
                except: pass

    def run_backtest(self, start_date='2021-01-01'):
        """Run the full backtest loop."""
        try:
            df_full = self.load_csv_data()
            
            # 1. Warmup
            warmup_idx = self.initialize_backtest(df_full)
            
            # 2. Sequential Processing
            logger.info(f"Starting Backtest from row {warmup_idx} to {len(df_full)}...")
            
            for i in range(warmup_idx, len(df_full)):
                row = df_full.iloc[i]
                self.process_new_candle(row)
                
                if i % 1000 == 0:
                    logger.info(f"Progress: {i}/{len(df_full)} rows processed.")

            # Combine warmup results and processed results
            df_final = pd.DataFrame(self.all_processed_rows)
            df_final.index = df_full.index
            
            # Filter from 2021 onwards
            logger.info(f"Filtering results from start date: {start_date}...")
            df_filtered = df_final[df_final.index >= pd.to_datetime(start_date)].copy()
            
            # Save results
            output_csv = os.path.join(self.output_dir, f"backtest_hawkes_{self.symbol}_{self.output_base}.csv")
            temp_csv = output_csv + ".tmp"
            df_filtered.to_csv(temp_csv)
            
            if os.path.exists(output_csv):
                csv_success = False
                for attempt in range(5):
                    try:
                        os.remove(output_csv)
                        csv_success = True
                        break
                    except PermissionError:
                        logger.warning(f"[LOCK] CSV locked: {output_csv} is open! (Attempt {attempt+1}/5)")
                        time.sleep(2)
                
                if not csv_success:
                    fallback_csv = output_csv.replace(".csv", "_LATEST.csv")
                    try:
                        if os.path.exists(fallback_csv):
                            os.remove(fallback_csv)
                        os.rename(temp_csv, fallback_csv)
                        logger.info(f"[FALLBACK] Saved CSV updates to fallback copy: {fallback_csv}")
                    except Exception as csv_backup_err:
                        logger.error(f"Failed to save fallback CSV: {csv_backup_err}")
                        if os.path.exists(temp_csv):
                            try: os.remove(temp_csv)
                            except: pass
                else:
                    os.rename(temp_csv, output_csv)
            else:
                os.rename(temp_csv, output_csv)
            
            excel_file = os.path.join(self.output_dir, f"backtest_hawkes_{self.symbol}_{self.output_base}_Dashboard.xlsx")
            self.save_pretty_excel(df_filtered, excel_file)
            
            logger.info(f"Backtest Complete. Results saved to {self.output_dir}")
            
        except Exception as e:
            logger.critical(f"FATAL BACKTEST ERROR: {e}", exc_info=True)

if __name__ == "__main__":
    csv_file = r'e:\strategy testing\NIFTY50_15m_2021_to_present.csv'
    backtester = HawkesCSVBacktester(
        csv_path=csv_file,
        symbol='NIFTY',
        k=1.5,
        vol_multiplier=1.5,
        decay=0.8,
        warmup_candles=1000
    )
    backtester.run_backtest(start_date='2021-01-01')
