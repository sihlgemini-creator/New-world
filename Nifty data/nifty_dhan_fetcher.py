import datetime
import os
import sqlite3
import pandas as pd
from dhanhq import dhanhq, DhanContext

import config

class NiftyDataFetcher:
    def __init__(self, client_id=None, access_token=None):
        self.client_id = client_id or config.DHAN_CLIENT_ID
        self.access_token = access_token or config.DHAN_ACCESS_TOKEN
        
        context = DhanContext(client_id=self.client_id, access_token=self.access_token)
        self.dhan = dhanhq(context)
        
        self.security_id = config.SECURITY_ID
        self.exchange_segment = config.EXCHANGE_SEGMENT
        self.instrument_type = config.INSTRUMENT_TYPE
        self.symbol_name = config.SYMBOL_NAME
        self.output_dir = config.OUTPUT_DIR
        self.db_path = config.DB_PATH

    def fetch_1min_raw_data(self, days_back=90) -> pd.DataFrame:
        """
        Fetches 1-minute historical OHLC + Volume data from Dhan API in 30-day chunks.
        """
        today = datetime.date.today()
        all_chunks = []
        
        chunk_days = 30
        num_chunks = (days_back + chunk_days - 1) // chunk_days
        
        print(f"\n========================================================")
        print(f"  Fetching 1-minute data for NIFTY 50 (Last {days_back} days)")
        print(f"========================================================\n")
        
        for i in range(num_chunks):
            end_date = today - datetime.timedelta(days=i * chunk_days)
            start_date = today - datetime.timedelta(days=(i + 1) * chunk_days - 1)
            
            from_str = start_date.strftime("%Y-%m-%d")
            to_str = end_date.strftime("%Y-%m-%d")
            
            print(f"[*] Chunk {i+1}/{num_chunks}: Requesting {from_str} to {to_str}...")
            
            try:
                res = self.dhan.intraday_minute_data(
                    security_id=self.security_id,
                    exchange_segment=self.exchange_segment,
                    instrument_type=self.instrument_type,
                    from_date=from_str,
                    to_date=to_str
                )
                
                if res.get('status') == 'success' and 'data' in res and res['data'].get('open'):
                    df_chunk = pd.DataFrame(res['data'])
                    print(f"    [OK] Received {len(df_chunk)} 1-minute candles.")
                    all_chunks.append(df_chunk)
                else:
                    msg = res.get('remarks') or res.get('message') or str(res)
                    print(f"    [WARNING] Chunk response: {msg}")
            except Exception as e:
                print(f"    [ERROR] Fetch failed: {e}")

        if not all_chunks:
            raise RuntimeError("Failed to fetch data from Dhan API. Please verify token and credentials.")

        full_df = pd.concat(all_chunks, ignore_index=True)
        
        # Convert Dhan epoch timestamp (seconds) to IST Datetime
        full_df['datetime'] = pd.to_datetime(full_df['timestamp'], unit='s', utc=True).dt.tz_convert('Asia/Kolkata')
        
        # Clean and sort
        full_df = full_df.drop_duplicates(subset=['datetime']).sort_values('datetime').reset_index(drop=True)
        
        # Reorder columns
        cols = ['datetime', 'open', 'high', 'low', 'close', 'volume']
        full_df = full_df[cols]
        
        print(f"\n[OK] Total 1-minute candles loaded: {len(full_df)}")
        print(f"     Date Range: {full_df['datetime'].min()} to {full_df['datetime'].max()}\n")
        return full_df

    def resample_ohlcv(self, df_1m: pd.DataFrame, timeframe_minutes: int) -> pd.DataFrame:
        """
        Resamples 1-minute OHLCV data into specified timeframe (1m to 20m) strictly aligned per trading session.
        """
        if timeframe_minutes == 1:
            return df_1m.copy()

        daily_groups = []
        for date, group in df_1m.groupby(df_1m['datetime'].dt.date):
            group_sorted = group.sort_values('datetime').set_index('datetime')
            
            resampler = group_sorted.resample(f'{timeframe_minutes}min', origin='start')
            agg_df = resampler.agg({
                'open': 'first',
                'high': 'max',
                'low': 'min',
                'close': 'last',
                'volume': 'sum'
            }).dropna(subset=['open'])
            
            daily_groups.append(agg_df.reset_index())

        resampled_df = pd.concat(daily_groups, ignore_index=True)
        return resampled_df

    def process_and_save_all_timeframes(self, df_1m: pd.DataFrame):
        """
        Generates and saves all timeframes from 1m to 20m into CSV files and SQLite database.
        """
        print(f"========================================================")
        print(f"  Generating Timeframe Files (1 min to 20 min)")
        print(f"========================================================\n")
        print(f"{'Timeframe':<12} | {'Candles Count':<15} | {'CSV File Saved':<30} | {'DB Table'}")
        print("-" * 80)

        # Open SQLite connection
        conn = sqlite3.connect(str(self.db_path))
        saved_files = []

        for tf in range(1, 21):
            df_tf = self.resample_ohlcv(df_1m, tf)
            
            # Format datetime for clean CSV/DB storage
            df_save = df_tf.copy()
            df_save['datetime_str'] = df_save['datetime'].dt.strftime('%Y-%m-%d %H:%M:%S')
            
            # Reorder for final file
            final_cols = ['datetime_str', 'open', 'high', 'low', 'close', 'volume']
            df_out = df_save[final_cols].rename(columns={'datetime_str': 'datetime'})

            # CSV filename
            csv_filename = f"{self.symbol_name}_{tf}m.csv"
            csv_path = self.output_dir / csv_filename
            df_out.to_csv(csv_path, index=False)
            saved_files.append(csv_path)

            # Save to SQLite table
            db_table_name = f"nifty_{tf}m"
            df_out.to_sql(db_table_name, conn, if_exists='replace', index=False)

            print(f"{tf:2d} Minute    | {len(df_out):<15,d} | {csv_filename:<30} | {db_table_name}")

        conn.close()

        print(f"\n" + "=" * 80)
        print(f"[SUCCESS] All 20 timeframe CSV files saved in:")
        print(f"          --> {self.output_dir}")
        print(f"[SUCCESS] SQLite Database saved at:")
        print(f"          --> {self.db_path}")
        print("=" * 80 + "\n")
        return saved_files

def main():
    fetcher = NiftyDataFetcher()
    df_1m = fetcher.fetch_1min_raw_data(days_back=90)
    fetcher.process_and_save_all_timeframes(df_1m)

if __name__ == "__main__":
    main()
