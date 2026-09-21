import os
import sys
import pandas as pd
import requests
import glob

# Ensure base directory is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from codes import config

def create_symbols_file():
    print("="*60)
    print("  INITIALIZING NIFTY 500 SYMBOLS FILE")
    print("="*60)
    
    # Try downloading from NSE
    print("Attempting to download official Nifty 500 list from NSE...")
    try:
        url = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/100.0.0.0 Safari/537.36'
        }
        r = requests.get(url, headers=headers, timeout=15)
        if r.status_code == 200:
            from io import StringIO
            df = pd.read_csv(StringIO(r.text))
            if 'Symbol' in df.columns:
                symbols = df['Symbol'].dropna().astype(str).str.strip().tolist()
                if symbols:
                    df[['Symbol']].to_csv(config.SYMBOLS_FILE_CSV, index=False)
                    print(f"[+] Success: Created {config.SYMBOLS_FILE_CSV} with {len(symbols)} symbols from NSE.")
                    return True
    except Exception as e:
        print(f"[-] Download from NSE failed: {e}")

    # Fallback to local files in data/stock data/
    fallback_dir = os.path.join(config.BASE_DIR, "data", "stock data")
    if os.path.exists(fallback_dir):
        print(f"Scanning local directory {fallback_dir} for symbols...")
        files = glob.glob(os.path.join(fallback_dir, "*.parquet"))
        symbols = []
        for f in files:
            filename = os.path.basename(f)
            # RELIANCE_minute.parquet -> RELIANCE
            symbol = filename.split('_')[0]
            if symbol and symbol not in symbols:
                symbols.append(symbol)
                
        if symbols:
            df_symbols = pd.DataFrame({'Symbol': symbols})
            df_symbols.to_csv(config.SYMBOLS_FILE_CSV, index=False)
            print(f"[+] Success: Created {config.SYMBOLS_FILE_CSV} with {len(symbols)} symbols from local stock data.")
            return True
            
    print("[-] Error: Could not generate symbols file.")
    return False

if __name__ == "__main__":
    success = create_symbols_file()
    sys.exit(0 if success else 1)
