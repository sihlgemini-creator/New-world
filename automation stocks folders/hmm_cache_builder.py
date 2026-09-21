from __future__ import annotations

import os
import sys
import pickle
import logging
import warnings
from pathlib import Path
from typing import Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import duckdb
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Thread optimization for high performance
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')
try:
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
except ImportError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("HMMCacheProper")

# Configuration
CACHE_DIR = PROJECT_ROOT / "hmm_cache_proper"
CACHE_DIR.mkdir(exist_ok=True)

EXCEL_FILE = PROJECT_ROOT / "dev_backtest_results_from_2026_01_01.xlsx"
EXCEL_FILE_OUT = PROJECT_ROOT / "dev_backtest_results_from_2026_01_01_HMM_Enriched.xlsx"

PARQUET_DIR_30M = PROJECT_ROOT / "data" / "output_converted" / "30m"
PARQUET_DIR_1H = PROJECT_ROOT / "data" / "output_converted" / "1h"

TF_WINDOWS = {
    "30m": 250,
    "1h": 500
}

# Prediction start date changed to 1 Jun 2025
START_DATE = pd.Timestamp("2025-12-25")


def get_trades_sheet_name(filepath: Path) -> str:
    xl = pd.ExcelFile(filepath)
    if "Trades" in xl.sheet_names:
        return "Trades"
    elif "Trades Log" in xl.sheet_names:
        return "Trades Log"
    return xl.sheet_names[0]


def get_stock_column(df: pd.DataFrame) -> str:
    if "Stock" in df.columns:
        return "Stock"
    elif "Symbol" in df.columns:
        return "Symbol"
    return df.columns[0]


def get_unique_stocks_from_file(filepath: Path) -> list:
    tsheet = get_trades_sheet_name(filepath)
    df = pd.read_excel(filepath, sheet_name=tsheet)
    stock_col = get_stock_column(df)
    return df[stock_col].dropna().astype(str).str.strip().unique().tolist()


STOCKS = sorted(get_unique_stocks_from_file(EXCEL_FILE))


def load_stock_data(symbol: str, tf: str) -> Optional[pd.DataFrame]:
    """Load historical data from pre-converted Parquet files."""
    W = TF_WINDOWS[tf]
    if tf == "30m":
        parquet_file = PARQUET_DIR_30M / f"{symbol.upper()}_30m.parquet"
    elif tf == "1h":
        parquet_file = PARQUET_DIR_1H / f"{symbol.upper()}_1h.parquet"
    else:
        return None
        
    if not parquet_file.exists():
        return None
        
    try:
        df = pd.read_parquet(parquet_file)
        if df is None or len(df) < W:
            return None
            
        # Standardize index and columns
        df.columns = [c.lower() for c in df.columns]
        if not isinstance(df.index, pd.DatetimeIndex):
            for col in ["datetime", "date", "time", "timestamp"]:
                if col in df.columns:
                    df.index = pd.to_datetime(df[col])
                    df.drop(columns=[col], inplace=True, errors="ignore")
                    break
        df.sort_index(inplace=True)
        df = df[~df.index.duplicated(keep="last")]
    except Exception as e:
        log.debug(f"Error loading {symbol} from parquet: {e}")
        return None

    # Common processing: standard lower columns and calculate Returns, Volatility
    try:
        df.columns = [c.lower() for c in df.columns]
        required = ["open", "high", "low", "close", "volume"]
        for col in required:
            if col not in df.columns:
                return None
        df.dropna(subset=required, inplace=True)
        if len(df) < W:
            return None
        df['Returns'] = np.log(df['close'] / df['close'].shift(1))
        df['Volatility'] = df['Returns'].rolling(window=20).std()
        df.dropna(subset=['Returns', 'Volatility'], inplace=True)
        return df
    except Exception as e:
        log.warning(f"Error processing data for {symbol} {tf}: {e}")
        return None


def train_hmm_and_predict(df_train: pd.DataFrame, current_row_idx: int, W: int) -> str:
    """Exact replica of the training methodology from dev diff time frame hmm model train main.py"""
    
    # Fit new model strictly on previous W completed candles: [current_row_idx - W, current_row_idx - 1]
    start_idx = current_row_idx - W
    if start_idx < 0:
        return "UNKNOWN"
        
    df_window = df_train.iloc[start_idx:current_row_idx].copy()
    X_train = df_window[['Returns', 'Volatility']].values
    
    if np.any(np.isnan(X_train)) or np.any(np.isinf(X_train)):
        return "UNKNOWN"
        
    try:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        
        # Add small Gaussian noise (jitter) to training features to prevent singular matrices
        # and resolve zero-sum transition probabilities under poor random seed initialization.
        np.random.seed(42)
        X_scaled_jitter = X_scaled + np.random.normal(0, 1e-5, X_scaled.shape)
        
        best_model = None
        best_mapping = None
        
        # Robust training loop trying different seeds if degenerate state transition occurs
        for attempt in range(3):
            # n_iter=30, tol=1e-2 for balanced execution speed and model convergence
            model = GaussianHMM(n_components=3, covariance_type="full", n_iter=30, tol=1e-2, random_state=42 + attempt)
            model.fit(X_scaled_jitter)
            
            # Check for degenerate transition matrix (zero-sum rows or NaN values)
            transmat_sums = np.sum(model.transmat_, axis=1)
            if np.any(transmat_sums == 0) or np.any(np.isnan(model.transmat_)):
                continue
                
            df_window['State'] = model.predict(X_scaled_jitter)
            stats = df_window.groupby('State').agg({'Returns': 'mean', 'Volatility': 'mean'}).reset_index()
            
            if len(stats) < 3:
                # Need exactly 3 states for mapping
                continue
                
            high_vol_s = int(stats.loc[stats['Volatility'].idxmax(), 'State'])
            rem = stats[stats['State'] != high_vol_s]
            trend_s = int(rem.loc[rem['Returns'].abs().idxmax(), 'State'])
            side_s = list(set(stats['State']) - {high_vol_s, trend_s})[0]
            
            mapping = {side_s: "SIDEWAYS", trend_s: "TREND", high_vol_s: "HIGH_VOL"}
            best_model = model
            best_mapping = mapping
            break
            
        if best_model is None:
            # Fallback for degenerate states if all attempts failed
            # Use last tried model but assign default/heuristic mappings
            if 'model' in locals() and 'stats' in locals() and len(stats) > 0:
                mapping = {s: "SIDEWAYS" for s in range(3)}
                high_vol_s = int(stats.loc[stats['Volatility'].idxmax(), 'State'])
                mapping[high_vol_s] = "HIGH_VOL"
                rem = stats[stats['State'] != high_vol_s]
                if not rem.empty:
                    trend_s = int(rem.loc[rem['Returns'].abs().idxmax(), 'State'])
                    mapping[trend_s] = "TREND"
                best_model = model
                best_mapping = mapping
            else:
                return "UNKNOWN"
                
        # Predict current state (candle N, where N = current_row_idx)
        X_curr = df_train.iloc[current_row_idx][['Returns', 'Volatility']].values.reshape(1, -1)
        X_curr_scaled = scaler.transform(X_curr)
        curr_state = int(best_model.predict(X_curr_scaled)[0])
        regime = best_mapping.get(curr_state, "SIDEWAYS")
        
        return regime
        
    except Exception:
        return "UNKNOWN"


def build_cache_for_stock(symbol: str, tf: str) -> bool:
    W = TF_WINDOWS[tf]
    cache_file = CACHE_DIR / f"hmm_cache_{symbol}_{tf}_W{W}.pkl"
    
    df = load_stock_data(symbol, tf)
    if df is None or len(df) < W:
        return False
    
    try:
        indices = np.where(df.index >= START_DATE)[0]
        if len(indices) == 0:
            return False
            
        start_predict_idx = max(int(indices[0]), W)
        
        regimes = []
        for idx in range(start_predict_idx, len(df)):
            regime = train_hmm_and_predict(df, idx, W)
            regimes.append({
                'datetime': df.index[idx],
                'regime': regime,
            })
        
        if len(regimes) == 0:
            return False
            
        result_df = pd.DataFrame(regimes).set_index('datetime')
        
        with open(cache_file, 'wb') as f:
            pickle.dump(result_df, f)
        
        return True
        
    except Exception:
        return False


def process_symbol_worker(symbol: str) -> Tuple[str, int]:
    count = 0
    for tf in TF_WINDOWS.keys():
        if build_cache_for_stock(symbol, tf):
            count += 1
    return symbol, count


def enrich_single_file(excel_in: Path, excel_out: Path):
    log.info("Starting Excel enrichment from %s to %s...", excel_in, excel_out)
    xl = pd.ExcelFile(excel_in)
    sheets_dict = {sheet: pd.read_excel(excel_in, sheet_name=sheet) for sheet in xl.sheet_names}
    
    trades_sheet = get_trades_sheet_name(excel_in)
    df_trades = sheets_dict[trades_sheet]
    df_trades['Entry Time'] = pd.to_datetime(df_trades['Entry Time'])
    
    stock_col = get_stock_column(df_trades)
    symbols = df_trades[stock_col].dropna().astype(str).str.strip().unique().tolist()
    cache_store = {}
    
    for sym in symbols:
        for tf in ["30m", "1h"]:
            W = TF_WINDOWS[tf]
            fpath = CACHE_DIR / f"hmm_cache_{sym}_{tf}_W{W}.pkl"
            if fpath.exists():
                try:
                    with open(fpath, 'rb') as fp:
                        cache_store[(sym, tf)] = pickle.load(fp)
                except Exception:
                    cache_store[(sym, tf)] = None
            else:
                cache_store[(sym, tf)] = None
                
    regimes_30m = []
    regimes_1h = []
    
    for idx, row in df_trades.iterrows():
        sym = str(row[stock_col]).strip()
        entry_time = row['Entry Time']
        
        if pd.isna(entry_time):
            regimes_30m.append("UNKNOWN")
            regimes_1h.append("UNKNOWN")
            continue

        if getattr(entry_time, 'tzinfo', None) is not None:
            entry_time = entry_time.tz_localize(None)
            
        # 30m
        c30 = cache_store.get((sym, "30m"))
        if c30 is not None and not c30.empty:
            i30 = c30.index.searchsorted(entry_time, side='right') - 1
            r30 = str(c30.iloc[i30]['regime']) if i30 >= 0 else "UNKNOWN"
        else:
            r30 = "UNKNOWN"
            
        # 1h
        c1h = cache_store.get((sym, "1h"))
        if c1h is not None and not c1h.empty:
            i1h = c1h.index.searchsorted(entry_time, side='right') - 1
            r1h = str(c1h.iloc[i1h]['regime']) if i1h >= 0 else "UNKNOWN"
        else:
            r1h = "UNKNOWN"
            
        regimes_30m.append(r30)
        regimes_1h.append(r1h)
        
    df_trades['Regime_30m_W250'] = regimes_30m
    df_trades['Regime_1h_W500'] = regimes_1h
    
    with pd.ExcelWriter(excel_out, engine="openpyxl") as writer:
        for sname, sdf in sheets_dict.items():
            if sname == trades_sheet:
                df_trades.to_excel(writer, sheet_name=sname, index=False)
            else:
                sdf.to_excel(writer, sheet_name=sname, index=False)
        
    log.info("SUCCESS! Enriched Excel file generated at: %s", excel_out)
    
    if excel_in != excel_out:
        try:
            with pd.ExcelWriter(excel_in, engine="openpyxl") as writer:
                for sname, sdf in sheets_dict.items():
                    if sname == trades_sheet:
                        df_trades.to_excel(writer, sheet_name=sname, index=False)
                    else:
                        sdf.to_excel(writer, sheet_name=sname, index=False)
            log.info("Updated original input file at: %s", excel_in)
        except Exception as e:
            log.warning("Could not overwrite input file directly: %s", e)


def main():
    log.info("Cleaning stale cache directory: %s", CACHE_DIR)
    for f in CACHE_DIR.glob("*.pkl"):
        try:
            f.unlink()
        except Exception:
            pass
            
    log.info("=" * 70)
    log.info("  PROPER HMM REGIMES CACHE BUILDER")
    log.info("  Timeframes: 30m (W=250), 1h (W=500)")
    log.info("  Start Date: 2025-06-01")
    log.info("  Total Stocks: %d", len(STOCKS))
    log.info("=" * 70)
    
    workers = os.cpu_count()
    log.info("  Running parallel execution across %d CPU workers...", workers)
    
    completed_stocks = 0
    total_caches = 0
    
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_symbol_worker, symbol): symbol for symbol in STOCKS}
        
        for future in as_completed(futures):
            symbol, count = future.result()
            completed_stocks += 1
            total_caches += count
            
            if completed_stocks % 10 == 0 or completed_stocks == len(STOCKS):
                log.info(f"Progress: {completed_stocks}/{len(STOCKS)} stocks done ({total_caches} caches created)")
                
    log.info("=" * 70)
    log.info("Cache training complete (%d caches created). Enriching Excel trades file...", total_caches)
    log.info("=" * 70)
    
    enrich_single_file(EXCEL_FILE, EXCEL_FILE_OUT)


if __name__ == "__main__":
    main()
