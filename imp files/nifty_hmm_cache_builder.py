from __future__ import annotations

import logging
import sys
import pickle
import warnings
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
log = logging.getLogger("NIFTYHMMCacheBuilder")

# Configuration
W = 1000
DATA_FILE = PROJECT_ROOT / "15m.xlsx"
CACHE_FILE = PROJECT_ROOT / "nifty_15m_hmm_cache.pkl"


def load_nifty_data() -> Optional[pd.DataFrame]:
    """Load NIFTY 15m historical data and construct features."""
    if not DATA_FILE.exists():
        log.error(f"Data file {DATA_FILE} does not exist.")
        return None
    try:
        log.info(f"Loading data from {DATA_FILE}...")
        df = pd.read_excel(DATA_FILE)
        
        # Check and normalize column names
        df.columns = [c.strip().lower() for c in df.columns]
        expected_cols = {'datetime', 'open', 'high', 'low', 'close'}
        if not expected_cols.issubset(df.columns):
            log.error(f"Excel missing expected columns. Found: {df.columns.tolist()}")
            return None
        
        # Datetime conversion and sorting
        df['datetime'] = pd.to_datetime(df['datetime'])
        df.sort_values('datetime', inplace=True)
        df.set_index('datetime', inplace=True)
        
        # Feature Engineering:
        # Returns = ln(Close / Previous Close)
        df['Returns'] = np.log(df['close'] / df['close'].shift(1))
        # Volatility = rolling standard deviation of Returns (window = 20)
        df['Volatility'] = df['Returns'].rolling(window=20).std()
        
        # Drop rows that do not have features
        df.dropna(subset=['Returns', 'Volatility'], inplace=True)
        log.info(f"Loaded {len(df)} candles after feature calculation.")
        return df
    except Exception as e:
        log.error(f"Error loading NIFTY data: {e}")
        return None


def train_hmm_and_predict(df_train: pd.DataFrame, current_row_idx: int, W: int) -> str:
    """Exact replica of the training methodology from dev diff time frame hmm model train main.py."""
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
            # n_iter=30, tol=1e-2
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
        
    except Exception as e:
        log.warning(f"Error at index {current_row_idx}: {e}")
        return "UNKNOWN"


def main():
    log.info("=" * 70)
    log.info("  NIFTY 15m HMM CACHE BUILDER")
    log.info(f"  Lookback Window W: {W}")
    log.info("=" * 70)
    
    df = load_nifty_data()
    if df is None or len(df) < W:
        log.error("Insufficient data or error loading dataset.")
        return
        
    # Start prediction from the first candle that has W completed preceding candles.
    # If df has length L, indices go from 0 to L-1.
    # For current_row_idx = W, training window is [0 to W-1] (exactly W candles).
    # So we start predicting at index W (which is the W+1-th candle).
    start_predict_idx = W
    
    regimes = []
    
    log.info(f"Starting rolling walk-forward training for {len(df) - start_predict_idx} candles...")
    for idx in range(start_predict_idx, len(df)):
        regime = train_hmm_and_predict(df, idx, W)
        regimes.append({
            'datetime': df.index[idx],
            'regime': regime,
        })
        
        processed = idx - start_predict_idx + 1
        if processed % 100 == 0 or processed == (len(df) - start_predict_idx):
            log.info(f"  Progress: {processed}/{len(df) - start_predict_idx} candles done")
            
    if len(regimes) == 0:
        log.error("No regimes predicted.")
        return
        
    result_df = pd.DataFrame(regimes).set_index('datetime')
    
    with open(CACHE_FILE, 'wb') as f:
        pickle.dump(result_df, f)
        
    log.info(f"Built cache: {CACHE_FILE} with {len(result_df)} regimes.")
    log.info(f"First 5 predictions:")
    print(result_df.head())
    log.info("=" * 70)


if __name__ == "__main__":
    main()
