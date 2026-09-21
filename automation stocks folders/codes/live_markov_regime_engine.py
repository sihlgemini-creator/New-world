"""
live_markov_regime_engine.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
NIFTY500 Multi-Timeframe rolling Markov Regime Engine (Production Live Version)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import os
import sys
# Configure threading limits before importing numpy / scikit-learn
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import warnings
import logging
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter

import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM
import duckdb

# Disable warnings
warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("LiveMarkovRegime")

# Add parent directory to path to ensure importing from codes works
sys_path_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if sys_path_dir not in sys.path:
    sys.path.append(sys_path_dir)

from codes import config
from codes.engine import load_stock_data, load_symbols

# ─────────────────────────────────────────────────────────────────────────────
# 2. CONFIGURATION SECTION
# ─────────────────────────────────────────────────────────────────────────────
TIMEFRAMES = ["1h", "4h"]

TF_MINUTES = {
    "1h": 60,
    "4h": 240
}

TF_WEIGHTS = {
    "1h": 0.50,
    "4h": 0.50
}

TF_WINDOW_SIZES = {
    "1h": int(os.environ.get("TF_WINDOW_SIZE_1H", "500")),
    "4h": int(os.environ.get("TF_WINDOW_SIZE_4H", "400"))
}

TF_CONTEXT_SIZES = {
    "1h": int(os.environ.get("TF_CONTEXT_SIZE_1H", "50")),
    "4h": int(os.environ.get("TF_CONTEXT_SIZE_4H", "35"))
}

TF_LOAD_LIMITS = {
    "1h": 650,
    "4h": 550
}

MARKET_DB_PATH = config.SQL_DATABASE_PATH
SCANNER_DB_PATH = os.path.join(os.path.dirname(config.SQL_DATABASE_PATH), "live_scanner.duckdb")
REGIME_DB_PATH = os.path.join(os.path.dirname(config.SQL_DATABASE_PATH), "live_regime.duckdb")

SCANNER_NAME = "volatility_expansion_4h"
MODEL_NAME = "rolling_markov_regime_1h_4h"

ENABLE_EXCEL_EXPORT = os.getenv("ENABLE_EXCEL_EXPORT", "False").lower() == "true"
EXCEL_OUT = "live_markov_results.xlsx"

N_THREADS = int(os.environ.get("N_THREADS", "4"))
PERSIST_NON_LIVE_RESULTS = os.getenv("PERSIST_NON_LIVE_RESULTS", "False").lower() == "true"
VALIDATE_LIVE_EQUIVALENCE = os.getenv("VALIDATE_LIVE_EQUIVALENCE", "False").lower() == "true"

RUN_MODE = os.environ.get("MARKOV_RUN_MODE", "NORMAL_LIVE").upper()
CANDLE_TIMESTAMP_CONVENTION = os.environ.get("CANDLE_TIMESTAMP_CONVENTION", "OPEN_TIME").upper()
if CANDLE_TIMESTAMP_CONVENTION not in {"OPEN_TIME", "CLOSE_TIME"}:
    raise ValueError(f"Invalid CANDLE_TIMESTAMP_CONVENTION '{CANDLE_TIMESTAMP_CONVENTION}'. Must be 'OPEN_TIME' or 'CLOSE_TIME'.")
MARKOV_SYMBOL = os.environ.get("MARKOV_SYMBOL", "").strip()

MARKOV_EXECUTION_FILTER = {
    "ONE_H_ALLOWED_REGIMES": {
        "Sideways",
        "Bull",
        "Volatility Expansion"
    },
    "ONE_H_MIN_CONFIDENCE_EXCLUSIVE": 75.0,

    "FOUR_H_ALLOWED_REGIMES": {
        "Bull",
        "Volatility Expansion"
    },
    "FOUR_H_MIN_CONFIDENCE_EXCLUSIVE": 70.0
}


# For validation mode checks
VALIDATION_SYMBOL = os.environ.get("VALIDATION_SYMBOL", "").strip()
VALIDATION_TIMESTAMP = os.environ.get("VALIDATION_TIMESTAMP", "").strip()

# ─────────────────────────────────────────────────────────────────────────────
# 3. MATHEMATICAL HELPER FUNCTIONS (UNCHANGED)
# ─────────────────────────────────────────────────────────────────────────────
def calc_wilder_atr(df, p=14):
    h, l, c = df["high"], df["low"], df["close"]
    cp = c.shift(1)
    tr = pd.concat([h - l, (h - cp).abs(), (l - cp).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/p, adjust=False).mean()

def calculate_indicators(df):
    df = df.copy()
    
    # Calculate Returns
    df['Return'] = df['close'].pct_change()
    df['LogReturn'] = np.log(df['close'] / df['close'].shift(1))
    
    # Calculate Momentum
    df['ROC10'] = ((df['close'] / df['close'].shift(10)) - 1) * 100
    df['ROC20'] = ((df['close'] / df['close'].shift(20)) - 1) * 100
    df['ROC50'] = ((df['close'] / df['close'].shift(50)) - 1) * 100
    
    # Calculate Volatility
    df['ATR14'] = calc_wilder_atr(df, 14)
    df['ATRExpansion'] = df['ATR14'] / df['ATR14'].rolling(20).mean()
    
    df['RV'] = df['LogReturn'].rolling(20).std()
    df['RVExpansion'] = df['RV'] / df['RV'].rolling(50).mean()
    
    df['CurrentRange'] = df['high'] - df['low']
    df['RangeExpansion'] = df['CurrentRange'] / df['CurrentRange'].rolling(20).mean()
    
    df['VolumeExpansion'] = df['volume'] / df['volume'].rolling(20).mean()
    
    # Forward Returns for Expected Move Stats (Sheet 5)
    df['ForwardReturn10'] = (df['close'].shift(-10) - df['close']) / df['close'] * 100
    df['ForwardReturn20'] = (df['close'].shift(-20) - df['close']) / df['close'] * 100
    df['ForwardReturn50'] = (df['close'].shift(-50) - df['close']) / df['close'] * 100
    
    return df

def smooth_states_weighted(states):
    if len(states) < 3:
        return states
    smoothed = list(states)
    for i in range(1, len(states) - 1):
        vals = [states[i-1], states[i], states[i+1]]
        weights = [1, 2, 1]
        weighted_counts = {}
        for val, w in zip(vals, weights):
            weighted_counts[val] = weighted_counts.get(val, 0) + w
        smoothed[i] = max(weighted_counts, key=weighted_counts.get)
    return np.array(smoothed)

# Helper to calculate candle completion times based on timestamps (naive local Kolkata time)
def get_candle_completion_time(candle_timestamp: datetime, timeframe: str, timestamp_convention: str) -> datetime:
    candle_timestamp = pd.to_datetime(candle_timestamp).to_pydatetime()
    if timestamp_convention == "CLOSE_TIME":
        return candle_timestamp
    if timeframe == "1h":
        # EOD check for 15:15 candle: it closes at 15:30
        if candle_timestamp.hour == 15 and candle_timestamp.minute == 15:
            return candle_timestamp.replace(hour=15, minute=30, second=0, microsecond=0)
        else:
            return candle_timestamp + pd.Timedelta(minutes=60)
    elif timeframe == "4h":
        # EOD check for 13:15 candle: it closes at 15:30
        if candle_timestamp.hour == 13 and candle_timestamp.minute == 15:
            return candle_timestamp.replace(hour=15, minute=30, second=0, microsecond=0)
        else:
            return candle_timestamp + pd.Timedelta(minutes=240)
    else:
        return candle_timestamp

def get_latest_eligible_completed_candle(df: pd.DataFrame, timeframe: str, model_evaluation_timestamp: datetime, timestamp_convention: str):
    """
    Returns only candles that were fully completed at model_evaluation_timestamp.
    """
    if df.empty:
        return df, None, None
        
    times = df.index.to_series()
    
    if timestamp_convention == "CLOSE_TIME":
        completion_times = times
    else:
        if timeframe == "1h":
            is_eod = (times.dt.hour == 15) & (times.dt.minute == 15)
            completion_times = pd.Series(np.where(
                is_eod,
                times.dt.normalize() + pd.Timedelta(hours=15, minutes=30),
                times + pd.Timedelta(minutes=60)
            ), index=df.index)
        elif timeframe == "4h":
            is_eod = (times.dt.hour == 13) & (times.dt.minute == 15)
            completion_times = pd.Series(np.where(
                is_eod,
                times.dt.normalize() + pd.Timedelta(hours=15, minutes=30),
                times + pd.Timedelta(minutes=240)
            ), index=df.index)
        else:
            completion_times = times
            
    eligible_mask = completion_times <= model_evaluation_timestamp
    df_eligible = df[eligible_mask]
    
    if df_eligible.empty:
        return df_eligible, None, None
        
    latest_open = df_eligible.index[-1]
    latest_close = completion_times.loc[latest_open]
    
    return df_eligible, latest_open, latest_close

# ─────────────────────────────────────────────────────────────────────────────
# 4. TIMEFRAME WORKER TRAINER & PREDICTOR
# ─────────────────────────────────────────────────────────────────────────────
def train_and_predict_tf(symbol: str, tf: str, model_evaluation_timestamp: datetime) -> dict:
    """
    Loads completed candles up to model_evaluation_timestamp, trains HMM model, predicts
    hidden state sequences, maps regimes, and calculates composite confidence & persistence.
    """
    # 1. Load Warmup data from SQL DuckDB via engine wrapper
    df = load_stock_data(symbol, tf, limit=TF_LOAD_LIMITS[tf])
    if df.empty:
        return {"status": f"MISSING_{tf.upper()}_DATA"}
        
    df.columns = [c.lower() for c in df.columns]
    
    required_ohlcv = ["open", "high", "low", "close", "volume"]
    for col in required_ohlcv:
        if col not in df.columns:
            return {"status": f"MISSING_{tf.upper()}_DATA", "error": f"Required column '{col}' missing"}
            
    # Force to numeric (errors="coerce" turns invalid strings into NaNs)
    for col in required_ohlcv:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        
    # Drop any rows containing NaN in OHLCV columns
    df.dropna(subset=required_ohlcv, inplace=True)
    
    # Reject rows containing infinite values (+inf, -inf)
    is_finite = np.isfinite(df[required_ohlcv]).all(axis=1)
    df = df[is_finite]
    
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)
    df = df[~df.index.duplicated(keep="last")]
    
    # 2. Calculate technical indicators
    df_indicators = calculate_indicators(df)
    
    features = [
        'LogReturn',
        'ROC10',
        'ROC20',
        'ROC50',
        'ATRExpansion',
        'RVExpansion',
        'RangeExpansion',
        'VolumeExpansion'
    ]
    df_indicators.dropna(subset=features, inplace=True)
    
    # 3. Completed-candle safety filtering
    convention = os.environ.get("CANDLE_TIMESTAMP_CONVENTION", "OPEN_TIME").upper()
    df_completed, latest_open, latest_close = get_latest_eligible_completed_candle(df_indicators, tf, model_evaluation_timestamp, convention)
    
    window_size = TF_WINDOW_SIZES[tf]
    if len(df_completed) < window_size:
        return {"status": f"INSUFFICIENT_{tf.upper()}_HISTORY", "length": len(df_completed)}
        
    # Take latest training window
    df_train = df_completed.iloc[-window_size:].copy()
    
    # Mask forward returns inside training window to prevent look-ahead bias
    idx_names = df_train.index
    for horizon in [10, 20, 50]:
        col = f'ForwardReturn{horizon}'
        if col in df_train.columns:
            df_train.loc[idx_names[-horizon:], col] = np.nan
            
    # 4. Train Gaussian HMM
    try:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_train[features])
        
        model = GaussianHMM(n_components=4, covariance_type="full", n_iter=100, random_state=42)
        model.fit(X_scaled)
        
        # Predict hidden states
        df_train['state'] = model.predict(X_scaled)
        
        # Smooth states using weighted window
        smoothed_states = smooth_states_weighted(df_train['state'].values)
        df_train['state'] = smoothed_states
        
        # Predict posterior probabilities
        probs_full = model.predict_proba(X_scaled)
        
        # Dynamic State Classification
        state_stats = {}
        for state in range(4):
            sub = df_train[df_train['state'] == state]
            if len(sub) == 0:
                state_stats[state] = {
                    'mean_return': -999.0 if state == 0 else (999.0 if state == 1 else 0.0),
                    'mean_roc20': 0.0,
                    'mean_roc50': 0.0,
                    'mean_atr_exp': 0.0,
                    'mean_rv_exp': 0.0,
                }
            else:
                state_stats[state] = {
                    'mean_return': sub['Return'].mean(),
                    'mean_roc20': sub['ROC20'].mean(),
                    'mean_roc50': sub['ROC50'].mean(),
                    'mean_atr_exp': sub['ATRExpansion'].mean(),
                    'mean_rv_exp': sub['RVExpansion'].mean(),
                }
                
        states = list(state_stats.keys())
        vol_metrics = {s: state_stats[s]['mean_atr_exp'] + state_stats[s]['mean_rv_exp'] for s in states}
        vol_exp_state = max(vol_metrics, key=vol_metrics.get)
        remaining_3 = [s for s in states if s != vol_exp_state]
        sideways_state = min(remaining_3, key=vol_metrics.get)
        remaining_2 = [s for s in states if s not in [vol_exp_state, sideways_state]]
        state_a, state_b = remaining_2[0], remaining_2[1]
        
        if state_stats[state_a]['mean_return'] > state_stats[state_b]['mean_return']:
            bull_state, bear_state = state_a, state_b
        else:
            bull_state, bear_state = state_b, state_a
            
        mapping = {
            bull_state: "Bull",
            bear_state: "Bear",
            sideways_state: "Sideways",
            vol_exp_state: "Volatility Expansion"
        }
        
        # 5. Prediction Context Analysis
        context_size = TF_CONTEXT_SIZES[tf]
        state_seq = df_train['state'].values[-context_size:]
        probs_seq = probs_full[-context_size:]
        regimes_seq = [mapping[s] for s in state_seq]
        
        # Weighted context regime selection
        sum_weights = sum(range(1, context_size + 1))
        weighted_scores = {reg: 0.0 for reg in ["Bull", "Bear", "Sideways", "Volatility Expansion"]}
        for i, r_val in enumerate(regimes_seq):
            weight = i + 1
            weighted_scores[r_val] = weighted_scores.get(r_val, 0.0) + weight
            
        max_score = max(weighted_scores.values())
        tied_candidates = [r for r, score in weighted_scores.items() if score == max_score]
        
        if len(tied_candidates) == 1:
            candidate_regime = tied_candidates[0]
        else:
            # Resolve ties
            def get_tie_breaker_key(reg):
                state_idx = [s for s in range(4) if mapping[s] == reg][0]
                w_post = sum((idx_i + 1) * probs_seq[idx_i][state_idx] for idx_i in range(len(state_seq)) if regimes_seq[idx_i] == reg)
                
                consec = 0
                for r_val in reversed(regimes_seq):
                    if r_val == reg:
                        consec += 1
                    else:
                        break
                recency_idx = -1
                for idx_i in reversed(range(len(regimes_seq))):
                    if regimes_seq[idx_i] == reg:
                        recency_idx = idx_i
                        break
                return (w_post, consec, recency_idx)
                
            candidate_regime = max(tied_candidates, key=get_tie_breaker_key)
            
        # Calculate consecutive persistence for candidate
        consecutive_count = 0
        for r_val in reversed(regimes_seq):
            if r_val == candidate_regime:
                consecutive_count += 1
            else:
                break
        candidate_persistence = (consecutive_count / len(state_seq)) * 100.0
        
        # Calculate regime stability
        sorted_scores = sorted(weighted_scores.values(), reverse=True)
        dom_score = weighted_scores.get(candidate_regime, 0.0)
        second_score = sorted_scores[1] if len(sorted_scores) > 1 else 0.0
        regime_stability = dom_score - second_score
        
        # Switch count
        switch_count = sum(1 for i in range(len(state_seq) - 1) if state_seq[i] != state_seq[i+1])
        
        # Composite Confidence Score
        avg_posterior = np.mean([probs_seq[i][state_seq[i]] for i in range(len(state_seq))]) * 100.0
        weighted_posterior = np.average([probs_seq[i][state_seq[i]] for i in range(len(state_seq))], weights=[i + 1 for i in range(len(state_seq))]) * 100.0
        consistency = (weighted_scores.get(candidate_regime, 0.0) / sum_weights) * 100.0
        
        dom_state_index = [s for s in range(4) if mapping[s] == candidate_regime][0]
        transition_certainty = float(model.transmat_[dom_state_index][dom_state_index]) * 100.0
        stability_score = max(0.0, 1.0 - (switch_count / (len(state_seq) - 1))) * 100.0 if len(state_seq) > 1 else 100.0
        
        candidate_confidence = 0.3 * avg_posterior + 0.3 * weighted_posterior + 0.2 * consistency + 0.1 * transition_certainty + 0.1 * stability_score
        
        return {
            "status": "SUCCESS",
            "candidate_regime": candidate_regime,
            "candidate_confidence": candidate_confidence,
            "candidate_persistence": candidate_persistence,
            "avg_posterior": avg_posterior,
            "weighted_posterior": weighted_posterior,
            "stability_score": stability_score,
            "consistency": consistency,
            "weighted_scores": weighted_scores,
            "sum_weights": sum_weights,
            "transmat": model.transmat_.tolist(),
            "mapping": mapping,
            "regimes_seq": regimes_seq,
            "last_row_metrics": {
                "roc20": float(df_completed['ROC20'].iloc[-1]),
                "roc50": float(df_completed['ROC50'].iloc[-1]),
                "atr_expansion": float(df_completed['ATRExpansion'].iloc[-1]),
                "rv_expansion": float(df_completed['RVExpansion'].iloc[-1]),
                "range_expansion": float(df_completed['RangeExpansion'].iloc[-1]),
                "volume_expansion": float(df_completed['VolumeExpansion'].iloc[-1])
            },
            "source_candle_timestamp": latest_open,
            "source_candle_completed_at": latest_close,
            "eligible_candle_count": len(df_completed),
            "first_train_timestamp": df_train.index[0],
            "last_train_timestamp": df_train.index[-1]
        }
    except Exception as e:
        return {"status": "PREDICTION_FAILED", "error": str(e)}

# ─────────────────────────────────────────────────────────────────────────────
# 5. STOCK TASK PROCESSOR (PARALLEL DISPATCHER)
# ─────────────────────────────────────────────────────────────────────────────
def process_single_stock_hmm(symbol: str, signal_timestamp: datetime) -> dict:
    """
    Evaluates both 1H and 4H timeframes for a symbol up to signal_timestamp.
    Returns status and raw metric dicts to the parent process.
    """
    tf_results = {}
    
    convention = os.environ.get("CANDLE_TIMESTAMP_CONVENTION", "OPEN_TIME").upper()
    scanner_candle_timestamp = pd.to_datetime(signal_timestamp).tz_localize(None)
    model_evaluation_timestamp = get_candle_completion_time(scanner_candle_timestamp, "4h", convention)
    
    for tf in TIMEFRAMES:
        res = train_and_predict_tf(symbol, tf, model_evaluation_timestamp)
        tf_results[tf] = res
        
    return {
        "symbol": symbol,
        "tf_results": tf_results,
        "scanner_candle_timestamp": scanner_candle_timestamp,
        "model_evaluation_timestamp": model_evaluation_timestamp
    }

# ─────────────────────────────────────────────────────────────────────────────
# 6. DECISION ENGINE LOGIC (UNCHANGED)
# ─────────────────────────────────────────────────────────────────────────────
def determine_overall_regime_7tf(regs, weighted_score, n_bull, n_bear, n_sideways, n_vol):
    n_tf = len([r for r in regs if not pd.isna(r)])
    if n_tf == 0:
        return "Mixed"
    if n_bull == n_tf:
        return "Strong Bull"
    if n_bear == n_tf:
        return "Strong Bear"
    if n_sideways == n_tf:
        return "Sideways"
    if n_vol == n_tf:
        return "High Volatility"
        
    if weighted_score >= 0.75:
        return "Strong Bull"
    elif weighted_score >= 0.40:
        return "Bull"
    elif weighted_score >= 0.10:
        return "Weak Bull"
    elif weighted_score <= -0.75:
        return "Strong Bear"
    elif weighted_score <= -0.40:
        return "Bear"
    elif weighted_score <= -0.10:
        return "Weak Bear"
        
    if n_vol >= max(1, int(n_tf * 0.43)):
        return "High Volatility"
    if n_sideways >= max(1, int(n_tf * 0.43)):
        return "Sideways"
        
    return "Mixed"

def determine_recommendation(overall_regime, trade_grade, weighted_score):
    if "Strong Bull" in overall_regime:
        if trade_grade in ["A+", "A"]:
            return "Strong Buy"
        elif trade_grade == "B":
            return "Buy"
        else:
            return "Buy with Caution"
    elif "Bull" in overall_regime:
        if trade_grade in ["A+", "A"]:
            return "Buy"
        elif trade_grade in ["B", "C"]:
            return "Buy with Caution"
        else:
            return "Wait"
    elif "Weak Bull" in overall_regime:
        if trade_grade in ["A+", "A", "B"]:
            return "Buy with Caution"
        else:
            return "Wait"
    elif "Strong Bear" in overall_regime:
        if trade_grade in ["A+", "A"]:
            return "Strong Sell"
        elif trade_grade == "B":
            return "Sell"
        else:
            return "Sell"
    elif "Bear" in overall_regime:
        if trade_grade in ["A+", "A"]:
            return "Sell"
        elif trade_grade in ["B", "C"]:
            return "Sell"
        else:
            return "Wait"
    elif "Weak Bear" in overall_regime:
        if trade_grade in ["A+", "A", "B"]:
            return "Sell"
        else:
            return "Wait"
    elif "Sideways" in overall_regime:
        return "Wait"
    elif "High Volatility" in overall_regime:
        if weighted_score > 0.2:
            return "Buy with Caution"
        elif weighted_score < -0.2:
            return "Sell"
        else:
            return "Wait"
    elif "Mixed" in overall_regime:
        return "No Trade"
    else:
        return "No Trade"

# ─────────────────────────────────────────────────────────────────────────────
# 7. EXCEL EXPORT SERVICE
# ─────────────────────────────────────────────────────────────────────────────
def save_and_style_excel(df: pd.DataFrame, output_path: str):
    """
    Saves the live regimes to Excel and applies styled headers and borders.
    """
    logger.info(f"Exporting results to Excel: {output_path}")
    
    success = False
    for attempt in range(1, 6):
        try:
            df.to_excel(output_path, index=False)
            wb = openpyxl.load_workbook(output_path)
            ws = wb.active
            ws.title = "Live Regimes"
            
            header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
            alt_row_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
            normal_row_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
            
            header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
            data_font = Font(name="Segoe UI", size=10, color="1E293B")
            
            align_center = Alignment(horizontal="center", vertical="center")
            align_right = Alignment(horizontal="right", vertical="center")
            
            thin_border_side = Side(style='thin', color='E2E8F0')
            cell_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
            
            ws.freeze_panes = "A2"
            ws.row_dimensions[1].height = 28
            
            max_col = ws.max_column
            headers = [ws.cell(1, c).value for c in range(1, max_col + 1)]
            
            # Style headers
            for col_idx in range(1, max_col + 1):
                cell = ws.cell(row=1, column=col_idx)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = align_center
                cell.border = cell_border
                
            # Style rows
            for row_idx in range(2, ws.max_row + 1):
                ws.row_dimensions[row_idx].height = 20
                row_fill = alt_row_fill if row_idx % 2 == 0 else normal_row_fill
                
                for col_idx in range(1, max_col + 1):
                    cell = ws.cell(row=row_idx, column=col_idx)
                    cell.fill = row_fill
                    cell.font = data_font
                    cell.border = cell_border
                    
                    col_name = headers[col_idx - 1]
                    if col_name in ['Symbol', 'overall_regime', 'trade_grade', 'recommendation']:
                        cell.alignment = align_center
                    elif isinstance(cell.value, float):
                        cell.alignment = align_right
                        cell.number_format = '#,##0.00'
                    elif isinstance(cell.value, int):
                        cell.alignment = align_right
                        cell.number_format = '#,##0'
                        
            # Auto column widths
            for col in ws.columns:
                max_len = 0
                col_letter = get_column_letter(col[0].column)
                for cell in col:
                    max_len = max(max_len, len(str(cell.value or '')))
                ws.column_dimensions[col_letter].width = max(max_len + 4, 12)
                
            wb.save(output_path)
            wb.close()
            success = True
            break
        except Exception as e:
            logger.warning(f"[Excel attempt {attempt}/5] File locked: {e}")
            time.sleep(3)
            
    if not success:
        logger.error("Failed to style Excel output.")

def make_candidate_key(symbol, signal_timestamp):
    return (
        str(symbol).strip(),
        pd.to_datetime(signal_timestamp).tz_localize(None)
    )

def evaluate_markov_execution_filter(
    one_h_regime,
    one_h_confidence,
    four_h_regime,
    four_h_confidence
):
    one_h_regime_pass = False
    one_h_confidence_pass = False
    four_h_regime_pass = False
    four_h_confidence_pass = False
    failed_conditions = []
    
    # 1H Regime
    allowed_1h = MARKOV_EXECUTION_FILTER["ONE_H_ALLOWED_REGIMES"]
    if one_h_regime in allowed_1h:
        one_h_regime_pass = True
    else:
        failed_conditions.append("1H_REGIME_NOT_ALLOWED")
        
    # 1H Confidence
    min_1h_conf = MARKOV_EXECUTION_FILTER["ONE_H_MIN_CONFIDENCE_EXCLUSIVE"]
    if one_h_confidence is not None and not pd.isna(one_h_confidence) and one_h_confidence > min_1h_conf:
        one_h_confidence_pass = True
    else:
        failed_conditions.append("1H_CONFIDENCE_NOT_ABOVE_75")
        
    # 4H Regime
    allowed_4h = MARKOV_EXECUTION_FILTER["FOUR_H_ALLOWED_REGIMES"]
    if four_h_regime in allowed_4h:
        four_h_regime_pass = True
    else:
        failed_conditions.append("4H_REGIME_NOT_ALLOWED")
        
    # 4H Confidence
    min_4h_conf = MARKOV_EXECUTION_FILTER["FOUR_H_MIN_CONFIDENCE_EXCLUSIVE"]
    if four_h_confidence is not None and not pd.isna(four_h_confidence) and four_h_confidence > min_4h_conf:
        four_h_confidence_pass = True
    else:
        failed_conditions.append("4H_CONFIDENCE_NOT_ABOVE_70")
        
    is_valid_for_execution = (
        one_h_regime_pass and 
        one_h_confidence_pass and 
        four_h_regime_pass and 
        four_h_confidence_pass
    )
    
    return {
        "is_valid_for_execution": is_valid_for_execution,
        "one_h_regime_pass": one_h_regime_pass,
        "one_h_confidence_pass": one_h_confidence_pass,
        "four_h_regime_pass": four_h_regime_pass,
        "four_h_confidence_pass": four_h_confidence_pass,
        "failed_conditions": failed_conditions
    }

RESULT_COLUMNS = [
    'symbol',
    'scanner_signal_timestamp',
    'model_name',
    'scanner_rank',
    'scanner_rank_score',
    'model_run_timestamp',
    'model_evaluation_timestamp',
    'one_h_status',
    'one_h_error_message',
    'one_h_source_candle_timestamp',
    'one_h_source_candle_completed_at',
    'one_h_regime',
    'one_h_confidence',
    'one_h_persistence',
    'one_h_roc20',
    'one_h_roc50',
    'one_h_atr_expansion',
    'one_h_rv_expansion',
    'one_h_range_expansion',
    'one_h_volume_expansion',
    'four_h_status',
    'four_h_error_message',
    'four_h_source_candle_timestamp',
    'four_h_source_candle_completed_at',
    'four_h_regime',
    'four_h_confidence',
    'four_h_persistence',
    'four_h_roc20',
    'four_h_roc50',
    'four_h_atr_expansion',
    'four_h_rv_expansion',
    'four_h_range_expansion',
    'four_h_volume_expansion',
    'agreement_pct',
    'weighted_confidence',
    'weighted_persistence',
    'trend_strength_score',
    'trade_quality_score',
    'weighted_score',
    'overall_regime',
    'trade_grade',
    'recommendation',
    'status',
    'error_message',
    'scanner_batch_timestamp',
    'source_candle_timestamp',
    'source_candle_completed_at',
    'scan_timestamp',
    'markov_processed_at',
    'one_h_regime_filter_pass',
    'one_h_confidence_filter_pass',
    'four_h_regime_filter_pass',
    'four_h_confidence_filter_pass',
    'markov_execution_valid',
    'markov_filter_failed_conditions'
]

COLUMN_TYPES = {
    'symbol': 'VARCHAR',
    'scanner_signal_timestamp': 'TIMESTAMP',
    'model_name': 'VARCHAR',
    'scanner_rank': 'INTEGER',
    'scanner_rank_score': 'DOUBLE',
    'model_run_timestamp': 'TIMESTAMP',
    'model_evaluation_timestamp': 'TIMESTAMP',
    'one_h_status': 'VARCHAR',
    'one_h_error_message': 'VARCHAR',
    'one_h_source_candle_timestamp': 'TIMESTAMP',
    'one_h_source_candle_completed_at': 'TIMESTAMP',
    'one_h_regime': 'VARCHAR',
    'one_h_confidence': 'DOUBLE',
    'one_h_persistence': 'DOUBLE',
    'one_h_roc20': 'DOUBLE',
    'one_h_roc50': 'DOUBLE',
    'one_h_atr_expansion': 'DOUBLE',
    'one_h_rv_expansion': 'DOUBLE',
    'one_h_range_expansion': 'DOUBLE',
    'one_h_volume_expansion': 'DOUBLE',
    'four_h_status': 'VARCHAR',
    'four_h_error_message': 'VARCHAR',
    'four_h_source_candle_timestamp': 'TIMESTAMP',
    'four_h_source_candle_completed_at': 'TIMESTAMP',
    'four_h_regime': 'VARCHAR',
    'four_h_confidence': 'DOUBLE',
    'four_h_persistence': 'DOUBLE',
    'four_h_roc20': 'DOUBLE',
    'four_h_roc50': 'DOUBLE',
    'four_h_atr_expansion': 'DOUBLE',
    'four_h_rv_expansion': 'DOUBLE',
    'four_h_range_expansion': 'DOUBLE',
    'four_h_volume_expansion': 'DOUBLE',
    'agreement_pct': 'DOUBLE',
    'weighted_confidence': 'DOUBLE',
    'weighted_persistence': 'DOUBLE',
    'trend_strength_score': 'DOUBLE',
    'trade_quality_score': 'DOUBLE',
    'weighted_score': 'DOUBLE',
    'overall_regime': 'VARCHAR',
    'trade_grade': 'VARCHAR',
    'recommendation': 'VARCHAR',
    'status': 'VARCHAR',
    'error_message': 'VARCHAR',
    'scanner_batch_timestamp': 'TIMESTAMP',
    'source_candle_timestamp': 'TIMESTAMP',
    'source_candle_completed_at': 'TIMESTAMP',
    'scan_timestamp': 'TIMESTAMP',
    'markov_processed_at': 'TIMESTAMP',
    'one_h_regime_filter_pass': 'BOOLEAN',
    'one_h_confidence_filter_pass': 'BOOLEAN',
    'four_h_regime_filter_pass': 'BOOLEAN',
    'four_h_confidence_filter_pass': 'BOOLEAN',
    'markov_execution_valid': 'BOOLEAN',
    'markov_filter_failed_conditions': 'VARCHAR'
}

def create_default_row(sym, sig_ts, rank, score, eval_ts, batch_ts, scan_ts):
    row = {col: None for col in RESULT_COLUMNS}
    row.update({
        'symbol': sym,
        'scanner_signal_timestamp': sig_ts,
        'model_name': MODEL_NAME,
        'scanner_rank': rank,
        'scanner_rank_score': score,
        'model_run_timestamp': datetime.now(),
        'model_evaluation_timestamp': eval_ts,
        'scanner_batch_timestamp': batch_ts,
        'source_candle_timestamp': sig_ts,
        'source_candle_completed_at': eval_ts,
        'scan_timestamp': scan_ts,
        'markov_processed_at': datetime.now()
    })
    return row

def get_create_table_ddl(table_name):
    lines = []
    for col in RESULT_COLUMNS:
        sql_type = COLUMN_TYPES[col]
        lines.append(f"    {col} {sql_type}")
    col_defs = ",\n".join(lines)
    return f"CREATE TABLE IF NOT EXISTS {table_name} (\n{col_defs},\n    PRIMARY KEY (symbol, scanner_signal_timestamp, model_name)\n);"

def migrate_regime_tables_schema(conn):
    existing_cols_results = [col[1].lower() for col in conn.execute("PRAGMA table_info(live_regime_results);").fetchall()]
    for col_name in RESULT_COLUMNS:
        if col_name.lower() not in existing_cols_results:
            col_type = COLUMN_TYPES[col_name]
            conn.execute(f"ALTER TABLE live_regime_results ADD COLUMN {col_name} {col_type};")
            logger.info(f"Migrated live_regime_results: added column {col_name} ({col_type})")

# ─────────────────────────────────────────────────────────────────────────────
# 8. MAIN ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    
    # 0. Print banner
    logger.info("TIMESTAMP CONVENTION: timezone-naive local time (Kolkata)")
    
    # Print configuration details
    print("\n" + "=" * 80)
    print("  LIVE MARKOV REGIME ENGINE")
    print(f"  Run Mode:             {RUN_MODE}")
    print(f"  Market DB:            {MARKET_DB_PATH}")
    print(f"  Scanner DB:           {SCANNER_DB_PATH}")
    print(f"  Regime DB:            {REGIME_DB_PATH}")
    print(f"  Timestamp Convention: {CANDLE_TIMESTAMP_CONVENTION}")
    print(f"  Timeframes:           {TIMEFRAMES}")
    print(f"  1H Training Window:   {TF_WINDOW_SIZES['1h']} candles")
    print(f"  4H Training Window:   {TF_WINDOW_SIZES['4h']} candles")
    print(f"  1H Context:           {TF_CONTEXT_SIZES['1h']} states")
    print(f"  4H Context:           {TF_CONTEXT_SIZES['4h']} states")
    print(f"  Workers:              {N_THREADS}")
    print("=" * 80 + "\n")
    
    # 1. Verify market database and scanner database exist
    if not os.path.exists(MARKET_DB_PATH):
        raise FileNotFoundError(f"Market database not found at: {MARKET_DB_PATH}")
    if not os.path.exists(SCANNER_DB_PATH):
        raise FileNotFoundError(f"Scanner database not found at: {SCANNER_DB_PATH}")
        
    # 2. Read scanner state
    conn_s = None
    try:
        conn_s = duckdb.connect(SCANNER_DB_PATH, read_only=True)
        res = conn_s.execute("""
            SELECT last_processed_candle, last_scan_timestamp, status, stocks_scanned, signals_found
            FROM scanner_state
            WHERE scanner_name = ?;
        """, [SCANNER_NAME]).fetchone()
    except Exception as e:
        raise RuntimeError(f"Failed to query scanner state from {SCANNER_DB_PATH}: {e}")
    finally:
        if conn_s is not None:
            conn_s.close()
            
    if not res:
        raise ValueError(f"No scanner state found for scanner '{SCANNER_NAME}' in database.")
        
    latest_scanner_timestamp = res[0]
    scanner_status = res[2]
    
    if scanner_status != "SUCCESS":
        logger.warning(f"Scanner status is '{scanner_status}' (not SUCCESS). Skipping HMM regime execution.")
        return
        
    # 3. Check regime_engine_state in live_regime.duckdb
    os.makedirs(os.path.dirname(REGIME_DB_PATH), exist_ok=True)
    conn_r = None
    last_processed_scanner = None
    try:
        conn_r = duckdb.connect(REGIME_DB_PATH)
        conn_r.execute("""
        CREATE TABLE IF NOT EXISTS regime_engine_state (
            model_name VARCHAR PRIMARY KEY,
            last_processed_scanner_timestamp TIMESTAMP,
            last_run_timestamp TIMESTAMP,
            status VARCHAR,
            candidates_received INTEGER,
            candidates_processed INTEGER,
            candidates_failed INTEGER
        );
        """)
        
        row_state = conn_r.execute("SELECT last_processed_scanner_timestamp FROM regime_engine_state WHERE model_name = ?;", [MODEL_NAME]).fetchone()
        last_processed_scanner = row_state[0] if row_state else None
    except Exception as e:
        logger.error(f"Failed to query regime engine state: {e}")
    finally:
        if conn_r is not None:
            conn_r.close()
            
    # For comparisons, normalize target timestamps
    latest_scanner_ts = pd.to_datetime(latest_scanner_timestamp).tz_localize(None)
    last_processed_scanner_ts = pd.to_datetime(last_processed_scanner).tz_localize(None) if last_processed_scanner is not None else None
    
    logger.info(f"Scanner timestamp: {latest_scanner_ts} | Last processed HMM timestamp: {last_processed_scanner_ts}")
    
    if RUN_MODE == "NORMAL_LIVE":
        if last_processed_scanner_ts is not None and latest_scanner_ts <= last_processed_scanner_ts:
            logger.info("NO NEW SCANNER BATCH -> SKIP MARKOV -> SKIP API ROUTING.")
            print("\n" + "=" * 50)
            print("  HMM ENGINE FINAL EXECUTION SUMMARY (BYPASS)")
            print("=" * 50)
            print("  Status: NO NEW SCANNER BATCH")
            print("=" * 50 + "\n")
            return
    
    # 4. Load candidates from current_live_matches
    conn_sc = None
    try:
        conn_sc = duckdb.connect(SCANNER_DB_PATH, read_only=True)
        df_candidates = conn_sc.execute("SELECT * FROM current_live_matches;").df()
    except Exception as e:
        logger.error(f"Failed to SELECT * FROM current_live_matches: {e}")
        df_candidates = pd.DataFrame()
    finally:
        if conn_sc is not None:
            conn_sc.close()
            
    raw_scanner_rows = len(df_candidates)
    
    # Standardize columns to lowercase if dataframe is not empty
    if not df_candidates.empty:
        df_candidates.columns = [c.lower() for c in df_candidates.columns]
        
        # Ensure we have symbol and signal_timestamp columns
        if 'symbol' not in df_candidates.columns:
            logger.warning("No 'symbol' column found in current_live_matches candidates.")
            df_candidates = pd.DataFrame()
        else:
            if 'signal_timestamp' not in df_candidates.columns:
                if 'scan_timestamp' in df_candidates.columns:
                    df_candidates['signal_timestamp'] = df_candidates['scan_timestamp']
                else:
                    df_candidates['signal_timestamp'] = latest_scanner_timestamp
            
            # Ensure final_rank and rank_score exist for dictionary mappings
            if 'final_rank' not in df_candidates.columns:
                df_candidates['final_rank'] = None
            if 'rank_score' not in df_candidates.columns:
                df_candidates['rank_score'] = None
    else:
        df_candidates = pd.DataFrame()
        
    # Deduplicate candidates using make_candidate_key helper
    unique_candidates = {}
    for _, row in df_candidates.iterrows():
        sym = row['symbol']
        sig_ts = row['signal_timestamp']
        cand_key = make_candidate_key(sym, sig_ts)
        if cand_key not in unique_candidates:
            unique_candidates[cand_key] = {
                'symbol': cand_key[0],
                'signal_timestamp': cand_key[1],
                'final_rank': row.get('final_rank'),
                'rank_score': row.get('rank_score')
            }
            
    unique_candidate_count = len(unique_candidates)
    exact_duplicates_removed = raw_scanner_rows - unique_candidate_count
    
    # 5. Apply SINGLE_SYMBOL filter if requested
    if RUN_MODE == "SINGLE_SYMBOL":
        if not MARKOV_SYMBOL:
            raise ValueError("MARKOV_SYMBOL env variable must be set in SINGLE_SYMBOL mode!")
        unique_candidates = {
            k: v for k, v in unique_candidates.items()
            if k[0].upper() == MARKOV_SYMBOL.upper()
        }
        unique_candidate_count = len(unique_candidates)
        
    # Consistency check: prove that each candidate belongs to the current scanner batch
    current_scanner_batch_timestamp = pd.to_datetime(latest_scanner_timestamp).tz_localize(None)
    
    # Verify model evaluation timestamp is not before scanner candle timestamp
    scanner_completion_time = get_candle_completion_time(current_scanner_batch_timestamp, "4h", CANDLE_TIMESTAMP_CONVENTION)
    if scanner_completion_time < current_scanner_batch_timestamp:
        raise ValueError(f"Model evaluation timestamp ({scanner_completion_time}) cannot be before scanner candle timestamp ({current_scanner_batch_timestamp})")
        
    # Logging startup and batch info
    logger.info(f"Scanner Candle Stored Timestamp:   {current_scanner_batch_timestamp}")
    logger.info(f"Timestamp Convention:             {CANDLE_TIMESTAMP_CONVENTION}")
    logger.info(f"Derived Model Evaluation Timestamp: {scanner_completion_time}")
    logger.info(f"Raw Scanner Rows:                 {raw_scanner_rows}")
    logger.info(f"Exact Duplicates Removed:         {exact_duplicates_removed}")
    logger.info(f"Unique Candidate Keys:             {unique_candidate_count}")
    
    valid_candidates = []
    stale_batch_candidates_list = []
    
    for cand_key, cand_data in unique_candidates.items():
        cand_ts = cand_data['signal_timestamp']
        if cand_ts != current_scanner_batch_timestamp:
            logger.warning(
                f"STALE SCANNER CANDIDATE: Symbol={cand_data['symbol']}, "
                f"candidate timestamp={cand_ts}, "
                f"current scanner batch timestamp={current_scanner_batch_timestamp}. "
                f"Reason: Candidate timestamp does not match latest scanner state timestamp."
            )
            stale_batch_candidates_list.append(cand_data)
        else:
            valid_candidates.append(cand_data)
            
    current_batch_valid_candidates = len(valid_candidates)
    stale_batch_candidates = len(stale_batch_candidates_list)
    
    logger.info(f"Current-Batch Valid Candidates:   {current_batch_valid_candidates}")
    logger.info(f"Stale/Invalid Batch Candidates:   {stale_batch_candidates}")
    
    # Setup for empty batch or parallel task runner
    # Prepare list for final results and default rows builder
    final_results = []
    hysteresis_updates = []
    
    # Append stale candidates with status STALE_SCANNER_CANDIDATE
    for stale_cand in stale_batch_candidates_list:
        sym = stale_cand['symbol']
        sig_ts = stale_cand['signal_timestamp']
        rank = stale_cand['final_rank']
        score = stale_cand['rank_score']
        eval_ts = get_candle_completion_time(sig_ts, "4h", CANDLE_TIMESTAMP_CONVENTION)
        
        row_stale = create_default_row(
            sym, sig_ts, rank, score, eval_ts,
            batch_ts=current_scanner_batch_timestamp,
            scan_ts=latest_scanner_timestamp
        )
        row_stale.update({
            'status': 'STALE_SCANNER_CANDIDATE',
            'error_message': 'Candidate timestamp does not match current scanner batch timestamp',
            'one_h_regime_filter_pass': False,
            'one_h_confidence_filter_pass': False,
            'four_h_regime_filter_pass': False,
            'four_h_confidence_filter_pass': False,
            'markov_execution_valid': False,
            'markov_filter_failed_conditions': 'STALE_SCANNER_CANDIDATE'
        })
        final_results.append(row_stale)
        
    # Check if there are zero valid current-batch candidates
    if current_batch_valid_candidates == 0:
        logger.warning("No valid current-batch candidates to process. Finalizing batch...")
        write_enabled = (RUN_MODE == "NORMAL_LIVE" or PERSIST_NON_LIVE_RESULTS)
        if write_enabled:
            conn_w = None
            try:
                conn_w = duckdb.connect(REGIME_DB_PATH)
                conn_w.execute("BEGIN TRANSACTION;")
                
                # Ensure tables exist
                conn_w.execute(get_create_table_ddl("live_regime_results"))
                migrate_regime_tables_schema(conn_w)
                
                # Recreate current_live_regime_results
                conn_w.execute("DROP TABLE IF EXISTS current_live_regime_results;")
                conn_w.execute("CREATE TABLE current_live_regime_results AS SELECT * FROM live_regime_results WHERE 1 = 0;")
                
                if RUN_MODE == "NORMAL_LIVE":
                    # Clear matches
                    conn_w.execute("DELETE FROM current_live_regime_results;")
                    
                    # If we have stale candidates, we can insert them into current matches & history
                    if final_results:
                        df_stale = pd.DataFrame(final_results)
                        df_stale = df_stale.reindex(columns=RESULT_COLUMNS)
                        df_stale = df_stale.where(pd.notnull(df_stale), None)
                        
                        col_list_str = ", ".join(RESULT_COLUMNS)
                        conn_w.execute(f"INSERT INTO live_regime_results ({col_list_str}) SELECT {col_list_str} FROM df_stale;")
                        conn_w.execute(f"INSERT INTO current_live_regime_results ({col_list_str}) SELECT {col_list_str} FROM df_stale;")
                    
                    # Update engine_state
                    if raw_scanner_rows > 0:
                        # Stale-only batch validation failure: do not advance timestamp
                        conn_w.execute("""
                            INSERT INTO regime_engine_state (
                                model_name, last_processed_scanner_timestamp, last_run_timestamp, status, candidates_received, candidates_processed, candidates_failed
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT (model_name) DO UPDATE SET
                                last_run_timestamp = EXCLUDED.last_run_timestamp,
                                status = EXCLUDED.status,
                                candidates_received = EXCLUDED.candidates_received,
                                candidates_processed = EXCLUDED.candidates_processed,
                                candidates_failed = EXCLUDED.candidates_failed;
                        """, [MODEL_NAME, last_processed_scanner, datetime.now(), "BATCH_VALIDATION_FAILED", raw_scanner_rows, 0, stale_batch_candidates])
                        logger.warning(f"Batch validation failed for stale-only candidates. Engine state marked BATCH_VALIDATION_FAILED.")
                    else:
                        # True empty batch: successful empty run
                        conn_w.execute("""
                            INSERT INTO regime_engine_state (
                                model_name, last_processed_scanner_timestamp, last_run_timestamp, status, candidates_received, candidates_processed, candidates_failed
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT (model_name) DO UPDATE SET
                                last_processed_scanner_timestamp = EXCLUDED.last_processed_scanner_timestamp,
                                last_run_timestamp = EXCLUDED.last_run_timestamp,
                                status = EXCLUDED.status,
                                candidates_received = EXCLUDED.candidates_received,
                                candidates_processed = EXCLUDED.candidates_processed,
                                candidates_failed = EXCLUDED.candidates_failed;
                        """, [MODEL_NAME, latest_scanner_timestamp, datetime.now(), "SUCCESS", raw_scanner_rows, 0, 0])
                        logger.info(f"True empty batch. Engine state updated to SUCCESS.")
                    
                conn_w.execute("COMMIT;")
                logger.info("[Live] Successfully completed empty/stale candidates batch transaction.")
            except Exception as err:
                if conn_w is not None:
                    conn_w.execute("ROLLBACK;")
                logger.error(f"Failed to finalize empty candidates batch: {err}")
                raise err
            finally:
                if conn_w is not None:
                    conn_w.close()
                    
        # Print summary and exit cleanly
        print("\n" + "=" * 50)
        print("  HMM ENGINE FINAL EXECUTION SUMMARY (EMPTY BATCH)")
        print("=" * 50)
        print(f"Candidates received:  {raw_scanner_rows}")
        print(f"Processed:            0")
        print(f"Failed:               {stale_batch_candidates}")
        print(f"Skipped:              0")
        print("=" * 50 + "\n")
        return
        
    # 6. Process HMM in parallel
    raw_tf_results = {}
    tasks_submitted = 0
    worker_outcomes_received = 0
    worker_success = 0
    worker_failure = 0
    
    with ProcessPoolExecutor(max_workers=N_THREADS) as executor:
        futures = {
            executor.submit(process_single_stock_hmm, item['symbol'], item['signal_timestamp']): (item['symbol'], item['signal_timestamp'])
            for item in valid_candidates
        }
        tasks_submitted = len(futures)
        
        # Hard Submission Reconciliation
        expected_tasks = len(valid_candidates)
        if tasks_submitted != expected_tasks:
            raise RuntimeError(f"TASK SUBMISSION RECONCILIATION FAILED: tasks_submitted ({tasks_submitted}) != expected_tasks ({expected_tasks})")
            
        logger.info(f"Tasks Submitted: {tasks_submitted}")
        
        for future in as_completed(futures):
            sym, sig_ts = futures[future]
            worker_outcomes_received += 1
            try:
                res = future.result()
                candidate_key = make_candidate_key(sym, sig_ts)
                raw_tf_results[candidate_key] = res
                
                # Verify HMM outcome status
                tf_res = res.get("tf_results", {})
                is_ok = False
                for tf in TIMEFRAMES:
                    if tf_res.get(tf, {}).get("status") == "SUCCESS":
                        is_ok = True
                        break
                if is_ok:
                    worker_success += 1
                else:
                    worker_failure += 1
            except Exception as e:
                logger.error(f"Worker execution failed for {sym}: {e}")
                candidate_key = make_candidate_key(sym, sig_ts)
                raw_tf_results[candidate_key] = {"symbol": sym, "error": str(e)}
                worker_failure += 1
                
    # Hard Outcome Reconciliation
    if worker_outcomes_received != tasks_submitted:
        raise RuntimeError(f"WORKER OUTCOME RECONCILIATION FAILED: outcomes received ({worker_outcomes_received}) != tasks submitted ({tasks_submitted})")
    if worker_success + worker_failure != tasks_submitted:
        raise RuntimeError(f"WORKER OUTCOME RECONCILIATION FAILED: success ({worker_success}) + failure ({worker_failure}) != tasks submitted ({tasks_submitted})")
        
    # 7. Parent Process Post-Processing: load hysteresis state, apply hysteresis, combine timeframes
    conn_r = None
    prev_regimes_state = {}
    try:
        conn_r = duckdb.connect(REGIME_DB_PATH)
        conn_r.execute("""
        CREATE TABLE IF NOT EXISTS regime_hysteresis_state (
            symbol VARCHAR,
            timeframe VARCHAR,
            previous_regime VARCHAR,
            previous_confidence DOUBLE,
            previous_persistence DOUBLE,
            source_candle_timestamp TIMESTAMP,
            updated_at TIMESTAMP,
            PRIMARY KEY (symbol, timeframe)
        );
        """)
        
        rows = conn_r.execute("SELECT symbol, timeframe, previous_regime, previous_confidence, previous_persistence FROM regime_hysteresis_state;").fetchall()
        for r in rows:
            prev_regimes_state[(r[0], r[1])] = {
                'regime': r[2],
                'confidence': r[3],
                'persistence': r[4]
            }
    except Exception as e:
        logger.warning(f"Failed to query regime_hysteresis_state: {e}")
    finally:
        if conn_r is not None:
            conn_r.close()
            
    final_results = []
    hysteresis_updates = []
    
    score_map = {"Bull": 1.0, "Bear": -1.0, "Sideways": 0.0, "Volatility Expansion": 0.0}
    
    successful_count = 0
    failed_count = 0
    
    recommendation_counts = Counter()
    
    for item in valid_candidates:
        symbol = item['symbol']
        signal_timestamp = item['signal_timestamp']
        scanner_rank = item.get('final_rank', None)
        scanner_rank_score = item.get('rank_score', None)
        
        evaluation_timestamp = pd.to_datetime(signal_timestamp).tz_localize(None)
        model_evaluation_timestamp = get_candle_completion_time(evaluation_timestamp, "4h", CANDLE_TIMESTAMP_CONVENTION)
        
        candidate_key = make_candidate_key(symbol, evaluation_timestamp)
        raw_res = raw_tf_results.get(candidate_key, {})
        if "error" in raw_res:
            failed_count += 1
            row_err = create_default_row(
                symbol, signal_timestamp, scanner_rank, scanner_rank_score, model_evaluation_timestamp,
                batch_ts=current_scanner_batch_timestamp,
                scan_ts=latest_scanner_timestamp
            )
            filter_res = evaluate_markov_execution_filter(None, None, None, None)
            row_err.update({
                'status': 'UNEXPECTED_ERROR',
                'error_message': raw_res["error"],
                'one_h_regime_filter_pass': filter_res['one_h_regime_pass'],
                'one_h_confidence_filter_pass': filter_res['one_h_confidence_pass'],
                'four_h_regime_filter_pass': filter_res['four_h_regime_pass'],
                'four_h_confidence_filter_pass': filter_res['four_h_confidence_pass'],
                'markov_execution_valid': filter_res['is_valid_for_execution'],
                'markov_filter_failed_conditions': ", ".join(filter_res['failed_conditions']) if filter_res['failed_conditions'] else "NONE"
            })
            final_results.append(row_err)
            continue
            
        tf_results = raw_res.get("tf_results", {})
        
        # Check if both timeframes failed
        all_failed = True
        for tf in TIMEFRAMES:
            tf_res = tf_results.get(tf, {})
            if tf_res.get("status") == "SUCCESS":
                all_failed = False
                break
                
        if all_failed:
            failed_count += 1
            errs = "; ".join([f"{tf}: {tf_results.get(tf, {}).get('status', 'FAILED')}" for tf in TIMEFRAMES])
            row_fail = create_default_row(
                symbol, signal_timestamp, scanner_rank, scanner_rank_score, model_evaluation_timestamp,
                batch_ts=current_scanner_batch_timestamp,
                scan_ts=latest_scanner_timestamp
            )
            filter_res = evaluate_markov_execution_filter(None, None, None, None)
            row_fail.update({
                'overall_regime': 'Mixed',
                'trade_grade': 'Avoid',
                'recommendation': 'No Trade',
                'status': 'MODEL_DATA_UNAVAILABLE',
                'error_message': errs,
                'one_h_status': tf_results.get('1h', {}).get('status', 'FAILED'),
                'four_h_status': tf_results.get('4h', {}).get('status', 'FAILED'),
                'one_h_regime_filter_pass': filter_res['one_h_regime_pass'],
                'one_h_confidence_filter_pass': filter_res['one_h_confidence_pass'],
                'four_h_regime_filter_pass': filter_res['four_h_regime_pass'],
                'four_h_confidence_filter_pass': filter_res['four_h_confidence_pass'],
                'markov_execution_valid': filter_res['is_valid_for_execution'],
                'markov_filter_failed_conditions': ", ".join(filter_res['failed_conditions']) if filter_res['failed_conditions'] else "NONE"
            })
            final_results.append(row_fail)
            recommendation_counts["No Trade"] += 1
            continue
            
        # Apply Hysteresis for each timeframe
        post_processed_tf = {}
        tf_hysteresis_temp = []
        
        for tf in TIMEFRAMES:
            tf_res = tf_results.get(tf, {})
            if tf_res.get("status") != "SUCCESS":
                post_processed_tf[tf] = None
                continue
                
            candidate_regime = tf_res['candidate_regime']
            candidate_confidence = tf_res['candidate_confidence']
            candidate_persistence = tf_res['candidate_persistence']
            consistency = tf_res['consistency']
            sum_weights = tf_res['sum_weights']
            weighted_scores = tf_res['weighted_scores']
            regimes_seq = tf_res['regimes_seq']
            transmat = tf_res['transmat']
            mapping = tf_res['mapping']
            avg_posterior = tf_res['avg_posterior']
            weighted_posterior = tf_res['weighted_posterior']
            stability_score = tf_res['stability_score']
            
            # Fetch previous regime state
            prev_key = (symbol, tf)
            prev_reg_info = prev_regimes_state.get(prev_key)
            prev_reg = prev_reg_info['regime'] if prev_reg_info else None
            
            if prev_reg is None:
                regime = candidate_regime
                persistence = candidate_persistence
                confidence = candidate_confidence
            else:
                if candidate_regime == prev_reg:
                    regime = candidate_regime
                    persistence = candidate_persistence
                    confidence = candidate_confidence
                else:
                    weighted_regime_dominance = consistency
                    if (candidate_confidence >= 70.0 and candidate_persistence >= 30.0) or (weighted_regime_dominance >= 60.0):
                        regime = candidate_regime
                        persistence = candidate_persistence
                        confidence = candidate_confidence
                    else:
                        regime = prev_reg
                        consec = 0
                        for r_val in reversed(regimes_seq):
                            if r_val == prev_reg:
                                consec += 1
                            else:
                                break
                        persistence = (consec / len(regimes_seq)) * 100.0
                        
                        prev_consistency = (weighted_scores.get(prev_reg, 0.0) / sum_weights) * 100.0
                        prev_state_index = [s for s in range(4) if mapping[s] == prev_reg][0]
                        prev_transition_certainty = float(transmat[prev_state_index][prev_state_index]) * 100.0
                        confidence = (
                            0.3 * avg_posterior + 
                            0.3 * weighted_posterior + 
                            0.2 * prev_consistency + 
                            0.1 * prev_transition_certainty + 
                            0.1 * stability_score
                        )
                        
            post_processed_tf[tf] = {
                'regime': regime,
                'confidence': confidence,
                'persistence': persistence,
                'last_row_metrics': tf_res['last_row_metrics'],
                'source_candle_timestamp': tf_res['source_candle_timestamp'],
                'source_candle_completed_at': tf_res['source_candle_completed_at']
            }
            
            tf_hysteresis_temp.append({
                'symbol': symbol,
                'timeframe': tf,
                'previous_regime': regime,
                'previous_confidence': confidence,
                'previous_persistence': persistence,
                'source_candle_timestamp': tf_res['source_candle_timestamp'],
                'updated_at': datetime.now()
            })
            
        # Combine Timeframe summaries
        regs = []
        confs = []
        pers = []
        rocs20 = []
        rocs50 = []
        atrs_exp = []
        rvs_exp = []
        ranges_exp = []
        vols_exp = []
        
        for tf in TIMEFRAMES:
            res = post_processed_tf.get(tf)
            if res is None:
                regs.append(np.nan)
                confs.append(np.nan)
                pers.append(np.nan)
                rocs20.append(np.nan)
                rocs50.append(np.nan)
                atrs_exp.append(np.nan)
                rvs_exp.append(np.nan)
                ranges_exp.append(np.nan)
                vols_exp.append(np.nan)
            else:
                regs.append(res['regime'])
                confs.append(res['confidence'])
                pers.append(res['persistence'])
                rocs20.append(res['last_row_metrics']['roc20'])
                rocs50.append(res['last_row_metrics']['roc50'])
                atrs_exp.append(res['last_row_metrics']['atr_expansion'])
                rvs_exp.append(res['last_row_metrics']['rv_expansion'])
                ranges_exp.append(res['last_row_metrics']['range_expansion'])
                vols_exp.append(res['last_row_metrics']['volume_expansion'])
                
        # Count regimes
        n_bull = sum(1 for r in regs if r == "Bull")
        n_bear = sum(1 for r in regs if r == "Bear")
        n_sideways = sum(1 for r in regs if r == "Sideways")
        n_vol = sum(1 for r in regs if r == "Volatility Expansion")
        
        valid_indices = [i for i, c in enumerate(confs) if not pd.isna(c)]
        
        # Calculate summary scores
        valid_tfs = [TIMEFRAMES[i] for i in valid_indices]
        total_w = sum(TF_WEIGHTS[tf] for tf in valid_tfs)
        norm_w = {tf: TF_WEIGHTS[tf] / total_w for tf in valid_tfs}
        
        c_regs = [regs[i] for i in valid_indices]
        counts = Counter(c_regs)
        max_c = counts.most_common(1)[0][1] if counts else 0
        agreement_pct = (max_c / len(valid_tfs)) * 100.0
        
        weighted_conf = sum(confs[i] * norm_w[TIMEFRAMES[i]] for i in valid_indices)
        weighted_pers = sum(pers[i] * norm_w[TIMEFRAMES[i]] for i in valid_indices)
        weighted_roc = sum(rocs20[i] * norm_w[TIMEFRAMES[i]] for i in valid_indices)
        weighted_atr = sum(atrs_exp[i] * norm_w[TIMEFRAMES[i]] for i in valid_indices)
        weighted_rv = sum(rvs_exp[i] * norm_w[TIMEFRAMES[i]] for i in valid_indices)
        
        weighted_vol_exp = (weighted_atr + weighted_rv) / 2.0
        
        # Trend Strength Score
        ROC_score = min(100.0, (abs(weighted_roc) / 5.0) * 100.0)
        Vol_score = min(100.0, max(0.0, (weighted_vol_exp - 0.5) / 1.5 * 100.0))
        trend_strength = (
            0.20 * ROC_score + 
            0.15 * Vol_score + 
            0.25 * weighted_pers + 
            0.20 * weighted_conf + 
            0.20 * agreement_pct
        )
        
        # Trade Quality Score
        reg_1h = regs[0] if 0 in valid_indices else np.nan
        reg_4h = regs[1] if 1 in valid_indices else np.nan
        htf_agreement = 100.0 if (not pd.isna(reg_1h) and not pd.isna(reg_4h) and reg_1h == reg_4h) else 0.0
        
        trade_quality_score = (
            0.20 * agreement_pct +
            0.15 * weighted_conf +
            0.15 * weighted_pers +
            0.20 * trend_strength +
            0.10 * Vol_score +
            0.10 * ROC_score +
            0.10 * htf_agreement
        )
        
        # Trade Grade
        if trade_quality_score >= 85:
            trade_grade = "A+"
        elif trade_quality_score >= 70:
            trade_grade = "A"
        elif trade_quality_score >= 55:
            trade_grade = "B"
        elif trade_quality_score >= 40:
            trade_grade = "C"
        else:
            trade_grade = "Avoid"
            
        # Weighted Score for Overall Regime
        weighted_score = sum(score_map.get(regs[i], 0.0) * norm_w[TIMEFRAMES[i]] for i in valid_indices)
        
        # Overall Regime
        overall_regime = determine_overall_regime_7tf(regs, weighted_score, n_bull, n_bear, n_sideways, n_vol)
        
        # Recommendation
        recommendation = determine_recommendation(overall_regime, trade_grade, weighted_score)
        
        # Validation checks
        one_h_res = post_processed_tf.get("1h")
        four_h_res = post_processed_tf.get("4h")
        
        one_h_src = one_h_res['source_candle_timestamp'] if one_h_res else None
        four_h_src = four_h_res['source_candle_timestamp'] if four_h_res else None
        one_h_close = one_h_res['source_candle_completed_at'] if one_h_res else None
        four_h_close = four_h_res['source_candle_completed_at'] if four_h_res else None
        
        status = "SUCCESS"
        error_msg = ""
        
        # Hard Validation Check
        validation_failed = False
        if one_h_close and (one_h_close > model_evaluation_timestamp):
            validation_failed = True
        if four_h_close and (four_h_close > model_evaluation_timestamp):
            validation_failed = True
            
        if validation_failed:
            status = "TIMESTAMP_VALIDATION_FAILED"
            error_msg = "Timeframe source candle timestamp/completion is in the future relative to the evaluation!"
            overall_regime = "Mixed"
            trade_grade = "Avoid"
            recommendation = "No Trade"
            
        if status == "SUCCESS":
            successful_count += 1
            # Append validated hysteresis updates
            hysteresis_updates.extend(tf_hysteresis_temp)
        else:
            failed_count += 1
            
        recommendation_counts[recommendation] += 1
        
        row_ok = create_default_row(
            symbol, signal_timestamp, scanner_rank, scanner_rank_score, model_evaluation_timestamp,
            batch_ts=current_scanner_batch_timestamp,
            scan_ts=latest_scanner_timestamp
        )
        
        one_h_res = post_processed_tf.get("1h")
        four_h_res = post_processed_tf.get("4h")
        
        o1_reg = one_h_res['regime'] if one_h_res else None
        o1_conf = one_h_res['confidence'] if one_h_res else None
        o4_reg = four_h_res['regime'] if four_h_res else None
        o4_conf = four_h_res['confidence'] if four_h_res else None
        
        filter_res = evaluate_markov_execution_filter(
            one_h_regime=o1_reg,
            one_h_confidence=o1_conf,
            four_h_regime=o4_reg,
            four_h_confidence=o4_conf
        )
        
        row_ok.update({
            'one_h_status': tf_results.get('1h', {}).get('status', 'FAILED'),
            'one_h_source_candle_timestamp': one_h_src,
            'one_h_source_candle_completed_at': one_h_close,
            'one_h_regime': regs[0] if not pd.isna(regs[0]) else None,
            'one_h_confidence': confs[0] if not pd.isna(confs[0]) else None,
            'one_h_persistence': pers[0] if not pd.isna(pers[0]) else None,
            'one_h_roc20': rocs20[0] if not pd.isna(rocs20[0]) else None,
            'one_h_roc50': rocs50[0] if not pd.isna(rocs50[0]) else None,
            'one_h_atr_expansion': atrs_exp[0] if not pd.isna(atrs_exp[0]) else None,
            'one_h_rv_expansion': rvs_exp[0] if not pd.isna(rvs_exp[0]) else None,
            'one_h_range_expansion': ranges_exp[0] if not pd.isna(ranges_exp[0]) else None,
            'one_h_volume_expansion': vols_exp[0] if not pd.isna(vols_exp[0]) else None,
            'four_h_status': tf_results.get('4h', {}).get('status', 'FAILED'),
            'four_h_source_candle_timestamp': four_h_src,
            'four_h_source_candle_completed_at': four_h_close,
            'four_h_regime': regs[1] if not pd.isna(regs[1]) else None,
            'four_h_confidence': confs[1] if not pd.isna(confs[1]) else None,
            'four_h_persistence': pers[1] if not pd.isna(pers[1]) else None,
            'four_h_roc20': rocs20[1] if not pd.isna(rocs20[1]) else None,
            'four_h_roc50': rocs50[1] if not pd.isna(rocs50[1]) else None,
            'four_h_atr_expansion': atrs_exp[1] if not pd.isna(atrs_exp[1]) else None,
            'four_h_rv_expansion': rvs_exp[1] if not pd.isna(rvs_exp[1]) else None,
            'four_h_range_expansion': ranges_exp[1] if not pd.isna(ranges_exp[1]) else None,
            'four_h_volume_expansion': vols_exp[1] if not pd.isna(vols_exp[1]) else None,
            'agreement_pct': agreement_pct if not pd.isna(agreement_pct) else None,
            'weighted_confidence': weighted_conf if not pd.isna(weighted_conf) else None,
            'weighted_persistence': weighted_pers if not pd.isna(weighted_pers) else None,
            'trend_strength_score': trend_strength if not pd.isna(trend_strength) else None,
            'trade_quality_score': trade_quality_score if not pd.isna(trade_quality_score) else None,
            'weighted_score': weighted_score if not pd.isna(weighted_score) else None,
            'overall_regime': overall_regime,
            'trade_grade': trade_grade,
            'recommendation': recommendation,
            'status': status,
            'error_message': error_msg,
            'one_h_regime_filter_pass': filter_res['one_h_regime_pass'],
            'one_h_confidence_filter_pass': filter_res['one_h_confidence_pass'],
            'four_h_regime_filter_pass': filter_res['four_h_regime_pass'],
            'four_h_confidence_filter_pass': filter_res['four_h_confidence_pass'],
            'markov_execution_valid': filter_res['is_valid_for_execution'],
            'markov_filter_failed_conditions': ", ".join(filter_res['failed_conditions']) if filter_res['failed_conditions'] else "NONE"
        })
        final_results.append(row_ok)
        
    df_results = pd.DataFrame(final_results)
    if not df_results.empty:
        df_results = df_results.reindex(columns=RESULT_COLUMNS)
        
    # 8. DuckDB Database transaction writes
    write_enabled = (RUN_MODE == "NORMAL_LIVE" or PERSIST_NON_LIVE_RESULTS)
    if write_enabled:
        logger.info(f"Writing HMM results to: {REGIME_DB_PATH}...")
        conn_w = None
        try:
            conn_w = duckdb.connect(REGIME_DB_PATH)
            conn_w.execute("BEGIN TRANSACTION;")
            
            # Ensure table schemas
            conn_w.execute(get_create_table_ddl("live_regime_results"))
            
            # Run schema migration helper
            migrate_regime_tables_schema(conn_w)
            
            # Recreate current_live_regime_results with fresh schema
            conn_w.execute("DROP TABLE IF EXISTS current_live_regime_results;")
            conn_w.execute("CREATE TABLE current_live_regime_results AS SELECT * FROM live_regime_results WHERE 1 = 0;")
            
            # Ensure engine_state and hysteresis tables exist
            conn_w.execute("""
            CREATE TABLE IF NOT EXISTS regime_hysteresis_state (
                symbol VARCHAR,
                timeframe VARCHAR,
                previous_regime VARCHAR,
                previous_confidence DOUBLE,
                previous_persistence DOUBLE,
                source_candle_timestamp TIMESTAMP,
                updated_at TIMESTAMP,
                PRIMARY KEY (symbol, timeframe)
            );
            """)
            
            col_list_str = ", ".join(RESULT_COLUMNS)
            
            # 8a. Insert historical signals
            if not df_results.empty:
                placeholders = ",".join(["?"] * len(df_results))
                existing_rows = conn_w.execute(
                    f"SELECT symbol, scanner_signal_timestamp, model_name FROM live_regime_results WHERE symbol IN ({placeholders})",
                    df_results['symbol'].tolist()
                ).fetchall()
                existing_keys = {(r[0], r[1], r[2]) for r in existing_rows}
                
                new_rows = []
                for _, row in df_results.iterrows():
                    key = (row['symbol'], pd.to_datetime(row['scanner_signal_timestamp']), row['model_name'])
                    if RUN_MODE == "FORCE_LATEST":
                        conn_w.execute("""
                            DELETE FROM live_regime_results 
                            WHERE symbol = ? AND scanner_signal_timestamp = ? AND model_name = ?;
                        """, [row['symbol'], row['scanner_signal_timestamp'], row['model_name']])
                        new_rows.append(row.to_dict())
                    elif key not in existing_keys:
                        new_rows.append(row.to_dict())
                        
                if new_rows:
                    df_new = pd.DataFrame(new_rows)
                    df_new = df_new.reindex(columns=RESULT_COLUMNS)
                    df_new = df_new.where(pd.notnull(df_new), None)
                    conn_w.execute(f"INSERT INTO live_regime_results ({col_list_str}) SELECT {col_list_str} FROM df_new;")
                    logger.info(f"Committed {len(new_rows)} historical records to live_regime_results.")
                else:
                    logger.info("No new HMM signals to append to live_regime_results.")
                    
            # 8b. Refresh current_live_regime_results
            if RUN_MODE == "NORMAL_LIVE":
                if not df_results.empty:
                    df_to_curr = df_results.reindex(columns=RESULT_COLUMNS)
                    df_to_curr = df_to_curr.where(pd.notnull(df_to_curr), None)
                    conn_w.execute(f"INSERT INTO current_live_regime_results ({col_list_str}) SELECT {col_list_str} FROM df_to_curr;")
                    logger.info(f"[Live] Refreshed current_live_regime_results with {len(df_to_curr)} matches.")
                    
            # 8c. Update regime_hysteresis_state
            if hysteresis_updates:
                df_hyst = pd.DataFrame(hysteresis_updates)
                df_hyst = df_hyst.where(pd.notnull(df_hyst), None)
                for _, r in df_hyst.iterrows():
                    conn_w.execute("""
                        INSERT INTO regime_hysteresis_state (
                            symbol, timeframe, previous_regime, previous_confidence, previous_persistence, source_candle_timestamp, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT (symbol, timeframe) DO UPDATE SET
                            previous_regime = EXCLUDED.previous_regime,
                            previous_confidence = EXCLUDED.previous_confidence,
                            previous_persistence = EXCLUDED.previous_persistence,
                            source_candle_timestamp = EXCLUDED.source_candle_timestamp,
                            updated_at = EXCLUDED.updated_at;
                    """, [r['symbol'], r['timeframe'], r['previous_regime'], r['previous_confidence'], r['previous_persistence'], r['source_candle_timestamp'], r['updated_at']])
                logger.info(f"Updated regime_hysteresis_state for {len(hysteresis_updates)} tf elements.")
                
            # 8d. Update engine_state
            if RUN_MODE == "NORMAL_LIVE":
                conn_w.execute("""
                    INSERT INTO regime_engine_state (
                        model_name, last_processed_scanner_timestamp, last_run_timestamp, status, candidates_received, candidates_processed, candidates_failed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (model_name) DO UPDATE SET
                        last_processed_scanner_timestamp = EXCLUDED.last_processed_scanner_timestamp,
                        last_run_timestamp = EXCLUDED.last_run_timestamp,
                        status = EXCLUDED.status,
                        candidates_received = EXCLUDED.candidates_received,
                        candidates_processed = EXCLUDED.candidates_processed,
                        candidates_failed = EXCLUDED.candidates_failed;
                """, [MODEL_NAME, latest_scanner_timestamp, datetime.now(), "SUCCESS", unique_candidate_count, successful_count, failed_count])
                logger.info(f"[Live] Updated regime_engine_state with last_processed_scanner_timestamp = {latest_scanner_timestamp}")
                
            conn_w.execute("COMMIT;")
        except Exception as e:
            if conn_w is not None:
                conn_w.execute("ROLLBACK;")
            logger.error(f"Transaction failed, changes rolled back: {e}")
            raise e
        finally:
            if conn_w is not None:
                conn_w.close()
    else:
        logger.info("Non-live mode: skipping database write (PERSIST_NON_LIVE_RESULTS is False).")
        
    # 9. Style and export Excel optionally
    if ENABLE_EXCEL_EXPORT:
        save_and_style_excel(df_results, EXCEL_OUT)
        
    # 10. Print validation details for chosen symbol
    if VALIDATE_LIVE_EQUIVALENCE and VALIDATION_SYMBOL and VALIDATION_TIMESTAMP:
        logger.info(f"VALIDATE_LIVE_EQUIVALENCE is active. Fetching validation output for {VALIDATION_SYMBOL} at {VALIDATION_TIMESTAMP}...")
        val_res = df_results[
            (df_results['symbol'].str.upper() == VALIDATION_SYMBOL.upper()) &
            (pd.to_datetime(df_results['scanner_signal_timestamp']).dt.strftime('%Y-%m-%d %H:%M') == VALIDATION_TIMESTAMP)
        ]
        if not val_res.empty:
            r = val_res.iloc[0]
            c_key = make_candidate_key(VALIDATION_SYMBOL, r['scanner_signal_timestamp'])
            stock_tf_res = raw_tf_results.get(c_key, {}).get("tf_results", {})
            one_h_tf = stock_tf_res.get("1h", {})
            four_h_tf = stock_tf_res.get("4h", {})
            
            print("\n" + "=" * 60)
            print("  LIVE MARKOV VALIDATION EQUIVALENCE DATA")
            print("=" * 60)
            print(f"1H eligible candle count:     {one_h_tf.get('eligible_candle_count')}")
            print(f"4H eligible candle count:     {four_h_tf.get('eligible_candle_count')}")
            print(f"1H first training timestamp:  {one_h_tf.get('first_train_timestamp')}")
            print(f"1H last training timestamp:   {one_h_tf.get('last_train_timestamp')}")
            print(f"4H first training timestamp:  {four_h_tf.get('first_train_timestamp')}")
            print(f"4H last training timestamp:   {four_h_tf.get('last_train_timestamp')}")
            print(f"1H source candle:             {r['one_h_source_candle_timestamp']}")
            print(f"4H source candle:             {r['four_h_source_candle_timestamp']}")
            print(f"1H regime:                    {r['one_h_regime']}")
            print(f"4H regime:                    {r['four_h_regime']}")
            print(f"1H confidence:                {r['one_h_confidence']:.2f}%" if r['one_h_confidence'] else "1H confidence: None")
            print(f"4H confidence:                {r['four_h_confidence']:.2f}%" if r['four_h_confidence'] else "4H confidence: None")
            print(f"1H persistence:               {r['one_h_persistence']:.2f}%" if r['one_h_persistence'] else "1H persistence: None")
            print(f"4H persistence:               {r['four_h_persistence']:.2f}%" if r['four_h_persistence'] else "4H persistence: None")
            print(f"overall regime:               {r['overall_regime']}")
            print(f"trade quality score:          {r['trade_quality_score']:.2f}" if r['trade_quality_score'] else "trade quality score: None")
            print(f"trade grade:                  {r['trade_grade']}")
            print(f"recommendation:               {r['recommendation']}")
            print("=" * 60 + "\n")
        else:
            logger.warning(f"Could not find validation details for {VALIDATION_SYMBOL} at {VALIDATION_TIMESTAMP}.")
            
    # 11. Final Completion logging and Audit Banner
    elapsed_time = time.time() - t0
    
    if valid_candidates:
        sample_cand = valid_candidates[0]
        sample_ts = pd.to_datetime(sample_cand['signal_timestamp'])
        completion_ts = get_candle_completion_time(sample_ts, "4h", CANDLE_TIMESTAMP_CONVENTION)
        
        print("\n" + "=" * 60)
        print("  AUDIT BANNER -- LATEST BATCH METADATA")
        print("=" * 60)
        print(f"Scanner candle:                 {sample_ts.strftime('%Y-%m-%d %H:%M')}")
        print(f"Scanner candle completion time: {completion_ts.strftime('%Y-%m-%d %H:%M')}")
        print(f"Number of stocks passed:        {len(valid_candidates)}")
        
        for idx, row in df_results.iterrows():
            sym = row['symbol']
            c_key = make_candidate_key(sym, row['scanner_signal_timestamp'])
            res_tf = raw_tf_results.get(c_key, {}).get("tf_results", {})
            one_h_info = res_tf.get("1h", {})
            four_h_info = res_tf.get("4h", {})
            
            print(f"\nFor each stock: {sym}")
            print(f"    1H last eligible source candle: {row['one_h_source_candle_timestamp']}")
            print(f"    1H training rows:               {one_h_info.get('eligible_candle_count', 'N/A')}")
            print(f"    4H last eligible source candle: {row['four_h_source_candle_timestamp']}")
            print(f"    4H training rows:               {four_h_info.get('eligible_candle_count', 'N/A')}")
            
            one_reg = row['one_h_regime']
            print(f"    1H current regime:              {one_reg}")
            
            one_conf = row['one_h_confidence']
            print(f"    1H confidence:                  {f'{one_conf:.2f}%' if one_conf is not None else 'None'}")
            
            one_pers = row['one_h_persistence']
            print(f"    1H persistence:                 {f'{one_pers:.2f}%' if one_pers is not None else 'None'}")
            
            four_reg = row['four_h_regime']
            print(f"    4H current regime:              {four_reg}")
            
            four_conf = row['four_h_confidence']
            print(f"    4H confidence:                  {f'{four_conf:.2f}%' if four_conf is not None else 'None'}")
            
            four_pers = row['four_h_persistence']
            print(f"    4H persistence:                 {f'{four_pers:.2f}%' if four_pers is not None else 'None'}")
            
            print(f"    Final overall regime:           {row['overall_regime']}")
            print(f"    Trade grade:                    {row['trade_grade']}")
            print(f"    Recommendation:                 {row['recommendation']}")
            
            print(f"    Symbol:                         {sym}")
            print(f"    1H Regime:                      {row['one_h_regime']}")
            print(f"    1H Confidence:                  {'{:.2f}%'.format(row['one_h_confidence']) if row['one_h_confidence'] is not None else 'None'}")
            print(f"    1H Regime Filter:               {'PASS' if row['one_h_regime_filter_pass'] else 'FAIL'}")
            print(f"    1H Confidence Filter:           {'PASS' if row['one_h_confidence_filter_pass'] else 'FAIL'}")
            print(f"    4H Regime:                      {row['four_h_regime']}")
            print(f"    4H Confidence:                  {'{:.2f}%'.format(row['four_h_confidence']) if row['four_h_confidence'] is not None else 'None'}")
            print(f"    4H Regime Filter:               {'PASS' if row['four_h_regime_filter_pass'] else 'FAIL'}")
            print(f"    4H Confidence Filter:           {'PASS' if row['four_h_confidence_filter_pass'] else 'FAIL'}")
            print(f"    Final Markov Execution Valid:   {row['markov_execution_valid']}")
            print(f"    Failed Conditions:              {row['markov_filter_failed_conditions']}")
        print("=" * 60 + "\n")
        
    print("\n" + "=" * 50)
    print("  HMM ENGINE FINAL EXECUTION SUMMARY")
    print("=" * 50)
    
    markov_rec_built = len(df_results)
    markov_exec_valid = int(df_results['markov_execution_valid'].sum()) if not df_results.empty else 0
    markov_exec_rejected = markov_rec_built - markov_exec_valid
    
    print(f"Scanner Candidates:          {unique_candidate_count}")
    print(f"Markov Records Built:        {markov_rec_built}")
    print(f"Markov Execution Valid:      {markov_exec_valid}")
    print(f"Markov Execution Rejected:   {markov_exec_rejected}")
    print(f"Processed:                   {successful_count}")
    print(f"Failed:                      {failed_count}")
    print(f"Skipped:                     {stale_batch_candidates}")
    print(f"Strong Buy:                  {recommendation_counts['Strong Buy']}")
    print(f"Buy:                         {recommendation_counts['Buy']}")
    print(f"Buy with Caution:            {recommendation_counts['Buy with Caution']}")
    print(f"Wait:                        {recommendation_counts['Wait']}")
    print(f"Strong Sell:                 {recommendation_counts['Strong Sell']}")
    print(f"Sell:                        {recommendation_counts['Sell']}")
    print(f"No Trade:                    {recommendation_counts['No Trade']}")
    print(f"Runtime:                     {elapsed_time:.2f} seconds")
    print("=" * 50 + "\n")
    
    # Required final logging parameters
    final_results_saved = len(new_rows) if write_enabled else 0
    current_live_results_count = len(df_results) if (write_enabled and RUN_MODE == "NORMAL_LIVE") else 0
    hysteresis_updates_saved = len(hysteresis_updates) if write_enabled else 0
    engine_state_updated = "YES" if (write_enabled and RUN_MODE == "NORMAL_LIVE") else "NO"
    
    logger.info(f"Final Results Saved: {final_results_saved}")
    logger.info(f"Current Live Results Count: {current_live_results_count}")
    logger.info(f"Hysteresis Updates Saved: {hysteresis_updates_saved}")
    logger.info(f"Engine State Updated: {engine_state_updated}")
    logger.info(f"Total Runtime: {elapsed_time:.2f} seconds")

if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        logger.error(f"Global regime execution failed: {err}")
        sys.exit(1)
