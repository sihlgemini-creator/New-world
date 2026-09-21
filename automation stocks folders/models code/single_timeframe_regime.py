"""
rolling_markov_regime_engine.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
NIFTY500 Multi-Timeframe Rolling Markov Regime Engine (Trade-Based Version)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import warnings
import logging
import shutil
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# Disable unnecessary warnings
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("rolling_regime_engine")

# ── CONFIGURATION ────────────────────────────────────────────────────
import sys

DATA_DIR = r"E:\automation stocks folders\data\output_converted"
TRADE_LIST_INPUT = r"E:\automation stocks folders\models code\Intelligent_TP_SL_Selection (1) (1).xlsx"

# Read single timeframe from command line argument
if len(sys.argv) < 2:
    print("Usage: python single_timeframe_regime.py <timeframe>")
    print("Example: python single_timeframe_regime.py 1h")
    sys.exit(1)

SELECTED_TF = sys.argv[1]

ALL_TF_CONFIG = {
    "30m":  {"minutes": 30,  "window": 500, "context": 60},
    "40m":  {"minutes": 40,  "window": 500, "context": 60},
    "45m":  {"minutes": 45,  "window": 500, "context": 55},
    "75m":  {"minutes": 75,  "window": 450, "context": 50},
    "90m":  {"minutes": 90,  "window": 450, "context": 50},
    "1h":   {"minutes": 60,  "window": 500, "context": 50},
    "2h":   {"minutes": 120, "window": 450, "context": 45},
    "3h":   {"minutes": 180, "window": 400, "context": 40},
    "4h":   {"minutes": 240, "window": 400, "context": 35},
    "105m": {"minutes": 105, "window": 400, "context": 35},
    "150m": {"minutes": 150, "window": 350, "context": 30},
}

if SELECTED_TF not in ALL_TF_CONFIG:
    print(f"Unknown timeframe: {SELECTED_TF}. Supported: {list(ALL_TF_CONFIG.keys())}")
    sys.exit(1)

TF_CONFIG = ALL_TF_CONFIG[SELECTED_TF]
EXCEL_OUT = r"E:\automation stocks folders\models code\Regime_Output_TF_" + SELECTED_TF + ".xlsx"

# Optional: limit to N stocks for testing (set to 0 for all)
MAX_STOCKS_TEST = int(os.environ.get("MAX_STOCKS_TEST", "0"))

TIMEFRAMES = [SELECTED_TF]
TF_MINUTES = {SELECTED_TF: TF_CONFIG["minutes"]}
TF_WEIGHTS = {SELECTED_TF: 1.0}
TF_WINDOW_SIZES = {SELECTED_TF: TF_CONFIG["window"]}
TF_CONTEXT_SIZES = {SELECTED_TF: TF_CONFIG["context"]}

N_THREADS = int(os.environ.get("N_THREADS", max(1, min(4, os.cpu_count() - 1))))

# ── HELPER FUNCTIONS ─────────────────────────────────────────────────
def calc_wilder_atr(df, p=14):
    h, l, c = df["high"], df["low"], df["close"]
    cp = c.shift(1)
    tr = pd.concat([h - l, (h - cp).abs(), (l - cp).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/p, adjust=False).mean()

def load_data(stock, tf):
    path = os.path.join(DATA_DIR, tf, f"{stock}_{tf}.parquet")
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_parquet(path)
        df.columns = [c.lower() for c in df.columns]
        
        required = ["open", "high", "low", "close", "volume"]
        for col in required:
            if col not in df.columns:
                return None
                
        if not isinstance(df.index, pd.DatetimeIndex):
            for col in ["datetime", "date", "time", "timestamp"]:
                if col in df.columns:
                    df.index = pd.to_datetime(df[col])
                    df.drop(columns=[col], inplace=True, errors="ignore")
                    break
        df.sort_index(inplace=True)
        df = df[~df.index.duplicated(keep="last")]
        df.dropna(subset=required, inplace=True)
        return df
    except:
        return None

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

def train_rolling_hmm(stock, tf, entry_time, df_full, cache):
    key = (stock, tf, entry_time)
    if key in cache:
        return cache[key]
        
    if df_full is None:
        cache[key] = None
        return None
        
    tf_minutes = TF_MINUTES[tf]
    window_size = TF_WINDOW_SIZES[tf]
    
    # 1. Find the last completed candle before the trade entry time.
    # Never use the candle containing the trade. Never use any future candle.
    cutoff_time = entry_time - pd.Timedelta(minutes=tf_minutes)
    idx = np.searchsorted(df_full.index, cutoff_time, side='right')
    df_completed = df_full.iloc[:idx]
    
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
    
    # We must have at least window_size candles to train the model
    if len(df_completed) < window_size:
        cache[key] = None
        return None
        
    # Take only the rolling training window (previous window_size completed candles)
    df_train = df_completed.iloc[-window_size:].copy()
    
    # Mask forward returns that extend beyond the training window to prevent look-ahead bias
    idx_names = df_train.index
    df_train.loc[idx_names[-10:], 'ForwardReturn10'] = np.nan
    df_train.loc[idx_names[-20:], 'ForwardReturn20'] = np.nan
    df_train.loc[idx_names[-50:], 'ForwardReturn50'] = np.nan
    
    try:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_train[features])
        
        model = GaussianHMM(n_components=4, covariance_type="full", n_iter=100, random_state=42)
        model.fit(X_scaled)
        
        # Predict hidden states for all training window candles
        df_train['state'] = model.predict(X_scaled)
        
        converged = model.monitor_.converged
        iterations = model.monitor_.iter
        log_likelihood = float(model.score(X_scaled))
        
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
        
        result_info = {
            'model': model,
            'scaler': scaler,
            'mapping': mapping,
            'features': features,
            'df_clean': df_train,
            'converged': converged,
            'iterations': iterations,
            'log_likelihood': log_likelihood
        }
        
        cache[key] = result_info
        return result_info
    except Exception as e:
        log.warning(f"Error training rolling model for {stock} {tf} at {entry_time}: {e}")
        cache[key] = None
        return None

# ── DECISION ENGINE ──────────────────────────────────────────────────
def determine_overall_regime_7tf(regs, weighted_score, n_bull, n_bear, n_sideways, n_vol):
    n_tf = len(regs)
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

# ── STOCK PROCESSOR (PARALLEL TASK) ──────────────────────────────────
def process_stock_task(stock, trades_list):
    cache = {}  # Local model cache for this stock
    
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
    
    # 1. Preload and calculate indicators for all timeframes for this stock
    stock_dfs = {}
    for tf in TIMEFRAMES:
        df = load_data(stock, tf)
        if df is not None and len(df) >= 300:
            df_indicators = calculate_indicators(df)
            stock_dfs[tf] = df_indicators.dropna(subset=features)
        else:
            stock_dfs[tf] = None
            
    trade_results = []
    
    validation_stats = {
        'total_trades': len(trades_list),
        'skipped_trades': 0,
        'convergence_status': {tf: [] for tf in TIMEFRAMES},
        'em_iterations': {tf: [] for tf in TIMEFRAMES},
        'log_likelihood': {tf: [] for tf in TIMEFRAMES},
        'training_candles': {tf: [] for tf in TIMEFRAMES},
        'prediction_candles': {tf: [] for tf in TIMEFRAMES},
        'state_distribution': {tf: [] for tf in TIMEFRAMES},
        'confidence': {tf: [] for tf in TIMEFRAMES},
        'persistence': {tf: [] for tf in TIMEFRAMES},
        'stability': {tf: [] for tf in TIMEFRAMES},
        'switch_count': {tf: [] for tf in TIMEFRAMES},
        'regime_changes': {tf: 0 for tf in TIMEFRAMES},
    }
    
    prev_regimes = {tf: None for tf in TIMEFRAMES}
    
    # 2. Process each trade
    for trade in trades_list:
        entry_time = trade['Entry Time']
        
        trade_res = {
            'Stock': stock,
            'Entry Time': entry_time,
            'Entry Price': trade.get('Entry Price', np.nan),
            'Trade Direction': trade.get('Trade Direction', 'Long'),
        }
        
        # Keep any other original trade columns
        for col, val in trade.items():
            if col not in ['Stock', 'Entry Time', 'Entry Price', 'Trade Direction']:
                trade_res[col] = val
                
        timeframe_metrics = {}
        
        for tf in TIMEFRAMES:
            tf_minutes = TF_MINUTES[tf]
            df = stock_dfs[tf]
            
            if df is None:
                for metric in ['Regime', 'Confidence', 'Persistence', 'ROC20', 'ROC50', 'ATR Expansion', 'RV Expansion', 'Range Expansion', 'Volume Expansion']:
                    timeframe_metrics[f"{tf} {metric}"] = np.nan
                validation_stats['convergence_status'][tf].append(False)
                continue
                
            # Last completed candle before entry_time using binary search
            cutoff_time = entry_time - pd.Timedelta(minutes=tf_minutes)
            idx = np.searchsorted(df.index, cutoff_time, side='right')
            df_completed = df.iloc[:idx]
            
            if df_completed.empty:
                for metric in ['Regime', 'Confidence', 'Persistence', 'ROC20', 'ROC50', 'ATR Expansion', 'RV Expansion', 'Range Expansion', 'Volume Expansion']:
                    timeframe_metrics[f"{tf} {metric}"] = np.nan
                validation_stats['convergence_status'][tf].append(False)
                continue
                
            last_row = df_completed.iloc[-1]
            
            model_info = train_rolling_hmm(stock, tf, entry_time, df, cache)
            if model_info is None:
                for metric in ['Regime', 'Confidence', 'Persistence', 'ROC20', 'ROC50', 'ATR Expansion', 'RV Expansion', 'Range Expansion', 'Volume Expansion']:
                    timeframe_metrics[f"{tf} {metric}"] = np.nan
                validation_stats['convergence_status'][tf].append(False)
                continue
                
            model = model_info['model']
            scaler = model_info['scaler']
            mapping = model_info['mapping']
            features = model_info['features']
            df_train = model_info['df_clean']
            
            try:
                # Prediction context size
                context_size = TF_CONTEXT_SIZES[tf]
                
                # Predict hidden states for all training window candles
                X_scaled_full = scaler.transform(df_train[features])
                state_full = model.predict(X_scaled_full)
                
                # Apply rolling weighted majority filter (window=3) for state smoothing
                state_full = smooth_states_weighted(state_full)
                
                probs_full = model.predict_proba(X_scaled_full)
                
                # Slice to the most recent prediction context
                state_seq = state_full[-context_size:]
                probs_seq = probs_full[-context_size:]
                
                # Analyze the complete prediction context
                regimes_seq = [mapping[s] for s in state_seq]
                
                # 1. Candidate regime from context using weighted scoring
                # Weight more recent candles higher: w_i = i + 1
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
                    # Resolve ties using specified priorities
                    def get_tie_breaker_key(reg):
                        # 1. Highest weighted posterior probability
                        w_post = sum((i + 1) * probs_seq[i][state_seq[i]] for i in range(len(state_seq)) if regimes_seq[i] == reg)
                        # 2. Highest recent persistence (consecutive count from latest backwards)
                        consec = 0
                        for r_val in reversed(regimes_seq):
                            if r_val == reg:
                                consec += 1
                            else:
                                break
                        # 3. Recency (most recent index in prediction context)
                        recency_idx = -1
                        for i in reversed(range(len(regimes_seq))):
                            if regimes_seq[i] == reg:
                                recency_idx = i
                                break
                        return (w_post, consec, recency_idx)
                    
                    candidate_regime = max(tied_candidates, key=get_tie_breaker_key)
                    
                # 2. Calculate consecutive persistence for candidate
                consecutive_count = 0
                for r_val in reversed(regimes_seq):
                    if r_val == candidate_regime:
                        consecutive_count += 1
                    else:
                        break
                candidate_persistence = (consecutive_count / len(state_seq)) * 100.0
                
                # 3. Calculate regime stability
                sorted_scores = sorted(weighted_scores.values(), reverse=True)
                dom_score = weighted_scores.get(candidate_regime, 0.0)
                second_score = sorted_scores[1] if len(sorted_scores) > 1 else 0.0
                regime_stability = dom_score - second_score
                
                # 4. Switch count
                switch_count = sum(1 for i in range(len(state_seq) - 1) if state_seq[i] != state_seq[i+1])
                
                # 5. Composite Confidence Score
                avg_posterior = np.mean([probs_seq[i][state_seq[i]] for i in range(len(state_seq))]) * 100.0
                weighted_posterior = np.average([probs_seq[i][state_seq[i]] for i in range(len(state_seq))], weights=[i + 1 for i in range(len(state_seq))]) * 100.0
                consistency = (weighted_scores.get(candidate_regime, 0.0) / sum_weights) * 100.0
                
                dom_state_index = [s for s in range(4) if mapping[s] == candidate_regime][0]
                transition_certainty = float(model.transmat_[dom_state_index][dom_state_index]) * 100.0
                stability_score = max(0.0, 1.0 - (switch_count / (len(state_seq) - 1))) * 100.0 if len(state_seq) > 1 else 100.0
                
                candidate_confidence = 0.3 * avg_posterior + 0.3 * weighted_posterior + 0.2 * consistency + 0.1 * transition_certainty + 0.1 * stability_score
                
                # 6. Hysteresis
                prev_reg = prev_regimes[tf]
                weighted_regime_dominance = consistency
                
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
                        if (candidate_confidence >= 70.0 and candidate_persistence >= 30.0) or (weighted_regime_dominance >= 60.0):
                            regime = candidate_regime
                            persistence = candidate_persistence
                            confidence = candidate_confidence
                            validation_stats['regime_changes'][tf] += 1
                        else:
                            regime = prev_reg
                            consec = 0
                            for r_val in reversed(regimes_seq):
                                if r_val == prev_reg:
                                    consec += 1
                                else:
                                    break
                            persistence = (consec / len(state_seq)) * 100.0
                            
                            prev_consistency = (weighted_scores.get(prev_reg, 0.0) / sum_weights) * 100.0
                            prev_state_index = [s for s in range(4) if mapping[s] == prev_reg][0]
                            prev_transition_certainty = float(model.transmat_[prev_state_index][prev_state_index]) * 100.0
                            confidence = 0.3 * avg_posterior + 0.3 * weighted_posterior + 0.2 * prev_consistency + 0.1 * prev_transition_certainty + 0.1 * stability_score
                            
                prev_regimes[tf] = regime
                
                # Record validation stats
                validation_stats['convergence_status'][tf].append(model_info['converged'])
                validation_stats['em_iterations'][tf].append(model_info['iterations'])
                validation_stats['log_likelihood'][tf].append(model_info['log_likelihood'])
                validation_stats['training_candles'][tf].append(len(df_train))
                validation_stats['prediction_candles'][tf].append(context_size)
                validation_stats['state_distribution'][tf].append(regime)
                validation_stats['confidence'][tf].append(confidence)
                validation_stats['persistence'][tf].append(persistence)
                validation_stats['stability'][tf].append(regime_stability)
                validation_stats['switch_count'][tf].append(switch_count)
                
                timeframe_metrics[f"{tf} Regime"] = regime
                timeframe_metrics[f"{tf} Confidence"] = confidence
                timeframe_metrics[f"{tf} Persistence"] = persistence
                timeframe_metrics[f"{tf} ROC20"] = float(last_row['ROC20'])
                timeframe_metrics[f"{tf} ROC50"] = float(last_row['ROC50'])
                timeframe_metrics[f"{tf} ATR Expansion"] = float(last_row['ATRExpansion'])
                timeframe_metrics[f"{tf} RV Expansion"] = float(last_row['RVExpansion'])
                timeframe_metrics[f"{tf} Range Expansion"] = float(last_row['RangeExpansion'])
                timeframe_metrics[f"{tf} Volume Expansion"] = float(last_row['VolumeExpansion'])
            except Exception as e:
                log.warning(f"Error predicting for {stock} {tf} at {entry_time}: {e}")
                validation_stats['convergence_status'][tf].append(False)
                for metric in ['Regime', 'Confidence', 'Persistence', 'ROC20', 'ROC50', 'ATR Expansion', 'RV Expansion', 'Range Expansion', 'Volume Expansion']:
                    timeframe_metrics[f"{tf} {metric}"] = np.nan
                    
        # Update skipped trades count if all timeframes are skipped
        if all(pd.isna(timeframe_metrics[f"{tf} Regime"]) for tf in TIMEFRAMES):
            validation_stats['skipped_trades'] += 1
            
        trade_res.update(timeframe_metrics)
        trade_results.append(trade_res)
        
    # 3. Collect transition matrix and expected moves for latest models of this stock
    latest_models = {}
    for (stk, tf, entry_time), model_info in cache.items():
        if model_info is None:
            continue
        key = (stk, tf)
        if key not in latest_models or entry_time > latest_models[key]['entry_time']:
            latest_models[key] = {
                'entry_time': entry_time,
                'model_info': {
                    'model': model_info['model'],
                    'mapping': model_info['mapping'],
                    'df_clean': model_info['df_clean'][[c for c in model_info['df_clean'].columns if c in ['state', 'ForwardReturn10', 'ForwardReturn20', 'ForwardReturn50']]].copy()
                }
            }
            
    transition_rows = []
    expected_move_rows = []
    
    for (stk, tf), info in latest_models.items():
        model_info = info['model_info']
        model = model_info['model']
        mapping = model_info['mapping']
        transmat = model.transmat_
        
        # Transition Matrix rows
        for i in range(4):
            from_reg = mapping[i]
            row_probs = transmat[i]
            regime_probs = {mapping[j]: float(row_probs[j]) * 100.0 for j in range(4)}
            transition_rows.append({
                'Stock': stock,
                'TF': tf,
                'From_Regime': from_reg,
                'To_Bull': regime_probs.get('Bull', 0.0),
                'To_Bear': regime_probs.get('Bear', 0.0),
                'To_Sideways': regime_probs.get('Sideways', 0.0),
                'To_Volatility_Expansion': regime_probs.get('Volatility Expansion', 0.0)
            })
            
        # Expected Moves
        df_clean = model_info['df_clean']
        df_clean['regime'] = df_clean['state'].map(mapping)
        for reg_name in ["Bull", "Bear", "Sideways", "Volatility Expansion"]:
            reg_occurrences = df_clean[df_clean['regime'] == reg_name]
            for horizon in [10, 20, 50]:
                col = f'ForwardReturn{horizon}'
                if col in reg_occurrences.columns:
                    vals = reg_occurrences[col].dropna()
                    if len(vals) > 0:
                        expected_move_rows.append({
                            'Stock': stock,
                            'TF': tf,
                            'Regime': reg_name,
                            'Horizon': f"{horizon} Bars",
                            'Mean': float(vals.mean()),
                            'Median': float(vals.median()),
                            'P75': float(np.percentile(vals, 75)),
                            'P90': float(np.percentile(vals, 90)),
                            'Max': float(vals.max()),
                            'Count': len(vals)
                        })
                    else:
                        expected_move_rows.append({
                            'Stock': stock,
                            'TF': tf,
                            'Regime': reg_name,
                            'Horizon': f"{horizon} Bars",
                            'Mean': 0.0, 'Median': 0.0, 'P75': 0.0, 'P90': 0.0, 'Max': 0.0, 'Count': 0
                        })
                        
    return {
        'trade_results': trade_results,
        'transition_rows': transition_rows,
        'expected_move_rows': expected_move_rows,
        'validation_stats': validation_stats
    }

# ── EXCEL BEAUTIFICATION ─────────────────────────────────────────────
def style_excel(path):
    wb = openpyxl.load_workbook(path)
    
    DARK_HEADER = "0F2027"
    TEXT_LIGHT = "F0F4F8"
    BORDER_COLOR = "D0D4DC"
    
    header_font = Font(color=TEXT_LIGHT, bold=True, size=10, name="Calibri")
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    
    cell_border = Border(
        left=Side(style="thin", color=BORDER_COLOR),
        right=Side(style="thin", color=BORDER_COLOR),
        top=Side(style="thin", color=BORDER_COLOR),
        bottom=Side(style="thin", color=BORDER_COLOR)
    )
    
    center_align = Alignment(horizontal="center", vertical="center")
    
    # Pre-create all font styles to avoid creating 800k objects
    font_normal = Font(name="Calibri", size=10)
    font_bull = Font(name="Calibri", size=10, bold=True, color="385723")
    font_bear = Font(name="Calibri", size=10, bold=True, color="C00000")
    font_side = Font(name="Calibri", size=10, bold=True, color="7F6000")
    font_vol = Font(name="Calibri", size=10, bold=True, color="1F497D")
    
    font_agree_90 = Font(name="Calibri", size=10, bold=True, color="006100")
    font_agree_75 = Font(name="Calibri", size=10, bold=True, color="385723")
    
    font_gold = Font(name="Calibri", size=10, bold=True, color="7F6000")
    font_gray = Font(name="Calibri", size=10, bold=True, color="595959")
    
    font_strong_buy = Font(name="Calibri", size=10, bold=True, color="006100")
    font_strong_sell = Font(name="Calibri", size=10, bold=True, color="9C0006")
    
    # Pre-create fills
    bull_fill = PatternFill("solid", fgColor="E2F0D9") # Light Green
    bear_fill = PatternFill("solid", fgColor="FCE4D6") # Light Red
    side_fill = PatternFill("solid", fgColor="FFF2CC") # Light Yellow
    vol_fill = PatternFill("solid", fgColor="E8F0F8")  # Light Blue
    
    fill_dark_green = PatternFill("solid", fgColor="C6EFCE")
    fill_gold = PatternFill("solid", fgColor="FFE699")
    fill_light_gray = PatternFill("solid", fgColor="F2F2F2")
    fill_light_red = PatternFill("solid", fgColor="FFC7CE")
    
    for name in wb.sheetnames:
        ws = wb[name]
        
        # Style headers
        for cell in ws[1]:
            cell.fill = PatternFill("solid", fgColor=DARK_HEADER)
            cell.font = header_font
            cell.alignment = header_align
            cell.border = cell_border
            
        ws.row_dimensions[1].height = 28
        ws.freeze_panes = "A2"
        
        # Cache column names to avoid repeated row-1 lookups
        col_names = [ws.cell(row=1, column=col).value for col in range(1, ws.max_column + 1)]
        col_strs = [str(c) if c else "" for c in col_names]
        
        # Determine if we should skip heavy data styling for this sheet
        skip_data_styling = name not in ["Timeframe Regimes", "Multi-Timeframe Summary"]
        
        if not skip_data_styling:
            # Use iter_rows for blazing fast cell-by-cell styling
            for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=ws.max_column):
                for col_idx, cell in enumerate(row, start=1):
                    cell.border = cell_border
                    cell.font = font_normal
                    cell.alignment = center_align
                    
                    col_str = col_strs[col_idx - 1]
                    if not col_str:
                        continue
                    
                    if col_str.endswith("Regime") or col_str == "From_Regime" or col_str == "Regime":
                        val = str(cell.value or "")
                        if "Bull" in val:
                            cell.fill = bull_fill
                            cell.font = font_bull
                        elif "Bear" in val:
                            cell.fill = bear_fill
                            cell.font = font_bear
                        elif "Sideways" in val:
                            cell.fill = side_fill
                            cell.font = font_side
                        elif "Volatility" in val or "Vol" in val:
                            cell.fill = vol_fill
                            cell.font = font_vol
                            
                    elif col_str == "Agreement %":
                        try:
                            val_float = float(cell.value or 0.0)
                        except:
                            val_float = 0.0
                        cell.number_format = '0.0"%"'
                        if val_float >= 90.0:
                            cell.fill = fill_dark_green
                            cell.font = font_agree_90
                        elif val_float >= 75.0:
                            cell.fill = bull_fill
                            cell.font = font_agree_75
                            
                    elif col_str in ["Trade Grade", "Trade Quality"]:
                        val = str(cell.value or "")
                        if val == "A+":
                            cell.fill = fill_gold
                            cell.font = font_gold
                        elif val == "A":
                            cell.fill = bull_fill
                            cell.font = font_bull
                        elif val == "B":
                            cell.fill = side_fill
                            cell.font = font_side
                        elif val == "C":
                            cell.fill = bear_fill
                            cell.font = font_bear
                        elif val == "Avoid":
                            cell.fill = fill_light_gray
                            cell.font = font_gray
                            
                    elif col_str == "Recommendation":
                        val = str(cell.value or "")
                        if "Strong Buy" in val:
                            cell.fill = fill_dark_green
                            cell.font = font_strong_buy
                        elif "Buy" in val:
                            cell.fill = bull_fill
                            cell.font = font_bull
                        elif "Strong Sell" in val:
                            cell.fill = fill_light_red
                            cell.font = font_strong_sell
                        elif "Sell" in val:
                            cell.fill = bear_fill
                            cell.font = font_bear
                        elif "Wait" in val or "No Trade" in val:
                            cell.fill = side_fill
                            cell.font = font_side
                            
                    else:
                        # Apply numeric formatting
                        if col_str in ["To_Bull", "To_Bear", "To_Sideways", "To_Volatility_Expansion"] or col_str.endswith("Confidence") or col_str.endswith("Persistence") or col_str.endswith("Confidence %") or col_str.endswith("Persistence %") or col_str in ["Weighted Confidence", "Weighted Persistence"]:
                            cell.number_format = '0.0"%"'
                        elif "ROC" in col_str or "Move" in col_str or col_str in ["Mean", "Median", "P75", "P90", "Max"] or col_str.endswith("PnL %") or col_str.endswith("SL %") or col_str.endswith("TP %"):
                            cell.number_format = '0.00"%"'
                        elif "Expansion" in col_str or col_str.endswith("Expansion"):
                            cell.number_format = '0.00'
                        elif col_str in ["Trend Strength Score", "Trade Quality Score"]:
                            cell.number_format = '0.0'
        else:
            # Just apply numeric formatting to data cells for reference sheets (no fonts/borders to save time)
            for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=ws.max_column):
                for col_idx, cell in enumerate(row, start=1):
                    col_str = col_strs[col_idx - 1]
                    if not col_str:
                        continue
                    if col_str in ["To_Bull", "To_Bear", "To_Sideways", "To_Volatility_Expansion"] or col_str.endswith("Confidence") or col_str.endswith("Persistence") or col_str.endswith("Confidence %") or col_str.endswith("Persistence %") or col_str in ["Weighted Confidence", "Weighted Persistence"]:
                        cell.number_format = '0.0"%"'
                    elif "ROC" in col_str or "Move" in col_str or col_str in ["Mean", "Median", "P75", "P90", "Max"] or col_str.endswith("PnL %") or col_str.endswith("SL %") or col_str.endswith("TP %"):
                        cell.number_format = '0.00"%"'
                    elif "Expansion" in col_str or col_str.endswith("Expansion"):
                        cell.number_format = '0.00'
                            
        # Auto-fit columns
        for col in range(1, ws.max_column + 1):
            col_letter = get_column_letter(col)
            vals = [ws.cell(row=r, column=col).value for r in range(1, min(100, ws.max_row + 1))]
            w = max((len(str(v or "")) for v in vals), default=8) + 4
            ws.column_dimensions[col_letter].width = min(max(w, 10), 26)
            
    # Save openpyxl workbook resiliently
    for attempt in range(1, 6):
        try:
            wb.save(path)
            wb.close()
            break
        except Exception as e:
            log.warning(f"[Attempt {attempt}/5] Output file is locked. Retrying in 3 seconds... ({e})")
            time.sleep(3)

# ── MAIN RUNNER ──────────────────────────────────────────────────────
def main():
    t0 = time.time()
    log.info("="*80)
    log.info("  NIFTY500 MULTI-TIMEFRAME ROLLING TRADE REGIME ENGINE")
    log.info("="*80)
    
    # 1. Load Trades
    if not os.path.exists(TRADE_LIST_INPUT):
        log.error(f"Trade list file not found: {TRADE_LIST_INPUT}")
        return
        
    log.info(f"Loading Trade List from {TRADE_LIST_INPUT}...")
    try:
        df_trades_raw = pd.read_excel(TRADE_LIST_INPUT, sheet_name='All Trades')
    except Exception as e:
        log.info(f"Could not load 'All Trades' sheet. Loading first sheet instead: {e}")
        df_trades_raw = pd.read_excel(TRADE_LIST_INPUT, sheet_name=0)
        
    log.info(f"Loaded {len(df_trades_raw)} trades.")
    
    # Standardize and clean input columns
    col_mapping = {}
    for col in df_trades_raw.columns:
        col_lower = str(col).lower().strip()
        if col_lower in ['stock', 'symbol', 'ticker']:
            col_mapping[col] = 'Stock'
        elif col_lower in ['entry time', 'entry_time', 'time']:
            col_mapping[col] = 'Entry Time'
        elif col_lower in ['entry date', 'entry_date', 'date']:
            col_mapping[col] = 'Entry Date'
        elif col_lower in ['entry price', 'entry_price', 'price']:
            col_mapping[col] = 'Entry Price'
        elif col_lower in ['trade direction', 'trade_direction', 'direction']:
            col_mapping[col] = 'Trade Direction'
            
    df_trades = df_trades_raw.rename(columns=col_mapping)
    
    if 'Stock' not in df_trades.columns:
        log.error("Could not find Stock/Symbol column in trades file.")
        return
        
    if 'Entry Date' in df_trades.columns and 'Entry Time' not in df_trades.columns:
        df_trades['Entry Time'] = pd.to_datetime(df_trades['Entry Date'])
    elif 'Entry Date' in df_trades.columns and 'Entry Time' in df_trades.columns:
        try:
            df_trades['Entry Time'] = pd.to_datetime(df_trades['Entry Date'].astype(str) + ' ' + df_trades['Entry Time'].astype(str))
        except:
            df_trades['Entry Time'] = pd.to_datetime(df_trades['Entry Time'])
    else:
        if 'Entry Time' not in df_trades.columns:
            log.error("Could not find Entry Time / Entry Date column in trades file.")
            return
        df_trades['Entry Time'] = pd.to_datetime(df_trades['Entry Time'])
        
    df_trades['Stock'] = df_trades['Stock'].astype(str).str.strip()
    
    # Backup original trades file
    backup_path = TRADE_LIST_INPUT + ".bak"
    if not os.path.exists(backup_path):
        log.info(f"Creating backup of original trade list: {backup_path}")
        shutil.copy2(TRADE_LIST_INPUT, backup_path)
        
    # Group trades by stock for parallel execution
    log.info("Grouping trades by Stock for processing...")
    stock_groups = {}
    for idx, row in df_trades.iterrows():
        stk = row['Stock']
        trade_dict = row.to_dict()
        if stk not in stock_groups:
            stock_groups[stk] = []
        stock_groups[stk].append(trade_dict)
        
    log.info(f"Identified {len(stock_groups)} unique stocks to process.")
    
    if MAX_STOCKS_TEST > 0:
        log.info(f"MAX_STOCKS_TEST={MAX_STOCKS_TEST}: limiting to first {MAX_STOCKS_TEST} stocks.")
        stock_groups = dict(list(stock_groups.items())[:MAX_STOCKS_TEST])
    
    all_trade_results = []
    all_transition_rows = []
    all_expected_move_rows = []
    
    # Validation stats aggregation
    agg_validation_stats = {
        'total_trades': 0,
        'skipped_trades': 0,
        'convergence_status': {tf: [] for tf in TIMEFRAMES},
        'em_iterations': {tf: [] for tf in TIMEFRAMES},
        'log_likelihood': {tf: [] for tf in TIMEFRAMES},
        'training_candles': {tf: [] for tf in TIMEFRAMES},
        'prediction_candles': {tf: [] for tf in TIMEFRAMES},
        'state_distribution': {tf: [] for tf in TIMEFRAMES},
        'confidence': {tf: [] for tf in TIMEFRAMES},
        'persistence': {tf: [] for tf in TIMEFRAMES},
        'stability': {tf: [] for tf in TIMEFRAMES},
        'switch_count': {tf: [] for tf in TIMEFRAMES},
        'regime_changes': {tf: 0 for tf in TIMEFRAMES},
    }
    
    done = 0
    # Process stocks in parallel
    if N_THREADS <= 1:
        for stock, trades in stock_groups.items():
            try:
                res = process_stock_task(stock, trades)
                if res:
                    all_trade_results.extend(res['trade_results'])
                    all_transition_rows.extend(res['transition_rows'])
                    all_expected_move_rows.extend(res['expected_move_rows'])
                    
                    v_stats = res['validation_stats']
                    agg_validation_stats['total_trades'] += v_stats['total_trades']
                    agg_validation_stats['skipped_trades'] += v_stats['skipped_trades']
                    for tf in TIMEFRAMES:
                        agg_validation_stats['convergence_status'][tf].extend(v_stats['convergence_status'][tf])
                        agg_validation_stats['em_iterations'][tf].extend(v_stats['em_iterations'][tf])
                        agg_validation_stats['log_likelihood'][tf].extend(v_stats['log_likelihood'][tf])
                        agg_validation_stats['training_candles'][tf].extend(v_stats['training_candles'][tf])
                        agg_validation_stats['prediction_candles'][tf].extend(v_stats['prediction_candles'][tf])
                        agg_validation_stats['state_distribution'][tf].extend(v_stats['state_distribution'][tf])
                        agg_validation_stats['confidence'][tf].extend(v_stats['confidence'][tf])
                        agg_validation_stats['persistence'][tf].extend(v_stats['persistence'][tf])
                        agg_validation_stats['stability'][tf].extend(v_stats['stability'][tf])
                        agg_validation_stats['switch_count'][tf].extend(v_stats['switch_count'][tf])
                        agg_validation_stats['regime_changes'][tf] += v_stats['regime_changes'][tf]
            except Exception as e:
                log.exception(f"Error executing task for stock {stock}: {e}")
            done += 1
            if done % 5 == 0 or done == len(stock_groups):
                log.info(f"  Processed {done}/{len(stock_groups)} stocks.")
    else:
        with ProcessPoolExecutor(max_workers=N_THREADS) as executor:
            futures = {
                executor.submit(process_stock_task, stock, trades): stock
                for stock, trades in stock_groups.items()
            }
            
            for fut in as_completed(futures):
                done += 1
                stock = futures[fut]
                try:
                    res = fut.result()
                    if res:
                        all_trade_results.extend(res['trade_results'])
                        all_transition_rows.extend(res['transition_rows'])
                        all_expected_move_rows.extend(res['expected_move_rows'])
                        
                        v_stats = res['validation_stats']
                        agg_validation_stats['total_trades'] += v_stats['total_trades']
                        agg_validation_stats['skipped_trades'] += v_stats['skipped_trades']
                        for tf in TIMEFRAMES:
                            agg_validation_stats['convergence_status'][tf].extend(v_stats['convergence_status'][tf])
                            agg_validation_stats['em_iterations'][tf].extend(v_stats['em_iterations'][tf])
                            agg_validation_stats['log_likelihood'][tf].extend(v_stats['log_likelihood'][tf])
                            agg_validation_stats['training_candles'][tf].extend(v_stats['training_candles'][tf])
                            agg_validation_stats['prediction_candles'][tf].extend(v_stats['prediction_candles'][tf])
                            agg_validation_stats['state_distribution'][tf].extend(v_stats['state_distribution'][tf])
                            agg_validation_stats['confidence'][tf].extend(v_stats['confidence'][tf])
                            agg_validation_stats['persistence'][tf].extend(v_stats['persistence'][tf])
                            agg_validation_stats['stability'][tf].extend(v_stats['stability'][tf])
                            agg_validation_stats['switch_count'][tf].extend(v_stats['switch_count'][tf])
                            agg_validation_stats['regime_changes'][tf] += v_stats['regime_changes'][tf]
                except Exception as e:
                    log.warning(f"Error executing task for stock {stock}: {e}")
                    
                if done % 5 == 0 or done == len(stock_groups):
                    log.info(f"  Processed {done}/{len(stock_groups)} stocks.")
                
    if not all_trade_results:
        log.error("No trades processed successfully. Exiting.")
        return
        
    # ── VALIDATION REPORT ─────────────────────────────────────────────
    log.info("="*80)
    log.info("  INSTITUTIONAL REGIME ENGINE VALIDATION REPORT")
    log.info("="*80)
    log.info(f"Total Trades Evaluated: {agg_validation_stats['total_trades']}")
    log.info(f"Total Skipped Trades:   {agg_validation_stats['skipped_trades']}")
    
    for tf in TIMEFRAMES:
        log.info(f"\nTimeframe: {tf}")
        log.info(f"  Training Window Size:         {TF_WINDOW_SIZES[tf]} candles")
        log.info(f"  Prediction Context Size:      {TF_CONTEXT_SIZES[tf]} candles")
        
        training_counts = agg_validation_stats['training_candles'][tf]
        avg_train = np.mean(training_counts) if training_counts else 0.0
        log.info(f"  Average Training Candles:     {avg_train:.1f}")
        
        pred_counts = agg_validation_stats['prediction_candles'][tf]
        avg_pred = np.mean(pred_counts) if pred_counts else 0.0
        log.info(f"  Average Prediction Candles:   {avg_pred:.1f}")
        
        conv_status = agg_validation_stats['convergence_status'][tf]
        conv_rate = (sum(1 for c in conv_status if c) / len(conv_status) * 100.0) if conv_status else 0.0
        log.info(f"  Model Convergence Rate:       {conv_rate:.2f}%")
        
        em_iters = agg_validation_stats['em_iterations'][tf]
        avg_em = np.mean(em_iters) if em_iters else 0.0
        log.info(f"  Average EM Iterations:        {avg_em:.1f}")
        
        log_liks = agg_validation_stats['log_likelihood'][tf]
        avg_ll = np.mean(log_liks) if log_liks else 0.0
        log.info(f"  Average Log-Likelihood:       {avg_ll:.2f}")
        
        confs = agg_validation_stats['confidence'][tf]
        avg_conf = np.mean(confs) if confs else 0.0
        log.info(f"  Average Confidence:           {avg_conf:.2f}%")
        
        perss = agg_validation_stats['persistence'][tf]
        avg_pers = np.mean(perss) if perss else 0.0
        log.info(f"  Average Persistence:          {avg_pers:.2f}%")
        
        stabs = agg_validation_stats['stability'][tf]
        avg_stab = np.mean(stabs) if stabs else 0.0
        log.info(f"  Average Stability (Diff):     {avg_stab:.2f}")
        
        switches = agg_validation_stats['switch_count'][tf]
        avg_sw = np.mean(switches) if switches else 0.0
        log.info(f"  Average Switch Count:         {avg_sw:.2f}")
        
        reg_chg = agg_validation_stats['regime_changes'][tf]
        log.info(f"  Total Regime Changes:         {reg_chg}")
        
        dist = agg_validation_stats['state_distribution'][tf]
        dist_counts = Counter(dist)
        total_dist = len(dist)
        log.info("  Regime Distribution:")
        for regime_name in ["Bull", "Bear", "Sideways", "Volatility Expansion"]:
            r_count = dist_counts.get(regime_name, 0)
            r_pct = (r_count / total_dist * 100.0) if total_dist else 0.0
            log.info(f"    - {regime_name:<20}: {r_count:<5} ({r_pct:.2f}%)")
    log.info("="*80)
        
    df_results = pd.DataFrame(all_trade_results)
    
    # ── CALCULATE SHEET 2 (MULTI-TIMEFRAME SUMMARY) & SHEET 3 (CONFIDENCE & PERSISTENCE) ──
    log.info("Building Multi-Timeframe Summaries...")
    summary_rows = []
    conf_pers_rows = []
    
    score_map = {"Bull": 1.0, "Bear": -1.0, "Sideways": 0.0, "Volatility Expansion": 0.0}
    
    for idx, row in df_results.iterrows():
        stock = row['Stock']
        entry_time = row['Entry Time']
        
        regs = []
        confs = []
        pers = []
        rocs20 = []
        rocs50 = []
        atrs_exp = []
        rvs_exp = []
        ranges_exp = []
        vols_exp = []
        
        # Extract metrics for all timeframes
        for tf in TIMEFRAMES:
            regs.append(row[f"{tf} Regime"])
            confs.append(row[f"{tf} Confidence"])
            pers.append(row[f"{tf} Persistence"])
            rocs20.append(row[f"{tf} ROC20"])
            rocs50.append(row[f"{tf} ROC50"])
            atrs_exp.append(row[f"{tf} ATR Expansion"])
            rvs_exp.append(row[f"{tf} RV Expansion"])
            ranges_exp.append(row[f"{tf} Range Expansion"])
            vols_exp.append(row[f"{tf} Volume Expansion"])
            
        # Count regimes
        n_bull = sum(1 for r in regs if r == "Bull")
        n_bear = sum(1 for r in regs if r == "Bear")
        n_sideways = sum(1 for r in regs if r == "Sideways")
        n_vol = sum(1 for r in regs if r == "Volatility Expansion")
        
        # Renormalize weights if some timeframes are missing (NaN)
        valid_indices = [i for i, c in enumerate(confs) if not pd.isna(c)]
        
        if not valid_indices:
            # Fallback for all NaNs
            agreement_pct = np.nan
            weighted_conf = np.nan
            weighted_pers = np.nan
            trend_strength = np.nan
            trade_quality_score = np.nan
            overall_regime = "Mixed"
            trade_grade = "Avoid"
            recommendation = "No Trade"
        else:
            valid_tfs = [TIMEFRAMES[i] for i in valid_indices]
            total_w = sum(TF_WEIGHTS[tf] for tf in valid_tfs)
            norm_w = {tf: TF_WEIGHTS[tf] / total_w for tf in valid_tfs}
            
            # Counts on valid timeframes
            c_regs = [regs[i] for i in valid_indices]
            counts = Counter(c_regs)
            max_c = counts.most_common(1)[0][1] if counts else 0
            agreement_pct = (max_c / len(valid_tfs)) * 100.0
            
            # Weighted averages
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
            reg_1h = row.get("1h Regime")
            reg_4h = row.get("4h Regime")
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
            
        summary_rows.append({
            'Stock': stock,
            'Timeframe': row.get('Timeframe', np.nan),
            'Entry Time': entry_time,
            'Exit Time': row.get('Exit Time', np.nan),
            'PnL %': row.get('PnL %', np.nan),
            'Bull Regimes': n_bull,
            'Bear Regimes': n_bear,
            'Sideways Regimes': n_sideways,
            'Vol Expansion Regimes': n_vol,
            'Agreement %': agreement_pct,
            'Weighted Confidence': weighted_conf,
            'Weighted Persistence': weighted_pers,
            'Trend Strength Score': trend_strength,
            'Trade Quality Score': trade_quality_score,
            'Overall Regime': overall_regime,
            'Recommendation': recommendation,
            'Trade Grade': trade_grade
        })
        
        # Conf/Pers and Indicators Sheet
        conf_pers_row = {
            'Stock': stock,
            'Entry Time': entry_time
        }
        for i, tf in enumerate(TIMEFRAMES):
            conf_pers_row[f"{tf} Confidence"] = confs[i]
            conf_pers_row[f"{tf} Persistence"] = pers[i]
            conf_pers_row[f"{tf} ROC20"] = rocs20[i]
            conf_pers_row[f"{tf} ROC50"] = rocs50[i]
            conf_pers_row[f"{tf} ATR Expansion"] = atrs_exp[i]
            conf_pers_row[f"{tf} RV Expansion"] = rvs_exp[i]
            conf_pers_row[f"{tf} Range Expansion"] = ranges_exp[i]
            conf_pers_row[f"{tf} Volume Expansion"] = vols_exp[i]
            
        conf_pers_rows.append(conf_pers_row)
        
    df_summary = pd.DataFrame(summary_rows)
    df_conf_pers = pd.DataFrame(conf_pers_rows)
    
    # ── CLEAN UP SHEET 1 TO MATCH EXAMPLE OUTPUT ──
    s1_cols = []
    # Find original columns
    for col in df_results.columns:
        is_metric = False
        for tf in TIMEFRAMES:
            if col.startswith(tf):
                is_metric = True
                break
        if not is_metric:
            s1_cols.append(col)
            
    # Add Regime, Confidence, Persistence for each tf
    for tf in TIMEFRAMES:
        s1_cols.extend([f"{tf} Regime", f"{tf} Confidence", f"{tf} Persistence"])
        
    df_sheet1 = df_results[s1_cols].copy()
    
    # Standardize time columns for output
    for df_tmp in [df_sheet1, df_summary, df_conf_pers]:
        if 'Entry Time' in df_tmp.columns:
            df_tmp['Entry Time'] = df_tmp['Entry Time'].dt.strftime('%Y-%m-%d %H:%M')
        if 'Exit Time' in df_tmp.columns:
            df_tmp['Exit Time'] = pd.to_datetime(df_tmp['Exit Time'], errors='coerce').dt.strftime('%Y-%m-%d %H:%M')
            
    df_transitions = pd.DataFrame(all_transition_rows)
    df_expected_moves = pd.DataFrame(all_expected_move_rows)
    
    # Sort and clean
    df_sheet1.sort_values(by=["Entry Time", "Stock"], inplace=True)
    df_summary.sort_values(by=["Entry Time", "Stock"], inplace=True)
    df_conf_pers.sort_values(by=["Entry Time", "Stock"], inplace=True)
    if not df_transitions.empty:
        df_transitions.sort_values(by=["Stock", "TF", "From_Regime"], inplace=True)
    if not df_expected_moves.empty:
        df_expected_moves.sort_values(by=["Stock", "TF", "Regime", "Horizon"], inplace=True)
        
    # ── SAVE TO EXCEL ──
    log.info(f"Saving final sheets to Excel report: {EXCEL_OUT}...")
    temp_excel = EXCEL_OUT + ".tmp.xlsx"
    
    # Load other sheets from the original file to copy them over
    df_stock_summary = None
    df_global_summary = None
    try:
        df_stock_summary = pd.read_excel(TRADE_LIST_INPUT, sheet_name='Stock Summary')
        df_global_summary = pd.read_excel(TRADE_LIST_INPUT, sheet_name='Global Summary')
        log.info("Loaded 'Stock Summary' and 'Global Summary' from input file to preserve them.")
    except Exception as e:
        log.warning(f"Could not load Stock/Global Summary from input file: {e}")

    with pd.ExcelWriter(temp_excel, engine="openpyxl") as writer:
        df_sheet1.to_excel(writer, sheet_name="Timeframe Regimes", index=False)
        df_summary.to_excel(writer, sheet_name="Multi-Timeframe Summary", index=False)
        df_conf_pers.to_excel(writer, sheet_name="Confidence & Persistence", index=False)
        df_transitions.to_excel(writer, sheet_name="Transition Matrices", index=False)
        df_expected_moves.to_excel(writer, sheet_name="Expected Move Statistics", index=False)
        if df_stock_summary is not None:
            df_stock_summary.to_excel(writer, sheet_name="Stock Summary", index=False)
        if df_global_summary is not None:
            df_global_summary.to_excel(writer, sheet_name="Global Summary", index=False)
        
    time.sleep(0.5)
    log.info("Applying professional styles and conditional formatting...")
    # style_excel(temp_excel)  # SKIPPED for speed
    
    try:
        if os.path.exists(EXCEL_OUT):
            os.remove(EXCEL_OUT)
        os.rename(temp_excel, EXCEL_OUT)
        log.info(f"Report saved successfully: {EXCEL_OUT}")
    except Exception as e:
        fallback = EXCEL_OUT.replace(".xlsx", f"_regimes_{int(time.time())}.xlsx")
        log.warning(f"Could not overwrite {EXCEL_OUT}. Saving to fallback: {fallback} ({e})")
        shutil.copy2(temp_excel, fallback)
        try:
            os.remove(temp_excel)
        except:
            pass
            
    log.info(f"Total processing runtime: {time.time() - t0:.1f}s  DONE ✅")

if __name__ == "__main__":
    main()
