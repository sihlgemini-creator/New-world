import os
import sys
import time
import warnings
import logging
import multiprocessing
import numpy as np
import pandas as pd
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# Suppress warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')
try:
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
except ImportError:
    pass

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger("hmm_optimizer")

# Configuration
INPUT_FILE = r"f:\stocks data convertor\Intelligent_TP_SL_Selection (1).xlsx"
OUTPUT_FILE = r"f:\stocks data convertor\HMM_Regime_Optimization_Report.xlsx"
ENRICHED_FILE = r"f:\stocks data convertor\Intelligent_TP_SL_Selection_HMM_Enriched.xlsx"
DATA_DIR = r"f:\stocks data convertor\output"

LOOKBACK_WINDOWS = [250, 500, 1000]

# Weighted Score Coefficients (matching regime_optimization_engine.py)
W_WR = 0.40
W_EXP = 0.25
W_PF = 0.20
W_RR = 0.10
W_DD = 0.05
MIN_TRADES = 100

def load_stock_data(stock, tf):
    """Loads historical OHLCV data for a stock and timeframe."""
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
        
        # Calculate Returns and Volatility (exactly as in the user's prompt)
        df['Returns'] = np.log(df['close'] / df['close'].shift(1))
        df['Volatility'] = df['Returns'].rolling(window=20).std()
        df.dropna(subset=['Returns', 'Volatility'], inplace=True)
        
        return df
    except Exception as e:
        log.warning(f"Error loading {stock} {tf}: {e}")
        return None

def train_hmm_and_predict(df_train, current_row_idx, last_fitted_info, W):
    """Trains 3-state HMM or reuses last fitted model to predict regime."""
    # Determine reuse window dynamically based on lookback window W to optimize execution time.
    # This prevents redundant training on slightly shifted windows and yields a massive speedup.
    reuse_window = W
    
    if last_fitted_info is not None:
        last_idx, last_model, last_scaler, last_mapping = last_fitted_info
        if current_row_idx - last_idx <= reuse_window:
            try:
                X_curr = df_train.iloc[current_row_idx][['Returns', 'Volatility']].values.reshape(1, -1)
                X_curr_scaled = last_scaler.transform(X_curr)
                state = int(last_model.predict(X_curr_scaled)[0])
                regime = last_mapping.get(state, "SIDEWAYS")
                return regime, last_fitted_info
            except Exception:
                pass # Fallback to refitting if anything fails
                
    # Fit new model on past W candles
    start_idx = max(0, current_row_idx - W + 1)
    if current_row_idx - start_idx + 1 < W:
        return "UNKNOWN", None
        
    df_window = df_train.iloc[start_idx:current_row_idx + 1].copy()
    X_train = df_window[['Returns', 'Volatility']].values
    
    if np.any(np.isnan(X_train)) or np.any(np.isinf(X_train)):
        return "UNKNOWN", None
        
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
                return "UNKNOWN", None
                
        # Predict current state
        X_curr = df_train.iloc[current_row_idx][['Returns', 'Volatility']].values.reshape(1, -1)
        X_curr_scaled = scaler.transform(X_curr)
        curr_state = int(best_model.predict(X_curr_scaled)[0])
        regime = best_mapping.get(curr_state, "SIDEWAYS")
        
        new_fitted_info = (current_row_idx, best_model, scaler, best_mapping)
        return regime, new_fitted_info
    except Exception as e:
        return "UNKNOWN", None

def process_stock_hmm(stock, native_tf, trades_list):
    """Processes a single stock's trades across timeframes and lookbacks."""
    # Ensure entry times are tz-naive
    for t in trades_list:
        t['Entry Time'] = pd.to_datetime(t['Entry Time']).tz_localize(None)
        
    # We will run HMM on all 11 timeframes to ensure all columns in the output are fully calculated.
    timeframes_to_run = ['30m', '40m', '45m', '1h', '75m', '90m', '105m', '2h', '150m', '3h', '4h']
        
    # Load data for all timeframes
    stock_dfs = {}
    for tf in timeframes_to_run:
        df = load_stock_data(stock, tf)
        if df is not None:
            stock_dfs[tf] = df
            
    results = []
    # Sort trades chronologically
    sorted_trades = sorted(trades_list, key=lambda x: x['Entry Time'])
    
    # Initialize cache structure: {(tf, W): last_fitted_info}
    hmm_caches = {}
    
    for trade in sorted_trades:
        trade_id = trade['trade_id']
        entry_time = trade['Entry Time']
        
        trade_res = {
            'trade_id': trade_id,
            'Stock': stock,
            'Entry Time': entry_time,
            'PnL %': trade['PnL %']
        }
        
        # Run lookbacks for each timeframe
        for tf in timeframes_to_run:
            df_full = stock_dfs.get(tf)
            if df_full is None:
                # If timeframe data is missing, mark as UNKNOWN
                for W in LOOKBACK_WINDOWS:
                    col_name = f"Regime_{tf}_W{W}"
                    trade_res[col_name] = "UNKNOWN"
                    if tf == native_tf:
                        trade_res[f"Regime_native_W{W}"] = "UNKNOWN"
                continue
                
            # Find last completed candle before entry_time
            # For 1h, candle starting at 10:00 completes at 11:00.
            # We map timeframe name to minutes (rough estimation is fine)
            if tf.endswith("m"):
                tf_minutes = int(tf[:-1])
            elif tf.endswith("h"):
                tf_minutes = int(tf[:-1]) * 60
            else:
                tf_minutes = 60 # fallback
                
            cutoff_time = entry_time - pd.Timedelta(minutes=tf_minutes)
            idx = np.searchsorted(df_full.index, cutoff_time, side='right') - 1
            
            if idx < 0:
                for W in LOOKBACK_WINDOWS:
                    col_name = f"Regime_{tf}_W{W}"
                    trade_res[col_name] = "UNKNOWN"
                    if tf == native_tf:
                        trade_res[f"Regime_native_W{W}"] = "UNKNOWN"
                continue
                
            for W in LOOKBACK_WINDOWS:
                col_name = f"Regime_{tf}_W{W}"
                cache_key = (tf, W)
                last_fitted = hmm_caches.get(cache_key)
                
                regime, new_fitted = train_hmm_and_predict(df_full, idx, last_fitted, W)
                if new_fitted is not None:
                    hmm_caches[cache_key] = new_fitted
                    
                trade_res[col_name] = regime
                if tf == native_tf:
                    trade_res[f"Regime_native_W{W}"] = regime
                
        results.append(trade_res)
        
    return results

def calculate_performance_metrics(df, name=""):
    """Calculates win rate, expectancy, profit factor, drawdown, and score."""
    total_trades = len(df)
    if total_trades == 0:
        return {
            "Configuration": name,
            "Trades": 0,
            "Win Rate %": 0.0,
            "Average RR": 0.0,
            "Profit Factor": 0.0,
            "Expectancy %": 0.0,
            "Max Drawdown %": 0.0,
            "Weighted Score": -999.0
        }

    wins_df = df[df["PnL %"] > 0]
    losses_df = df[df["PnL %"] <= 0]

    wins = len(wins_df)
    losses = len(losses_df)

    win_rate = (wins / total_trades) * 100.0
    avg_profit = wins_df["PnL %"].mean() if wins > 0 else 0.0
    avg_loss = losses_df["PnL %"].mean() if losses > 0 else 0.0

    abs_avg_loss = abs(avg_loss)
    avg_rr = (avg_profit / abs_avg_loss) if abs_avg_loss > 0 else avg_profit

    sum_gains = wins_df["PnL %"].sum()
    sum_losses = abs(losses_df["PnL %"].sum())
    profit_factor = (sum_gains / sum_losses) if sum_losses > 0 else (sum_gains if sum_gains > 0 else 1.0)

    expectancy = df["PnL %"].mean()

    # Drawdown (Chronological Trade-by-trade)
    df_sorted = df.sort_values("Entry Time")
    pnls = df_sorted["PnL %"].values
    equity = 100.0 + np.cumsum(pnls)
    peaks = np.maximum.accumulate(equity)
    drawdowns = (peaks - equity) / peaks * 100.0
    max_dd = drawdowns.max() if len(drawdowns) > 0 else 0.0

    score = (W_WR * win_rate) + (W_EXP * expectancy) + (W_PF * profit_factor) + (W_RR * avg_rr) - (W_DD * max_dd)

    return {
        "Configuration": name,
        "Trades": total_trades,
        "Win Rate %": round(win_rate, 2),
        "Average RR": round(avg_rr, 2),
        "Profit Factor": round(profit_factor, 2) if not np.isinf(profit_factor) else 99.0,
        "Expectancy %": round(expectancy, 4),
        "Max Drawdown %": round(max_dd, 2),
        "Weighted Score": round(score, 4)
    }

def save_enriched_with_sheets(df_enriched, source_path, target_path):
    print(f"      Preserving original workbook sheets and writing trade log sheet...")
    wb = openpyxl.load_workbook(source_path)
    
    trade_sheet_name = "All Trades"
    for name in ["All Trades", "Trades Log"]:
        if name in wb.sheetnames:
            trade_sheet_name = name
            break
            
    if trade_sheet_name in wb.sheetnames:
        ws = wb[trade_sheet_name]
        # Clear the sheet contents completely to overwrite
        ws.delete_rows(1, ws.max_row + 1)
        ws.delete_cols(1, ws.max_column + 1)
    else:
        ws = wb.create_sheet(trade_sheet_name)
        
    # Write columns
    columns = list(df_enriched.columns)
    for col_idx, col_name in enumerate(columns, 1):
        ws.cell(row=1, column=col_idx, value=col_name)
        
    # Write data rows
    values = df_enriched.values
    for row_idx, row in enumerate(values, 2):
        for col_idx, val in enumerate(row, 1):
            if pd.isna(val):
                ws.cell(row=row_idx, column=col_idx, value=None)
            else:
                ws.cell(row=row_idx, column=col_idx, value=val)
                
    wb.save(target_path)
    wb.close()
    print(f"      Enriched trade log saved successfully to sheet '{trade_sheet_name}' in: {target_path}")

def main():
    t_start = time.time()
    print("=" * 80)
    print("   HMM TRADE REGIME OPTIMIZER — Multi-Timeframe rolling HMM search")
    print("=" * 80)
    
    global INPUT_FILE, OUTPUT_FILE, ENRICHED_FILE
    if len(sys.argv) > 1:
        INPUT_FILE = sys.argv[1]
        base, ext = os.path.splitext(INPUT_FILE)
        ENRICHED_FILE = f"{base}_HMM_Enriched{ext}"
        dir_name = os.path.dirname(INPUT_FILE) or "."
        base_name = os.path.basename(base)
        OUTPUT_FILE = os.path.join(dir_name, f"{base_name}_HMM_Report{ext}")
        print(f"Using CLI argument inputs:")
        print(f"  Input file:    {INPUT_FILE}")
        print(f"  Enriched file: {ENRICHED_FILE}")
        print(f"  Report file:   {OUTPUT_FILE}")
    
    if not os.path.exists(INPUT_FILE):
        print(f"[ERROR] Input file not found: {INPUT_FILE}")
        return
        
    # 1. Load data
    print(f"\n[1/5] Loading sheets from: {INPUT_FILE}...")
    xl = pd.ExcelFile(INPUT_FILE)
    
    # Detect trades sheet
    trades_sheet = None
    for name in ["All Trades", "Trades Log"]:
        if name in xl.sheet_names:
            trades_sheet = name
            break
    if not trades_sheet:
        print(f"[ERROR] Could not find any of ['All Trades', 'Trades Log'] sheets in input file.")
        return
        
    # Detect portfolio/metrics sheet
    portfolio_sheet = None
    for name in ["Final Portfolio", "Stock Metrics"]:
        if name in xl.sheet_names:
            portfolio_sheet = name
            break
    if not portfolio_sheet:
        print(f"[ERROR] Could not find any of ['Final Portfolio', 'Stock Metrics'] sheets in input file.")
        return
        
    df_all_trades = xl.parse(trades_sheet)
    df_portfolio = xl.parse(portfolio_sheet)
    
    print(f"      Loaded {len(df_all_trades):,} trades across {df_all_trades['Stock'].nunique()} stocks from sheet '{trades_sheet}'.")
    df_all_trades['trade_id'] = range(len(df_all_trades))
    df_all_trades['Entry Time'] = pd.to_datetime(df_all_trades['Entry Time'])
    
    # Detect Symbol / Stock column in portfolio sheet
    portfolio_key = None
    for key in ['Symbol', 'Stock']:
        if key in df_portfolio.columns:
            portfolio_key = key
            break
    if not portfolio_key:
        print(f"[ERROR] Could not find stock/symbol identifier column in portfolio sheet '{portfolio_sheet}'.")
        return
        
    # Map symbols/stocks to timeframes
    symbol_tf_map = df_portfolio.set_index(portfolio_key)['Timeframe'].to_dict()
    
    # Group trades by stock
    trades_by_stock = {}
    for idx, row in df_all_trades.iterrows():
        stock = row['Stock']
        if stock not in trades_by_stock:
            trades_by_stock[stock] = []
        trades_by_stock[stock].append({
            'trade_id': row['trade_id'],
            'Entry Time': row['Entry Time'],
            'PnL %': row['PnL %']
        })
        
    # 2. Run rolling HMM in parallel
    print(f"\n[2/5] Running rolling HMM model training in parallel (cores={multiprocessing.cpu_count()})...")
    
    processed_results = []
    futures = []
    
    with ProcessPoolExecutor(max_workers=max(1, multiprocessing.cpu_count())) as executor:
        for stock, trades in trades_by_stock.items():
            native_tf = symbol_tf_map.get(stock, "1h") # Fallback to 1h
            futures.append(executor.submit(process_stock_hmm, stock, native_tf, trades))
            
        completed = 0
        total_tasks = len(futures)
        
        for future in as_completed(futures):
            try:
                res_list = future.result()
                processed_results.extend(res_list)
            except Exception as e:
                log.error(f"Error in future task: {e}")
                
            completed += 1
            if completed % 50 == 0 or completed == total_tasks:
                print(f"      Completed {completed}/{total_tasks} stocks...")
                
    # Reconstruct dataframe
    df_hmm_results = pd.DataFrame(processed_results).set_index('trade_id')
    
    # Merge HMM regime columns back into the main trade log
    df_enriched = df_all_trades.merge(df_hmm_results.drop(columns=['Stock', 'Entry Time', 'PnL %']), left_on='trade_id', right_index=True)
    df_enriched.drop(columns=['trade_id'], inplace=True)
    
    # Save enriched trade log first, preserving original worksheets
    print(f"\n[3/5] Saving HMM enriched trade log to: {ENRICHED_FILE}...")
    save_enriched_with_sheets(df_enriched, INPUT_FILE, ENRICHED_FILE)
    
    # 3. Analyze configurations and rank them
    print(f"\n[4/5] Analyzing performance across lookback windows and timeframes...")
    
    # Baseline performance (no filters)
    baseline_metrics = calculate_performance_metrics(df_enriched, name="Baseline (No Filters)")
    print(f"      Baseline Win Rate: {baseline_metrics['Win Rate %']}% | Expectancy: {baseline_metrics['Expectancy %']}% | Score: {baseline_metrics['Weighted Score']}")
    
    # Let's collect all possible column names of HMM regimes
    regime_cols = [c for c in df_hmm_results.columns if c.startswith("Regime_")]
    
    all_configs = []
    
    for col in regime_cols:
        # Col format: Regime_{tf}_W{W}
        parts = col.split("_")
        tf = parts[1]
        W = parts[2].replace("W", "")
        
        # Test each regime: TREND, SIDEWAYS, HIGH_VOL
        for regime in ["TREND", "SIDEWAYS", "HIGH_VOL"]:
            df_filtered = df_enriched[df_enriched[col] == regime]
            metrics = calculate_performance_metrics(df_filtered, name=f"{tf} W{W} | {regime}")
            
            all_configs.append({
                "Timeframe": tf,
                "Lookback": int(W),
                "Regime": regime,
                "Trades": metrics["Trades"],
                "Win Rate %": metrics["Win Rate %"],
                "Average RR": metrics["Average RR"],
                "Profit Factor": metrics["Profit Factor"],
                "Expectancy %": metrics["Expectancy %"],
                "Max Drawdown %": metrics["Max Drawdown %"],
                "Weighted Score": metrics["Weighted Score"]
            })
            
    df_configs = pd.DataFrame(all_configs)
    
    # Rank configurations by Weighted Score
    df_configs_sorted = df_configs.sort_values("Weighted Score", ascending=False).reset_index(drop=True)
    df_configs_sorted["Rank"] = df_configs_sorted.index + 1
    
    # Separate recommendations passing the MIN_TRADES filter
    valid_recs = df_configs_sorted[df_configs_sorted["Trades"] >= MIN_TRADES].copy()
    valid_recs["Recommendation Rank"] = range(1, len(valid_recs) + 1)
    
    print(f"\n      Top 5 configurations by Weighted Score (Min Trades >= {MIN_TRADES}):")
    for idx, row in valid_recs.head(5).iterrows():
        print(f"      Rank {row['Recommendation Rank']}: TF: {row['Timeframe']} | W: {row['Lookback']} | Regime: {row['Regime']} -> Win Rate: {row['Win Rate %']}% | Expectancy: {row['Expectancy %']}% | Score: {row['Weighted Score']}")
        
    # Let's find best lookback window overall
    lookback_perf = df_configs_sorted.groupby('Lookback')['Weighted Score'].mean().reset_index()
    print("\n      Average Weighted Score by Lookback Window:")
    for idx, row in lookback_perf.iterrows():
        print(f"      Lookback {int(row['Lookback'])} candles: Avg Score = {row['Weighted Score']:.4f}")
        
    # 4. Generate beautiful, styled report
    print(f"\n[5/5] Writing optimization report to: {OUTPUT_FILE}...")
    tmp = OUTPUT_FILE + ".tmp.xlsx"
    
    # Create master dashboard recommendations
    dashboard_rows = []
    
    # Add baseline first
    dashboard_rows.append({
        "Category": "0. Baseline (No Filter)",
        "Timeframe": "All",
        "Lookback": "N/A",
        "Regime": "All",
        "Trades": baseline_metrics["Trades"],
        "Win Rate %": baseline_metrics["Win Rate %"],
        "Avg RR": baseline_metrics["Average RR"],
        "Profit Factor": baseline_metrics["Profit Factor"],
        "Expectancy %": baseline_metrics["Expectancy %"],
        "Max Drawdown %": baseline_metrics["Max Drawdown %"],
        "Weighted Score": baseline_metrics["Weighted Score"]
    })
    
    # Best overall recommendation (max score)
    if not valid_recs.empty:
        best_overall = valid_recs.iloc[0]
        dashboard_rows.append({
            "Category": "1. Best Overall Filter",
            "Timeframe": best_overall["Timeframe"],
            "Lookback": best_overall["Lookback"],
            "Regime": best_overall["Regime"],
            "Trades": best_overall["Trades"],
            "Win Rate %": best_overall["Win Rate %"],
            "Avg RR": best_overall["Average RR"],
            "Profit Factor": best_overall["Profit Factor"],
            "Expectancy %": best_overall["Expectancy %"],
            "Max Drawdown %": best_overall["Max Drawdown %"],
            "Weighted Score": best_overall["Weighted Score"]
        })
        
        # Best TREND configuration
        trend_recs = valid_recs[valid_recs["Regime"] == "TREND"]
        if not trend_recs.empty:
            best_trend = trend_recs.iloc[0]
            dashboard_rows.append({
                "Category": "2. Best Trend Regime Filter",
                "Timeframe": best_trend["Timeframe"],
                "Lookback": best_trend["Lookback"],
                "Regime": best_trend["Regime"],
                "Trades": best_trend["Trades"],
                "Win Rate %": best_trend["Win Rate %"],
                "Avg RR": best_trend["Average RR"],
                "Profit Factor": best_trend["Profit Factor"],
                "Expectancy %": best_trend["Expectancy %"],
                "Max Drawdown %": best_trend["Max Drawdown %"],
                "Weighted Score": best_trend["Weighted Score"]
            })
            
        # Best SIDEWAYS configuration
        sideways_recs = valid_recs[valid_recs["Regime"] == "SIDEWAYS"]
        if not sideways_recs.empty:
            best_side = sideways_recs.iloc[0]
            dashboard_rows.append({
                "Category": "3. Best Sideways Regime Filter",
                "Timeframe": best_side["Timeframe"],
                "Lookback": best_side["Lookback"],
                "Regime": best_side["Regime"],
                "Trades": best_side["Trades"],
                "Win Rate %": best_side["Win Rate %"],
                "Avg RR": best_side["Average RR"],
                "Profit Factor": best_side["Profit Factor"],
                "Expectancy %": best_side["Expectancy %"],
                "Max Drawdown %": best_side["Max Drawdown %"],
                "Weighted Score": best_side["Weighted Score"]
            })
            
        # Best HIGH_VOL configuration
        high_vol_recs = valid_recs[valid_recs["Regime"] == "HIGH_VOL"]
        if not high_vol_recs.empty:
            best_vol = high_vol_recs.iloc[0]
            dashboard_rows.append({
                "Category": "4. Best High Vol Regime Filter",
                "Timeframe": best_vol["Timeframe"],
                "Lookback": best_vol["Lookback"],
                "Regime": best_vol["Regime"],
                "Trades": best_vol["Trades"],
                "Win Rate %": best_vol["Win Rate %"],
                "Avg RR": best_vol["Average RR"],
                "Profit Factor": best_vol["Profit Factor"],
                "Expectancy %": best_vol["Expectancy %"],
                "Max Drawdown %": best_vol["Max Drawdown %"],
                "Weighted Score": best_vol["Weighted Score"]
            })
            
        # Best native timeframe configuration
        # Native timeframe in enriched is denoted by stock's native resolution, but columns are Regime_native_W250, etc.
        native_recs = valid_recs[valid_recs["Timeframe"] == "native"]
        if not native_recs.empty:
            best_native = native_recs.iloc[0]
            dashboard_rows.append({
                "Category": "5. Best Native Timeframe Filter",
                "Timeframe": "Native",
                "Lookback": best_native["Lookback"],
                "Regime": best_native["Regime"],
                "Trades": best_native["Trades"],
                "Win Rate %": best_native["Win Rate %"],
                "Avg RR": best_native["Average RR"],
                "Profit Factor": best_native["Profit Factor"],
                "Expectancy %": best_native["Expectancy %"],
                "Max Drawdown %": best_native["Max Drawdown %"],
                "Weighted Score": best_native["Weighted Score"]
            })

    df_dashboard = pd.DataFrame(dashboard_rows)
    
    with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
        df_dashboard.to_excel(writer, sheet_name="Dashboard Summary", index=False)
        df_configs_sorted.to_excel(writer, sheet_name="All Configurations Ranked", index=False)
        lookback_perf.to_excel(writer, sheet_name="Lookback Sensitivity", index=False)
        
    # Apply professional styling
    style_excel_workbook(tmp)
    
    if os.path.exists(OUTPUT_FILE):
        try:
            os.remove(OUTPUT_FILE)
        except Exception:
            pass
            
    try:
        os.rename(tmp, OUTPUT_FILE)
        print(f"      Successfully saved styled report to: {OUTPUT_FILE}")
    except Exception:
        import shutil
        shutil.copy2(tmp, OUTPUT_FILE)
        os.remove(tmp)
        print(f"      Copied report to final destination: {OUTPUT_FILE}")
        
    print(f"\nSUCCESS! Execution completed in {time.time() - t_start:.2f} seconds.")

def style_excel_workbook(path):
    wb = openpyxl.load_workbook(path)
    
    # Premium theme colors (Slate theme)
    DARK_HEADER = "0F2027"
    TEXT_LIGHT = "F0F4F8"
    BORDER_COLOR = "2D5A70"
    
    header_font = Font(name="Segoe UI", size=11, bold=True, color=TEXT_LIGHT)
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    header_fill = PatternFill("solid", fgColor=DARK_HEADER)
    
    cell_border = Border(
        left=Side(style="thin", color=BORDER_COLOR),
        right=Side(style="thin", color=BORDER_COLOR),
        top=Side(style="thin", color=BORDER_COLOR),
        bottom=Side(style="thin", color=BORDER_COLOR)
    )
    
    align_center = Alignment(horizontal="center", vertical="center")
    align_right = Alignment(horizontal="right", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")
    
    data_font = Font(name="Segoe UI", size=10, color="FFFFFF")
    bold_white = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
    
    row_fill_even = PatternFill("solid", fgColor="1C3642")
    row_fill_odd = PatternFill("solid", fgColor="152535")
    
    # Dashboard styling
    dash_header_fill = PatternFill("solid", fgColor="1A365D")
    dash_row_fill = PatternFill("solid", fgColor="EDF2F7")
    dash_font = Font(name="Segoe UI", size=10, color="1A202C")
    dash_bold_font = Font(name="Segoe UI", size=10, bold=True, color="1A202C")
    
    # Soft fills for regime status
    trend_fill = PatternFill("solid", fgColor="E2F0D9")  # Soft Green
    side_fill = PatternFill("solid", fgColor="FFF2CC")   # Soft Yellow
    vol_fill = PatternFill("solid", fgColor="FCE4D6")    # Soft Red
    
    for name in wb.sheetnames:
        ws = wb[name]
        is_dash = (name == "Dashboard Summary")
        h_fill = dash_header_fill if is_dash else header_fill
        
        # Style headers
        for cell in ws[1]:
            cell.fill = h_fill
            cell.font = header_font
            cell.alignment = header_align
            cell.border = cell_border
            
        ws.row_dimensions[1].height = 28
        ws.freeze_panes = "A2"
        
        headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
        
        # Style data cells
        for row in range(2, ws.max_row + 1):
            ws.row_dimensions[row].height = 20
            row_bg = dash_row_fill if is_dash else (row_fill_even if row % 2 == 0 else row_fill_odd)
            
            for col in range(1, ws.max_column + 1):
                cell = ws.cell(row=row, column=col)
                cell.border = cell_border
                cell.font = dash_font if is_dash else data_font
                cell.fill = row_bg
                
                col_name = headers[col - 1]
                if not col_name:
                    continue
                    
                # Format cell values
                if col_name in ["Win Rate %", "Max Drawdown %", "Expectancy %"]:
                    cell.alignment = align_right
                    cell.number_format = '0.00"%"'
                elif col_name in ["Average RR", "Profit Factor", "Weighted Score", "Avg Score"]:
                    cell.alignment = align_right
                    cell.number_format = '0.00'
                elif col_name in ["Trades", "Lookback", "Rank", "Recommendation Rank"]:
                    cell.alignment = align_right
                    cell.number_format = '#,##0'
                elif col_name in ["Timeframe", "Regime"]:
                    cell.alignment = align_center
                else:
                    cell.alignment = align_left
                    
                # Highlight best performing row in sheets (first row after sorting)
                if not is_dash and row == 2 and name == "All Configurations Ranked":
                    cell.fill = PatternFill("solid", fgColor="2D5A27") # Dark Green accent for top performer
                    cell.font = bold_white
                    
                # Dashboard formatting
                if is_dash:
                    if col == 1:
                        cell.font = dash_bold_font
                    if col_name == "Regime":
                        val = str(cell.value or "")
                        if "TREND" in val:
                            cell.fill = trend_fill
                            cell.font = Font(name="Segoe UI", size=10, bold=True, color="375623")
                        elif "SIDEWAYS" in val:
                            cell.fill = side_fill
                            cell.font = Font(name="Segoe UI", size=10, bold=True, color="7F6000")
                        elif "HIGH_VOL" in val:
                            cell.fill = vol_fill
                            cell.font = Font(name="Segoe UI", size=10, bold=True, color="9C0006")
                            
                # Regime column styling in All Configurations Ranked
                if col_name == "Regime" and not is_dash:
                    val = str(cell.value or "")
                    if "TREND" in val:
                        cell.fill = trend_fill
                        cell.font = Font(name="Segoe UI", size=10, bold=True, color="375623")
                    elif "SIDEWAYS" in val:
                        cell.fill = side_fill
                        cell.font = Font(name="Segoe UI", size=10, bold=True, color="7F6000")
                    elif "HIGH_VOL" in val:
                        cell.fill = vol_fill
                        cell.font = Font(name="Segoe UI", size=10, bold=True, color="9C0006")
                        
        # Auto-adjust column widths
        for col in range(1, ws.max_column + 1):
            col_letter = get_column_letter(col)
            vals = [ws.cell(row=r, column=col).value for r in range(1, min(100, ws.max_row + 1))]
            w = max((len(str(v or "")) for v in vals), default=8) + 4
            if is_dash and col == 1:
                ws.column_dimensions[col_letter].width = 30
            else:
                ws.column_dimensions[col_letter].width = min(max(w, 12), 25)
                
    wb.save(path)
    wb.close()

if __name__ == "__main__":
    main()
