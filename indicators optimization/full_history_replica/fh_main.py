import os
import sys
import argparse
import pandas as pd
import numpy as np
import json
import time
from datetime import datetime

# Ensure project root is in sys.path
sys.path.append(r"e:\indicators optimization")

import full_history_replica.fh_config as fh_config
from full_history_replica.fh_optimizer import optimize_indicator_full_history
from full_history_replica.fh_ranking import rank_results
from full_history_replica.fh_writer import write_full_history_results
from full_history_replica.fh_backtester import run_backtest
from indicator_registry import get_registry
from signal_adapters import generate_signals

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)

def load_data(filepath):
    print(f"Loading data from {filepath}...")
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath)
    else:
        df = pd.read_excel(filepath)
        
    required_cols = ['Date', 'Time', 'Open', 'High', 'Low', 'Close']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
            
    df['Date'] = pd.to_datetime(df['Date'])
    df['Year'] = df['Date'].dt.year
    df = df.sort_values(by=['Date', 'Time']).reset_index(drop=True)
    
    # Pre-calculate integer dates and times for fast Numba backtesting
    df['DatesInt'] = df['Date'].dt.strftime('%Y%m%d').astype(int)
    times_obj = df['Time']
    try:
        df['TimesMin'] = np.array([t.hour * 60 + t.minute for t in times_obj], dtype=np.int32)
    except:
        df['TimesMin'] = np.array([int(t.split(':')[0]) * 60 + int(t.split(':')[1]) for t in times_obj.astype(str)], dtype=np.int32)
        
    return df

def run_full_history_backtest(sanity_check=False):
    print("\n================================================================================")
    print("=== FULL-HISTORY CONTINUOUS BACKTEST (2021–2026 CONTINUOUS DATASET) ===")
    print("================================================================================")
    print("Title: FULL-HISTORY CONTINUOUS BACKTEST")
    print("Note: NO Walk-Forward Optimization / NO Train-Test Split / NO OOS Parameter Selection\n")
    
    data_files = fh_config.get_data_files(r"e:\indicators optimization")
    if not data_files:
        print("No NIFTY data files found.")
        return
        
    registry = get_registry()
    print(f"Loaded {len(registry)} indicators from registry.")
    
    if sanity_check:
        print("SANITY CHECK MODE: Testing first 2000 rows only.")
        registry = dict(list(registry.items())[:2])
        if '1m' in data_files:
            data_files = {'1m': data_files['1m']}
        else:
            tf_keys = list(data_files.keys())
            data_files = {tf_keys[0]: data_files[tf_keys[0]]}
            
    all_results = []
    all_yearly = []
    all_behavior = []
    all_errors = []
    
    for tf, filepath in data_files.items():
        try:
            full_data = load_data(filepath)
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            all_errors.append({'Timeframe': tf, 'Indicator': 'N/A', 'Parameters': 'N/A', 'Error': f"Data Load Error: {e}", 'Severity': 'Fatal File Error'})
            continue
            
        if sanity_check:
            full_data = full_data.head(2000)
            
        print(f"\n-------------------------------------------------------")
        print(f"--- TIMEFRAME: {tf} (FULL CHRONOLOGICAL DATASET: {len(full_data)} rows) ---")
        print(f"-------------------------------------------------------\n")
        
        checkpoint_file = f"{fh_config.RESULTS_DIR}/checkpoint_full_history_{tf}.json"
        tf_results = []
        tf_yearly = []
        tf_behavior = []
        completed_indicators = set()
        
        if os.path.exists(checkpoint_file) and not sanity_check:
            try:
                with open(checkpoint_file, 'r') as f:
                    ckpt_data = json.load(f)
                    tf_results = ckpt_data.get('results', [])
                    tf_yearly = ckpt_data.get('yearly', [])
                    tf_behavior = ckpt_data.get('behavior', [])
                completed_indicators = {r['Indicator'] for r in tf_results}
                print(f"Resumed {len(completed_indicators)} indicators from checkpoint for {tf}.")
            except Exception as e:
                print(f"Checkpoint corrupted for {tf}, starting fresh.")
                
        total = len(registry)
        for i, (name, info) in enumerate(registry.items()):
            if name in completed_indicators:
                continue
                
            print(f"[FULL-HISTORY CONTINUOUS BACKTEST] [{i+1}/{total}] [{tf}] Running {name} (2021-2026)...")
            res_dict = optimize_indicator_full_history(name, info, full_data, tf)
            
            tf_results.extend(res_dict['results'])
            tf_yearly.extend(res_dict['yearly'])
            tf_behavior.extend(res_dict['behavior'])
            all_errors.extend(res_dict['errors'])
            
            if not sanity_check and res_dict['results']:
                with open(checkpoint_file, 'w') as f:
                    json.dump({'results': tf_results, 'yearly': tf_yearly, 'behavior': tf_behavior}, f, cls=NpEncoder)
                    
        if tf_results:
            df_tf = rank_results(tf_results)
            all_results.append(df_tf)
            all_yearly.extend(tf_yearly)
            all_behavior.extend(tf_behavior)
            
    print("\n--- Aggregating Final Full-History Continuous Backtest Results ---")
    if not all_results:
        print("No valid results generated.")
        return
        
    final_dict = {}
    final_dict['all_results'] = pd.concat(all_results, ignore_index=True)
    final_dict['yearly_breakdown'] = pd.DataFrame(all_yearly)
    final_dict['intraday_behavior'] = pd.DataFrame(all_behavior)
    final_dict['errors'] = pd.DataFrame(all_errors)
    
    write_full_history_results(final_dict)
    
    # Generate trade logs for top candidates per timeframe
    print("\nGenerating trade logs for top 5 candidates per timeframe...")
    top_candidates = final_dict['all_results'].groupby('Timeframe').head(5)
    for idx, row in top_candidates.iterrows():
        tf = row['Timeframe']
        ind_name = row['Indicator']
        params_str = row['Parameters']
        exit_model_name = row['Exit Model']
        hp_str = row['Holding Period']
        
        try:
            params = eval(params_str)
        except:
            params = {}
            
        if tf in data_files:
            df_tf = load_data(data_files[tf])
            func = registry[ind_name]['func']
            try:
                ind_result = func(df_tf, **params)
            except:
                ind_result = func(df_tf['Close'], **params)
                
            sigs = generate_signals(ind_name, ind_result, df_tf)
            
            # Parse exit model
            tp_val, sl_val, em_type = None, None, 'fixed'
            if exit_model_name.startswith('TP'):
                parts = exit_model_name.split('_')
                tp_val = float(parts[0].replace('TP', ''))
                sl_val = float(parts[1].replace('SL', ''))
            elif exit_model_name == "Indicator Reverse":
                em_type = 'indicator'
            elif exit_model_name == "Next Candle Close":
                em_type = 'next_candle'
                
            h_days = 0 if hp_str == "Intraday" else int(hp_str.split('-')[0])
            trade_log = run_backtest(df_tf, sigs, tp_points=tp_val, sl_points=sl_val, exit_model=em_type, max_holding_days=h_days)
            
            if not trade_log.empty:
                safe_ind = ind_name.replace('/', '_')
                safe_em = exit_model_name.replace('/', '_')
                log_file = os.path.join(fh_config.TRADE_LOGS_DIR, f"tradelog_{tf}_{safe_ind}_{safe_em}.csv")
                trade_log.to_csv(log_file, index=False)
                
    print("\n================================================================================")
    print("=== FULL-HISTORY CONTINUOUS BACKTEST COMPLETE ===")
    print("================================================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full-History Continuous Backtest 2021-2026")
    parser.add_argument('--sanity_check', action='store_true', help="Run quick 2000-row sanity check")
    args = parser.parse_args()
    
    run_full_history_backtest(sanity_check=args.sanity_check)
