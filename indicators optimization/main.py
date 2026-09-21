import os
import argparse
import json
import numpy as np
import pandas as pd
from datetime import datetime

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)

import config
from indicator_registry import get_registry
from optimizer import optimize_indicator
from ranking import rank_results, calculate_metrics
from combination_engine import test_combinations
from results_writer import write_all_results
from backtester import run_backtest
from signal_adapters import generate_signals

def load_data(filepath):
    print(f"Loading data from {filepath}...")
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath)
    else:
        df = pd.read_excel(filepath)
        
    if 'Date' not in df.columns or 'Time' not in df.columns:
        if 'Datetime' in df.columns:
            df['Date'] = pd.to_datetime(df['Datetime']).dt.date
            df['Time'] = pd.to_datetime(df['Datetime']).dt.time
            
    df['open'] = df['Open']
    df['high'] = df['High']
    df['low'] = df['Low']
    df['close'] = df['Close']
    if 'Volume' in df.columns:
        df['volume'] = df['Volume']
        
    required = ['Open', 'High', 'Low', 'Close', 'Date', 'Time']
    for req in required:
        if req not in df.columns:
            if req.lower() in df.columns:
                df = df.rename(columns={req.lower(): req})
            else:
                raise ValueError(f"Missing required column: {req}")
                
    df = df.dropna(subset=['Open', 'High', 'Low', 'Close']).reset_index(drop=True)
    if len(df) < 100:
        raise ValueError(f"Insufficient valid data ({len(df)} rows)")
    df = df.sort_values(by=['Date', 'Time']).reset_index(drop=True)
    df['Year'] = pd.to_datetime(df['Date']).dt.year
    
    # Precompute integer dates and times for ultra-fast Numba backtesting
    df['DatesInt'] = pd.to_datetime(df['Date']).dt.strftime('%Y%m%d').astype(int)
    times_obj = df['Time']
    try:
        df['TimesMin'] = np.array([t.hour * 60 + t.minute for t in times_obj], dtype=np.int32)
    except:
        df['TimesMin'] = np.array([int(t.split(':')[0]) * 60 + int(t.split(':')[1]) for t in times_obj.astype(str)], dtype=np.int32)
        
    return df

def reconstruct_trades(price_data, ind_name, raw_params, raw_exit_model, holding_days, registry):
    func = registry[ind_name]['func']
    try:
        ind_result = func(price_data, **raw_params)
    except:
        ind_result = func(price_data['Close'], **raw_params)
        
    signals = generate_signals(ind_name, ind_result, price_data)
    trades_df = run_backtest(
        price_data, signals, 
        tp_points=raw_exit_model['tp'], 
        sl_points=raw_exit_model['sl'], 
        exit_model=raw_exit_model['type'], 
        max_holding_days=holding_days
    )
    return trades_df, signals

def main():
    parser = argparse.ArgumentParser(description="Multi-Stage Walk-Forward NIFTY Engine")
    parser.add_argument("--data_dir", type=str, default=".", help="Directory containing data files")
    parser.add_argument("--top_n_combo", type=int, default=10, help="Top N indicators to pass to Phase B")
    parser.add_argument("--sanity_check", action='store_true', help="Run small subset")
    args = parser.parse_args()
    
    data_files = config.get_data_files(args.data_dir)
    if not data_files:
        print(f"No data files found in {args.data_dir}.")
        return
        
    registry = get_registry()
    print(f"Loaded {len(registry)} indicators from registry.")
    
    if args.sanity_check:
        print("SANITY CHECK MODE: Testing first 2000 rows only.")
        registry = dict(list(registry.items())[:2])
        if '1m' in data_files:
            data_files = {'1m': data_files['1m']}
        else:
            tf_keys = list(data_files.keys())
            data_files = {tf_keys[0]: data_files[tf_keys[0]]}

    all_timeframe_results = []
    
    for tf, filepath in data_files.items():
        try:
            full_data = load_data(filepath)
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            continue
            
        if args.sanity_check:
            phase_a_data = full_data.head(2000)
            phase_b_data = pd.DataFrame()
            phase_d_data = pd.DataFrame()
        else:
            # MULTI-STAGE SPLIT
            phase_a_data = full_data[full_data['Year'] <= 2024].reset_index(drop=True)
            phase_b_data = full_data[full_data['Year'] == 2025].reset_index(drop=True)
            phase_d_data = full_data[full_data['Year'] >= 2026].reset_index(drop=True)
            
        print(f"\n=======================================================")
        print(f"--- TIMEFRAME: {tf} ---")
        print(f"Phase A (Robustness, 2021-2024): {len(phase_a_data)} rows")
        print(f"Phase B (Development, 2025): {len(phase_b_data)} rows")
        print(f"Phase D (Final OOS, 2026-): {len(phase_d_data)} rows")
        print(f"=======================================================\n")
        
        checkpoint_file = f"{config.RESULTS_DIR}/checkpoint_{tf}_phase_a.json"
        phase_a_results = []
        completed_indicators = set()
        
        if os.path.exists(checkpoint_file) and not args.sanity_check:
            try:
                with open(checkpoint_file, 'r') as f:
                    phase_a_results = json.load(f)
                completed_indicators = {r['Indicator'] for r in phase_a_results}
                print(f"Resumed {len(completed_indicators)} indicators for Phase A.")
            except json.JSONDecodeError:
                print("Checkpoint corrupted, starting Phase A from scratch.")
        
        # ---------------------------------------------------------
        # PHASE A: HISTORICAL ROBUSTNESS
        # ---------------------------------------------------------
        total = len(registry)
        for i, (name, info) in enumerate(registry.items()):
            if name in completed_indicators:
                continue
                
            print(f"[Phase A] [{i+1}/{total}] Optimizing {name} (2021-2024)...")
            res = optimize_indicator(name, info, phase_a_data)
            
            if res:
                phase_a_results.extend(res)
                if not args.sanity_check:
                    with open(checkpoint_file, 'w') as f:
                        json.dump(phase_a_results, f, cls=NpEncoder)
                        
        if not phase_a_results:
            print(f"No valid Phase A results for {tf}.")
            continue
            
        df_phase_a = rank_results(phase_a_results)
        df_phase_a['Timeframe'] = tf
        
        if args.sanity_check:
            best_is = df_phase_a.iloc[0]
            trades_df, _ = reconstruct_trades(phase_a_data, best_is['Indicator'], best_is['Raw Parameters'], best_is['Raw Exit Model'], best_is['Raw Holding Days'], registry)
            trades_df.to_csv(f"{config.RESULTS_DIR}/sanity_check_trades.csv", index=False)
            print(f"Sanity Check complete.")
            return

        # ---------------------------------------------------------
        # PHASE B & C: DEVELOPMENT & STRATEGY CONSTRUCTION (2025)
        # ---------------------------------------------------------
        print("\n--- Transitioning to Phase B (2025 Development) ---")
        best_signals_dict = {}
        top_n = min(args.top_n_combo, len(df_phase_a))
        
        # Get unique top indicators from Phase A
        top_candidates = []
        added_names = set()
        for idx, row in df_phase_a.iterrows():
            if len(top_candidates) >= top_n: break
            if row['Indicator'] not in added_names:
                top_candidates.append(row)
                added_names.add(row['Indicator'])
                
        # Generate signals on 2025 data
        for row in top_candidates:
            sig_key = f"{row['Indicator']}_{row['Parameters']}"
            if not phase_b_data.empty:
                _, sigs = reconstruct_trades(
                    phase_b_data, row['Indicator'], 
                    row['Raw Parameters'], 
                    row['Raw Exit Model'], 
                    row['Raw Holding Days'], 
                    registry
                )
                best_signals_dict[sig_key] = sigs

        # Test Combinations strictly on Phase B (2025) data
        print(f"Testing 2-Indicator Combinations on Phase B data...")
        combo2_results = test_combinations(best_signals_dict, phase_b_data, k=2) if not phase_b_data.empty else []
        df_combo2 = rank_results(combo2_results)
        if not df_combo2.empty:
            df_combo2['Timeframe'] = tf
            
        print(f"Testing 3-Indicator Combinations on Phase B data...")
        combo3_results = test_combinations(best_signals_dict, phase_b_data, k=3) if not phase_b_data.empty else []
        df_combo3 = rank_results(combo3_results)
        if not df_combo3.empty:
            df_combo3['Timeframe'] = tf
            
        # ---------------------------------------------------------
        # PHASE D: FINAL UNTOUCHED OOS (2026)
        # ---------------------------------------------------------
        print("\n--- Transitioning to Phase D (Final 2026 OOS) ---")
        best_trade_log = pd.DataFrame()
        
        # Determine absolute best strategy generated in Phase B
        # Let's check Individual Phase B performance first
        ind_phase_b_results = []
        for row in top_candidates:
            if not phase_b_data.empty:
                trades_df, _ = reconstruct_trades(
                    phase_b_data, row['Indicator'], 
                    row['Raw Parameters'], 
                    row['Raw Exit Model'], 
                    row['Raw Holding Days'], 
                    registry
                )
                m = calculate_metrics(trades_df)
                if m:
                    m['Indicator'] = row['Indicator']
                    m['Parameters'] = row['Parameters']
                    m['Exit Model'] = row['Exit Model'] if 'Exit Model' in row else 'N/A'
                    m['Holding Period'] = row['Holding Period'] if 'Holding Period' in row else 'N/A'
                    m['Raw Parameters'] = row['Raw Parameters']
                    m['Raw Exit Model'] = row['Raw Exit Model']
                    m['Raw Holding Days'] = row['Raw Holding Days']
                    ind_phase_b_results.append(m)
                    
        df_ind_b = rank_results(ind_phase_b_results)
        
        # Extract top strategy for each objective (Intraday, 3-Day Swing, 15-Day Swing)
        objectives = ['Intraday', '3-Day Swing', '15-Day Swing']
        top_objective_strategies = {}
        
        for obj in objectives:
            obj_df = df_ind_b[df_ind_b['Holding Period'] == obj] if not df_ind_b.empty else pd.DataFrame()
            if not obj_df.empty and not phase_d_data.empty:
                best_obj = obj_df.iloc[0]
                trade_log, _ = reconstruct_trades(
                    phase_d_data, best_obj['Indicator'], 
                    best_obj['Raw Parameters'], 
                    best_obj['Raw Exit Model'], 
                    best_obj['Raw Holding Days'], 
                    registry
                )
                oos_m = calculate_metrics(trade_log)
                if oos_m:
                    print(f"Final OOS Phase D Score for Top {obj} Strategy ({best_obj['Indicator']}): {oos_m['Score']}")
                    top_objective_strategies[obj] = {
                        'Candidate': best_obj,
                        'OOS Metrics': oos_m,
                        'Trade Log': trade_log
                    }
                    
        # Store primary trade log for final summary
        if 'Intraday' in top_objective_strategies:
            best_trade_log = top_objective_strategies['Intraday']['Trade Log']
        elif top_objective_strategies:
            best_trade_log = list(top_objective_strategies.values())[0]['Trade Log']
        
        all_timeframe_results.append({
            'tf': tf,
            'ind_phase_a': df_phase_a,
            'ind_phase_b': df_ind_b,
            'combo2_phase_b': df_combo2,
            'combo3_phase_b': df_combo3,
            'trade_log_phase_d': best_trade_log
        })
        
    print("\n--- Aggregating Final Results ---")
    if not all_timeframe_results:
        return
        
    final_dict = {}
    drop_cols = ['Raw Parameters', 'Raw Exit Model', 'Raw Holding Days']
    
    final_dict['ind_phase_a'] = pd.concat([x['ind_phase_a'].drop(columns=drop_cols, errors='ignore') for x in all_timeframe_results], ignore_index=True)
    final_dict['ind_phase_b'] = pd.concat([x['ind_phase_b'].drop(columns=drop_cols, errors='ignore') for x in all_timeframe_results if not x['ind_phase_b'].empty], ignore_index=True) if any(not x['ind_phase_b'].empty for x in all_timeframe_results) else pd.DataFrame()
    final_dict['combo2_phase_b'] = pd.concat([x['combo2_phase_b'].drop(columns=drop_cols, errors='ignore') for x in all_timeframe_results if not x['combo2_phase_b'].empty], ignore_index=True) if any(not x['combo2_phase_b'].empty for x in all_timeframe_results) else pd.DataFrame()
    final_dict['combo3_phase_b'] = pd.concat([x['combo3_phase_b'].drop(columns=drop_cols, errors='ignore') for x in all_timeframe_results if not x['combo3_phase_b'].empty], ignore_index=True) if any(not x['combo3_phase_b'].empty for x in all_timeframe_results) else pd.DataFrame()
    
    # Save the absolute best OOS Trade Log
    for x in all_timeframe_results:
        if not x['trade_log_phase_d'].empty:
            final_dict['final_OOS_trades'] = x['trade_log_phase_d']
            break
            
    write_all_results(final_dict)
    print("Done! Multi-Stage Walk-Forward Optimization Complete.")

if __name__ == "__main__":
    main()
