import os
import pandas as pd
import full_history_replica.fh_config as fh_config

def write_full_history_results(final_dict):
    res_dir = fh_config.RESULTS_DIR
    os.makedirs(res_dir, exist_ok=True)
    
    # 1. Master Results
    df_all = final_dict.get('all_results', pd.DataFrame())
    if not df_all.empty:
        df_all.to_csv(os.path.join(res_dir, 'full_history_all_results.csv'), index=False)
        
        # Best per timeframe + indicator
        best_df = df_all.loc[df_all.groupby(['Timeframe', 'Indicator'])['Score'].idxmax()] if 'Score' in df_all.columns else df_all
        best_df.to_csv(os.path.join(res_dir, 'full_history_best_candidates.csv'), index=False)
        
    # 2. Yearly Breakdown
    df_yearly = final_dict.get('yearly_breakdown', pd.DataFrame())
    if not df_yearly.empty:
        df_yearly.to_csv(os.path.join(res_dir, 'full_history_yearly_breakdown.csv'), index=False)
        
    # 3. Intraday Behavior
    df_behavior = final_dict.get('intraday_behavior', pd.DataFrame())
    if not df_behavior.empty:
        df_behavior.to_csv(os.path.join(res_dir, 'full_history_intraday_behavior.csv'), index=False)
        
    # 4. Error Log
    df_errors = final_dict.get('errors', pd.DataFrame())
    if not df_errors.empty:
        df_errors.to_csv(os.path.join(res_dir, 'full_history_errors.csv'), index=False)
    else:
        pd.DataFrame(columns=['Timeframe', 'Indicator', 'Parameters', 'Error', 'Severity']).to_csv(os.path.join(res_dir, 'full_history_errors.csv'), index=False)
        
    # 5. Consolidated Excel Report
    excel_path = os.path.join(res_dir, 'full_history_master_results.xlsx')
    with pd.ExcelWriter(excel_path, engine='xlsxwriter') as writer:
        if not df_all.empty:
            best_df.head(5000).to_excel(writer, sheet_name='Best Candidates (Full History)', index=False)
        if not df_yearly.empty:
            df_yearly.head(5000).to_excel(writer, sheet_name='Yearly Breakdown', index=False)
        if not df_behavior.empty:
            df_behavior.head(5000).to_excel(writer, sheet_name='Intraday Behavior', index=False)
        if not df_errors.empty:
            df_errors.to_excel(writer, sheet_name='Error Log', index=False)
            
    print(f"\n[FULL-HISTORY CONTINUOUS BACKTEST] All results successfully saved to '{res_dir}'.")
