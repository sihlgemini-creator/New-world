import os
import pandas as pd
import config

def write_all_results(final_dict):
    """
    Writes all dataframes in final_dict to CSV files and one consolidated Excel workbook.
    Handles the new Multi-Stage Walk-Forward Architecture.
    """
    res_dir = config.RESULTS_DIR
    
    # 1. Phase A Results
    ind_phase_a = final_dict.get('ind_phase_a', pd.DataFrame())
    if not ind_phase_a.empty:
        ind_phase_a.to_csv(os.path.join(res_dir, 'phase_a_all_individual_results.csv'), index=False)
        best_ind_a = ind_phase_a.loc[ind_phase_a.groupby(['Timeframe', 'Indicator'])['Score'].idxmax()]
        best_ind_a.to_csv(os.path.join(res_dir, 'phase_a_best_individual_results.csv'), index=False)
        
    # 2. Phase B Individual Results
    ind_phase_b = final_dict.get('ind_phase_b', pd.DataFrame())
    if not ind_phase_b.empty:
        ind_phase_b.to_csv(os.path.join(res_dir, 'phase_b_individual_results.csv'), index=False)
        
    # 3. Phase B 2-Indicator Combinations
    c2_df = final_dict.get('combo2_phase_b', pd.DataFrame())
    if not c2_df.empty:
        c2_df.to_csv(os.path.join(res_dir, 'phase_b_2_indicator_results.csv'), index=False)
        best_c2 = c2_df.loc[c2_df.groupby(['Timeframe', 'Combination'])['Score'].idxmax()]
        best_c2.to_csv(os.path.join(res_dir, 'phase_b_best_2_indicator.csv'), index=False)
        
    # 4. Phase B 3-Indicator Combinations
    c3_df = final_dict.get('combo3_phase_b', pd.DataFrame())
    if not c3_df.empty:
        c3_df.to_csv(os.path.join(res_dir, 'phase_b_3_indicator_results.csv'), index=False)
        best_c3 = c3_df.loc[c3_df.groupby(['Timeframe', 'Combination'])['Score'].idxmax()]
        best_c3.to_csv(os.path.join(res_dir, 'phase_b_best_3_indicator.csv'), index=False)
        
    # 5. Phase D Final OOS Trades
    tl_df = final_dict.get('final_OOS_trades', pd.DataFrame())
    if not tl_df.empty:
        tl_df.to_csv(os.path.join(res_dir, 'phase_d_OOS_trade_log.csv'), index=False)
        
    # Save to Excel
    excel_path = os.path.join(res_dir, 'final_walkforward_report.xlsx')
    with pd.ExcelWriter(excel_path, engine='xlsxwriter') as writer:
        if not ind_phase_a.empty: 
            best_ind_a.to_excel(writer, sheet_name='Phase A (Best Ind)', index=False)
        if not ind_phase_b.empty: 
            ind_phase_b.to_excel(writer, sheet_name='Phase B (Ind)', index=False)
        if not c2_df.empty: 
            best_c2.to_excel(writer, sheet_name='Phase B (Combo 2)', index=False)
        if not c3_df.empty: 
            best_c3.to_excel(writer, sheet_name='Phase B (Combo 3)', index=False)
        if not tl_df.empty: 
            tl_df.head(10000).to_excel(writer, sheet_name='Phase D OOS Trades', index=False)
