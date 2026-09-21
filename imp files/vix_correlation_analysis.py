import os
import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

def parse_time_field(val):
    if isinstance(val, (datetime.datetime, datetime.time)):
        return val.strftime('%H:%M:%S')
    elif isinstance(val, str):
        val = val.strip()
        if ' ' in val:
            val = val.split(' ')[-1]
        return val
    else:
        return str(val)

def run_analysis():
    excel_path = r"e:\imp files\Passive Trades + model 05-08-26_KELLY_SIZED.xlsx"
    vix_1m_path = r"e:\imp files\INDIA_VIX_1M.csv"
    vix_min_path = r"e:\imp files\INDIA VIX_minute.csv"
    output_excel = r"e:\imp files\Passive Trades + VIX Correlation.xlsx"

    print("Loading trades...")
    df_trades = pd.read_excel(excel_path, sheet_name='Complete_History')
    print(f"Loaded {len(df_trades)} trades.")

    print("Loading VIX datasets...")
    v1 = pd.read_csv(vix_1m_path)
    v1 = v1.rename(columns={'Datetime': 'datetime', 'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'volume'})
    v2 = pd.read_csv(vix_min_path)
    v2 = v2.rename(columns={'date': 'datetime'})

    print("Combining VIX datasets...")
    df_vix = pd.concat([v1, v2], ignore_index=True)
    df_vix['datetime'] = pd.to_datetime(df_vix['datetime'])
    df_vix = df_vix.sort_values('datetime').drop_duplicates(subset=['datetime']).reset_index(drop=True)
    print(f"Total VIX data points: {len(df_vix)}")

    # Clean and construct Datetime columns for merging
    df_trades['Clean_EntryTime'] = df_trades['EntryTime'].apply(parse_time_field)
    df_trades['Date_str'] = df_trades['Date'].dt.strftime('%Y-%m-%d')
    df_trades['EntryTime_HHMM'] = df_trades['Clean_EntryTime'].str.slice(0, 5) + ':00'
    df_trades['Entry_Datetime'] = pd.to_datetime(df_trades['Date_str'] + ' ' + df_trades['EntryTime_HHMM'])

    # Rename VIX columns beforehand to avoid conflicts with trade dataset's existing open/high/low/close columns
    df_vix = df_vix.rename(columns={
        'open': 'VIX Open',
        'high': 'VIX High',
        'low': 'VIX Low',
        'close': 'VIX Close',
        'volume': 'VIX Volume'
    })

    # Merge
    print("Merging trades with VIX data...")
    df_merged = pd.merge(df_trades, df_vix, left_on='Entry_Datetime', right_on='datetime', how='inner')
    
    # Calculate Return %
    df_merged['Return %'] = (df_merged['PnL'] / df_merged['EntryPrice']) * 100
    
    print(f"Successfully merged {len(df_merged)} trades with VIX data.")

    # List of correlation variables
    vix_vars = ['VIX Close', 'VIX High', 'VIX Low', 'VIX Open']
    metrics = ['Return %', 'PnL']
    
    results = []
    
    for metric in metrics:
        for var in vix_vars:
            x = df_merged[var]
            y = df_merged[metric]
            
            # Pearson
            pearson_r, pearson_p = stats.pearsonr(x, y)
            # Spearman
            spearman_r, spearman_p = stats.spearmanr(x, y)
            # Kendall
            kendall_r, kendall_p = stats.kendalltau(x, y)
            
            results.append({
                'Variable': f"{var} vs {metric}",
                'Pearson': pearson_r,
                'Spearman': spearman_r,
                'Kendall': kendall_r,
                'P-value (Pearson)': pearson_p,
                'P-value (Spearman)': spearman_p,
                'P-value (Kendall)': kendall_p,
                # For output format matching Step 3 (we can show p-value from Pearson or present them cleanly)
                'P-value': pearson_p
            })
            
    df_results = pd.DataFrame(results)
    
    print("\n--- Correlation Results ---")
    print(df_results[['Variable', 'Pearson', 'Spearman', 'Kendall', 'P-value']].to_string(index=False))
    
    # Generate Visualizations
    sns.set_theme(style="darkgrid", palette="muted")
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
    
    # 1. Scatter Plot of Trade Return % vs VIX Close with regression line
    plt.figure(figsize=(8, 6))
    sns.regplot(data=df_merged, x='VIX Close', y='Return %', 
                scatter_kws={'alpha': 0.6, 'color': '#3498db', 'edgecolor': 'w'}, 
                line_kws={'color': '#e74c3c', 'linewidth': 2})
    plt.title('Trade Return % vs India VIX Close', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('India VIX Close', fontsize=12)
    plt.ylabel('Trade Return %', fontsize=12)
    plt.tight_layout()
    plt.savefig(r'e:\imp files\vix_return_scatter.png', dpi=300)
    plt.close()
    
    # 2. Scatter Plot of PnL vs VIX Close with regression line
    plt.figure(figsize=(8, 6))
    sns.regplot(data=df_merged, x='VIX Close', y='PnL', 
                scatter_kws={'alpha': 0.6, 'color': '#2ecc71', 'edgecolor': 'w'}, 
                line_kws={'color': '#e74c3c', 'linewidth': 2})
    plt.title('PnL vs India VIX Close', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('India VIX Close', fontsize=12)
    plt.ylabel('PnL', fontsize=12)
    plt.tight_layout()
    plt.savefig(r'e:\imp files\vix_pnl_scatter.png', dpi=300)
    plt.close()
    
    # 3. Correlation Matrix Heatmap
    heatmap_cols = ['PnL', 'Return %', 'VIX Open', 'VIX High', 'VIX Low', 'VIX Close']
    corr_matrix = df_merged[heatmap_cols].corr(method='pearson')
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".4f", linewidths=0.5, vmin=-1.0, vmax=1.0,
                square=True, cbar_kws={"shrink": .8})
    plt.title('Correlation Matrix Heatmap', fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(r'e:\imp files\vix_correlation_heatmap.png', dpi=300)
    plt.close()
    
    print("\nVisualizations saved to 'e:\\imp files\\'.")
    
    # Export back to excel workbook
    xls = pd.ExcelFile(excel_path)
    with pd.ExcelWriter(output_excel, engine='openpyxl') as writer:
        df_merged.to_excel(writer, sheet_name='Complete_History', index=False)
        for name in xls.sheet_names:
            if name != 'Complete_History':
                df_sheet = pd.read_excel(excel_path, sheet_name=name)
                df_sheet.to_excel(writer, sheet_name=name, index=False)
                
    print(f"Saved merged dataset with VIX values to {output_excel}")
    
    # Print a text summary of the results to copy to output
    print("\nInterpretation Summary:")
    for res in results:
        var = res['Variable']
        pearson_val = res['Pearson']
        p_val = res['P-value (Pearson)']
        
        sig = "statistically significant (p < 0.05)" if p_val < 0.05 else "not statistically significant (p >= 0.05)"
        direction = "positive" if pearson_val > 0 else "negative"
        
        abs_r = abs(pearson_val)
        if abs_r < 0.1:
            strength = "extremely weak/negligible"
        elif abs_r < 0.3:
            strength = "weak"
        elif abs_r < 0.5:
            strength = "moderate"
        else:
            strength = "strong"
            
        print(f"- {var}: Pearson R = {pearson_val:.4f}, p-value = {p_val:.4g}. This indicates a {strength} {direction} relationship that is {sig}.")

if __name__ == '__main__':
    run_analysis()
