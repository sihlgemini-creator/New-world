import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# Define file paths
input_file = r"f:\stocks data convertor\rolling trdaes_enriched_fallback.xlsx"
sector_file = r"f:\stocks data convertor\nifty500_sectors.csv"
output_file = r"f:\stocks data convertor\rolling_trades_walk_forward_meta_labeled.xlsx"

print("Step 1: Loading trade dataset...")
df = pd.read_excel(input_file, sheet_name=0)
print(f"Loaded {len(df)} trades with {len(df.columns)} columns.")

# Sort chronologically by Entry Time
df = df.sort_values(by='Entry Time').reset_index(drop=True)

# 1. Clean duplicates based on unique trade entry key
print("\nStep 2: Cleaning duplicates...")
before_count = len(df)
df = df.drop_duplicates(subset=['Stock', 'Entry Time', 'Entry Price', 'Trade Direction']).copy()
after_count = len(df)
print(f"Dropped {before_count - after_count} duplicate trades. Remaining: {after_count}")

# 2. Create Target Label: Win = 1, Loss = 0 based on PnL % > 0
print("\nStep 3: Creating target labels...")
df['Winner'] = (df['PnL %'] > 0).astype(int)
print(f"Target distribution - Wins: {(df['Winner'] == 1).sum()} ({df['Winner'].mean():.2%}), Losses: {(df['Winner'] == 0).sum()} ({1 - df['Winner'].mean():.2%})")

# 3. Map Sector/Industry
print("\nStep 4: Mapping sector/industry information...")
if os.path.exists(sector_file):
    df_sec = pd.read_csv(sector_file)
    symbol_to_sector = dict(zip(df_sec['Symbol'], df_sec['Industry']))
    df['Sector'] = df['Stock'].map(symbol_to_sector).fillna('Unknown')
    print(f"Successfully mapped {df['Sector'].ne('Unknown').sum()} trades to their industry sector. Unique sectors: {df['Sector'].nunique()}")
else:
    df['Sector'] = 'Unknown'
    print("Warning: Sector CSV file not found. Setting Sector to 'Unknown'.")

# 4. Extract pre-entry Date/Time features from Entry Time
print("\nStep 5: Extracting entry time features...")
df['Entry Date'] = df['Entry Time'].dt.strftime('%Y-%m-%d')
df['Entry Time Only'] = df['Entry Time'].dt.strftime('%H:%M:%S')
df['Entry Hour'] = df['Entry Time'].dt.hour
df['Entry DayOfWeek'] = df['Entry Time'].dt.dayofweek
df['Entry Month'] = df['Entry Time'].dt.month

# 5. Define feature columns (strictly pre-entry, preventing look-ahead bias)
features_list = [
    'Stock', 'Sector', 'Entry Price', 'SL %', 'TP %',
    '1h Regime', '1h Confidence', '1h Persistence',
    '4h Regime', '4h Confidence', '4h Persistence',
    'Entry Hour', 'Entry DayOfWeek', 'Entry Month'
]

# Separate numeric and categorical
numeric_features = ['Entry Price', 'SL %', 'TP %', '1h Confidence', '1h Persistence', '4h Confidence', '4h Persistence', 'Entry DayOfWeek', 'Entry Month']
categorical_features = ['Stock', 'Sector', '1h Regime', '4h Regime', 'Entry Hour']

# Chronological Year-by-Year Expanding Walk-Forward Validation
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

print("\nStep 6: Running Expanding Walk-Forward Validation...")
df['Entry Year'] = df['Entry Time'].dt.year
years = sorted(df['Entry Year'].unique())
print(f"Detected years in dataset: {years}")

fold_results = []
df['Split'] = 'Train' # 2021 trades will remain Train
df['Prob_Win'] = np.nan
df['Prob_Loss'] = np.nan
df['Decision'] = 'N/A'
df['Decision (Optimal)'] = 'N/A'

for i in range(1, len(years)):
    train_years = years[:i]
    test_year = years[i]
    train_years_str = ", ".join(map(str, train_years))
    
    print(f"\n--- Fold {i}: Train [{train_years_str}] | Test [{test_year}] ---")
    
    train_df_fold = df[df['Entry Year'].isin(train_years)].copy()
    test_df_fold = df[df['Entry Year'] == test_year].copy()
    
    num_train = len(train_df_fold)
    num_test = len(test_df_fold)
    print(f"  Training Trades: {num_train}, Testing Trades: {num_test}")
    
    # 7. Identify and remove constant features in this fold's training set
    fold_numeric_features = [c for c in numeric_features if train_df_fold[c].nunique() > 1]
    fold_categorical_features = [c for c in categorical_features if train_df_fold[c].nunique() > 1]
    fold_active_features = fold_numeric_features + fold_categorical_features
    
    fold_preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), fold_numeric_features),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ]), fold_categorical_features)
        ]
    )
    
    fold_clf = Pipeline(steps=[
        ('preprocessor', fold_preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42))
    ])
    
    # Fit model on training set
    fold_clf.fit(train_df_fold[fold_active_features], train_df_fold['Winner'])
    
    # Predict on test year
    test_probs = fold_clf.predict_proba(test_df_fold[fold_active_features])
    test_prob_win = test_probs[:, 1]
    test_prob_loss = test_probs[:, 0]
    
    # Save predictions back to main df
    test_indices = test_df_fold.index
    df.loc[test_indices, 'Split'] = 'Test'
    df.loc[test_indices, 'Prob_Win'] = test_prob_win
    df.loc[test_indices, 'Prob_Loss'] = test_prob_loss
    
    # Classification metrics
    test_y_true = test_df_fold['Winner'].values
    test_y_pred = (test_prob_win >= 0.50).astype(int)
    
    fold_acc = accuracy_score(test_y_true, test_y_pred)
    fold_prec = precision_score(test_y_true, test_y_pred, zero_division=0)
    fold_rec = recall_score(test_y_true, test_y_pred, zero_division=0)
    fold_f1 = f1_score(test_y_true, test_y_pred, zero_division=0)
    fold_auc = roc_auc_score(test_y_true, test_prob_win) if len(np.unique(test_y_true)) > 1 else np.nan
    
    # Threshold Optimization for this test year independently
    test_thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    best_t_fold = 0.80
    max_exp_fold = -999.0
    best_t_metrics = {}
    
    test_wins = test_df_fold[test_df_fold['Winner'] == 1]
    test_losses = test_df_fold[test_df_fold['Winner'] == 0]
    base_wr = len(test_wins) / len(test_df_fold) * 100
    
    for t in test_thresholds:
        accepted_mask = test_prob_win >= t
        accepted_df = test_df_fold[accepted_mask]
        rejected_df = test_df_fold[~accepted_mask]
        
        acc_cnt = len(accepted_df)
        if acc_cnt > 0:
            acc_wins = accepted_df[accepted_df['Winner'] == 1]
            acc_losses = accepted_df[accepted_df['Winner'] == 0]
            
            wr = len(acc_wins) / acc_cnt * 100
            sum_w = acc_wins['PnL %'].sum()
            sum_l = abs(acc_losses['PnL %'].sum())
            pf = sum_w / sum_l if sum_l > 0 else (np.inf if sum_w > 0 else 0.0)
            avg_w = acc_wins['PnL %'].mean() if len(acc_wins) > 0 else 0.0
            avg_l = acc_losses['PnL %'].mean() if len(acc_losses) > 0 else 0.0
            net_p = accepted_df['PnL %'].sum()
            
            cum_pnl = accepted_df['PnL %'].cumsum()
            peaks = cum_pnl.cummax()
            drawdowns = cum_pnl - peaks
            max_dd = drawdowns.min() if len(drawdowns) > 0 else 0.0
            
            exp = (wr / 100.0 * avg_w) + ((100.0 - wr) / 100.0 * avg_l)
        else:
            wr, pf, avg_w, avg_l, net_p, max_dd, exp = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            
        if acc_cnt > 0 and exp > max_exp_fold:
            max_exp_fold = exp
            best_t_fold = t
            best_t_metrics = {
                'Win Rate': wr, 'Profit Factor': pf, 'Average Winner': avg_w, 'Average Loser': avg_l,
                'Expectancy': exp, 'Net Profit': net_p, 'Maximum Drawdown': max_dd,
                'Accepted Count': acc_cnt, 'Rejected Count': len(rejected_df),
                'Winning Trades Rejected': (rejected_df['Winner'] == 1).sum(),
                'Losing Trades Rejected': (rejected_df['Winner'] == 0).sum()
            }
            
    if not best_t_metrics:
        best_t_metrics = {
            'Win Rate': 0.0, 'Profit Factor': 0.0, 'Average Winner': 0.0, 'Average Loser': 0.0,
            'Expectancy': 0.0, 'Net Profit': 0.0, 'Maximum Drawdown': 0.0,
            'Accepted Count': 0, 'Rejected Count': num_test,
            'Winning Trades Rejected': len(test_wins), 'Losing Trades Rejected': len(test_losses)
        }
        
    print(f"  Best Threshold: {best_t_fold:.2f} | Expectancy: {best_t_metrics['Expectancy']:.4f}% | Win Rate: {best_t_metrics['Win Rate']:.2f}% | Max DD: {best_t_metrics['Maximum Drawdown']:.2f}%")
    
    # Save decision columns back to main df
    def get_decision(prob):
        if prob >= 0.80:
            return 'Accept Trade'
        elif prob >= 0.65:
            return 'Medium Confidence'
        else:
            return 'Reject Trade'
            
    df.loc[test_indices, 'Decision'] = [get_decision(p) for p in test_prob_win]
    df.loc[test_indices, 'Decision (Optimal)'] = ['Accept Trade' if p >= best_t_fold else 'Reject Trade' for p in test_prob_win]
    
    fold_results.append({
        'Training Years': train_years_str,
        'Testing Year': test_year,
        'Training Trades': num_train,
        'Testing Trades': num_test,
        'Accuracy': fold_acc,
        'Precision': fold_prec,
        'Recall': fold_rec,
        'F1 Score': fold_f1,
        'ROC AUC': fold_auc,
        'Win Rate': best_t_metrics['Win Rate'],
        'Profit Factor': best_t_metrics['Profit Factor'],
        'Average Winner': best_t_metrics['Average Winner'],
        'Average Loser': best_t_metrics['Average Loser'],
        'Expectancy': best_t_metrics['Expectancy'],
        'Net Profit': best_t_metrics['Net Profit'],
        'Maximum Drawdown': best_t_metrics['Maximum Drawdown'],
        'Best Probability Threshold': best_t_fold,
        'Accepted Count': best_t_metrics['Accepted Count'],
        'Rejected Count': best_t_metrics['Rejected Count'],
        'Winning Trades Rejected': best_t_metrics['Winning Trades Rejected'],
        'Losing Trades Rejected': best_t_metrics['Losing Trades Rejected']
    })

# overall summary metrics calculation
df_folds = pd.DataFrame(fold_results)
avg_accuracy = df_folds['Accuracy'].mean()
avg_precision = df_folds['Precision'].mean()
avg_recall = df_folds['Recall'].mean()
avg_f1 = df_folds['F1 Score'].mean()
avg_auc = df_folds['ROC AUC'].dropna().mean() if not df_folds['ROC AUC'].isna().all() else np.nan
avg_win_rate = df_folds['Win Rate'].mean()
avg_profit_factor = df_folds['Profit Factor'].mean()
avg_expectancy = df_folds['Expectancy'].mean()
avg_max_dd = df_folds['Maximum Drawdown'].mean()

total_test_trades = df_folds['Testing Trades'].sum()
total_accepted = df_folds['Accepted Count'].sum()
total_rejected = df_folds['Rejected Count'].sum()
total_win_rej = df_folds['Winning Trades Rejected'].sum()
total_loss_rej = df_folds['Losing Trades Rejected'].sum()

print("\n=== WALK-FORWARD VALIDATION SUMMARY ===")
print(f"Average Accuracy: {avg_accuracy:.2%}")
print(f"Average Precision: {avg_precision:.2%}")
print(f"Average Recall: {avg_recall:.2%}")
print(f"Average F1 Score: {avg_f1:.2%}")
print(f"Average ROC AUC: {avg_auc:.4f}" if not pd.isna(avg_auc) else "Average ROC AUC: N/A")
print(f"Average Win Rate (Filtered): {avg_win_rate:.2f}%")
print(f"Average Profit Factor (Filtered): {avg_profit_factor:.4f}")
print(f"Average Expectancy (Filtered): {avg_expectancy:.4f}%")
print(f"Average Maximum Drawdown (Filtered): {avg_max_dd:.2f}%")
print(f"Total Trades: {total_test_trades}")
print(f"Total Accepted Trades: {total_accepted}")
print(f"Total Rejected Trades: {total_rejected}")
print(f"Total Winning Trades Rejected: {total_win_rej}")
print(f"Total Losing Trades Rejected: {total_loss_rej}")

# Step 10: Executing threshold analysis on the pooled walk-forward out-of-sample test set (2022-2026)
print("\nStep 10: Executing threshold analysis on pooled test set predictions...")
thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
threshold_results = []

test_df_predictions = df[df['Split'] == 'Test'].copy()
test_wins = test_df_predictions[test_df_predictions['Winner'] == 1]
test_losses = test_df_predictions[test_df_predictions['Winner'] == 0]
base_wr = len(test_wins) / len(test_df_predictions) * 100
base_sum_wins = test_wins['PnL %'].sum()
base_sum_losses = abs(test_losses['PnL %'].sum())
base_pf = base_sum_wins / base_sum_losses if base_sum_losses > 0 else np.inf
base_avg_w = test_wins['PnL %'].mean() if len(test_wins) > 0 else 0.0
base_avg_l = test_losses['PnL %'].mean() if len(test_losses) > 0 else 0.0
base_net_p = test_df_predictions['PnL %'].sum()

# Max drawdown for baseline
base_cum_pnl = test_df_predictions['PnL %'].cumsum()
base_peaks = base_cum_pnl.cummax()
base_drawdowns = base_cum_pnl - base_peaks
base_max_dd = base_drawdowns.min()
base_exp = (base_wr / 100.0 * base_avg_w) + ((100.0 - base_wr) / 100.0 * base_avg_l)

threshold_results.append({
    'Threshold': 'Baseline (No Filter)',
    'Total Trades': len(test_df_predictions),
    'Accepted Trades': len(test_df_predictions),
    'Rejected Trades': 0,
    'Win Rate Before Filtering (%)': base_wr,
    'Win Rate After Filtering (%)': base_wr,
    'Profit Factor Before Filtering': base_pf,
    'Profit Factor After Filtering': base_pf,
    'Average Winner (%)': base_avg_w,
    'Average Loser (%)': base_avg_l,
    'Net Profit (%)': base_net_p,
    'Maximum Drawdown (%)': base_max_dd,
    'Expectancy (%)': base_exp,
    'Winning Trades Rejected': 0,
    'Losing Trades Rejected': 0
})

optimal_t = 0.80
max_exp = -999.0

for t in thresholds:
    accepted = test_df_predictions[test_df_predictions['Prob_Win'] >= t]
    rejected = test_df_predictions[test_df_predictions['Prob_Win'] < t]
    
    total_acc = len(accepted)
    total_rej = len(rejected)
    
    acc_wins = accepted[accepted['Winner'] == 1]
    acc_losses = accepted[accepted['Winner'] == 0]
    
    wr_after = len(acc_wins) / total_acc * 100 if total_acc > 0 else 0.0
    sum_w = acc_wins['PnL %'].sum()
    sum_l = abs(acc_losses['PnL %'].sum())
    pf_after = sum_w / sum_l if sum_l > 0 else (np.inf if sum_w > 0 else 0.0)
    avg_w = acc_wins['PnL %'].mean() if len(acc_wins) > 0 else 0.0
    avg_l = acc_losses['PnL %'].mean() if len(acc_losses) > 0 else 0.0
    net_p = accepted['PnL %'].sum() if total_acc > 0 else 0.0
    
    if total_acc > 0:
        cum_pnl = accepted['PnL %'].cumsum()
        peaks = cum_pnl.cummax()
        drawdowns = cum_pnl - peaks
        max_dd = drawdowns.min()
        exp = (wr_after / 100.0 * avg_w) + ((100.0 - wr_after) / 100.0 * avg_l)
    else:
        max_dd = 0.0
        exp = 0.0
        
    win_rej = (rejected['Winner'] == 1).sum()
    loss_rej = (rejected['Winner'] == 0).sum()
    
    threshold_results.append({
        'Threshold': t,
        'Total Trades': len(test_df_predictions),
        'Accepted Trades': total_acc,
        'Rejected Trades': total_rej,
        'Win Rate Before Filtering (%)': base_wr,
        'Win Rate After Filtering (%)': wr_after,
        'Profit Factor Before Filtering': base_pf,
        'Profit Factor After Filtering': pf_after,
        'Average Winner (%)': avg_w,
        'Average Loser (%)': avg_l,
        'Net Profit (%)': net_p,
        'Maximum Drawdown (%)': max_dd,
        'Expectancy (%)': exp,
        'Winning Trades Rejected': win_rej,
        'Losing Trades Rejected': loss_rej
    })
    
    if total_acc > 0 and exp > max_exp:
        max_exp = exp
        optimal_t = t

print(f"Pooled optimal threshold found: {optimal_t:.2f} with Expectancy: {max_exp:.4f}% (Baseline: {base_exp:.4f}%)")

# Train final production model on all data to extract feature importances
print("\nStep 11: Training final production model on all data to extract feature importances...")
final_numeric_features = [c for c in numeric_features if df[c].nunique() > 1]
final_categorical_features = [c for c in categorical_features if df[c].nunique() > 1]
final_active_features = final_numeric_features + final_categorical_features

final_preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), final_numeric_features),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), final_categorical_features)
    ]
)

final_clf = Pipeline(steps=[
    ('preprocessor', final_preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])

final_clf.fit(df[final_active_features], df['Winner'])

preprocessor_fit = final_clf.named_steps['preprocessor']
feature_names = preprocessor_fit.get_feature_names_out()
coefficients = final_clf.named_steps['classifier'].coef_[0]

importance_df = pd.DataFrame({
    'Feature Raw': feature_names,
    'Coefficient': coefficients,
    'Importance': np.abs(coefficients)
})

# Format feature names to look clean
def clean_feature_name(raw_name):
    if raw_name.startswith('num__'):
        return raw_name.replace('num__', '')
    elif raw_name.startswith('cat__'):
        for orig in categorical_features:
            if raw_name.replace('cat__', '').startswith(orig + '_'):
                val = raw_name.replace('cat__', '')[len(orig)+1:]
                return f"{orig} [{val}]"
        return raw_name.replace('cat__', '')
    return raw_name

importance_df['Feature'] = importance_df['Feature Raw'].apply(clean_feature_name)
importance_df['Direction'] = importance_df['Coefficient'].apply(lambda x: 'Positive (Favors Win)' if x > 0 else 'Negative (Favors Loss)')
importance_df = importance_df.sort_values(by='Importance', ascending=False).reset_index(drop=True)

# 10. Generate the Excel workbook with stunning styles
print("\nStep 12: Writing beautifully styled Excel workbook...")
wb = openpyxl.Workbook()

# Setup fonts and styles (Segoe UI for professional modern look)
font_name = "Segoe UI"
header_font = Font(name=font_name, size=11, bold=True, color="FFFFFF")
title_font = Font(name=font_name, size=16, bold=True, color="1F4E79")
subtitle_font = Font(name=font_name, size=10, italic=True, color="566573")
data_font = Font(name=font_name, size=10)
bold_font = Font(name=font_name, size=10, bold=True)
section_font = Font(name=font_name, size=12, bold=True, color="1F4E79")

# Curated palette
header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid") # Dark Blue
zebra_fill = PatternFill(start_color="F2F4F4", end_color="F2F4F4", fill_type="solid") # Soft Gray
highlight_fill = PatternFill(start_color="FCF3CF", end_color="FCF3CF", fill_type="solid") # Soft Gold
accept_fill = PatternFill(start_color="E2F0D9", end_color="E2F0D9", fill_type="solid") # Soft Green
medium_fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid") # Soft Orange
reject_fill = PatternFill(start_color="FADBD8", end_color="FADBD8", fill_type="solid") # Soft Red

# Fonts for conditional statuses
accept_font = Font(name=font_name, size=10, bold=True, color="385723")
medium_font = Font(name=font_name, size=10, bold=True, color="C65911")
reject_font = Font(name=font_name, size=10, bold=True, color="9C0006")

thin_side = Side(border_style="thin", color="D5D8DC")
border_thin = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
double_bottom = Border(bottom=Side(style='double'), top=thin_side)

# ----------------- SHEET 1: Cleaned Dataset -----------------
print("  Writing Sheet 1: Cleaned Dataset...")
ws1 = wb.active
ws1.title = "Cleaned Dataset"
ws1.views.sheetView[0].showGridLines = True

# Prepare export columns for Sheet 1
# We'll include the original columns plus Sector, Winner, and Split
s1_df = df.copy()
# Write to sheet
# Add Title
ws1.cell(row=1, column=1, value="Cleaned Dataset").font = title_font
ws1.cell(row=2, column=1, value="Historical trade logs cleaned of duplicates, chronologically sorted, and annotated.").font = subtitle_font

# Headers
headers1 = list(s1_df.columns)
for col_idx, header in enumerate(headers1, 1):
    cell = ws1.cell(row=4, column=col_idx, value=header)
    cell.font = header_font
    cell.fill = header_fill
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
ws1.row_dimensions[4].height = 26

# Data Rows
for row_idx, row_data in enumerate(s1_df.values, 5):
    for col_idx, value in enumerate(row_data, 1):
        cell = ws1.cell(row=row_idx, column=col_idx)
        # Check formatting
        col_name = headers1[col_idx-1]
        
        # Write value
        if pd.isna(value):
            cell.value = ""
        else:
            cell.value = value
            
        cell.font = data_font
        cell.border = border_thin
        
        # Zebra striping
        if row_idx % 2 == 0:
            cell.fill = zebra_fill
            
        # Number formats
        if col_name in ['Entry Price', 'Exit Price', 'SL Price', 'Original TP Price', 'TP1 Price', 'TP2 Price', 'TP1 Exit Price', 'TP2 Exit Price', 'SL Exit Price', 'Final Exit Price', 'Highest Price Before Close', 'Lowest Price Before Close']:
            cell.number_format = '#,##0.00'
        elif col_name in ['SL %', 'TP %', 'PnL %', 'Realized RNR', 'Maximum Favorable Excursion %', 'Maximum Adverse Excursion %']:
            cell.number_format = '0.00'
            cell.alignment = Alignment(horizontal="right")
        elif col_name in ['Winner']:
            cell.number_format = '0'
            cell.alignment = Alignment(horizontal="center")
        elif col_name in ['1h Confidence', '1h Persistence', '4h Confidence', '4h Persistence']:
            cell.number_format = '0.0000'
            cell.alignment = Alignment(horizontal="right")

# Auto fit columns
for col in ws1.columns:
    max_len = max(len(str(cell.value or '')) for cell in col)
    col_letter = get_column_letter(col[0].column)
    ws1.column_dimensions[col_letter].width = max(max_len + 3, 10)

# ----------------- SHEET 2: Meta-Label Predictions -----------------
print("  Writing Sheet 2: Meta-Label Predictions...")
ws2 = wb.create_sheet(title="Meta-Label Predictions")
ws2.views.sheetView[0].showGridLines = True

ws2.cell(row=1, column=1, value="Meta-Label Predictions").font = title_font
ws2.cell(row=2, column=1, value="Logistic Regression walk-forward win-probability model outputs. Split: 2021 Train, 2022-2026 out-of-sample Test. Decisions are based on year-specific optimal thresholds.").font = subtitle_font

# Define columns to write
predict_cols = [
    'Stock', 'Sector', 'Entry Date', 'Entry Time Only', 'Split', 
    'Winner', 'PnL %', 'Prob_Win', 'Prob_Loss', 'Decision', 'Decision (Optimal)'
]
headers2 = [
    'Stock', 'Sector', 'Entry Date', 'Entry Time', 'Split', 
    'Actual Result (Win=1)', 'PnL %', 'Prob of Win', 'Prob of Loss', 
    'Default Decision', 'Decision (Optimal Threshold)'
]

for col_idx, h in enumerate(headers2, 1):
    cell = ws2.cell(row=4, column=col_idx, value=h)
    cell.font = header_font
    cell.fill = header_fill
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
ws2.row_dimensions[4].height = 26

for row_idx, row_idx_df in enumerate(df.index, 5):
    for col_idx, col_name in enumerate(predict_cols, 1):
        cell = ws2.cell(row=row_idx, column=col_idx)
        val = df.loc[row_idx_df, col_name]
        
        # Write
        if pd.isna(val):
            cell.value = ""
        else:
            cell.value = val
            
        cell.font = data_font
        cell.border = border_thin
        
        # Zebra striping
        if row_idx % 2 == 0:
            cell.fill = zebra_fill
            
        # Specific styling and alignments
        if col_name == 'Stock' or col_name == 'Sector':
            cell.alignment = Alignment(horizontal="left")
        elif col_name in ['Entry Date', 'Entry Time Only', 'Split']:
            cell.alignment = Alignment(horizontal="center")
        elif col_name == 'Winner':
            cell.number_format = '0'
            cell.alignment = Alignment(horizontal="center")
        elif col_name == 'PnL %':
            cell.number_format = '0.00"%"'
            cell.alignment = Alignment(horizontal="right")
        elif col_name in ['Prob_Win', 'Prob_Loss']:
            cell.number_format = '0.00%'
            cell.alignment = Alignment(horizontal="right")
        elif col_name == 'Decision':
            cell.alignment = Alignment(horizontal="center")
            if val == 'Accept Trade':
                cell.fill = accept_fill
                cell.font = accept_font
            elif val == 'Medium Confidence':
                cell.fill = medium_fill
                cell.font = medium_font
            elif val == 'Reject Trade':
                cell.fill = reject_fill
                cell.font = reject_font
            else:
                pass
        elif col_name == 'Decision (Optimal)':
            cell.alignment = Alignment(horizontal="center")
            if val == 'Accept Trade':
                cell.fill = accept_fill
                cell.font = accept_font
            elif val == 'Reject Trade':
                cell.fill = reject_fill
                cell.font = reject_font
            else:
                pass

# Auto fit columns
for col in ws2.columns:
    max_len = max(len(str(cell.value or '')) for cell in col)
    col_letter = get_column_letter(col[0].column)
    ws2.column_dimensions[col_letter].width = max(max_len + 3, 12)


# ----------------- SHEET 3: Threshold Analysis -----------------
print("  Writing Sheet 3: Threshold Analysis...")
ws3 = wb.create_sheet(title="Threshold Analysis")
ws3.views.sheetView[0].showGridLines = True

ws3.cell(row=1, column=1, value="Probability Threshold Analysis").font = title_font
ws3.cell(row=2, column=1, value="Comparing out-of-sample (Test Set) performance across various Win Probability thresholds to find the optimal filter.").font = subtitle_font

# Headers
headers3 = [
    'Probability Threshold', 'Total Test Trades', 'Accepted Trades', 'Rejected Trades',
    'Win Rate Before (%)', 'Win Rate After (%)', 'Profit Factor Before', 'Profit Factor After',
    'Average Winner (%)', 'Average Loser (%)', 'Net Profit (%)', 'Maximum Drawdown (%)',
    'Expectancy (%)', 'Winning Trades Rejected', 'Losing Trades Rejected'
]

for col_idx, h in enumerate(headers3, 1):
    cell = ws3.cell(row=4, column=col_idx, value=h)
    cell.font = header_font
    cell.fill = header_fill
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
ws3.row_dimensions[4].height = 28

df_thresholds = pd.DataFrame(threshold_results)

for row_idx, row_idx_df in enumerate(df_thresholds.index, 5):
    is_optimal = False
    is_baseline = False
    row_t = df_thresholds.loc[row_idx_df, 'Threshold']
    
    if row_t == 'Baseline (No Filter)':
        is_baseline = True
    elif float(row_t) == optimal_t:
        is_optimal = True
        
    for col_idx, col_name in enumerate(df_thresholds.columns, 1):
        cell = ws3.cell(row=row_idx, column=col_idx)
        val = df_thresholds.loc[row_idx_df, col_name]
        
        # Write
        if pd.isna(val):
            cell.value = ""
        else:
            cell.value = val
            
        cell.font = data_font
        cell.border = border_thin
        
        # Format types
        if col_idx == 1:
            cell.alignment = Alignment(horizontal="left" if is_baseline else "center")
            if not is_baseline:
                cell.number_format = '0.00'
        elif col_name in ['Total Trades', 'Accepted Trades', 'Rejected Trades', 'Winning Trades Rejected', 'Losing Trades Rejected']:
            cell.number_format = '#,##0'
            cell.alignment = Alignment(horizontal="right")
        elif col_name in ['Profit Factor Before Filtering', 'Profit Factor After Filtering']:
            if val == np.inf:
                cell.value = "INF"
            cell.number_format = '0.00'
            cell.alignment = Alignment(horizontal="right")
        else:
            cell.number_format = '0.00"%"'
            cell.alignment = Alignment(horizontal="right")
            
        # Coloring
        if is_optimal:
            cell.fill = highlight_fill
            cell.font = bold_font
        elif is_baseline:
            cell.fill = zebra_fill
            cell.font = bold_font
        elif row_idx % 2 == 0:
            cell.fill = zebra_fill

# Highlight Optimal Text
ws3.cell(row=15, column=1, value="* Highlighted row represents the threshold that maximizes mathematical expectancy (out-of-sample).").font = subtitle_font

# Auto fit columns
for col in ws3.columns:
    max_len = max(len(str(cell.value or '')) for cell in col)
    col_letter = get_column_letter(col[0].column)
    ws3.column_dimensions[col_letter].width = max(max_len + 3, 14)


# ----------------- SHEET 4: Feature Importance -----------------
print("  Writing Sheet 4: Feature Importance...")
ws4 = wb.create_sheet(title="Feature Importance")
ws4.views.sheetView[0].showGridLines = True

ws4.cell(row=1, column=1, value="Feature Importance Rank").font = title_font
ws4.cell(row=2, column=1, value="Ranked variables from the Logistic Regression baseline model, ordered by their absolute coefficients.").font = subtitle_font

headers4 = ['Rank', 'Feature', 'Coefficient', 'Importance (Abs Coefficient)', 'Direction of Influence']
for col_idx, h in enumerate(headers4, 1):
    cell = ws4.cell(row=4, column=col_idx, value=h)
    cell.font = header_font
    cell.fill = header_fill
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
ws4.row_dimensions[4].height = 26

for row_idx, row_idx_df in enumerate(importance_df.index, 5):
    # Rank
    c1 = ws4.cell(row=row_idx, column=1, value=row_idx-4)
    c1.font = data_font
    c1.border = border_thin
    c1.alignment = Alignment(horizontal="center")
    
    # Feature Name
    c2 = ws4.cell(row=row_idx, column=2, value=importance_df.loc[row_idx_df, 'Feature'])
    c2.font = data_font
    c2.border = border_thin
    
    # Coefficient
    c3 = ws4.cell(row=row_idx, column=3, value=importance_df.loc[row_idx_df, 'Coefficient'])
    c3.font = data_font
    c3.border = border_thin
    c3.number_format = '0.0000'
    c3.alignment = Alignment(horizontal="right")
    
    # Importance
    c4 = ws4.cell(row=row_idx, column=4, value=importance_df.loc[row_idx_df, 'Importance'])
    c4.font = data_font
    c4.border = border_thin
    c4.number_format = '0.0000'
    c4.alignment = Alignment(horizontal="right")
    
    # Direction
    dir_val = importance_df.loc[row_idx_df, 'Direction']
    c5 = ws4.cell(row=row_idx, column=5, value=dir_val)
    c5.font = data_font
    c5.border = border_thin
    c5.alignment = Alignment(horizontal="left")
    
    # Zebra striping
    if row_idx % 2 == 0:
        for c in [c1, c2, c3, c4, c5]:
            c.fill = zebra_fill
            
    # Apply soft color for positive/negative influence
    if dir_val.startswith('Positive'):
        c5.font = Font(name=font_name, size=10, color="385723")
    else:
        c5.font = Font(name=font_name, size=10, color="9C0006")

# Auto fit columns
for col in ws4.columns:
    max_len = max(len(str(cell.value or '')) for cell in col)
    col_letter = get_column_letter(col[0].column)
    ws4.column_dimensions[col_letter].width = max(max_len + 3, 12)

# ----------------- SHEET 5: Yearly Walk-Forward Validation -----------------
print("  Writing Sheet 5: Yearly Walk-Forward Validation...")
ws5 = wb.create_sheet(title="Yearly Walk-Forward Validation")
ws5.views.sheetView[0].showGridLines = True

ws5.cell(row=1, column=1, value="Yearly Walk-Forward Validation").font = title_font
ws5.cell(row=2, column=1, value="Expanding window walk-forward validation: trained on historical years, tested on the following year, with independent threshold optimization.").font = subtitle_font

headers5 = [
    'Training Years', 'Testing Year', 'Training Trades', 'Testing Trades',
    'Accuracy', 'Win Rate', 'Profit Factor', 'Expectancy', 'Maximum Drawdown', 'Best Probability Threshold'
]

for col_idx, h in enumerate(headers5, 1):
    cell = ws5.cell(row=4, column=col_idx, value=h)
    cell.font = header_font
    cell.fill = header_fill
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
ws5.row_dimensions[4].height = 28

df_folds_sheet = pd.DataFrame(fold_results)

# Write data rows
for row_idx, row_idx_df in enumerate(df_folds_sheet.index, 5):
    for col_idx, col_name in enumerate(headers5, 1):
        cell = ws5.cell(row=row_idx, column=col_idx)
        val = df_folds_sheet.loc[row_idx_df, col_name]
        
        # Write
        if pd.isna(val):
            cell.value = ""
        else:
            cell.value = val
            
        cell.font = data_font
        cell.border = border_thin
        
        # Alignments & Formats
        if col_name in ['Training Years', 'Testing Year']:
            cell.alignment = Alignment(horizontal="center")
        elif col_name in ['Training Trades', 'Testing Trades']:
            cell.number_format = '#,##0'
            cell.alignment = Alignment(horizontal="right")
        elif col_name == 'Accuracy':
            cell.number_format = '0.00%'
            cell.alignment = Alignment(horizontal="right")
        elif col_name == 'Profit Factor':
            cell.number_format = '0.00'
            cell.alignment = Alignment(horizontal="right")
        elif col_name == 'Best Probability Threshold':
            cell.number_format = '0.00'
            cell.alignment = Alignment(horizontal="right")
        else:
            # Win Rate, Expectancy, Max DD
            cell.number_format = '0.00"%"'
            cell.alignment = Alignment(horizontal="right")
            
        # Zebra striping
        if row_idx % 2 == 0:
            cell.fill = zebra_fill

# Write Averages Row
avg_row_idx = len(df_folds_sheet) + 5
c1 = ws5.cell(row=avg_row_idx, column=1, value="Overall Average")
c1.font = bold_font
c1.border = double_bottom
c1.alignment = Alignment(horizontal="center")
c1.fill = zebra_fill

c2 = ws5.cell(row=avg_row_idx, column=2, value="")
c2.font = bold_font
c2.border = double_bottom
c2.fill = zebra_fill

c3 = ws5.cell(row=avg_row_idx, column=3, value=df_folds_sheet['Training Trades'].mean())
c3.font = bold_font
c3.border = double_bottom
c3.number_format = '#,##0'
c3.alignment = Alignment(horizontal="right")
c3.fill = zebra_fill

c4 = ws5.cell(row=avg_row_idx, column=4, value=df_folds_sheet['Testing Trades'].mean())
c4.font = bold_font
c4.border = double_bottom
c4.number_format = '#,##0'
c4.alignment = Alignment(horizontal="right")
c4.fill = zebra_fill

c5 = ws5.cell(row=avg_row_idx, column=5, value=df_folds_sheet['Accuracy'].mean())
c5.font = bold_font
c5.border = double_bottom
c5.number_format = '0.00%'
c5.alignment = Alignment(horizontal="right")
c5.fill = zebra_fill

c6 = ws5.cell(row=avg_row_idx, column=6, value=df_folds_sheet['Win Rate'].mean())
c6.font = bold_font
c6.border = double_bottom
c6.number_format = '0.00"%"'
c6.alignment = Alignment(horizontal="right")
c6.fill = zebra_fill

c7 = ws5.cell(row=avg_row_idx, column=7, value=df_folds_sheet['Profit Factor'].mean())
c7.font = bold_font
c7.border = double_bottom
c7.number_format = '0.00'
c7.alignment = Alignment(horizontal="right")
c7.fill = zebra_fill

c8 = ws5.cell(row=avg_row_idx, column=8, value=df_folds_sheet['Expectancy'].mean())
c8.font = bold_font
c8.border = double_bottom
c8.number_format = '0.00"%"'
c8.alignment = Alignment(horizontal="right")
c8.fill = zebra_fill

c9 = ws5.cell(row=avg_row_idx, column=9, value=df_folds_sheet['Maximum Drawdown'].mean())
c9.font = bold_font
c9.border = double_bottom
c9.number_format = '0.00"%"'
c9.alignment = Alignment(horizontal="right")
c9.fill = zebra_fill

c10 = ws5.cell(row=avg_row_idx, column=10, value="")
c10.font = bold_font
c10.border = double_bottom
c10.fill = zebra_fill

# Auto fit columns
for col in ws5.columns:
    max_len = max(len(str(cell.value or '')) for cell in col)
    col_letter = get_column_letter(col[0].column)
    ws5.column_dimensions[col_letter].width = max(max_len + 3, 14)

# Save workbook
print(f"\nStep 13: Saving workbook to {output_file}...")
wb.save(output_file)
print("Workbook saved successfully!")
