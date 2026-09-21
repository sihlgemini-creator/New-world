"""
Compare per-TF regimes between the 2021-26 deterministic run and the 2025-26 run.
Common trades are matched on Stock + Entry Time.
Only rows from the 2021-26 file that fall in 2025-01-01 onwards are used.
"""
import pandas as pd
import numpy as np
import os

FILE_2021_26 = r"E:\automation stocks folders\new data\Dev_Long_Backtest_Results_2021_2026_Regimes_All_TFs_DETERMINISTIC.xlsx"
FILE_2025_26 = r"E:\automation stocks folders\new data\Dev_Long_Backtest_Results_2025_2026_Regimes_All_TFs_DETERMINISTIC.xlsx"
SHEET = "Timeframe Regimes"

print("Loading 2021-26 sheet...")
df21 = pd.read_excel(FILE_2021_26, sheet_name=SHEET)
df21['Entry Time'] = pd.to_datetime(df21['Entry Time'])
df21 = df21[df21['Entry Time'] >= pd.Timestamp('2025-01-01')].copy()
print(f"2021-26 rows from 2025 onward: {len(df21)}")

print("Loading 2025-26 sheet...")
df25 = pd.read_excel(FILE_2025_26, sheet_name=SHEET)
df25['Entry Time'] = pd.to_datetime(df25['Entry Time'])
print(f"2025-26 rows: {len(df25)}")

regime_cols = [c for c in df21.columns if c.endswith(' Regime')]
print(f"\nRegime columns to compare: {regime_cols}")

df21['_key'] = df21['Stock'].astype(str).str.strip() + '::' + df21['Entry Time'].dt.strftime('%Y-%m-%d %H:%M')
df25['_key'] = df25['Stock'].astype(str).str.strip() + '::' + df25['Entry Time'].dt.strftime('%Y-%m-%d %H:%M')

merged = df21.merge(df25, on='_key', how='inner', suffixes=('_21', '_25'))
print(f"Common trades matched: {len(merged)}")

mismatch_summary = []
for col in regime_cols:
    c21 = col + '_21'
    c25 = col + '_25'
    if c21 not in merged.columns or c25 not in merged.columns:
        print(f"Skipping {col}: not present in both merged frames")
        continue
    s21 = merged[c21].astype(str).str.strip()
    s25 = merged[c25].astype(str).str.strip()
    nan_mask = (s21 == 'nan') | (s25 == 'nan')
    both_nan = (s21 == 'nan') & (s25 == 'nan')
    mismatch = (s21 != s25) & ~both_nan
    mismatch_count = mismatch.sum()
    total_with_value = (~nan_mask).sum()
    mismatch_pct = (mismatch_count / total_with_value * 100.0) if total_with_value else 0.0
    mismatch_summary.append({
        'Timeframe': col.replace(' Regime', ''),
        'Common_Trades': len(merged),
        'Both_Valid': total_with_value,
        'Mismatches': mismatch_count,
        'Mismatch_Pct': round(mismatch_pct, 3),
    })
    if mismatch_count:
        print(f"\n{col}: {mismatch_count} mismatches ({mismatch_pct:.3f}% of valid)")
        bad = merged[mismatch][['Stock_21', 'Entry Time_21', c21, c25]].head(10)
        bad = bad.rename(columns={'Stock_21': 'Stock', 'Entry Time_21': 'Entry Time'})
        print(bad.to_string(index=False))

print("\n" + "="*80)
print("SUMMARY")
print(pd.DataFrame(mismatch_summary).to_string(index=False))
print("="*80)
