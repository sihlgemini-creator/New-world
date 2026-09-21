"""Diagnose why 2021-26 vs 2025-26 regime mismatches happen."""
import pandas as pd
import numpy as np

FILE_2021_26 = r"E:\automation stocks folders\new data\Dev_Long_Backtest_Results_2021_2026_Regimes_All_TFs_DETERMINISTIC.xlsx"
FILE_2025_26 = r"E:\automation stocks folders\new data\Dev_Long_Backtest_Results_2025_2026_Regimes_All_TFs_DETERMINISTIC.xlsx"
SHEET = "Timeframe Regimes"

df21 = pd.read_excel(FILE_2021_26, sheet_name=SHEET)
df21['Entry Time'] = pd.to_datetime(df21['Entry Time'])
df21 = df21[df21['Entry Time'] >= pd.Timestamp('2025-01-01')].copy()

df25 = pd.read_excel(FILE_2025_26, sheet_name=SHEET)
df25['Entry Time'] = pd.to_datetime(df25['Entry Time'])

df21['_key'] = df21['Stock'].astype(str).str.strip() + '::' + df21['Entry Time'].dt.strftime('%Y-%m-%d %H:%M')
df25['_key'] = df25['Stock'].astype(str).str.strip() + '::' + df25['Entry Time'].dt.strftime('%Y-%m-%d %H:%M')

merged = df21.merge(df25, on='_key', suffixes=('_21', '_25'))

# For each stock, identify first trade in 2025-26 run
first_trade_keys = set()
for stock, sub in df25.groupby('Stock'):
    first = sub.sort_values('Entry Time').iloc[0]
    first_trade_keys.add(f"{stock}::{first['Entry Time'].strftime('%Y-%m-%d %H:%M')}")

regime_cols = [c for c in df21.columns if c.endswith(' Regime')]

print("Mismatch diagnosis: first-trade vs later mismatches per TF")
for col in regime_cols:
    c21 = col + '_21'
    c25 = col + '_25'
    s21 = merged[c21].astype(str).str.strip()
    s25 = merged[c25].astype(str).str.strip()
    nan_mask = (s21 == 'nan') | (s25 == 'nan')
    both_nan = (s21 == 'nan') & (s25 == 'nan')
    mismatch = (s21 != s25) & ~both_nan
    first_mismatch = 0
    later_mismatch = 0
    for idx in merged[mismatch].index:
        stock = merged.loc[idx, 'Stock_21']
        et = merged.loc[idx, 'Entry Time_21'].strftime('%Y-%m-%d %H:%M')
        if f"{stock}::{et}" in first_trade_keys:
            first_mismatch += 1
        else:
            later_mismatch += 1
    total = mismatch.sum()
    print(f"{col}: total mismatches={total}, first-trade={first_mismatch} ({100*first_mismatch/total:.1f}%), later={later_mismatch} ({100*later_mismatch/total:.1f}%)")
