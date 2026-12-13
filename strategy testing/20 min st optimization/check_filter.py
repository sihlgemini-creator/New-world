import pandas as pd

df = pd.read_excel('fvg_hawkes_options_optimization_with_trades_2021_2026.xlsx', sheet_name='3M ATR15 M4.75 W4', skiprows=26)

# The dates shown in image 1:
target_dates = [
    '2026-07-23', '2026-07-24', '2026-07-29', '2026-07-30',
    '2026-08-05', '2026-08-13', '2026-08-17', '2026-08-17',
    '2026-08-18', '2026-08-20', '2026-08-26', '2026-08-28',
    '2026-08-31', '2026-09-17', '2026-09-17', '2026-09-22',
    '2026-09-23', '2026-09-29', '2026-10-07', '2026-10-12',
    '2026-10-13', '2026-10-21', '2026-10-23', '2026-10-23',
    '2026-10-26', '2026-10-27'
]

sub = df[df['Trade Date'].astype(str).isin(target_dates)]
print("Total matching rows in df:", len(sub))

# Check filter gates on these rows
for col in ['Pass_Ultra_Accuracy', 'Pass_High_Accuracy', 'Pass_Balanced', 'Pass_Trend_Aligned', 'Pass_Order_Flow', 'Trade Outcome']:
    print(f"\nValue counts for {col} on these rows:")
    print(sub[col].value_counts())

# Now check all rows in df between 2026-07-23 and 2026-10-27
all_sub = df[(df['Trade Date'].astype(str) >= '2026-07-23') & (df['Trade Date'].astype(str) <= '2026-10-27')]
print(f"\nTotal rows in df between 2026-07-23 and 2026-10-27: {len(all_sub)}")
diff_dates = set(all_sub['Trade Date'].astype(str)) - set(target_dates)
print("Dates in all_sub that are NOT in target_dates:", sorted(list(diff_dates)))
