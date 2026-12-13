import pandas as pd

df = pd.read_excel('fvg_hawkes_options_optimization_with_trades_2021_2026.xlsx', sheet_name='3M ATR15 M4.75 W4', skiprows=26)
sub = df[df['Trade #'] >= 1060]
for idx, r in sub.iterrows():
    print(r['Trade #'], r['Signal Direction'], r['Trade Date'], r['Entry Timestamp'], "Entry:", r['Entry Price'], "Exit:", r['Exit Price'], "PnL:", r['Option PnL'], "ExitType:", r['Exit Type'])

print("\n--- Check all dates in October and November 2026 ---")
print("Unique Trade Dates in 2026-10 and 2026-11:")
dates_2026 = df[df['Trade Date'].astype(str).str.startswith('2026')]['Trade Date'].astype(str).unique()
print(sorted([d for d in dates_2026 if '2026-10' in d or '2026-11' in d]))

print("\nMax Trade Date in file:", df['Trade Date'].max())
print("Total trades in 2026-10:", len(df[df['Trade Date'].astype(str).str.startswith('2026-10')]))
print("Total trades in 2026-11:", len(df[df['Trade Date'].astype(str).str.startswith('2026-11')]))
