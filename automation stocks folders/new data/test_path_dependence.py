"""Test whether regime mismatches between full and filtered runs are caused by cross-trade persistence."""
import sys
import pandas as pd
import importlib.util

path = r"E:\automation stocks folders\new data\my rolling markov regime concept main_optimized_tf.py"
spec = importlib.util.spec_from_file_location("main_opt", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

TRADE_FILE = r"E:\automation stocks folders\new data\Dev_Long_Backtest_Results_2021_2026 (1).xlsx"
STOCK = "AUBANK"

opt_map = mod.load_optimized_timeframes(mod.OPTIMIZED_TF_FILE, mod.OPTIMIZED_TF_SHEET)

df_trades = pd.read_excel(TRADE_FILE, sheet_name='Trades Log')
df_trades.columns = [c.strip() for c in df_trades.columns]
df_trades['Stock'] = df_trades['Stock'].astype(str).str.strip()
df_trades['Entry Time'] = pd.to_datetime(df_trades['Entry Time'])

stock_trades = df_trades[df_trades['Stock'] == STOCK].sort_values('Entry Time').to_dict('records')
filtered_trades = [t for t in stock_trades if pd.Timestamp(t['Entry Time']) >= pd.Timestamp('2025-01-01')]

print(f"{STOCK}: all trades={len(stock_trades)}, filtered 2025+={len(filtered_trades)}")

res_full = mod.process_stock_task((STOCK, stock_trades, opt_map, mod.MODE))
res_filt = mod.process_stock_task((STOCK, filtered_trades, opt_map, mod.MODE))

# Map by entry time
full_by_time = {pd.Timestamp(r['Entry Time']): r for r in res_full['trade_results']}
filt_by_time = {pd.Timestamp(r['Entry Time']): r for r in res_filt['trade_results']}
common_times = sorted(set(full_by_time) & set(filt_by_time))
print(f"Common trades to compare: {len(common_times)}")

regime_cols = [c for c in stock_trades[0].keys() if c.endswith(' Regime')] if stock_trades else []
if not regime_cols:
    regime_cols = [c for c in res_full['trade_results'][0].keys() if c.endswith(' Regime')]
print("Regime columns:", regime_cols)

mismatches = 0
total = 0
for et in common_times:
    rf = full_by_time[et]
    rfil = filt_by_time[et]
    for col in regime_cols:
        v1 = rf.get(col)
        v2 = rfil.get(col)
        total += 1
        if pd.isna(v1) and pd.isna(v2):
            continue
        if v1 != v2:
            mismatches += 1
            print(f"Mismatch {col} at {et}: full={v1}, filtered={v2}")

print(f"\nTotal regime cells compared: {total}")
print(f"Mismatches: {mismatches}")
print(f"Mismatch %: {100*mismatches/total:.2f}%")
