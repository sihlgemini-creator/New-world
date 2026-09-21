import pandas as pd
import numpy as np

# Load the file
file_path = "e:/etf data fetching from dhan/weekly_sma_30_testing/index_basket_weekly_sma30_50pct_vol_2021_2026_trades.csv"
df = pd.read_csv(file_path)

# Filter for 2024 onwards
df['signal_date'] = pd.to_datetime(df['signal_date'])
df['entry_date'] = pd.to_datetime(df['entry_date'])
df['exit_date'] = pd.to_datetime(df['exit_date'], errors='coerce')

df_2024 = df[df['signal_date'] >= '2024-01-01'].copy()
df_2024 = df_2024.sort_values('entry_date').reset_index(drop=True)

# Simulation parameters
INITIAL_CAPITAL = 50000.0
MAX_SLOTS = 5
cash = INITIAL_CAPITAL
active_positions = []  # store dicts of {symbol, entry_date, exit_date, qty, entry_price, exit_price}

completed_trades = []

# Collect all unique dates (entries and exits)
dates_set = set(df_2024['entry_date'].dropna())
dates_set.update(set(df_2024['exit_date'].dropna()))
all_dates = sorted(list(dates_set))

print(f"Starting simulation from 2024 with INR {INITIAL_CAPITAL:,.2f}...")
print(f"Total raw signals found from 2024 onwards: {len(df_2024)}")

for current_date in all_dates:
    # 1. Process Exits
    exits_today = []
    for pos in active_positions[:]:
        if pd.notna(pos['exit_date']) and current_date >= pos['exit_date']:
            # Exit this position
            exit_value = pos['qty'] * pos['exit_price']
            cash += exit_value
            pnl = exit_value - pos['allocated_cash']
            completed_trades.append({
                'Symbol': pos['symbol'],
                'Entry Date': pos['entry_date'].strftime('%Y-%m-%d'),
                'Exit Date': pos['exit_date'].strftime('%Y-%m-%d'),
                'Entry Price': pos['entry_price'],
                'Exit Price': pos['exit_price'],
                'Qty': pos['qty'],
                'Invested': pos['allocated_cash'],
                'Exit Value': exit_value,
                'PnL': pnl,
                'Return %': (pos['exit_price'] / pos['entry_price'] - 1) * 100
            })
            active_positions.remove(pos)
            exits_today.append(pos['symbol'])
            
    if exits_today:
        print(f"{current_date.strftime('%Y-%m-%d')} | EXITED: {', '.join(exits_today)} | New Cash: {cash:.2f}")

    # 2. Process Entries
    entries_today = df_2024[df_2024['entry_date'] == current_date]
    for _, row in entries_today.iterrows():
        if len(active_positions) < MAX_SLOTS:
            # We have a slot
            target_alloc = cash / (MAX_SLOTS - len(active_positions))
            alloc_to_use = min(target_alloc, cash)
            
            entry_price = row['entry_price_inr']
            if entry_price > 0:
                qty = int(np.floor(alloc_to_use / entry_price))
                if qty > 0:
                    invested = qty * entry_price
                    cash -= invested
                    active_positions.append({
                        'symbol': row['symbol'],
                        'entry_date': row['entry_date'],
                        'exit_date': row['exit_date'],
                        'entry_price': entry_price,
                        'exit_price': row['exit_price_inr'],
                        'qty': qty,
                        'allocated_cash': invested
                    })
                    print(f"{current_date.strftime('%Y-%m-%d')} | BOUGHT: {row['symbol']} | Qty: {qty} | Invested: {invested:.2f} | Remaining Cash: {cash:.2f}")
        else:
            print(f"{current_date.strftime('%Y-%m-%d')} | REJECTED (No Slots): {row['symbol']}")

print("\\n" + "="*50)
print("FINAL RESULTS FOR 2024 CLIENT A")
print("="*50)

# Value of open positions at the end (assuming last known exit price or entry price if open)
open_value = 0
for pos in active_positions:
    val = pos['qty'] * (pos['exit_price'] if pd.notna(pos['exit_price']) else pos['entry_price'])
    open_value += val

total_equity = cash + open_value
print(f"Initial Capital: INR {INITIAL_CAPITAL:,.2f}")
print(f"Final Equity   : INR {total_equity:,.2f}")
print(f"Total Return   : {((total_equity/INITIAL_CAPITAL)-1)*100:.2f}%")
print(f"Total Trades   : {len(completed_trades)}")
print(f"Win Rate       : {len([t for t in completed_trades if t['PnL'] > 0]) / len(completed_trades) * 100:.2f}% (if any closed)")

results_df = pd.DataFrame(completed_trades)
if not results_df.empty:
    out_path = "e:/etf data fetching from dhan/weekly_sma_30_testing/client_a_2024_simulation_results.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\\nSaved detailed 2024 trade log to: {out_path}")
