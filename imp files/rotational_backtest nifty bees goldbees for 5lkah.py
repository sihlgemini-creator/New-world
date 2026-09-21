import pandas as pd
import numpy as np
import os

def run_backtest():
    # File paths
    nifty_path = r'f:\Exit time option\antigravity\NSE_NIFTYBEES, 240.csv'
    gold_path = r'f:\Exit time option\antigravity\NSE_GOLDBEES, 240.csv'

    # STEP 1: PREPARE DATA
    print("Loading 240m data...")
    nifty = pd.read_csv(nifty_path)
    gold = pd.read_csv(gold_path)

    # Convert Datetime to proper format
    nifty['time'] = pd.to_datetime(nifty['time'])
    gold['time'] = pd.to_datetime(gold['time'])

    # Sort by Datetime
    nifty = nifty.sort_values('time')
    gold = gold.sort_values('time')

    # Create Trend column
    # Trend = UP if Up Trend is NOT NULL, ELSE DOWN if Down Trend is NOT NULL
    nifty['Trend'] = np.where(nifty['Up Trend'].notnull(), 'UP', 
                     np.where(nifty['Down Trend'].notnull(), 'DOWN', None))
    
    gold['Trend'] = np.where(gold['Up Trend'].notnull(), 'UP', 
                    np.where(gold['Down Trend'].notnull(), 'DOWN', None))

    # STEP 2: MERGE DATA
    # Keep only aligned rows (inner join)
    print("Merging data...")
    df = pd.merge(nifty[['time', 'open', 'close', 'Trend']], 
                  gold[['time', 'open', 'close', 'Trend']], 
                  on='time', suffixes=('_NIFTY', '_GOLD'))
    
    df = df.sort_values('time').reset_index(drop=True)

    # STEP 3 & 4: CORE STRATEGY (ROTATIONAL LOGIC)
    # Long Only, One position at a time
    # Execution at NEXT candle OPEN
    
    
    capital = 100000.0
    position = None # None, 'NIFTY', 'GOLD'
    entry_price = 0.0
    entry_time = None
    
    trade_log = []
    equity_curve = []
    active_positions = []

    # Shift trends to simulate signal confirmation AFTER candle close
    # Signal[i] is based on Trend[i], Execution happens at Open[i+1]
    
    for i in range(len(df) - 1):
        # State at the end of candle i
        nifty_trend = df.loc[i, 'Trend_NIFTY']
        gold_trend = df.loc[i, 'Trend_GOLD']
        
        # Execution price at start of candle i+1
        next_open_nifty = df.loc[i+1, 'open_NIFTY']
        next_open_gold = df.loc[i+1, 'open_GOLD']
        next_time = df.loc[i+1, 'time']

        # Determine target position based on confirmed trends at close of i
        # Primary: NIFTY if UP. Secondary: GOLD if NIFTY DOWN and GOLD UP.
        target_position = None
        if nifty_trend == 'UP':
            target_position = 'NIFTY'
        elif nifty_trend == 'DOWN' and gold_trend == 'UP':
            target_position = 'GOLD'
        else:
            # Both DOWN -> CASH
            target_position = None

        # Logic for switching/exiting
        if position != target_position:
            # Exit current position if any
            if position == 'NIFTY':
                exit_price = next_open_nifty
                ret = (exit_price / entry_price - 1) * 100
                capital = capital * (exit_price / entry_price)
                trade_log.append({
                    'Entry Datetime': entry_time,
                    'Asset': 'NIFTYBEES',
                    'Entry Price': entry_price,
                    'Exit Datetime': next_time,
                    'Exit Price': exit_price,
                    'Return (%)': ret
                })
            elif position == 'GOLD':
                exit_price = next_open_gold
                ret = (exit_price / entry_price - 1) * 100
                capital = capital * (exit_price / entry_price)
                trade_log.append({
                    'Entry Datetime': entry_time,
                    'Asset': 'GOLDBEES',
                    'Entry Price': entry_price,
                    'Exit Datetime': next_time,
                    'Exit Price': exit_price,
                    'Return (%)': ret
                })

            # Enter new position if target is not None
            if target_position == 'NIFTY':
                entry_price = next_open_nifty
                entry_time = next_time
            elif target_position == 'GOLD':
                entry_price = next_open_gold
                entry_time = next_time
            
            position = target_position
            # print(f"Trade: {next_time} -> {position}")

        # Track state for output
        active_positions.append(position if position else 'CASH')
        
        # Equity tracking (Mark-to-market)
        current_equity = capital
        if position == 'NIFTY':
            current_equity = capital * (df.loc[i+1, 'close_NIFTY'] / entry_price)
        elif position == 'GOLD':
            current_equity = capital * (df.loc[i+1, 'close_GOLD'] / entry_price)
        
        equity_curve.append({
            'Datetime': next_time,
            'Equity': current_equity
        })

    # Adjust active_positions to match df length
    # active_positions reflects position DURING the candle interval starting at i+1
    # We'll prepend 'CASH' for the first candle where no signal was possible yet
    active_positions = ['CASH'] + active_positions

    # STEP 6: OUTPUT REQUIRED
    trades_df = pd.DataFrame(trade_log)
    equity_df = pd.DataFrame(equity_curve)
    
    final_df = df.copy()
    final_df['Active Position'] = active_positions
    final_df = final_df.rename(columns={'Trend_NIFTY': 'NIFTY Trend', 'Trend_GOLD': 'GOLD Trend'})

    # Save results
    output_dir = r'f:\Exit time option\antigravity'
    trades_df.to_csv(os.path.join(output_dir, 'rotational_240m_trade_log.csv'), index=False)
    equity_df.to_csv(os.path.join(output_dir, 'rotational_240m_equity_curve.csv'), index=False)
    final_df.to_csv(os.path.join(output_dir, 'rotational_240m_final_dataset.csv'), index=False)

    print("\nBacktest Complete.")
    print(f"Total Trades: {len(trades_df)}")
    if len(equity_df) > 0:
        print(f"Final Capital: {equity_df.iloc[-1]['Equity']:.2f}")
        print(f"Total Return: {((equity_df.iloc[-1]['Equity'] / 100000) - 1) * 100:.2f}%")
    
    return trades_df, equity_df, final_df

if __name__ == "__main__":
    run_backtest()
