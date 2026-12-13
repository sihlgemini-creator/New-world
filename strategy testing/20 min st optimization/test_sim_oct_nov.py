import duckdb
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

BASE = Path(r"E:\strategy testing\20 min st optimization")
DB_2026 = BASE / "duckdb_greeks" / "nifty_options_greeks_2026.duckdb"
RAW_SIGNALS_FILE = BASE / "20 min raw signals.xlsx"
TRADES_FILE = BASE / "fvg_hawkes_spread_backtest_2021_2026_20261118_105039.xlsx"

MONTH_ABBR = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
              "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

def format_ticker(exp_dt, strike, opt_type):
    dd = f"{exp_dt.day:02d}"
    mmm = MONTH_ABBR[exp_dt.month - 1]
    yy = f"{exp_dt.year % 100:02d}"
    k = int(round(float(strike)))
    return f"NIFTY{dd}{mmm}{yy}{k}{opt_type}.NFO"

def load_raw_signals():
    raw_df = pd.read_excel(RAW_SIGNALS_FILE)
    raw_df['dt'] = pd.to_datetime(raw_df['Date and time'])
    raw_df['dir'] = raw_df['Type'].map({'Entry long': 'BUY', 'Entry short': 'SELL'})
    raw_df = raw_df.sort_values('dt').reset_index(drop=True)
    raw_sell = raw_df[raw_df['dir'] == 'SELL'][['dt', 'Signal', 'Price']].reset_index(drop=True)
    raw_buy = raw_df[raw_df['dir'] == 'BUY'][['dt', 'Signal', 'Price']].reset_index(drop=True)
    return raw_sell, raw_buy

def get_raw_exit(sig_dir, conf_dt, raw_sell, raw_buy):
    src = raw_sell if sig_dir == 'BUY' else raw_buy
    m = src[src['dt'] > conf_dt]
    if not m.empty:
        r = m.iloc[0]
        return r['dt'], float(r['Price']), str(r['Signal'])
    return None, None, None

def main():
    print("Connecting to DuckDB ...")
    con = duckdb.connect(str(DB_2026), read_only=True)
    raw_sell, raw_buy = load_raw_signals()
    
    xl = pd.ExcelFile(TRADES_FILE)
    sheets = xl.sheet_names[1:]
    
    # Collect all unique NO_DATA events for Oct/Nov
    all_nd = []
    for s in sheets:
        df = pd.read_excel(xl, sheet_name=s)
        nd = df[df['Date'].astype(str).str.contains('2026-10|2026-11') & (df['ExitType'] == 'NO_DATA')].copy()
        all_nd.append(nd)
    combined = pd.concat(all_nd, ignore_index=True)
    unique_events = combined.drop_duplicates(subset=['SelectionTimestamp', 'Signal_Direction']).copy()
    print(f"Testing {len(unique_events)} unique Oct/Nov trade events ...")
    
    results = {}
    success_cnt = 0
    
    for idx, r in unique_events.iterrows():
        sel_ts = pd.to_datetime(r['SelectionTimestamp'])
        entry_ts = pd.to_datetime(r['EntryTimestamp'])
        sig_dir = str(r['Signal_Direction']).strip().upper()
        opt_type = 'PE' if sig_dir == 'BUY' else 'CE'
        target_sell_delta = -0.35 if opt_type == 'PE' else 0.35
        target_buy_delta = -0.15 if opt_type == 'PE' else 0.15
        
        # 1. Available Expiries >= sel_ts
        sel_min = sel_ts.strftime('%Y-%m-%d %H:%M:%S')
        exp_df = con.execute(f"""
            SELECT DISTINCT expiry FROM nifty_options
            WHERE timestamp >= '{sel_min}' AND timestamp <= '{sel_ts + timedelta(minutes=2)}'
              AND expiry >= '{sel_ts.date()}'
            ORDER BY expiry
        """).fetchdf()
        
        if exp_df.empty:
            print(f"FAIL: No expiry found for {sel_min}")
            continue
            
        target_exp = exp_df['expiry'].iloc[0]
        target_exp_dt = pd.to_datetime(target_exp)
        
        # 2. Select strikes
        chain = con.execute(f"""
            SELECT strike, delta, open, close
            FROM nifty_options
            WHERE timestamp = '{sel_min}' AND expiry = '{target_exp}' AND option_type = '{opt_type}'
            ORDER BY strike
        """).fetchdf()
        
        if chain.empty:
            # fallback +/- 1 min
            chain = con.execute(f"""
                SELECT strike, delta, open, close
                FROM nifty_options
                WHERE timestamp >= '{sel_ts - timedelta(minutes=1)}' AND timestamp <= '{sel_ts + timedelta(minutes=1)}'
                  AND expiry = '{target_exp}' AND option_type = '{opt_type}'
                ORDER BY strike
            """).fetchdf()
            
        if chain.empty:
            print(f"FAIL: Empty chain for {sel_min}")
            continue
            
        # Best sell strike
        chain['sell_diff'] = (chain['delta'] - target_sell_delta).abs()
        sell_row = chain.sort_values('sell_diff').iloc[0]
        sell_strike = int(sell_row['strike'])
        sell_delta = sell_row['delta']
        
        # Best buy strike
        if opt_type == 'PE':
            buy_candidates = chain[chain['strike'] < sell_strike].copy()
        else:
            buy_candidates = chain[chain['strike'] > sell_strike].copy()
            
        if buy_candidates.empty:
            print(f"FAIL: No buy strike candidates for {sel_min}")
            continue
            
        buy_candidates['buy_diff'] = (buy_candidates['delta'] - target_buy_delta).abs()
        buy_row = buy_candidates.sort_values('buy_diff').iloc[0]
        buy_strike = int(buy_row['strike'])
        buy_delta = buy_row['delta']
        
        sell_leg = format_ticker(target_exp_dt, sell_strike, opt_type)
        buy_leg = format_ticker(target_exp_dt, buy_strike, opt_type)
        
        # 3. Entry Price at entry_ts
        entry_min = entry_ts.strftime('%Y-%m-%d %H:%M:%S')
        e_bars = con.execute(f"""
            SELECT strike, open, close
            FROM nifty_options
            WHERE timestamp = '{entry_min}' AND expiry = '{target_exp}'
              AND strike IN ({sell_strike}, {buy_strike}) AND option_type = '{opt_type}'
        """).fetchdf()
        
        if len(e_bars) < 2:
            # fallback to nearest minute
            e_bars = con.execute(f"""
                SELECT strike, open, close
                FROM nifty_options
                WHERE timestamp >= '{entry_ts - timedelta(minutes=1)}' AND timestamp <= '{entry_ts + timedelta(minutes=1)}'
                  AND expiry = '{target_exp}' AND strike IN ({sell_strike}, {buy_strike}) AND option_type = '{opt_type}'
                ORDER BY timestamp DESC
                LIMIT 2
            """).fetchdf()
            
        if len(e_bars) < 2:
            print(f"FAIL: Missing entry bar at {entry_min}")
            continue
            
        s_open = e_bars[e_bars['strike'] == sell_strike]['open'].iloc[0]
        b_open = e_bars[e_bars['strike'] == buy_strike]['open'].iloc[0]
        entry_price = round(float(s_open - b_open), 2)
        
        if entry_price <= 0:
            # fallback to close
            s_close = e_bars[e_bars['strike'] == sell_strike]['close'].iloc[0]
            b_close = e_bars[e_bars['strike'] == buy_strike]['close'].iloc[0]
            entry_price = round(float(s_close - b_close), 2)
            
        sl = round(entry_price * 1.25, 4)
        tp = round(entry_price * 0.60, 2)
        
        # 4. Raw Exit Time
        raw_exit_dt, _, _ = get_raw_exit(sig_dir, entry_ts, raw_sell, raw_buy)
        if raw_exit_dt is None:
            raw_exit_dt = entry_ts.replace(hour=15, minute=29, second=0)
            
        # 5. Minute-by-minute simulation
        sim_bars = con.execute(f"""
            SELECT timestamp, strike, open, close
            FROM nifty_options
            WHERE timestamp >= '{entry_min}' AND timestamp <= '{raw_exit_dt.strftime('%Y-%m-%d %H:%M:%S')}'
              AND expiry = '{target_exp}' AND strike IN ({sell_strike}, {buy_strike}) AND option_type = '{opt_type}'
            ORDER BY timestamp
        """).fetchdf()
        
        if sim_bars.empty:
            print(f"FAIL: No sim bars between {entry_min} and {raw_exit_dt}")
            continue
            
        sim_bars = sim_bars.drop_duplicates(subset=['timestamp', 'strike'])
        piv_close = sim_bars.pivot(index='timestamp', columns='strike', values='close').ffill()
        piv_open = sim_bars.pivot(index='timestamp', columns='strike', values='open').ffill()
        
        if sell_strike not in piv_close.columns or buy_strike not in piv_close.columns:
            print(f"FAIL: Leg missing from pivot for {entry_min}")
            continue
            
        spread_close = piv_close[sell_strike] - piv_close[buy_strike]
        spread_open = piv_open[sell_strike] - piv_open[buy_strike]
        
        # Walk through bars
        exit_ts = None
        exit_price = None
        exit_type = None
        
        for bar_ts in spread_close.index:
            if bar_ts == entry_ts:
                continue
            is_morning_bar = (bar_ts.time() <= datetime.strptime("09:20:00", "%H:%M:%S").time()) and (bar_ts.date() > entry_ts.date())
            s_o = spread_open.loc[bar_ts]
            s_c = spread_close.loc[bar_ts]
            
            # Morning breakout check
            if is_morning_bar:
                if s_o >= sl:
                    exit_ts = bar_ts
                    exit_price = round(float(s_o), 2)
                    exit_type = 'SL_BREAKOUT_MORNING'
                    break
                elif s_o <= tp:
                    exit_ts = bar_ts
                    exit_price = round(float(s_o), 2)
                    exit_type = 'TP_BREAKOUT_MORNING'
                    break
                    
            # Intraday check
            if s_c >= sl:
                exit_ts = bar_ts
                exit_price = round(float(s_c), 2)
                exit_type = 'SL'
                break
            elif s_c <= tp:
                exit_ts = bar_ts
                exit_price = round(float(s_c), 2)
                exit_type = 'TP'
                break
                
        if exit_type is None:
            # Reached raw exit or last available bar
            exit_ts = spread_close.index[-1]
            exit_price = round(float(spread_close.iloc[-1]), 2)
            exit_type = 'SCHEDULED_EXIT'
            
        pnl = round(entry_price - exit_price, 2)
        ret_pct = round((pnl / entry_price) * 100, 2) if entry_price > 0 else 0.0
        
        results[(sel_min, sig_dir)] = {
            'SellLeg': sell_leg,
            'BuyLeg': buy_leg,
            'EntryPrice': entry_price,
            'SL': sl,
            'TP': tp,
            'ExitTimestamp': exit_ts,
            'ExitTime': exit_ts.strftime('%H:%M:%S'),
            'ExitDate': exit_ts.date(),
            'ExitPrice': exit_price,
            'ExitType': exit_type,
            'PnL': pnl,
            'Return_Pct': ret_pct
        }
        success_cnt += 1
        
    print(f"\nSuccessfully simulated {success_cnt} / {len(unique_events)} events!")
    con.close()
    
    # Print sample results
    for k, v in list(results.items())[:10]:
        print(f"{k} -> {v['SellLeg']} | {v['BuyLeg']} | Entry={v['EntryPrice']} Exit={v['ExitPrice']} PnL={v['PnL']} Type={v['ExitType']}")

if __name__ == '__main__':
    main()
