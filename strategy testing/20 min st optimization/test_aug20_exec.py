import duckdb
import pandas as pd
from algotest_delta_selector.expiry_utils import get_expiry_date

con = duckdb.connect('duckdb_greeks/nifty_options_greeks_2026.duckdb', read_only=True)

exp, is_monthly = get_expiry_date(pd.Timestamp('2026-08-20').date())
print('Expiry for Aug 20:', exp)

pe_strikes = con.execute(f"""
    SELECT Ticker, strike, delta, open, close
    FROM nifty_options
    WHERE timestamp = '2026-08-20 09:55:00'
      AND option_type = 'PE'
      AND expiry = '{exp}'
""").fetchdf()

sell_leg = pe_strikes.iloc[(pe_strikes['delta'] - (-0.35)).abs().argsort()[:1]].iloc[0]
buy_leg = pe_strikes.iloc[(pe_strikes['delta'] - (-0.15)).abs().argsort()[:1]].iloc[0]
print('Sell Leg:', sell_leg['Ticker'], 'delta:', sell_leg['delta'], 'open:', sell_leg['open'])
print('Buy Leg:', buy_leg['Ticker'], 'delta:', buy_leg['delta'], 'open:', buy_leg['open'])

s0 = sell_leg['open'] - buy_leg['open']
target = s0 - 3.0
print(f'Initial spread S0: {s0:.2f}, Target: {target:.2f}')

bars_sell = con.execute(f"""
    SELECT timestamp, open, close
    FROM nifty_options
    WHERE Ticker = '{sell_leg["Ticker"]}'
      AND timestamp >= '2026-08-20 09:55:00'
      AND timestamp <= '2026-08-20 11:15:00'
    ORDER BY timestamp
""").fetchdf().set_index('timestamp')

bars_buy = con.execute(f"""
    SELECT timestamp, open, close
    FROM nifty_options
    WHERE Ticker = '{buy_leg["Ticker"]}'
      AND timestamp >= '2026-08-20 09:55:00'
      AND timestamp <= '2026-08-20 11:15:00'
    ORDER BY timestamp
""").fetchdf().set_index('timestamp')

combined = bars_sell[['open', 'close']].join(bars_buy[['open', 'close']], lsuffix='_sell', rsuffix='_buy')
combined['spread_close'] = combined['close_sell'] - combined['close_buy']
combined['spread_open'] = combined['open_sell'] - combined['open_buy']

trig = combined[combined['spread_close'] <= target]
if not trig.empty:
    t_trig = trig.index[0]
    post = combined.loc[t_trig:]
    if len(post) > 1:
        t_exec = post.index[1]
        exec_price = post.iloc[1]['spread_open']
        print(f'Triggered at {t_trig} (spread={trig.iloc[0]["spread_close"]:.2f}), Executed at {t_exec} at price {exec_price:.2f}')
    else:
        print('Triggered at end of window')
else:
    print('Not triggered (expired)')

print("--- TESTING AUG 18 ---")
exp, is_monthly = get_expiry_date(pd.Timestamp('2026-08-18').date())
print('Expiry for Aug 18:', exp)

ce_strikes = con.execute(f"""
    SELECT Ticker, strike, delta, open, close
    FROM nifty_options
    WHERE timestamp = '2026-08-18 09:55:00'
      AND option_type = 'CE'
      AND expiry = '{exp}'
""").fetchdf()

sell_leg = ce_strikes.iloc[(ce_strikes['delta'] - 0.35).abs().argsort()[:1]].iloc[0]
buy_leg = ce_strikes.iloc[(ce_strikes['delta'] - 0.15).abs().argsort()[:1]].iloc[0]
print('Sell Leg:', sell_leg['Ticker'], 'delta:', sell_leg['delta'], 'open:', sell_leg['open'])
print('Buy Leg:', buy_leg['Ticker'], 'delta:', buy_leg['delta'], 'open:', buy_leg['open'])

s0 = sell_leg['open'] - buy_leg['open']
target = s0 - 3.0
print(f'Initial spread S0: {s0:.2f}, Target: {target:.2f}')

bars_sell = con.execute(f"""
    SELECT timestamp, open, close
    FROM nifty_options
    WHERE Ticker = '{sell_leg["Ticker"]}'
      AND timestamp >= '2026-08-18 09:55:00'
      AND timestamp <= '2026-08-18 11:15:00'
    ORDER BY timestamp
""").fetchdf().set_index('timestamp')

bars_buy = con.execute(f"""
    SELECT timestamp, open, close
    FROM nifty_options
    WHERE Ticker = '{buy_leg["Ticker"]}'
      AND timestamp >= '2026-08-18 09:55:00'
      AND timestamp <= '2026-08-18 11:15:00'
    ORDER BY timestamp
""").fetchdf().set_index('timestamp')

combined = bars_sell[['open', 'close']].join(bars_buy[['open', 'close']], lsuffix='_sell', rsuffix='_buy')
combined['spread_close'] = combined['close_sell'] - combined['close_buy']
combined['spread_open'] = combined['open_sell'] - combined['open_buy']

trig = combined[combined['spread_close'] <= target]
if not trig.empty:
    t_trig = trig.index[0]
    post = combined.loc[t_trig:]
    if len(post) > 1:
        t_exec = post.index[1]
        exec_price = post.iloc[1]['spread_open']
        print(f'Triggered at {t_trig} (spread={trig.iloc[0]["spread_close"]:.2f}), Executed at {t_exec} at price {exec_price:.2f}')
    else:
        print('Triggered at end of window')
else:
    print('Not triggered (expired)')
