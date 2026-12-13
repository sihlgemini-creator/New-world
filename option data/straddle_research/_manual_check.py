import pandas as pd
meta = pd.read_csv('output/straddle_build_meta.csv', parse_dates=['date', 'expiry']).set_index('date')
for d in ['2021-06-15', '2022-11-09', '2025-12-23', '2024-01-02']:
    date = pd.Timestamp(d)
    day = pd.read_parquet(f'cache/day_{d}.parquet')
    s = pd.read_parquet(f'cache/straddle_fixed_{d}.parquet')
    k = int(s.strike.iloc[0])
    exp = meta.loc[date, 'expiry']
    t = '11:30'
    sub = day[(day.expiry == exp) & (day.strike == k)]
    ce = sub[(sub.otype == 'CE') & (sub.time == t)]['close']
    pe = sub[(sub.otype == 'PE') & (sub.time == t)]['close']
    manual = ce.iloc[0] + pe.iloc[0]
    got = s.loc[t, 'close']
    ok = 'MATCH' if abs(manual - got) < 1e-6 else 'MISMATCH'
    print(d, 'expiry', exp.date(), 'strike', k, 'manual', round(manual, 2),
          'straddle', round(got, 2), ok)
