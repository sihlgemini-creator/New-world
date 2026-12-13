import sys
sys.path.insert(0, r'E:\option data\client strategy kishan bhai')
import strike_optimizer as so
import pandas as pd, numpy as np, datetime, re
from datetime import time as dtime

so.build_options_index(r'E:\option data')

df = pd.read_csv(r'E:\option data\client strategy kishan bhai\signals_new.csv')
df['ts'] = pd.to_datetime(df['Signal_Timestamp'], errors='coerce').dt.tz_localize(None)
df = df[df['ts'].dt.year >= 2024].sort_values('ts').reset_index(drop=True)

sig = df['Signal_Type'].str.upper().str.strip()
trades=[]
cur=None
for _,row in df.iterrows():
    t=row['ts']; s=row['Signal_Type'].upper().strip(); sp=float(row['NIFTY_Close'])
    if cur is None: cur={'e':t,'s':s,'sp':sp}
    elif s!=cur['s']:
        cur['x']= t if t.date()==cur['e'].date() else datetime.datetime.combine(cur['e'].date(), dtime(15,29))
        trades.append(cur); cur={'e':t,'s':s,'sp':sp}
cur['x']=datetime.datetime.combine(cur['e'].date(), dtime(15,29)); trades.append(cur)
print('trades:', len(trades))

fails=[]
reasons={}
for i,tr in enumerate(trades):
    entry=tr['e']; spot=tr['sp']
    typ='CE' if 'BUY' in tr['s'] else 'PE'
    atm=int(np.floor((spot+25)/50))*50
    strike=atm
    d=entry.date()
    fp=so.get_options_filepath(d)
    if not fp:
        fails.append((i+1,str(entry),'no day csv for '+str(d))); reasons['no day csv']=reasons.get('no day csv',0)+1; continue
    exps=so.get_available_expiries_for_date(fp)
    exp,expstr=so.get_actual_historical_monthly_expiry(entry, exps)
    if not expstr:
        fails.append((i+1,str(entry),'no monthly expiry found')); reasons['no expiry']=reasons.get('no expiry',0)+1; continue
    tick=f'NIFTY{expstr}{strike}{typ}.NFO'
    day=so.load_options_csv_cached(fp)
    od=day[day['Ticker']==tick]
    if od.empty:
        allexp=sorted(set(re.findall(r'^NIFTY(\d{2}[A-Z]{3}\d{2})', ' '.join(day['Ticker'].unique()))))
        fails.append((i+1,str(entry),f'{tick} MISSING; expiries in file ({len(allexp)}): {allexp[:4]}'))
        reasons['ticker missing']=reasons.get('ticker missing',0)+1; continue
    od=od.copy()
    od['ts']=pd.to_datetime(od['Date'].astype(str)+' '+od['Time'].astype(str), dayfirst=True, errors='coerce')
    od=od.dropna(subset=['ts'])
    after=od[od['ts']>=entry]
    if after.empty:
        fails.append((i+1,str(entry),f'{tick}: no candles after entry {entry.time()} (data ends {od["ts"].max().time()})'))
        reasons['no candles after entry']=reasons.get('no candles after entry',0)+1

print()
print('FAILURE REASONS:', reasons)
print('total fails:', len(fails))
print()
out = pd.DataFrame(fails, columns=['Trade_Number', 'Entry_DateTime', 'Reason'])
out.to_csv(r'E:\option data\client strategy kishan bhai\optimizer_output\missing_option_data_trades.csv', index=False)
print('Saved: optimizer_output/missing_option_data_trades.csv')
