import pandas as pd
import numpy as np
import os, sys
from datetime import timedelta
import concurrent.futures
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, r"E:\option data")
from option_optimizer import (
    get_options_filepath, get_calculated_expiry_date,
    load_options_csv_cached, _ticker_set_cache,
)

TRADES_FILE = r"E:\option data\futures_trades_config1_240M_30M.csv"
FUT_FILE    = r"E:\option data\nifty continuos future data.csv"
OUT_DIR     = r"E:\option data\client strategy kishan bhai"
EXIT_HM     = (15, 10)
TARGET_PREMIUM = 40.0

print("[INFO] Loading futures 1-min ...", flush=True)
f = pd.read_csv(FUT_FILE)
f.columns = [c.strip() for c in f.columns]
f['datetime'] = pd.to_datetime(f['date'].astype(str).str.strip()+' '+f['time'].astype(str).str.strip(), dayfirst=True)
for c in ['open','high','low','close']:
    f[c] = pd.to_numeric(f[c], errors='coerce')
f = f.dropna(subset=['datetime','close']).sort_values('datetime').reset_index(drop=True)

trades = pd.read_csv(TRADES_FILE)
trades['Entry_Time'] = pd.to_datetime(trades['Entry_Time'])
print(f"[INFO] {len(trades)} trades loaded", flush=True)

def round50(x): return int(round(float(x)/50.0)*50)

def process_date(trade_date, date_trades):
    rows=[]
    start = pd.Timestamp(trade_date)
    fut_slice = f[(f['datetime']>=start)&(f['datetime']<start+pd.Timedelta(days=1))]
    if fut_slice.empty: return rows

    opt_file = get_options_filepath(trade_date)
    if not opt_file or not os.path.exists(opt_file): return rows
    try:
        day_df = load_options_csv_cached(opt_file)
    except Exception:
        return rows
    tickers = _ticker_set_cache.get(opt_file, set())

    for i,t in date_trades:
        side = t['Side'].upper(); ep=float(t['Fut_Entry_Open']); et=t['Entry_Time']
        if (et.hour, et.minute) >= EXIT_HM: continue
        eod = et.replace(hour=EXIT_HM[0], minute=EXIT_HM[1], second=0)
        candles = fut_slice[fut_slice['datetime']>=et]
        if candles.empty: continue
        candles = candles[candles['datetime']<=eod]
        if candles.empty: continue
        xp = float(candles.iloc[-1]['close'])
        fut_pnl = (xp-ep) if side=='BUY' else (ep-xp)

        otype = 'PE' if side=='BUY' else 'CE'
        sched = get_calculated_expiry_date(et)

        # Candidate strikes: base-200 .. base+200 (PE below fut, CE above fut)
        base = round50(ep)
        cands = []
        for d in range(5):
            exp_d = sched - timedelta(days=d)
            tag = exp_d.strftime('%d%b%y').upper()
            for k in range(-4, 5):
                strike = base + k*50
                if otype=='PE' and strike >= ep: continue
                if otype=='CE' and strike <= ep: continue
                tkr = f"NIFTY{tag}{strike}{otype}.NFO"
                if tkr in tickers:
                    cands.append((exp_d, tag, strike, tkr))

        best=None; bestdiff=1e9
        for exp_d, tag, strike, tkr in cands:
            sub = day_df[day_df['Ticker']==tkr]
            if sub.empty: continue
            sub = sub.copy()
            sub['ts'] = pd.to_datetime(sub['Date'].astype(str).str.strip()+' '+sub['Time'].astype(str).str.strip(), dayfirst=True)
            sub = sub.sort_values('ts')
            a = sub[sub['ts']>=et]
            if a.empty: continue
            prem = float(a.iloc[0]['Open'])
            if prem<=0: continue
            dd = abs(prem-TARGET_PREMIUM)
            if dd<bestdiff:
                bestdiff=dd; best=(exp_d,tag,strike,tkr,sub,prem)

        r = dict(Trade_No=i+1, Date=str(trade_date), Side=side,
                 Entry_Time=str(et), Fut_Entry=ep,
                 Exit_Time=str(candles.iloc[-1]['datetime']), Fut_Exit=xp,
                 Fut_PnL=round(fut_pnl,2))
        if best:
            exp_d,tag,strike,tkr,sub,prem_entry = best
            a = sub[sub['ts']>=et]
            op_entry = float(a.iloc[0]['Open'])
            b = sub[sub['ts']<=eod]
            op_exit = float(b.iloc[-1]['Close']) if not b.empty else None
            if op_exit is not None:
                r.update(Hedge_Ticker=tkr, Hedge_Strike=strike, Hedge_Expiry=str(exp_d),
                         Opt_Entry_Price=op_entry, Opt_Exit_Price=op_exit,
                         Opt_PnL=round(op_exit-op_entry,2),
                         Total_PnL=round(fut_pnl+(op_exit-op_entry),2))
            else:
                r.update(Hedge_Ticker=tkr, Hedge_Strike=strike, Hedge_Expiry=str(exp_d),
                         Opt_Entry_Price=op_entry, Opt_Exit_Price=None,
                         Opt_PnL=None, Total_PnL=None)
        else:
            r.update(Hedge_Ticker=None, Hedge_Strike=None, Hedge_Expiry=None,
                     Opt_Entry_Price=None, Opt_Exit_Price=None,
                     Opt_PnL=None, Total_PnL=None)
        rows.append(r)
    return rows

trades_by_date={}
for i,(_,t) in enumerate(trades.iterrows()):
    trades_by_date.setdefault(t['Entry_Time'].date(), []).append((i, t))

all_rows=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    futs={ex.submit(process_date, dt, ts): dt for dt,ts in trades_by_date.items()}
    for fu in concurrent.futures.as_completed(futs):
        all_rows.extend(fu.result())
        print(f"[DONE] {futs[fu]}", flush=True)

df=pd.DataFrame(all_rows).sort_values('Trade_No').reset_index(drop=True)
s=df['Total_PnL'].dropna()
w=(s>0).sum(); l=(s<0).sum()
aw=s[s>0].mean(); al=s[s<0].mean()
print("\n=== INTRADAY 15:10 + HEDGE (premium closest to Rs40) ===", flush=True)
print(f"Trades: {len(s)} | Net: {s.sum():.1f} | WR: {w/len(s)*100:.1f}% ({w}W/{l}L) | RR: {abs(aw/al):.2f} | PF: {abs(s[s>0].sum()/s[s<0].sum()):.2f}", flush=True)
print(f"Futures leg: {df['Fut_PnL'].sum():.1f} | Hedge leg: {df['Opt_PnL'].sum():.1f} | Avg prem paid: {df['Opt_Entry_Price'].mean():.1f}", flush=True)

csv=os.path.join(OUT_DIR,'intraday_240M_hedge_prem40_trades.csv')
df.to_csv(csv,index=False)
summ=pd.DataFrame([{
    'Variant':'Intraday 15:10 sq-off + hedge (premium closest Rs40)',
    'Trades':len(s),'Net_PnL':round(s.sum(),2),
    'Win_Rate_%':round(w/len(s)*100,2),'Avg_Win':round(aw,2),'Avg_Loss':round(al,2),
    'Realized_RR':round(abs(aw/al),3),'Profit_Factor':round(abs(s[s>0].sum()/s[s<0].sum()),3),
    'Futures_PnL':round(df['Fut_PnL'].sum(),2),'Hedge_PnL':round(df['Opt_PnL'].sum(),2),
    'Avg_Premium_Paid':round(df['Opt_Entry_Price'].mean(),2)}])
xlsx=os.path.join(OUT_DIR,'intraday_240M_hedge_prem40_trades.xlsx')
with pd.ExcelWriter(xlsx, engine='xlsxwriter') as wr:
    summ.to_excel(wr, sheet_name='Summary', index=False)
    df.to_excel(wr, sheet_name='Trades', index=False)
print(f"Saved: {csv}", flush=True)
print(f"Saved: {xlsx}", flush=True)
