"""
Manual reconciliation: verify sample trades from the generated ledger against
the raw 1-minute option CSVs.

For a chosen CE trade and PE trade:
  1. Rebuild the 15m candle (open) for the trade's exact ticker at the
     entry/exit timestamps directly from raw 1-minute rows.
  2. Confirm the ledger's entry = raw 15m open - slippage, exit = raw open + slippage.
  3. Confirm no execution price came from the opposite leg.
"""
import datetime
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atm_ema_crossover_backtest import CONFIG, DATE_REGEX

ROOT = os.path.dirname(os.path.abspath(__file__))


def find_options_csv(date_obj):
    pat = os.path.join(ROOT, '**', f'GFDLNFO_OPTIONS_{date_obj.strftime("%d%m%Y")}.csv')
    hits = [p for p in glob.glob(pat, recursive=True)
            if 'bank nifty' not in p.lower() and 'banknifty' not in p.lower()
            and 'sensex' not in p.lower()]
    return sorted(hits, key=lambda p: 'proper' in p.lower(), reverse=True)[0]


def raw_15m_open(date_obj, ticker, candle_start):
    csv_path = find_options_csv(date_obj)
    opens = {}
    with open(csv_path, 'r', encoding='utf-8', errors='ignore') as fp:
        next(fp)
        for line in fp:
            parts = line.split(',')
            if parts[0] != ticker:
                continue
            try:
                dt = datetime.datetime.strptime(parts[1] + ' ' + parts[2],
                                                '%d/%m/%Y %H:%M:%S')
            except Exception:
                continue
            lbl = dt.replace(second=0, minute=(dt.minute // 15) * 15, microsecond=0)
            lbl = lbl - datetime.timedelta(minutes=15) if (dt.minute % 15) == 0 and dt.second == 0 and False else lbl
            # candle label: floor to 15m (closed='left' means minute m belongs
            # to candle starting at floor15(m))
            lbl = dt.replace(second=0, microsecond=0)
            lbl = lbl - datetime.timedelta(minutes=lbl.minute % 15)
            if lbl not in opens:
                opens[lbl] = float(parts[3])
    key = pd.Timestamp(candle_start).to_pydatetime().replace(second=0, microsecond=0)
    return opens.get(key)


def reconcile(trades_csv, n_per_leg=2):
    df = pd.read_csv(trades_csv)
    out = []
    for leg in ('CE', 'PE'):
        sub = df[df['Option_Type'] == leg].head(n_per_leg)
        for _, t in sub.iterrows():
            d = datetime.date.fromisoformat(t['Signal_Date'])
            e_raw = raw_15m_open(d, t['Ticker'], t['Entry_Timestamp'])
            x_raw = raw_15m_open(d, t['Ticker'], t['Exit_Timestamp'])
            e_exp = round(e_raw - CONFIG['SLIPPAGE_POINTS'], 2) if e_raw is not None else None
            x_exp = round(x_raw + CONFIG['SLIPPAGE_POINTS'], 2) if x_raw is not None else None
            gross = (t['Entry_Price'] - t['Exit_Price']) * t['Quantity']
            out.append({
                'Leg': leg, 'Trade_ID': t['Trade_ID'], 'Ticker': t['Ticker'],
                'Entry_Ledger': t['Entry_Price'], 'Entry_RawRebuilt': e_exp,
                'Entry_Match': e_exp is not None and abs(e_exp - t['Entry_Price']) < 0.02,
                'Exit_Ledger': t['Exit_Price'], 'Exit_RawRebuilt': x_exp,
                'Exit_Match': x_exp is not None and abs(x_exp - t['Exit_Price']) < 0.02,
                'Gross_Ledger': t['Gross_PnL'],
                'Gross_Recomputed': round(gross, 2),
                'PnL_Match': abs(gross - t['Gross_PnL']) < 0.05,
            })
    res = pd.DataFrame(out)
    print(res.to_string(index=False))
    ok = res[['Entry_Match', 'Exit_Match', 'PnL_Match']].all().all()
    print(f"\nRECONCILIATION {'PASSED' if ok else 'FAILED'} "
          f"({res['Entry_Match'].sum()}/{len(res)} entries, "
          f"{res['Exit_Match'].sum()}/{len(res)} exits matched)")
    return res


if __name__ == '__main__':
    csv_path = sys.argv[1] if len(sys.argv) > 1 else CONFIG['TRADES_CSV']
    reconcile(csv_path)
