import pandas as pd
import numpy as np
import os
import sys
import datetime
from datetime import time, timedelta
from pathlib import Path
import warnings
import concurrent.futures

warnings.filterwarnings("ignore")

sys.path.insert(0, r"E:\option data")
from option_optimizer import (
    get_options_filepath,
    get_calculated_expiry_date,
    load_options_csv_cached,
    _ticker_set_cache,
)

# ================= CONFIGURATION =================
FUTURES_TRADES_FILE = r"E:\option data\futures_trades_config1_240M_30M.csv"
FUTURES_1MIN_FILE   = r"E:\option data\nifty continuos future data.csv"
OPTIONS_DATA_ROOT   = r"E:\option data"
OUTPUT_DIR          = r"E:\option data\client strategy kishan bhai"

OUTPUT_CSV          = os.path.join(OUTPUT_DIR, 'futures_hedge_SL06_TP12_config1_240M_30M.csv')
OUTPUT_XLSX         = os.path.join(OUTPUT_DIR, 'futures_hedge_SL06_TP12_config1_240M_30M.xlsx')
SUMMARY_TXT         = os.path.join(OUTPUT_DIR, 'futures_hedge_SL06_TP12_summary_config1_240M_30M.txt')

FUT_TP_PCT = 0.012
FUT_SL_PCT = 0.006
STRIKE_OFFSET = 25
MARKET_CLOSE_TIME = time(15, 29)

# ================= HELPERS =================
def load_futures_1min(file_path):
    print(f"[INFO] Loading futures 1-min data from {file_path} ...")
    df = pd.read_csv(file_path)
    df.columns = [c.strip() for c in df.columns]
    df['datetime'] = pd.to_datetime(df['date'].astype(str).str.strip() + ' ' + df['time'].astype(str).str.strip(), dayfirst=True)
    for col in ['open', 'high', 'low', 'close']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['datetime', 'open', 'high', 'low', 'close'])
    df = df.sort_values('datetime').reset_index(drop=True)
    print(f"[INFO] Loaded {len(df):,} futures 1-min candles from {df['datetime'].min()} to {df['datetime'].max()}")
    return df

def load_futures_trades(file_path):
    print(f"[INFO] Loading futures trades from {file_path} ...")
    df = pd.read_csv(file_path)
    df['Entry_Time'] = pd.to_datetime(df['Entry_Time'])
    df['Exit_Time']  = pd.to_datetime(df['Exit_Time'])
    print(f"[INFO] Loaded {len(df)} trades from {df['Entry_Time'].min()} to {df['Entry_Time'].max()}")
    return df

def round_to_nearest_50(x):
    return int(round(float(x) / 50.0) * 50)

def resolve_hedge_ticker(entry_ts, side, futures_entry_price, unique_tickers):
    option_type = 'PE' if side.upper() == 'BUY' else 'CE'
    # Pick the valid 50-strike closest to ~25 points away from entry price
    if option_type == 'PE':
        target_strike = round_to_nearest_50(futures_entry_price - STRIKE_OFFSET)
    else:
        target_strike = round_to_nearest_50(futures_entry_price + STRIKE_OFFSET)

    scheduled_expiry = get_calculated_expiry_date(entry_ts)

    for offset_days in range(5):
        candidate = scheduled_expiry - timedelta(days=offset_days)
        weekly_str = candidate.strftime('%d%b%y').upper()
        weekly_ticker = f"NIFTY{weekly_str}{target_strike}{option_type}.NFO"
        if weekly_ticker in unique_tickers:
            return weekly_ticker, target_strike, candidate, option_type

    monthly_str = scheduled_expiry.strftime('%y%b').upper()
    monthly_ticker = f"NIFTY{monthly_str}{target_strike}{option_type}.NFO"
    if monthly_ticker in unique_tickers:
        return monthly_ticker, target_strike, scheduled_expiry, option_type

    return None, target_strike, None, option_type

def simulate_futures_exit(side, entry_price, candles_df, signal_exit_ts):
    """Walk 1-min futures candles. Conservative stop-first assumption."""
    if side.upper() == 'BUY':
        tp_price = entry_price * (1 + FUT_TP_PCT)
        sl_price = entry_price * (1 - FUT_SL_PCT)
    else:
        tp_price = entry_price * (1 - FUT_TP_PCT)
        sl_price = entry_price * (1 + FUT_SL_PCT)

    for _, row in candles_df.iterrows():
        ts = row['datetime']
        if ts >= signal_exit_ts:
            return signal_exit_ts, row['close'], 'SIGNAL_EXIT'

        o, h, l, c = row['open'], row['high'], row['low'], row['close']

        if side.upper() == 'BUY':
            if l <= sl_price:
                fill = o if o <= sl_price else sl_price
                return ts, fill, 'SL'
            if h >= tp_price:
                fill = o if o >= tp_price else tp_price
                return ts, fill, 'TP'
        else:
            if h >= sl_price:
                fill = o if o >= sl_price else sl_price
                return ts, fill, 'SL'
            if l <= tp_price:
                fill = o if o <= tp_price else tp_price
                return ts, fill, 'TP'

    last = candles_df.iloc[-1]
    return last['datetime'], last['close'], 'TIME_EXIT'

def get_option_price_at(option_ticker, target_ts, day_df):
    """Return the open price of the first candle at or after target_ts and the close price of the last candle at or before target_ts."""
    opt_df = day_df[day_df['Ticker'] == option_ticker].copy()
    if opt_df.empty:
        return None, None
    opt_df['timestamp'] = pd.to_datetime(opt_df['Date'].astype(str).str.strip() + ' ' + opt_df['Time'].astype(str).str.strip(), dayfirst=True)
    opt_df = opt_df.sort_values('timestamp')

    after = opt_df[opt_df['timestamp'] >= target_ts]
    before = opt_df[opt_df['timestamp'] <= target_ts]
    entry_price = float(after.iloc[0]['Open']) if not after.empty else None
    exit_price = float(before.iloc[-1]['Close']) if not before.empty else None
    return entry_price, exit_price

def compute_option_pnl(option_ticker, entry_ts, exit_ts):
    """Load option data for entry and exit dates, get entry open and exit close."""
    entry_date = entry_ts.date()
    exit_date = exit_ts.date()

    entry_file = get_options_filepath(entry_date)
    exit_file = get_options_filepath(exit_date)

    if not entry_file or not os.path.exists(entry_file):
        return None, None, None

    entry_df = load_options_csv_cached(entry_file)
    entry_price, _ = get_option_price_at(option_ticker, entry_ts, entry_df)
    if entry_price is None:
        return None, None, None

    if exit_date == entry_date:
        exit_df = entry_df
    else:
        if not exit_file or not os.path.exists(exit_file):
            return entry_price, None, None
        exit_df = load_options_csv_cached(exit_file)

    _, exit_price = get_option_price_at(option_ticker, exit_ts, exit_df)
    if exit_price is None:
        return entry_price, None, None

    return entry_price, exit_price, exit_price - entry_price

def process_single_date(trade_date, date_trades, fut_1min):
    """Process all trades that start on the same calendar date."""
    rows = []

    # Futures candles for this date (include next day for overnight trades)
    start_dt = pd.Timestamp(trade_date)
    end_dt = start_dt + pd.Timedelta(days=2)
    fut_slice = fut_1min[(fut_1min['datetime'] >= start_dt) & (fut_1min['datetime'] < end_dt)]
    if fut_slice.empty:
        return rows

    # Load option CSV once for this date
    options_file = get_options_filepath(trade_date)
    day_df = None
    unique_tickers = set()
    if options_file and os.path.exists(options_file):
        try:
            day_df = load_options_csv_cached(options_file)
            unique_tickers = _ticker_set_cache.get(options_file, set())
        except Exception as e:
            print(f"[WARN] Could not load options for {trade_date}: {e}")

    for trade in date_trades:
        side = str(trade['Side']).strip().upper()
        entry_ts = trade['Entry_Time']
        signal_exit_ts = trade['Exit_Time']
        futures_entry_price = float(trade['Fut_Entry_Open'])

        fut_candles = fut_slice[fut_slice['datetime'] >= entry_ts]
        if fut_candles.empty:
            continue

        fut_exit_ts, fut_exit_price, fut_exit_reason = simulate_futures_exit(
            side, futures_entry_price, fut_candles, signal_exit_ts
        )

        if side.upper() == 'BUY':
            fut_pnl = fut_exit_price - futures_entry_price
        else:
            fut_pnl = futures_entry_price - fut_exit_price

        hedge_entry = hedge_exit = hedge_pnl = np.nan
        hedge_ticker = None
        hedge_strike = None
        hedge_expiry = None
        hedge_type = None

        if day_df is not None:
            hedge_ticker, hedge_strike, hedge_expiry, hedge_type = resolve_hedge_ticker(
                entry_ts, side, futures_entry_price, unique_tickers
            )
            if hedge_ticker:
                hedge_entry, hedge_exit, hedge_pnl = compute_option_pnl(
                    hedge_ticker, entry_ts, fut_exit_ts
                )

        total_pnl = fut_pnl
        if not pd.isna(hedge_pnl):
            total_pnl += hedge_pnl

        rows.append({
            'Trade_Number': trade.get('orig_idx', 0) + 1,
            'Side': side,
            'Entry_Time': entry_ts,
            'Futures_Entry_Price': futures_entry_price,
            'Signal_Exit_Time': signal_exit_ts,
            'Futures_Exit_Time': fut_exit_ts,
            'Futures_Exit_Price': fut_exit_price,
            'Futures_Exit_Reason': fut_exit_reason,
            'Futures_PnL': fut_pnl,
            'Hedge_Type': hedge_type,
            'Hedge_Ticker': hedge_ticker,
            'Hedge_Strike': hedge_strike,
            'Hedge_Expiry': hedge_expiry.strftime('%Y-%m-%d') if hedge_expiry else None,
            'Hedge_Entry_Price': hedge_entry,
            'Hedge_Exit_Price': hedge_exit,
            'Hedge_PnL': hedge_pnl,
            'Total_PnL': total_pnl,
            'Original_Trade_Win': trade['Win'],
            'Original_Trade_PnL': trade['PnL_Points'],
        })

    return rows

# ================= MAIN BACKTEST =================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fut_1min = load_futures_1min(FUTURES_1MIN_FILE)
    trades = load_futures_trades(FUTURES_TRADES_FILE)
    trades['orig_idx'] = trades.index

    # Group by entry date
    trades_by_date = {}
    for _, row in trades.iterrows():
        d = row['Entry_Time'].date()
        trades_by_date.setdefault(d, []).append(row.to_dict())

    print(f"[INFO] Processing trades across {len(trades_by_date)} distinct dates...")

    all_rows = []
    date_list = list(trades_by_date.items())

    # Use parallel workers to load/process each date's data
    max_workers = min(16, (os.cpu_count() or 4))
    print(f"[INFO] Using {max_workers} worker threads for date-wise processing.")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_single_date, dt, dt_trades, fut_1min): dt
            for dt, dt_trades in date_list
        }
        for fut in concurrent.futures.as_completed(futures):
            dt = futures[fut]
            try:
                res = fut.result()
                all_rows.extend(res)
                print(f"[DONE] {dt}: {len(res)} trades processed")
            except Exception as e:
                print(f"[ERROR] {dt}: {e}")

    results_df = pd.DataFrame(all_rows)
    # Restore original trade order
    results_df = results_df.sort_values('Trade_Number').reset_index(drop=True)

    try:
        results_df.to_csv(OUTPUT_CSV, index=False)
        out_csv = OUTPUT_CSV
    except PermissionError:
        out_csv = OUTPUT_CSV.replace('.csv', '_v2.csv')
        print(f"[WARNING] Could not write {OUTPUT_CSV} (file open?). Saving to {out_csv}")
        results_df.to_csv(out_csv, index=False)

    try:
        with pd.ExcelWriter(OUTPUT_XLSX, engine='xlsxwriter') as writer:
            results_df.to_excel(writer, sheet_name='Hedge_Trades', index=False)
            workbook = writer.book
            worksheet = writer.sheets['Hedge_Trades']
            header_format = workbook.add_format({'bold': True, 'bg_color': '#D7E4BC', 'border': 1, 'align': 'center'})
            for col_num, value in enumerate(results_df.columns.values):
                worksheet.write(0, col_num, value, header_format)
                max_len = max(results_df[value].astype(str).map(len).max(), len(value)) + 2
                worksheet.set_column(col_num, col_num, min(max_len, 45))
        out_xlsx = OUTPUT_XLSX
    except PermissionError:
        out_xlsx = OUTPUT_XLSX.replace('.xlsx', '_v2.xlsx')
        print(f"[WARNING] Could not write {OUTPUT_XLSX} (file open?). Saving to {out_xlsx}")
        with pd.ExcelWriter(out_xlsx, engine='xlsxwriter') as writer:
            results_df.to_excel(writer, sheet_name='Hedge_Trades', index=False)
            workbook = writer.book
            worksheet = writer.sheets['Hedge_Trades']
            header_format = workbook.add_format({'bold': True, 'bg_color': '#D7E4BC', 'border': 1, 'align': 'center'})
            for col_num, value in enumerate(results_df.columns.values):
                worksheet.write(0, col_num, value, header_format)
                max_len = max(results_df[value].astype(str).map(len).max(), len(value)) + 2
                worksheet.set_column(col_num, col_num, min(max_len, 45))

    total = len(results_df)
    wins = int((results_df['Total_PnL'] > 0).sum())
    losses = int((results_df['Total_PnL'] < 0).sum())
    breakeven = total - wins - losses
    win_rate = (wins / total * 100) if total else 0.0
    gross_profit = results_df.loc[results_df['Total_PnL'] > 0, 'Total_PnL'].sum()
    gross_loss = results_df.loc[results_df['Total_PnL'] < 0, 'Total_PnL'].sum()
    net_pnl = results_df['Total_PnL'].sum()
    avg_win = results_df.loc[results_df['Total_PnL'] > 0, 'Total_PnL'].mean() if wins else 0.0
    avg_loss = results_df.loc[results_df['Total_PnL'] < 0, 'Total_PnL'].mean() if losses else 0.0
    realized_rr = abs(avg_win / avg_loss) if avg_loss != 0 else 0.0
    profit_factor = abs(gross_profit / gross_loss) if gross_loss != 0 else 0.0

    exit_counts = results_df['Futures_Exit_Reason'].value_counts().to_dict()
    fut_wins = int((results_df['Futures_PnL'] > 0).sum())
    fut_win_rate = (fut_wins / total * 100) if total else 0.0

    summary_lines = [
        "FUTURES + OPTION HEDGE BACKTEST SUMMARY",
        "========================================",
        "Configuration: Config1 240M HTF / 30M Entry",
        f"Futures TP: +/- {FUT_TP_PCT*100:.2f}%  |  Futures SL: +/- {FUT_SL_PCT*100:.2f}%",
        f"Hedge strike offset: {STRIKE_OFFSET} points from base 50-strike",
        f"Total processed trades: {total}",
        "",
        "COMBINED (FUTURES + HEDGE) RESULTS",
        f"  Total net P&L (points): {net_pnl:.2f}",
        f"  Win rate: {win_rate:.2f}%  ({wins} wins / {losses} losses / {breakeven} breakeven)",
        f"  Average win: {avg_win:.2f}  |  Average loss: {avg_loss:.2f}",
        f"  Realized RR: {realized_rr:.3f}",
        f"  Profit factor: {profit_factor:.3f}",
        f"  Gross profit: {gross_profit:.2f}  |  Gross loss: {gross_loss:.2f}",
        "",
        "FUTURES LEG ONLY",
        f"  Futures win rate: {fut_win_rate:.2f}%  ({fut_wins} wins)",
        f"  Futures gross P&L: {results_df['Futures_PnL'].sum():.2f}",
        f"  Hedge gross P&L: {results_df['Hedge_PnL'].sum():.2f}",
        "",
        "EXIT REASON BREAKDOWN",
    ]
    for reason, cnt in exit_counts.items():
        summary_lines.append(f"  {reason}: {cnt}")

    summary_text = "\n".join(summary_lines)
    with open(SUMMARY_TXT, 'w') as f:
        f.write(summary_text)

    print("\n" + summary_text)
    print(f"\n[SUCCESS] CSV: {out_csv}")
    print(f"[SUCCESS] Excel: {out_xlsx}")
    print(f"[SUCCESS] Summary: {SUMMARY_TXT}")

if __name__ == "__main__":
    main()
