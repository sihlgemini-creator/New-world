import pandas as pd
import numpy as np
import os
import glob
import sys
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

def enrich_trades():
    # Use command line argument if passed, else fallback to default path
    if len(sys.argv) > 1:
        excel_path = sys.argv[1]
        base_name = os.path.splitext(os.path.basename(excel_path))[0]
        output_dir = os.path.dirname(os.path.abspath(excel_path))
        output_path = os.path.join(output_dir, f"{base_name}_enriched.xlsx")
    else:
        excel_path = r"C:\Users\dev00\Downloads\rolling trdaes.xlsx"
        output_path = r"C:\Users\dev00\Downloads\rolling trdaes_enriched.xlsx"

    # Adjusted to point to the local Data directory in the workspace
    parquet_dir = r"D:\AI screener\output_converted\5m"
    debug_replays_dir = os.path.join(parquet_dir, "debug_replays")
    
    os.makedirs(debug_replays_dir, exist_ok=True)

    print(f"Loading trades from {excel_path}...")
    df_trades = pd.read_excel(excel_path)
    
    # Normalize columns to handle both 'Stock' and 'Symbol' headers
    had_stock = False
    if 'Stock' in df_trades.columns and 'Symbol' not in df_trades.columns:
        df_trades.rename(columns={'Stock': 'Symbol'}, inplace=True)
        had_stock = True
        
    # Ensure times are parsed as datetimes
    df_trades['Entry Time'] = pd.to_datetime(df_trades['Entry Time'])
    df_trades['Exit Time'] = pd.to_datetime(df_trades['Exit Time'])
    
    # Define the cleaned new columns in order
    new_cols_ordered = [
        'SL Price',
        'Original TP Price',
        'TP1 Price',
        'TP2 Price',
        'TP1 Hit',
        'TP1 Hit Time',
        'TP2 Hit',
        'TP2 Hit Time',
        'SL Hit',
        'SL Hit Time',
        'First Event',
        'Final Exit Type',
        'TP1 Exit Price',
        'TP2 Exit Price',
        'SL Exit Price',
        'Final Exit Price',
        'Realized RNR',
        'Highest Price Before Close',
        'Lowest Price Before Close',
        'Maximum Favorable Excursion %',
        'Maximum Adverse Excursion %',
        'Trade Duration'
    ]
    
    # Initialize all new columns
    for col in new_cols_ordered:
        if 'Time' in col:
            df_trades[col] = pd.NaT
        elif col in ['TP1 Hit', 'TP2 Hit', 'SL Hit', 'First Event', 'Final Exit Type']:
            df_trades[col] = "None"
        else:
            df_trades[col] = np.nan

    # To accumulate mismatches
    replay_errors = []
    processed_trades_count = 0
    
    # Group trades by Symbol to load each parquet file only once
    grouped = df_trades.groupby('Symbol')
    total_symbols = len(grouped)
    print(f"Total unique symbols to process: {total_symbols}")
    
    missing_symbols = []
    
    for i, (symbol, group_df) in enumerate(grouped, 1):
        if i % 50 == 0 or i == total_symbols:
            print(f"Processing symbol {i}/{total_symbols}: {symbol}...")
        
        # Locate parquet file
        pq_path = os.path.join(parquet_dir, f"{symbol}_5m.parquet")
        if not os.path.exists(pq_path):
            pq_path_alt = os.path.join(parquet_dir, f"{symbol.replace('-', '_')}_5m.parquet")
            if os.path.exists(pq_path_alt):
                pq_path = pq_path_alt
            else:
                missing_symbols.append(symbol)
                continue
        
        try:
            df_stock = pd.read_parquet(pq_path)
            if 'Datetime' in df_stock.index.names:
                df_stock = df_stock.reset_index()
            if 'Datetime' in df_stock.columns:
                df_stock.rename(columns={'Datetime': 'date'}, inplace=True)
            df_stock.columns = [c.lower() for c in df_stock.columns]
            df_stock['date'] = pd.to_datetime(df_stock['date'])
            df_stock = df_stock.sort_values('date').reset_index(drop=True)
        except Exception as e:
            print(f"Error loading {pq_path}: {e}")
            continue
            
        for idx, row in group_df.iterrows():
            entry_time = row['Entry Time']
            entry_price = row['Entry Price']
            sl_pct = row['SL %']
            tp2_pct = row['TP %']
            tp1_pct = 0.45 * tp2_pct
            orig_outcome = row['Outcome']
            
            # Calculate SL and TP levels
            sl_price = entry_price * (1.0 - sl_pct / 100.0)
            tp1_price = entry_price * (1.0 + tp1_pct / 100.0)
            tp2_price = entry_price * (1.0 + tp2_pct / 100.0)
            
            # Slice stock data from Entry Time onwards (up to 2026-06-29)
            trade_data = df_stock[(df_stock['date'] >= entry_time) & (df_stock['date'] <= '2026-06-29 23:59:59')].copy()
            num_candles = len(trade_data)
            
            first_candle_time = trade_data['date'].min() if num_candles > 0 else pd.NaT
            last_candle_time = trade_data['date'].max() if num_candles > 0 else pd.NaT
            lowest_low_replay = float(trade_data['low'].min()) if num_candles > 0 else np.nan
            highest_high_replay = float(trade_data['high'].max()) if num_candles > 0 else np.nan
            
            if num_candles == 0:
                df_trades.at[idx, 'Final Exit Type'] = 'No TP / No SL'
                df_trades.at[idx, 'First Event'] = 'None'
                continue
            
            processed_trades_count += 1
            
            # Convert columns to lists/numpy arrays for massive speedup
            candle_dates = trade_data['date'].tolist()
            candle_highs = trade_data['high'].values
            candle_lows = trade_data['low'].values
            candle_opens = trade_data['open'].values
            candle_closes = trade_data['close'].values
            
            # State machine variables
            state = '100%_POSITION'
            tp1_hit = 'No'
            tp1_hit_time = pd.NaT
            tp2_hit = 'No'
            tp2_hit_time = pd.NaT
            sl_hit = 'No'
            sl_hit_time = pd.NaT
            first_event = 'None'
            final_exit_type = 'None'
            
            tp1_exit_price = np.nan
            tp2_exit_price = np.nan
            sl_exit_price = np.nan
            final_exit_price = np.nan
            
            max_high = -float('inf')
            min_low = float('inf')
            
            final_exit_time = pd.NaT
            replay_history = []
            
            # Iterate candle by candle using fast index access
            for idx_c in range(num_candles):
                candle_high = float(candle_highs[idx_c])
                candle_low = float(candle_lows[idx_c])
                candle_date = candle_dates[idx_c]
                
                max_high = max(max_high, candle_high)
                min_low = min(min_low, candle_low)
                
                action_taken = "Waiting"
                
                if state == '100%_POSITION':
                    # 1. Check SL (LOW <= SL Price)
                    if candle_low <= sl_price:
                        sl_hit = 'Yes'
                        sl_hit_time = candle_date
                        first_event = 'SL'
                        final_exit_type = 'SL Hit'
                        
                        sl_exit_price = sl_price
                        final_exit_price = sl_price
                        
                        state = 'CLOSED'
                        final_exit_time = candle_date
                        action_taken = "SL Hit"
                        
                    # 2. Check TP1 (HIGH >= TP1 Price)
                    elif candle_high >= tp1_price:
                        tp1_hit = 'Yes'
                        tp1_hit_time = candle_date
                        first_event = 'TP1'
                        tp1_exit_price = tp1_price
                        action_taken = "TP1 Hit"
                        
                        # Check if TP2 is also hit in the same candle
                        if candle_high >= tp2_price:
                            tp2_hit = 'Yes'
                            tp2_hit_time = candle_date
                            tp2_exit_price = tp2_price
                            final_exit_type = 'TP1 → TP2'
                            final_exit_price = (0.60 * tp1_price) + (0.40 * tp2_price)
                            state = 'CLOSED'
                            final_exit_time = candle_date
                            action_taken = "TP1 & TP2 Hit"
                        else:
                            state = '40%_POSITION'
                            
                elif state == '40%_POSITION':
                    # 1. Check SL (LOW <= SL Price)
                    if candle_low <= sl_price:
                        sl_hit = 'Yes'
                        sl_hit_time = candle_date
                        sl_exit_price = sl_price
                        final_exit_type = 'TP1 → SL'
                        final_exit_price = (0.60 * tp1_price) + (0.40 * sl_price)
                        state = 'CLOSED'
                        final_exit_time = candle_date
                        action_taken = "SL Hit"
                        
                    # 2. Check TP2 (HIGH >= TP2 Price)
                    elif candle_high >= tp2_price:
                        tp2_hit = 'Yes'
                        tp2_hit_time = candle_date
                        tp2_exit_price = tp2_price
                        final_exit_type = 'TP1 → TP2'
                        final_exit_price = (0.60 * tp1_price) + (0.40 * tp2_price)
                        state = 'CLOSED'
                        final_exit_time = candle_date
                        action_taken = "TP2 Hit"
                
                replay_history.append({
                    'Minute Time': candle_date,
                    'Open': float(candle_opens[idx_c]),
                    'High': candle_high,
                    'Low': candle_low,
                    'Close': float(candle_closes[idx_c]),
                    'SL Price': sl_price,
                    'TP1 Price': tp1_price,
                    'TP2 Price': tp2_price,
                    'Current State': state,
                    'Action': action_taken
                })
                
                if state == 'CLOSED':
                    break
            
            # If trade is still open at the end of the 10,000 candle limit
            if state != 'CLOSED':
                close_exit = float(candle_closes[-1])
                final_exit_time = candle_dates[-1]
                
                if state == '100%_POSITION':
                    final_exit_type = 'Timeout'
                    first_event = 'None'
                    final_exit_price = close_exit
                elif state == '40%_POSITION':
                    final_exit_type = 'TP1' # Had TP1, but timed out before TP2 or SL
                    final_exit_price = tp1_price
                
                state = 'CLOSED'
                
                replay_history.append({
                    'Minute Time': final_exit_time,
                    'Open': float(candle_opens[-1]),
                    'High': float(candle_highs[-1]),
                    'Low': float(candle_lows[-1]),
                    'Close': close_exit,
                    'SL Price': sl_price,
                    'TP1 Price': tp1_price,
                    'TP2 Price': tp2_price,
                    'Current State': 'CLOSED',
                    'Action': 'Timeout Close'
                })
            
            # Determine Final Exit Price based on the rules
            close_exit = float(candle_closes[-1])
            if final_exit_type == 'SL Hit':
                final_exit_price = sl_price
            elif final_exit_type == 'TP1 → TP2':
                final_exit_price = (0.60 * tp1_price) + (0.40 * tp2_price)
            elif final_exit_type == 'TP1 → SL':
                final_exit_price = (0.60 * tp1_price) + (0.40 * sl_price)
            elif final_exit_type == 'TP1':
                final_exit_price = (0.60 * tp1_price) + (0.40 * close_exit)
            elif final_exit_type in ['Timeout', 'No TP / No SL']:
                final_exit_price = close_exit
            else:
                final_exit_price = close_exit

            # Excursions
            mfe_pct = ((max_high - entry_price) / entry_price) * 100.0
            mae_pct = ((entry_price - min_low) / entry_price) * 100.0
            
            # Duration
            trade_duration = (final_exit_time - entry_time).total_seconds() / 60.0
            
            # Realized RNR
            risk = entry_price - sl_price
            reward = final_exit_price - entry_price
            realized_rnr = round(reward / risk, 4) if risk != 0 else np.nan
            
            # Write to DataFrame
            df_trades.at[idx, 'SL Price'] = sl_price
            df_trades.at[idx, 'Original TP Price'] = tp2_price
            df_trades.at[idx, 'TP1 Price'] = tp1_price
            df_trades.at[idx, 'TP2 Price'] = tp2_price
            df_trades.at[idx, 'TP1 Hit'] = tp1_hit
            df_trades.at[idx, 'TP1 Hit Time'] = tp1_hit_time
            df_trades.at[idx, 'TP2 Hit'] = tp2_hit
            df_trades.at[idx, 'TP2 Hit Time'] = tp2_hit_time
            df_trades.at[idx, 'SL Hit'] = sl_hit
            df_trades.at[idx, 'SL Hit Time'] = sl_hit_time
            df_trades.at[idx, 'First Event'] = first_event
            df_trades.at[idx, 'Final Exit Type'] = final_exit_type
            df_trades.at[idx, 'TP1 Exit Price'] = tp1_exit_price
            df_trades.at[idx, 'TP2 Exit Price'] = tp2_exit_price
            df_trades.at[idx, 'SL Exit Price'] = sl_exit_price
            df_trades.at[idx, 'Final Exit Price'] = final_exit_price
            df_trades.at[idx, 'Realized RNR'] = realized_rnr
            df_trades.at[idx, 'Highest Price Before Close'] = max_high
            df_trades.at[idx, 'Lowest Price Before Close'] = min_low
            df_trades.at[idx, 'Maximum Favorable Excursion %'] = mfe_pct
            df_trades.at[idx, 'Maximum Adverse Excursion %'] = mae_pct
            df_trades.at[idx, 'Trade Duration'] = trade_duration

            # Check for mismatch (Ignore Timeout)
            is_mismatch = False
            reason = "Unknown"
            
            low_touched_sl = 'Yes' if lowest_low_replay <= sl_price else 'No'
            high_touched_tp1 = 'Yes' if highest_high_replay >= tp1_price else 'No'
            high_touched_tp2 = 'Yes' if highest_high_replay >= tp2_price else 'No'
            
            if final_exit_type not in ['Timeout', 'TP1']:
                if orig_outcome == 'SL Hit' and sl_hit == 'No':
                    is_mismatch = True
                    if lowest_low_replay <= sl_price:
                        reason = 'SL should have triggered'
                    else:
                        reason = 'Wrong replay window'
                elif orig_outcome == 'TP Hit' and tp1_hit == 'No':
                    is_mismatch = True
                    if highest_high_replay >= tp1_price:
                        reason = 'TP should have triggered'
                    else:
                        reason = 'Wrong replay window'
                
            if is_mismatch:
                replay_errors.append({
                    'Trade ID': idx,
                    'Stock': symbol,
                    'Timeframe': row['Timeframe'],
                    'Entry Time': entry_time,
                    'Exit Time': row['Exit Time'],
                    'Entry Price': entry_price,
                    'Exit Price': row['Exit Price'],
                    'Replay Exit Price': final_exit_price,
                    'Original Outcome': orig_outcome,
                    'Replay Outcome': 'SL Hit' if sl_hit == 'Yes' else ('TP Hit' if tp1_hit == 'Yes' else 'No TP / No SL'),
                    'Replay Final Exit Type': final_exit_type,
                    'SL Price': sl_price,
                    'TP1 Price': tp1_price,
                    'TP2 Price': tp2_price,
                    'Number of 1-minute candles loaded': num_candles,
                    'First Candle Time': first_candle_time,
                    'Last Candle Time': last_candle_time,
                    'Lowest Low in replay window': lowest_low_replay,
                    'Highest High in replay window': highest_high_replay,
                    'Did Lowest Low <= SL ?': low_touched_sl,
                    'Did Highest High >= TP1 ?': high_touched_tp1,
                    'Did Highest High >= TP2 ?': high_touched_tp2,
                    'Reason for mismatch': reason
                })
                
                # Export the complete replay for this mismatch
                df_history = pd.DataFrame(replay_history)
                csv_filename = f"trade_{idx}_{symbol}.csv"
                df_history.to_csv(os.path.join(debug_replays_dir, csv_filename), index=False)

    print(f"\nSimulation complete. Missing symbols: {missing_symbols}")

    # Counts for Summary and Validation
    total_trades = len(df_trades)
    sl_count = int((df_trades['Final Exit Type'] == 'SL Hit').sum())
    tp1_count = int((df_trades['TP1 Hit'] == 'Yes').sum())
    tp2_count = int((df_trades['Final Exit Type'] == 'TP1 → TP2').sum())
    tp1_sl_count = int((df_trades['Final Exit Type'] == 'TP1 → SL').sum())
    timeout_count = int((df_trades['Final Exit Type'] == 'Timeout').sum())
    
    avg_rnr = df_trades['Realized RNR'].mean()
    median_rnr = df_trades['Realized RNR'].median()
    max_rnr = df_trades['Realized RNR'].max()
    min_rnr = df_trades['Realized RNR'].min()
    avg_duration = df_trades['Trade Duration'].mean()

    # Generate Summary Metrics DataFrame
    summary_data = {
        'Metric': [
            'Total Trades',
            'Processed Trades',
            'SL Count',
            'TP1 Count',
            'TP2 Count',
            'TP1 → SL Count',
            'Timeout Count',
            'Average Realized RNR',
            'Median Realized RNR',
            'Maximum RNR',
            'Minimum RNR',
            'Average Trade Duration'
        ],
        'Value': [
            total_trades,
            processed_trades_count,
            sl_count,
            tp1_count,
            tp2_count,
            tp1_sl_count,
            timeout_count,
            avg_rnr,
            median_rnr,
            max_rnr,
            min_rnr,
            avg_duration
        ]
    }
    df_summary = pd.DataFrame(summary_data)

    # Replay Validation Sheet Counts
    orig_sl_count = int((df_trades['Outcome'] == 'SL Hit').sum())
    orig_tp_count = int((df_trades['Outcome'] == 'TP Hit').sum())
    replay_sl_count = int((df_trades['SL Hit'] == 'Yes').sum())
    replay_tp_count = int((df_trades['TP1 Hit'] == 'Yes').sum())
    no_tp_no_sl_count = int((df_trades['Final Exit Type'] == 'No TP / No SL').sum())
    tp1_only_count = int((df_trades['Final Exit Type'] == 'TP1').sum())

    df_validation = pd.DataFrame({
        'Metric': [
            'Total Trades',
            'Original Trades',
            'Replay Trades',
            'Original SL Count',
            'Replay SL Count',
            'Original TP Count',
            'Replay TP Count',
            'No TP / No SL Count',
            'TP1 Only Count',
            'TP1 → SL Count',
            'TP1 → TP2 Count',
            'SL Hit Type Count'
        ],
        'Value': [
            total_trades,
            total_trades,
            total_trades,
            orig_sl_count,
            replay_sl_count,
            orig_tp_count,
            replay_tp_count,
            no_tp_no_sl_count,
            tp1_only_count,
            tp1_sl_count,
            tp2_count,
            sl_count
        ]
    })

    # Save to Excel using openpyxl
    print(f"Saving enriched workbook to {output_path}...")
    
    df_errors = pd.DataFrame(replay_errors)
    
    if had_stock:
        df_trades.rename(columns={'Symbol': 'Stock'}, inplace=True)
        
    try:
        writer = pd.ExcelWriter(output_path, engine='openpyxl')
        df_trades.to_excel(writer, sheet_name='Sheet1', index=False)
        df_summary.to_excel(writer, sheet_name='TP Analysis Summary', index=False)
        df_errors.to_excel(writer, sheet_name='Replay Errors', index=False)
        df_validation.to_excel(writer, sheet_name='Replay Validation', index=False)
        writer.close()
    except PermissionError:
        output_path = output_path.replace(".xlsx", "_fallback.xlsx")
        print(f"\n[WARNING] Permission denied on the primary file. Saving instead to: {output_path}")
        writer = pd.ExcelWriter(output_path, engine='openpyxl')
        df_trades.to_excel(writer, sheet_name='Sheet1', index=False)
        df_summary.to_excel(writer, sheet_name='TP Analysis Summary', index=False)
        df_errors.to_excel(writer, sheet_name='Replay Errors', index=False)
        df_validation.to_excel(writer, sheet_name='Replay Validation', index=False)
        writer.close()

    # Style the Excel Sheet
    wb = load_workbook(output_path)
    
    # Color palette
    navy_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    light_blue_fill = PatternFill(start_color="F0F4F8", end_color="F0F4F8", fill_type="solid")
    white_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    bold_font = Font(name="Calibri", size=11, bold=True)
    regular_font = Font(name="Calibri", size=11)
    
    thin_side = Side(border_style="thin", color="D0D5DD")
    thin_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    double_bottom = Border(bottom=Side(border_style="double", color="1B365D"), top=Side(border_style="thin", color="D0D5DD"))
    
    # Format all sheets
    for ws_name in wb.sheetnames:
        ws = wb[ws_name]
        ws.views.sheetView[0].showGridLines = True
        
        # Format Headers
        for col_idx in range(1, ws.max_column + 1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = navy_fill
            cell.font = white_font
            cell.alignment = Alignment(horizontal="center" if ws_name not in ['TP Analysis Summary', 'Replay Validation', 'Replay Errors'] else "left", vertical="center", wrap_text=True)
            
        # Auto-fit columns
        for col in ws.columns:
            col_letter = get_column_letter(col[0].column)
            max_len = 0
            for cell in col:
                if isinstance(cell.value, pd.Timestamp):
                    cell.number_format = 'yyyy-mm-dd hh:mm'
                elif isinstance(cell.value, float) and cell.row > 1:
                    cell.number_format = '0.00'
                max_len = max(max_len, len(str(cell.value or '')))
            ws.column_dimensions[col_letter].width = max(max_len + 3, 12)
            
    # Specific styling for TP Analysis Summary and Replay Validation
    for ws_name in ['TP Analysis Summary', 'Replay Validation']:
        ws = wb[ws_name]
        ws.column_dimensions['A'].width = 35
        ws.column_dimensions['B'].width = 20
        for row_idx in range(2, ws.max_row + 1):
            metric_cell = ws.cell(row=row_idx, column=1)
            val_cell = ws.cell(row=row_idx, column=2)
            metric_cell.font = regular_font
            val_cell.font = bold_font
            metric_cell.border = thin_border
            val_cell.border = thin_border
            if row_idx % 2 == 0:
                metric_cell.fill = light_blue_fill
                val_cell.fill = light_blue_fill
            
            metric_name = str(metric_cell.value)
            if "Count" in metric_name or "Total" in metric_name or "Trades" in metric_name:
                val_cell.number_format = '#,##0'
                val_cell.alignment = Alignment(horizontal="right")
            elif "RNR" in metric_name:
                val_cell.number_format = '0.0000'
                val_cell.alignment = Alignment(horizontal="right")
            elif "Duration" in metric_name:
                val_cell.number_format = '0.0" mins"'
                val_cell.alignment = Alignment(horizontal="right")
                
        # Double bottom line
        for col_idx in range(1, ws.max_column + 1):
            ws.cell(row=ws.max_row, column=col_idx).border = double_bottom

    wb.save(output_path)
    print("Workbook styled and saved successfully!")
    
    # Print the final validation report
    mismatches = len(replay_errors)
    mismatch_pct = (mismatches / total_trades) * 100 if total_trades > 0 else 0
    print(f"\n========================================")
    print(f"Original SL Count: {orig_sl_count}")
    print(f"Replay SL Count: {replay_sl_count}")
    print(f"Mismatch Count: {mismatches}")
    print(f"Mismatch %: {mismatch_pct:.2f}%")
    print(f"========================================")

if __name__ == "__main__":
    enrich_trades()