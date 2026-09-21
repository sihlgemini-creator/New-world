"""
excel_report_writer.py
──────────────────────
Generates a styled, executive-ready Excel report for NIFTY Credit Spread Backtesting.
Sheets:
1. Summary_KPIs      – Key performance indicators, monthly/yearly matrices, exit statistics.
2. Trade_Log         – Complete trade-by-trade execution log.
3. Bar_Trace_Sample  – Sample 1-minute resolution trace logs.
"""

import os
import time
import logging
import pandas as pd
import numpy as np

logger = logging.getLogger("excel_report_writer")


def save_backtest_report(
    df_results: pd.DataFrame,
    kpis: dict,
    output_path: str,
    df_traces: pd.DataFrame = None
) -> None:
    """
    Saves backtest results into a multi-tab styled Excel workbook using xlsxwriter.
    """
    logger.info(f"Generating formatted backtest report at: {output_path}")

    # Ensure parent dir exists
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Retry loop for file lock safety
    for attempt in range(1, 6):
        try:
            with pd.ExcelWriter(output_path, engine='xlsxwriter') as writer:
                wb = writer.book

                # ── Custom Formatting Tokens ───────────────────────────────────
                title_fmt = wb.add_format({'bold': True, 'font_size': 16, 'font_color': '#FFFFFF', 'bg_color': '#1B365D', 'align': 'center', 'valign': 'vcenter'})
                subtitle_fmt = wb.add_format({'italic': True, 'font_size': 10, 'font_color': '#555555', 'align': 'left'})
                header_fmt = wb.add_format({'bold': True, 'font_size': 11, 'font_color': '#FFFFFF', 'bg_color': '#2C3E50', 'align': 'center', 'valign': 'vcenter', 'border': 1})
                
                kpi_label_fmt = wb.add_format({'bold': True, 'font_size': 10, 'font_color': '#333333', 'bg_color': '#EAECEE', 'border': 1})
                kpi_val_num_fmt = wb.add_format({'bold': True, 'font_size': 12, 'font_color': '#1B365D', 'bg_color': '#F2F4F4', 'border': 1, 'align': 'right', 'num_format': '₹#,##0.00'})
                kpi_val_pct_fmt = wb.add_format({'bold': True, 'font_size': 12, 'font_color': '#1B365D', 'bg_color': '#F2F4F4', 'border': 1, 'align': 'right', 'num_format': '0.0%'})
                kpi_val_int_fmt = wb.add_format({'bold': True, 'font_size': 12, 'font_color': '#1B365D', 'bg_color': '#F2F4F4', 'border': 1, 'align': 'right', 'num_format': '#,##0'})

                green_pnl_fmt = wb.add_format({'font_color': '#006100', 'bg_color': '#C6EFCE', 'bold': True, 'align': 'right', 'num_format': '₹#,##0.00', 'border': 1})
                red_pnl_fmt = wb.add_format({'font_color': '#9C0006', 'bg_color': '#FFC7CE', 'bold': True, 'align': 'right', 'num_format': '₹#,##0.00', 'border': 1})
                date_fmt = wb.add_format({'align': 'center', 'num_format': 'yyyy-mm-dd hh:mm', 'border': 1})
                text_center_fmt = wb.add_format({'align': 'center', 'border': 1})
                currency_fmt = wb.add_format({'align': 'right', 'num_format': '₹#,##0.00', 'border': 1})

                # ── SHEET 1: Summary_KPIs ───────────────────────────────────────
                ws_kpi = wb.add_worksheet('Summary_KPIs')
                ws_kpi.merge_range('A1:F1', 'NIFTY Credit Spread Backtest Engine – Performance Summary', title_fmt)
                ws_kpi.write('A2', f'Generated on {time.strftime("%Y-%m-%d %H:%M:%S")} | Dataset: 2021 - 2026', subtitle_fmt)

                ws_kpi.write('A4', 'Key Performance Indicator', header_fmt)
                ws_kpi.write('B4', 'Value', header_fmt)
                ws_kpi.set_column('A:A', 32)
                ws_kpi.set_column('B:B', 22)

                kpi_rows = [
                    ('Total Simulated Trades', kpis.get('valid_simulated_trades', 0), kpi_val_int_fmt),
                    ('Winning Trades', kpis.get('winning_trades', 0), kpi_val_int_fmt),
                    ('Losing Trades', kpis.get('losing_trades', 0), kpi_val_int_fmt),
                    ('Win Rate %', kpis.get('win_rate_percent', 0.0) / 100.0, kpi_val_pct_fmt),
                    ('Total Net Profit (₹)', kpis.get('total_net_pnl_rs', 0.0), kpi_val_num_fmt),
                    ('Total Gross Profit (₹)', kpis.get('total_gross_pnl_rs', 0.0), kpi_val_num_fmt),
                    ('Total Transaction Costs (₹)', kpis.get('total_transaction_costs_rs', 0.0), kpi_val_num_fmt),
                    ('Profit Factor', kpis.get('profit_factor', 0.0), kpi_val_num_fmt),
                    ('Average Trade Net P&L (₹)', kpis.get('avg_trade_net_pnl_rs', 0.0), kpi_val_num_fmt),
                    ('Max Single Winning Trade (₹)', kpis.get('max_single_win_rs', 0.0), kpi_val_num_fmt),
                    ('Max Single Losing Trade (₹)', kpis.get('max_single_loss_rs', 0.0), kpi_val_num_fmt),
                    ('Max Drawdown (₹)', kpis.get('max_drawdown_rs', 0.0), kpi_val_num_fmt),
                    ('TSL Activated Count', kpis.get('tsl_activated_count', 0), kpi_val_int_fmt),
                    ('TSL Activation Rate %', kpis.get('tsl_activation_rate_percent', 0.0) / 100.0, kpi_val_pct_fmt),
                ]

                for row_idx, (label, val, fmt) in enumerate(kpi_rows, start=4):
                    ws_kpi.write(row_idx, 0, label, kpi_label_fmt)
                    ws_kpi.write(row_idx, 1, val if not pd.isna(val) else 0.0, fmt)

                # Exit Reason Breakdown Table
                ws_kpi.write('D4', 'Exit Reason', header_fmt)
                ws_kpi.write('E4', 'Trade Count', header_fmt)
                ws_kpi.set_column('D:D', 35)
                ws_kpi.set_column('E:E', 18)

                exit_dict = kpis.get('exit_reasons_breakdown', {})
                for r_idx, (reason, count) in enumerate(exit_dict.items(), start=4):
                    ws_kpi.write(r_idx, 3, str(reason), kpi_label_fmt)
                    ws_kpi.write(r_idx, 4, count, kpi_val_int_fmt)

                # Yearly Breakdown Table
                if not df_results.empty:
                    df_results['Year'] = pd.to_datetime(df_results['confirmation_time']).dt.year
                    yearly = df_results.groupby('Year').agg(
                        Trades=('status', 'count'),
                        Net_PnL=('net_pnl', 'sum'),
                        Win_Rate=('net_pnl', lambda x: (x > 0).mean() * 100.0)
                    ).reset_index()

                    start_y_row = 20
                    ws_kpi.write(start_y_row, 0, 'Year', header_fmt)
                    ws_kpi.write(start_y_row, 1, 'Trades', header_fmt)
                    ws_kpi.write(start_y_row, 2, 'Net P&L (₹)', header_fmt)
                    ws_kpi.write(start_y_row, 3, 'Win Rate %', header_fmt)
                    ws_kpi.set_column('C:C', 20)

                    for y_idx, y_row in yearly.iterrows():
                        curr_r = start_y_row + 1 + y_idx
                        ws_kpi.write(curr_r, 0, int(y_row['Year']), text_center_fmt)
                        ws_kpi.write(curr_r, 1, int(y_row['Trades']), text_center_fmt)
                        ws_kpi.write(curr_r, 2, float(y_row['Net_PnL']), green_pnl_fmt if y_row['Net_PnL'] >= 0 else red_pnl_fmt)
                        ws_kpi.write(curr_r, 3, float(y_row['Win_Rate']) / 100.0, kpi_val_pct_fmt)

                # ── SHEET 2: Trade_Log ─────────────────────────────────────────
                df_results.to_excel(writer, sheet_name='Trade_Log', index=False)
                ws_log = writer.sheets['Trade_Log']

                # Format Trade Log Headers
                for col_idx, col_name in enumerate(df_results.columns):
                    ws_log.write(0, col_idx, col_name, header_fmt)

                # Set Column widths for Trade Log
                ws_log.set_column('A:A', 16) # trade_id
                ws_log.set_column('B:B', 18) # confirmation_time
                ws_log.set_column('C:C', 12) # signal_direction
                ws_log.set_column('D:D', 10) # option_type
                ws_log.set_column('E:E', 14) # selected_expiry
                ws_log.set_column('F:F', 14) # expiry_date
                ws_log.set_column('G:J', 14) # strikes & premiums
                ws_log.set_column('K:N', 16) # exit times & reasons
                ws_log.set_column('O:Z', 15) # PnL & TSL metrics

                # Format PnL columns with green/red
                pnl_col_idx = df_results.columns.get_loc('net_pnl') if 'net_pnl' in df_results.columns else -1
                if pnl_col_idx >= 0:
                    for row_idx, val in enumerate(df_results['net_pnl'], start=1):
                        pnl_val = float(val) if pd.notna(val) else 0.0
                        ws_log.write(row_idx, pnl_col_idx, pnl_val, green_pnl_fmt if pnl_val >= 0 else red_pnl_fmt)

                # ── SHEET 3: Bar_Trace_Sample ─────────────────────────────────
                if df_traces is not None and not df_traces.empty:
                    df_traces.head(2000).to_excel(writer, sheet_name='Bar_Trace_Sample', index=False)
                    ws_trace = writer.sheets['Bar_Trace_Sample']
                    for col_idx, col_name in enumerate(df_traces.columns):
                        ws_trace.write(0, col_idx, col_name, header_fmt)
                    ws_trace.set_column('A:Z', 16)

            break
        except Exception as exc:
            if attempt == 5:
                logger.error(f"Failed to write Excel report after retries: {exc}")
                # Fallback to plain pandas excel writer
                df_results.to_excel(output_path, sheet_name='Trade_Log', index=False)
            else:
                time.sleep(1)

    logger.info(f"Report written successfully to: {output_path}")
