import os
import logging
import argparse
import datetime
import json
import pandas as pd
from typing import List
from engine.config import load_config
from engine.strategy_engine import StrategyEngine
from engine.logger import setup_logger, get_logger

# Set up logging (console & file)
setup_logger(log_level=10)  # DEBUG level for detailed diagnostic info
logger = get_logger()

def parse_date(date_str: str) -> datetime.date:
    try:
        return datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid date format: {date_str}. Use YYYY-MM-DD.")

def main():
    parser = argparse.ArgumentParser(description="Institutional Options Strategy Entry Engine (Part 1)")
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.yaml", 
        help="Path to the YAML configuration file (default: config.yaml)"
    )
    parser.add_argument(
        "--date", 
        type=parse_date, 
        help="Run strategy entry selection for a single date (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Scan and execute strategy entry selection for all dates in 2019-2026"
    )
    parser.add_argument(
        "--demo", 
        action="store_true", 
        help="Run a demo execution on a pre-selected list of weekly expiry dates in August 2024"
    )
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="output", 
        help="Directory to save execution output logs and excel summaries"
    )
    
    args = parser.parse_args()
    
    # 1. Load Config
    config_path = args.config
    if not os.path.exists(config_path):
        # check if it is in the script directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, args.config)
        
    config = load_config(config_path)
    logger.info(f"Loaded strategy configuration for index: {config.symbol}")
    
    # 2. Instantiate Strategy Engine
    engine = StrategyEngine(config)
    
    # 3. Determine run dates
    run_dates: List[datetime.date] = []
    if args.date:
        run_dates.append(args.date)
    elif args.all:
        logger.info(f"Scanning all option dates under: {config.options_data_root}...")
        import re
        rx = re.compile(r'GFDLNFO_(OPTIONS|BACKADJUSTED)_(\d{2})(\d{2})(\d{4})\.csv', re.IGNORECASE)
        dates = []
        for root, _, files in os.walk(config.options_data_root):
            for file in files:
                m = rx.match(file)
                if m:
                    try:
                        day = int(m.group(2))
                        month = int(m.group(3))
                        year = int(m.group(4))
                        if 2019 <= year <= 2026:
                            dates.append(datetime.date(year, month, day))
                    except ValueError:
                        pass
        run_dates = sorted(list(set(dates)))
        logger.info(f"Found {len(run_dates)} unique option dates in directory between 2019 and 2026.")
    elif args.demo:
        logger.info("Demo mode active. Selecting 0DTE weekly expiry dates in August 2024.")
        run_dates = [
            datetime.date(2024, 8, 1),
            datetime.date(2024, 8, 8),
            datetime.date(2024, 8, 14), # Wed expiry (holiday roll)
            datetime.date(2024, 8, 22),
            datetime.date(2024, 8, 29)
        ]
    else:
        # Default fallback to run a demo date if nothing is specified
        logger.info("No execution date specified. Defaulting to demo mode with 0DTE expiry dates in August 2024.")
        run_dates = [
            datetime.date(2024, 8, 1),
            datetime.date(2024, 8, 8),
            datetime.date(2024, 8, 14),
            datetime.date(2024, 8, 22),
            datetime.date(2024, 8, 29)
        ]

    # 4. Execute Entry Selection
    results = []
    
    for idx, run_date in enumerate(run_dates):
        try:
            if args.all:
                # Use warning level for strategy logs to prevent stdout flooding on 2000 runs
                if idx == 0:
                    logger.info("Reducing logger level to WARNING to prevent console spam during batch run...")
                    for handler in logger.handlers:
                        handler.setLevel(logging.WARNING)
                if (idx + 1) % 50 == 0 or idx == 0 or idx == len(run_dates) - 1:
                    print(f"[{idx+1}/{len(run_dates)}] Processing date: {run_date}...")
            state = engine.execute_entry(run_date)
            
            # Format leg outputs
            ce_leg_info = "N/A"
            pe_leg_info = "N/A"
            ce_premium = 0.0
            pe_premium = 0.0
            ce_strike = 0.0
            pe_strike = 0.0
            
            for leg in state.legs:
                if leg.option_type == "CE":
                    ce_leg_info = f"{leg.ticker} (Strike: {leg.strike}, Premium: {leg.entry_premium:.2f})"
                    ce_premium = leg.entry_premium
                    ce_strike = leg.strike
                elif leg.option_type == "PE":
                    pe_leg_info = f"{leg.ticker} (Strike: {leg.strike}, Premium: {leg.entry_premium:.2f})"
                    pe_premium = leg.entry_premium
                    pe_strike = leg.strike
                    
            res_summary = {
                "Date": run_date.strftime("%Y-%m-%d"),
                "Status": state.status,
                "Spot Price": state.spot_price if state.spot_price else "N/A",
                "Expiry Date": state.expiry_date.strftime("%Y-%m-%d") if state.expiry_date else "N/A",
                "CE Leg Selected": ce_leg_info,
                "PE Leg Selected": pe_leg_info,
                "CE Strike": ce_strike if ce_strike > 0 else None,
                "CE Premium": ce_premium if ce_premium > 0 else None,
                "PE Strike": pe_strike if pe_strike > 0 else None,
                "PE Premium": pe_premium if pe_premium > 0 else None,
                "Total Premium": (ce_premium + pe_premium) if (ce_premium + pe_premium) > 0 else None
            }
            results.append((state, res_summary))
            
            # Print execution details
            logger.info(f"Result for Date {run_date}: Status={state.status} | Spot={state.spot_price} | Expiry={res_summary['Expiry Date']}")
            if state.status == "INITIALIZED":
                logger.info(f"  CE Leg: {ce_leg_info}")
                logger.info(f"  PE Leg: {pe_leg_info}")
            
        except Exception as e:
            logger.exception(f"Unhandled exception running engine on {run_date}: {e}")

    # 5. Output Reporting & Summarization
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save detailed JSON log of the strategy states
    json_output_path = os.path.join(args.output_dir, "execution_states.json")
    serializable_states = []
    for state, _ in results:
        # Convert state object to dict
        state_dict = {
            "entry_date": state.entry_date.strftime("%Y-%m-%d"),
            "entry_time": state.entry_time.strftime("%H:%M:%S"),
            "spot_price": state.spot_price,
            "expiry_date": state.expiry_date.strftime("%Y-%m-%d") if state.expiry_date else None,
            "status": state.status,
            "validation_logs": state.validation_logs,
            "legs": [
                {
                    "leg_id": leg.leg_id,
                    "position_type": leg.position_type.value,
                    "option_type": leg.option_type.value,
                    "lots": leg.lots,
                    "strike": leg.strike,
                    "ticker": leg.ticker,
                    "entry_premium": leg.entry_premium,
                    "expiry_date": leg.expiry_date.strftime("%Y-%m-%d"),
                    "metadata": leg.metadata
                }
                for leg in state.legs
            ],
            "metadata": state.metadata
        }
        serializable_states.append(state_dict)
        
    with open(json_output_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_states, f, indent=4)
    logger.info(f"Saved detailed JSON state objects to: {json_output_path}")

    # Save summary table as Excel
    summary_rows = [res for _, res in results]
    df_summary = pd.DataFrame(summary_rows)
    
    excel_path = os.path.join(args.output_dir, "entry_selection_summary.xlsx")
    try:
        # Save summary using pandas excel writer
        with pd.ExcelWriter(excel_path, engine='xlsxwriter') as writer:
            df_summary.to_excel(writer, sheet_name="Entry_Selection", index=False)
            
            # Format sheet nicely
            workbook = writer.book
            worksheet = writer.sheets["Entry_Selection"]
            header_format = workbook.add_format({
                'bold': True,
                'bg_color': '#1F497D',
                'font_color': 'white',
                'border': 1,
                'align': 'center',
                'valign': 'vcenter'
            })
            cell_format = workbook.add_format({
                'border': 1,
                'align': 'center'
            })
            
            # Write headers with formatting
            for col_num, value in enumerate(df_summary.columns.values):
                worksheet.write(0, col_num, value, header_format)
                
            # Autofit column widths
            for i, col in enumerate(df_summary.columns):
                val_lens = [len(str(val)) for val in df_summary[col] if pd.notna(val)]
                max_len = max(val_lens + [len(col)]) + 3
                worksheet.set_column(i, i, max_len, cell_format)
                
        # Restore logger levels for final summaries
        if args.all:
            for handler in logger.handlers:
                handler.setLevel(logging.INFO)
                
        logger.info(f"Saved Excel summary report to: {excel_path}")
    except Exception as e:
        logger.error(f"Failed to write Excel summary report: {e}")

    # Print final console summary (filtering out skipped dates to avoid overflow)
    df_console = df_summary
    if args.all and not df_summary.empty:
        df_console = df_summary[df_summary["Status"] != "SKIPPED_NOT_EXPIRY"]

    print("\n" + "="*80)
    print(f"ENTRY CONTRACT SELECTION SUMMARY REPORT (Showing {len(df_console)} of {len(df_summary)} days)")
    print("="*80)
    print(df_console.to_string(index=False))
    print("="*80)
    print("Status codes guide:")
    print("  INITIALIZED: Strategy legs selected and validated successfully.")
    print("  SKIPPED_NOT_EXPIRY: Date was skipped as it is not the resolved expiry day (0DTE check).")
    print("  FAILED_*: Entry setup failed due to specified lookup or data error.")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
