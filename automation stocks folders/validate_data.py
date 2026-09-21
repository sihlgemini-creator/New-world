import os
import sys
import argparse
from pathlib import Path

# Add workspace directory to path to ensure data_validator package is importable
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_validator.config import ValidationConfig
from data_validator.engine import validate_dataset
from data_validator.reporter import generate_excel_report, generate_html_dashboard

def main():
    parser = argparse.ArgumentParser(description="Professional Institutional-Grade Market Data Integrity Validation Engine")
    parser.add_argument(
        "--config",
        help="Path to JSON validation configuration file."
    )
    parser.add_argument(
        "--source",
        choices=["parquet", "duckdb", "both"],
        help="Override data source to validate ('parquet', 'duckdb', or 'both')."
    )
    parser.add_argument(
        "--symbols",
        help="Comma-separated list of symbols to process (e.g. RELIANCE,TCS). If omitted, processes all available."
    )
    parser.add_argument(
        "--timeframes",
        help="Comma-separated list of timeframes to validate (e.g. 15m,4h)."
    )
    parser.add_argument(
        "--output-dir",
        help="Path to save validation reports."
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("  INSTITUTIONAL MARKET DATA INTEGRITY VALIDATION ENGINE")
    print("=" * 80)
    
    # Initialize config
    config_path = args.config if args.config else "validation_folders_config.json"
    config = ValidationConfig(config_path=config_path)
    
    # Command-line overrides
    if args.source:
        config.data_source = args.source
    if args.symbols:
        config.symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if args.timeframes:
        config.timeframes = [tf.strip() for tf in args.timeframes.split(",") if tf.strip()]
    if args.output_dir:
        config.output_dir = Path(args.output_dir).resolve()
        
    # Execute validation
    print(f"[CLI] Starting validation run...")
    results = validate_dataset(config)
    
    if not results:
        print("[Error] Validation failed to run. Check logs.")
        sys.exit(1)
        
    metrics = results["metrics"]
    data = results["data"]
    
    # Generate reports
    print(f"[CLI] Generating formatted Excel workbook report...")
    excel_path = generate_excel_report(results, config)
    print(f"[CLI] Generating interactive HTML dashboard...")
    html_path = generate_html_dashboard(results, config)
    
    print("\n" + "=" * 80)
    print("  AUDIT METRIC KPI SUMMARY")
    print("=" * 80)
    print(f"  Total Stocks Checked:        {metrics['Total Stocks']}")
    print(f"  Total Rows Checked:          {metrics['Rows Checked']:,}")
    print(f"  Total Rows Passed:           {metrics['Rows Passed']:,}")
    print(f"  Total Rows Failed:           {metrics['Rows Failed']:,}")
    print(f"  Overall Score:               {metrics['Overall Score']:.2f}%")
    print(f"  Global Quality Status:       {metrics['Dataset Status']}")
    print(f"  Excel Workbook Saved At:     {excel_path}")
    print(f"  HTML Dashboard Saved At:     {html_path}")
    print("=" * 80)
    
    # Calculate detailed error counts for checking institutional-grade success
    missing_cnt = len(data["missing"])
    dup_cnt = len(data["duplicates"])
    ts_err_cnt = len(data["order"]) + len(data["grid"])
    ohlc_err_cnt = len(data["ohlc"])
    vol_err_cnt = len(data["volume"])
    nan_err_cnt = len(data["nans"])
    comp_err_cnt = len(data["comparison"])
    gap_cnt = len(data["gaps"])
    
    has_critical_errors = (missing_cnt > 0 or dup_cnt > 0 or ts_err_cnt > 0 or ohlc_err_cnt > 0 or vol_err_cnt > 0 or nan_err_cnt > 0)
    
    if not has_critical_errors:
        # Standard institutional success print statement
        print("\nDATASET VERIFIED")
        print("No Missing Candle")
        print("No Duplicate Candle")
        print("No Timestamp Error")
        print("No OHLC Error")
        print("Dataset Ready For Institutional Model Training\n")
    else:
        print("\nDATASET INVALIDATED - DATA INTEGRITY FAILS AUDIT")
        print("Detailed Error Summary:")
        print(f"  - Missing Candles:           {missing_cnt}")
        print(f"  - Duplicate Candles:         {dup_cnt}")
        print(f"  - Timestamp Errors (Grid):   {ts_err_cnt}")
        print(f"  - OHLC Relationship Errors:  {ohlc_err_cnt}")
        print(f"  - Volume Anomalies:          {vol_err_cnt}")
        print(f"  - NaN / Null / Inf Errors:   {nan_err_cnt}")
        if comp_err_cnt > 0:
            print(f"  - DuckDB vs Parquet Mismatch: {comp_err_cnt}")
        print(f"  - Large gaps (> timeframe):  {gap_cnt}")
        print("\nPlease inspect the Excel workbook or HTML Dashboard for specific candle locations.\n")
        sys.exit(1)

if __name__ == "__main__":
    main()
