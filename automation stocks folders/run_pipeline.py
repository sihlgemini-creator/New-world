import os
import sys
import subprocess
import duckdb
import pandas as pd
from datetime import datetime
from tabulate import tabulate

def run_script(script_name, args=[], extra_env={}):
    cmd = [sys.executable, script_name] + args
    print("\n" + "="*80)
    print(f"  EXECUTING: {' '.join(cmd)}")
    print("="*80)
    
    # Merge current environment with script-specific parameters
    env = os.environ.copy()
    env.update(extra_env)
    
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        print(f"\n[Error] Script {script_name} failed with exit code {res.returncode}.")
        sys.exit(res.returncode)

def display_latest_valid_stocks():
    db_path = os.path.join("market_data", "live_regime.duckdb")
    if not os.path.exists(db_path):
        print(f"\n[Notice] No HMM regime database found at {db_path} yet.")
        return
        
    conn = None
    try:
        conn = duckdb.connect(db_path, read_only=True)
        # Check if table exists
        exists = conn.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'live_regime_results';").fetchone()[0]
        if not exists:
            print("\n[Notice] No regime results table found in database yet.")
            return
            
        # Get the latest scanner_signal_timestamp in the database
        latest_ts_row = conn.execute("SELECT MAX(scanner_signal_timestamp) FROM live_regime_results;").fetchone()
        latest_ts = latest_ts_row[0] if latest_ts_row else None
        
        if latest_ts is None:
            print("\n[Notice] No regime records found in the database yet.")
            return
            
        print("\n" + "="*80)
        print(f"  FINAL MARKOV REGIME FILTER RESULTS FOR CANDLE: {latest_ts}")
        print("="*80)
        
        # Query results for this latest candle
        query = """
            SELECT symbol, 
                   one_h_regime, one_h_confidence, 
                   four_h_regime, four_h_confidence, 
                   overall_regime, trade_grade, recommendation,
                   markov_execution_valid, markov_filter_failed_conditions
            FROM live_regime_results
            WHERE scanner_signal_timestamp = ?
            ORDER BY symbol;
        """
        res = conn.execute(query, [latest_ts]).fetchall()
        
        if not res:
            print("No candidates processed for this candle.")
            return
            
        # Separate into passed and failed
        passed_rows = []
        failed_rows = []
        
        for r in res:
            sym, o_reg, o_conf, f_reg, f_conf, ov_reg, grade, rec, valid, failed_conds = r
            o_conf_str = f"{o_conf:.2f}%" if o_conf is not None else "N/A"
            f_conf_str = f"{f_conf:.2f}%" if f_conf is not None else "N/A"
            
            row_data = [
                sym, 
                f"{o_reg} ({o_conf_str})", 
                f"{f_reg} ({f_conf_str})", 
                grade, 
                rec
            ]
            
            if valid:
                passed_rows.append(row_data)
            else:
                row_data.append(failed_conds if failed_conds else "REJECTED")
                failed_rows.append(row_data)
                
        headers = ["Symbol", "1H Regime (Conf)", "4H Regime (Conf)", "Grade", "Recommendation"]
        
        if passed_rows:
            print("\n[PASS] STOCKS THAT PASSED ALL MARKOV REGIME FILTERS (VALID FOR TRADING):")
            print(tabulate(passed_rows, headers=headers, tablefmt="grid"))
        else:
            print("\n[FAIL] NO STOCKS PASSED ALL MARKOV REGIME FILTERS FOR THIS CANDLE.")
            
        if failed_rows:
            print("\n[REJECTED] STOCKS REJECTED BY FILTERS:")
            fail_headers = headers + ["Failed Conditions"]
            print(tabulate(failed_rows, headers=fail_headers, tablefmt="simple"))
            
    except Exception as e:
        print(f"\n[Warning] Failed to read results from DuckDB: {e}")
    finally:
        if conn:
            conn.close()

def main():
    print("=" * 80)
    print("  NIFTY 500 STRATEGY PIPELINE RUNNER (SEQUENTIAL)")
    print("=" * 80)
    
    # 1. Fetch latest 15m candles to catch up data
    run_script("fetcher.py", ["--mode", "backfill"])
    
    # 2. Convert raw 15m to 4H candles
    run_script("converter.py")
    
    # 3. Run Volatility Scanner (Scan latest candle only and save to DB)
    run_script(
        os.path.join("codes", "chartink_volatility_scanner one time frame only 4hour.py"),
        extra_env={
            "SCAN_HISTORICAL": "False",
            "SCAN_DATE": "",
            "PERSIST_NON_LIVE_RESULTS": "True"
        }
    )
    
    # 4. Run HMM Regime Filters on Candidates
    run_script(
        os.path.join("codes", "live_markov_regime_engine.py"),
        extra_env={
            "MARKOV_RUN_MODE": "FORCE_LATEST",
            "PERSIST_NON_LIVE_RESULTS": "True"
        }
    )
    
    # 5. Output Summary Results
    display_latest_valid_stocks()
    print("\n" + "="*80)
    print("  PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print("="*80)

if __name__ == "__main__":
    main()
