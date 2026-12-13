#!/usr/bin/env python3
"""
update_duckdb_cache_nov.py
--------------------------
Processes the 122 new 2026 signals (from 2026-10-22 to 2026-11-16) into
st_cache/signals_lookup_cache.pkl using duckdb_greeks/nifty_options_greeks_2026.duckdb.
Then runs:
1. build_best_setting_per_timeframe_trades_workbook.py
2. merge_hawkes_on_updated_best_settings.py
"""

import pickle
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

from algotest_delta_selector.expiry_utils import get_expiry_date
from optimize_spread_decay_and_windows import (
    DUCKDB_DIR,
    RAW_SIGNALS_FILE,
    TRADES_XLSX,
    DECAY_POINTS,
    load_raw_signals,
    load_all_setting_trades,
    get_raw_exit,
)

BASE = Path(r"E:\strategy testing\20 min st optimization")
CACHE_FILE = BASE / "st_cache" / "signals_lookup_cache.pkl"
DB_2026 = DUCKDB_DIR / "nifty_options_greeks_2026.duckdb"

def main():
    print("=" * 80)
    print("UPDATING DUCKDB CACHE WITH NEW SIGNALS THROUGH NOV 16, 2026")
    print("=" * 80)

    # 1. Load existing cache
    if CACHE_FILE.exists():
        backup_cache = BASE / "st_cache" / "signals_lookup_cache_backup.pkl"
        shutil.copy2(CACHE_FILE, backup_cache)
        print(f"Backed up cache to {backup_cache.name}")
        with open(CACHE_FILE, "rb") as f:
            signals_lookup = pickle.load(f)
        print(f"Loaded existing cache with {len(signals_lookup):,} entries.")
    else:
        signals_lookup = {}

    raw_sell, raw_buy = load_raw_signals()
    setting_sheets, settings_data, unique_sigs = load_all_setting_trades()

    # Find missing signals
    missing_sigs = []
    for _, row in unique_sigs.iterrows():
        c_time_str = str(row["Confirmation Time"]).strip()
        sig_dir = str(row["Signal Direction"]).strip().upper()
        if (c_time_str, sig_dir) not in signals_lookup:
            missing_sigs.append(row)

    print(f"Total unique signals in workbook: {len(unique_sigs):,}")
    print(f"Missing signals to process in DuckDB: {len(missing_sigs)}")

    if missing_sigs:
        missing_df = pd.DataFrame(missing_sigs)
        print(f"Processing {len(missing_df)} signals from {DB_2026.name} ...")
        con = duckdb.connect(str(DB_2026), read_only=True)
        t0 = time.time()
        found_cnt = 0

        for idx, (_, row) in enumerate(missing_df.iterrows(), 1):
            c_time_str = str(row["Confirmation Time"]).strip()
            sig_dir = str(row["Signal Direction"]).strip().upper()
            conf_dt = row["Confirmation_DT"]
            spot_close = float(row["Confirmation Spot Close"]) if pd.notnull(row["Confirmation Spot Close"]) else None

            key = (c_time_str, sig_dir)

            # Raw Exit matching
            exit_dt, exit_spot, exit_sig = get_raw_exit(sig_dir, conf_dt, raw_sell, raw_buy)
            spot_pnl = None
            if spot_close is not None and exit_spot is not None:
                spot_pnl = round(exit_spot - spot_close if sig_dir == "BUY" else spot_close - exit_spot, 2)

            opt_type = "PE" if sig_dir == "BUY" else "CE"
            exp_date, _ = get_expiry_date(conf_dt.date())
            exp_str = str(exp_date)
            end_min = conf_dt + timedelta(seconds=59)

            # 1. Strike Selection at confirmation minute
            q_s = f"""
                SELECT strike, delta, open, close
                FROM nifty_options
                WHERE timestamp >= '{c_time_str}' AND timestamp <= '{end_min}'
                  AND expiry = '{exp_str}' AND option_type = '{opt_type}'
            """
            try:
                df_s = con.execute(q_s).df()
            except Exception:
                df_s = pd.DataFrame()

            if df_s.empty:
                # Fallback to nearest available expiry in DB
                try:
                    q_avail_exp = f"""
                        SELECT distinct expiry FROM nifty_options
                        WHERE timestamp >= '{c_time_str}' AND timestamp <= '{end_min}'
                          AND expiry >= '{conf_dt.date()}' ORDER BY expiry LIMIT 1
                    """
                    res_exp = con.execute(q_avail_exp).fetchall()
                    if res_exp:
                        exp_str = str(res_exp[0][0])
                        df_s = con.execute(f"""
                            SELECT strike, delta, open, close
                            FROM nifty_options
                            WHERE timestamp >= '{c_time_str}' AND timestamp <= '{end_min}'
                              AND expiry = '{exp_str}' AND option_type = '{opt_type}'
                        """).df()
                except Exception:
                    pass

            if df_s.empty:
                signals_lookup[key] = {
                    "status": "NO_DATA",
                    "initial_spread_open": None,
                    "sell_strike": None,
                    "buy_strike": None,
                    "exit_dt": exit_dt,
                    "exit_spot": exit_spot,
                    "spot_pnl": spot_pnl,
                    "triggers": {}
                }
                continue

            df_s["d35"] = (df_s["delta"].abs() - 0.35).abs()
            df_s["d15"] = (df_s["delta"].abs() - 0.15).abs()
            s_row = df_s.sort_values("d35").iloc[0]
            b_row = df_s.sort_values("d15").iloc[0]
            sell_k = int(s_row["strike"])
            buy_k = int(b_row["strike"])
            s0 = round(float(s_row["open"]) - float(b_row["open"]), 2)

            # 2. 75-Minute Spread Window Query
            end_75 = min(conf_dt + timedelta(minutes=75), conf_dt.replace(hour=15, minute=30, second=0))
            q_w = f"""
                SELECT timestamp, strike, open, close
                FROM nifty_options
                WHERE timestamp >= '{c_time_str}' AND timestamp <= '{end_75}'
                  AND expiry = '{exp_str}' AND strike IN ({sell_k}, {buy_k}) AND option_type = '{opt_type}'
                ORDER BY timestamp, strike
            """
            try:
                df_w = con.execute(q_w).df()
            except Exception:
                df_w = pd.DataFrame()

            if df_w.empty:
                signals_lookup[key] = {
                    "status": "NO_WINDOW_DATA",
                    "initial_spread_open": s0,
                    "sell_strike": sell_k,
                    "buy_strike": buy_k,
                    "exit_dt": exit_dt,
                    "exit_spot": exit_spot,
                    "spot_pnl": spot_pnl,
                    "triggers": {}
                }
                continue

            piv = df_w.pivot_table(index="timestamp", columns="strike", values=["open", "close"])
            piv.columns = [f"{col[0]}_{int(col[1])}" for col in piv.columns]

            if f"close_{sell_k}" not in piv.columns or f"close_{buy_k}" not in piv.columns:
                signals_lookup[key] = {
                    "status": "MISSING_LEG",
                    "initial_spread_open": s0,
                    "sell_strike": sell_k,
                    "buy_strike": buy_k,
                    "exit_dt": exit_dt,
                    "exit_spot": exit_spot,
                    "spot_pnl": spot_pnl,
                    "triggers": {}
                }
                continue

            piv = piv.ffill()
            piv["sp_close"] = piv[f"close_{sell_k}"] - piv[f"close_{buy_k}"]
            if f"open_{sell_k}" in piv.columns and f"open_{buy_k}" in piv.columns:
                piv["sp_open"] = piv[f"open_{sell_k}"] - piv[f"open_{buy_k}"]
            else:
                piv["sp_open"] = piv["sp_close"]

            cand_slice = piv["sp_close"].iloc[1:]
            triggers_dict = {}

            for d in DECAY_POINTS:
                target_price = round(s0 - d, 2)
                trigs = cand_slice[cand_slice <= target_price]
                if not trigs.empty:
                    trig_ts = trigs.index[0]
                    mins_to_trig = round((trig_ts - conf_dt).total_seconds() / 60.0, 1)
                    pos = piv.index.get_loc(trig_ts)
                    if pos + 1 < len(piv):
                        exec_ts = piv.index[pos + 1]
                        exec_open = round(float(piv.iloc[pos + 1]["sp_open"]), 2)
                    else:
                        exec_ts = trig_ts + timedelta(minutes=1)
                        exec_open = round(float(trigs.iloc[0]), 2)
                    triggers_dict[d] = {
                        "triggered": True,
                        "minutes": mins_to_trig,
                        "trig_ts": trig_ts,
                        "exec_ts": exec_ts,
                        "exec_price": exec_open
                    }
                else:
                    triggers_dict[d] = {
                        "triggered": False,
                        "minutes": 999.0,
                        "trig_ts": None,
                        "exec_ts": None,
                        "exec_price": None
                    }

            signals_lookup[key] = {
                "status": "OK",
                "initial_spread_open": s0,
                "sell_strike": sell_k,
                "buy_strike": buy_k,
                "exit_dt": exit_dt,
                "exit_spot": exit_spot,
                "spot_pnl": spot_pnl,
                "triggers": triggers_dict
            }
            found_cnt += 1

            if idx % 20 == 0 or idx == len(missing_df):
                print(f"  Processed {idx}/{len(missing_df)} signals ({found_cnt} resolved with OK status)...")

        con.close()
        print(f"Finished processing in {round(time.time() - t0, 1)}s. Total resolved: {found_cnt}/{len(missing_df)}")

        # Save updated cache
        with open(CACHE_FILE, "wb") as f:
            pickle.dump(signals_lookup, f)
        print(f"Saved updated cache with {len(signals_lookup):,} total entries to {CACHE_FILE.name}.")

    print("\nNext step: Running build_best_setting_per_timeframe_trades_workbook.py ...")

if __name__ == "__main__":
    main()
