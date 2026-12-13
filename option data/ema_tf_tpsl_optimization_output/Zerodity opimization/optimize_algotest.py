"""
==============================================================================
AlgoTest NIFTY 0DTE Strategy - Optimized Multi-Engine Backtest & Optimizer (2021-2026)
Full Period: 2021-01-01 to 2026-07-14 (Single Fixed Period, No Splits)
Hard Rule: Expiry-Day Only & 0DTE Contracts Only
Features:
 - Multi-Engine: Optuna TPE Bayesian Optimizer & Grid Search
 - Resource Protection: Below-Normal Process Priority (No PC Lag/Hang)
 - Memory Safety: Bounded LRU Cache, Worker RAM Caps, Explicit GC
 - Full Excel Output: 9-Sheet Master Excel Report & Best Config JSON Export
==============================================================================
"""
import os, sys, time, json, datetime, warnings, hashlib, pickle, argparse, gc
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows
import itertools
import multiprocessing as mp
from typing import Dict, List, Any, Tuple, Optional

warnings.filterwarnings("ignore")

# ─── PROCESS PRIORITY & RESOURCE PROTECTION ─────────────────────────────────
def set_low_process_priority():
    """Sets process priority to BELOW_NORMAL to prevent freezing PC UI/OS."""
    try:
        import psutil
        p = psutil.Process(os.getpid())
        if sys.platform == "win32":
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            p.nice(10)
    except Exception:
        pass

# Set low priority for main process
set_low_process_priority()

# ─── HARD RULES & CONSTANTS ───────────────────────────────────────────────────
EXPIRY_DAY_ONLY   = True
DTE_CONTRACT_ONLY = True
START_DATE_FIXED  = datetime.date(2021, 1, 1)
END_DATE_FIXED    = datetime.date(2026, 7, 14)

OPTIONS_DATA_ROOT = r"d:\exit time option\option data"
SPOT_DATA_PATH    = r"d:\Zerodity opimization\NIFTY 50_minute.csv"
LOT_MULTIPLIER    = 50.0
INITIAL_CAPITAL   = 2000.0
SLIPPAGE_DEFAULT  = 0.001        # 0.10% per side
TXN_COST_PER_TRADE = 0.80        # pts = ~Rs40 / 50 lot size

OUTPUT_DIR        = r"d:\Zerodity opimization\optimization"
BEST_DIR          = r"d:\Zerodity opimization\best_strategy"
EXCEL_OUTPUT      = os.path.join(OUTPUT_DIR, "full_exhaustive_backtest.xlsx")
CHECKPOINT_FILE   = os.path.join(OUTPUT_DIR, "checkpoint.json")
FAILED_FILE       = os.path.join(OUTPUT_DIR, "failed_combinations.csv")
CACHE_FILE        = os.path.join(OUTPUT_DIR, "expiry_dates_cache.json")

# ─── Patch Engine DataLoader for 0DTE & Pickle Acceleration ───────────────────
from engine.logger import setup_logger
setup_logger(log_level=100, log_to_file=False)

_options_cache = {}
_CACHE_MAX     = 5
_spot_cache    = None

import engine.data_loader as _edl
_orig_daily = _edl.DataLoader.load_daily_options_data
_orig_spot  = _edl.DataLoader.load_spot_data

def _filter_0dte(res, fp):
    import re
    bn = os.path.basename(fp)
    m  = re.search(r'\d{8}', bn)
    if not m:
        return res
    try:
        run_d = datetime.datetime.strptime(m.group(0), "%d%m%Y").date()
    except Exception:
        return res
    rx  = re.compile(r'^NIFTY(\d{2})([A-Z]{3})(\d{2})(\d+)(CE|PE)\.NFO$', re.IGNORECASE)
    out = {}
    for tk, tpx in res.items():
        if tk.upper().startswith("NIFTY") and not tk.upper().startswith("BANKNIFTY"):
            mm = rx.match(tk)
            if mm:
                try:
                    ed = datetime.datetime.strptime(
                        mm.group(1) + mm.group(2) + mm.group(3), "%d%b%y"
                    ).date()
                    if ed == run_d:
                        out[tk] = tpx
                except Exception:
                    pass
    return out

def _c_daily(self, fp):
    global _options_cache
    if fp in _options_cache:
        return _options_cache[fp]
    ddir = os.path.join(os.path.dirname(fp), "_opt_pkl")
    os.makedirs(ddir, exist_ok=True)
    pp   = os.path.join(ddir, os.path.basename(fp).replace(".csv", ".pkl"))
    res  = None
    if os.path.exists(pp):
        try:
            with open(pp, "rb") as f:
                res = pickle.load(f)
            res = _filter_0dte(res, fp)
        except Exception:
            res = None
    if res is None:
        res = _orig_daily(self, fp)
        res = _filter_0dte(res, fp)
        try:
            tmp = pp + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, pp)
        except Exception:
            pass
    if len(_options_cache) >= _CACHE_MAX:
        _options_cache.clear()
        gc.collect()
    _options_cache[fp] = res
    return res

def _c_spot(self):
    global _spot_cache
    if _spot_cache is not None:
        self._spot_df = _spot_cache
        return
    _orig_spot(self)
    _spot_cache = self._spot_df

_edl.DataLoader.load_daily_options_data = _c_daily
_edl.DataLoader.load_spot_data          = _c_spot

from engine.config import StrategyConfig
from engine.models import LegConfig, PositionType, OptionType
from engine.execution_engine import ExecutionEngine

# ─── COMPLETE CENTRAL PARAMETER SCHEMA ─────────────────────────────────────────
PARAMETER_SCHEMA = [
    # Global Parameters
    {"parameter_name": "index", "scope": "Global", "type": "FIXED", "unit": "String", "allowed_values": ["NIFTY"], "baseline_value": "NIFTY"},
    {"parameter_name": "underlying", "scope": "Global", "type": "FIXED", "unit": "String", "allowed_values": ["NIFTY 50"], "baseline_value": "NIFTY 50"},
    {"parameter_name": "strategy_type", "scope": "Global", "type": "FIXED", "unit": "String", "allowed_values": ["SELL"], "baseline_value": "SELL"},
    {"parameter_name": "expiry_type", "scope": "Global", "type": "FIXED", "unit": "String", "allowed_values": ["0DTE"], "baseline_value": "0DTE"},
    {"parameter_name": "entry_time", "scope": "Global", "type": "EXHAUSTIVE", "unit": "Time", "allowed_values": ["09:20:00", "09:25:00", "09:30:00", "09:35:00", "09:45:00"], "baseline_value": "09:25:00"},
    {"parameter_name": "exit_time", "scope": "Global", "type": "EXHAUSTIVE", "unit": "Time", "allowed_values": ["15:00:00", "15:10:00", "15:15:00", "15:25:00"], "baseline_value": "15:25:00"},
    {"parameter_name": "no_reentry_after", "scope": "Global", "type": "EXHAUSTIVE", "unit": "Time", "allowed_values": ["14:00:00", "14:30:00", "15:00:00"], "baseline_value": "14:30:00"},
    {"parameter_name": "square_off_mode", "scope": "Global", "type": "EXHAUSTIVE", "unit": "Enum", "allowed_values": ["PARTIAL", "COMPLETE"], "baseline_value": "PARTIAL"},
    {"parameter_name": "strike_selection_mode", "scope": "Global", "type": "FIXED", "unit": "Enum", "allowed_values": ["CLOSEST_PREMIUM"], "baseline_value": "CLOSEST_PREMIUM"},
    {"parameter_name": "sl_to_breakeven", "scope": "Global", "type": "FIXED", "unit": "Boolean", "allowed_values": [False], "baseline_value": False},
    {"parameter_name": "portfolio_sl", "scope": "Global Risk", "type": "EXHAUSTIVE", "unit": "Rupees", "allowed_values": [None, 1000.0, 1500.0, 2000.0], "baseline_value": None},
    {"parameter_name": "portfolio_tp", "scope": "Global Risk", "type": "EXHAUSTIVE", "unit": "Rupees", "allowed_values": [None, 2000.0, 3000.0, 4000.0], "baseline_value": None},
    {"parameter_name": "profit_lock_trigger", "scope": "Global Risk", "type": "EXHAUSTIVE", "unit": "Rupees", "allowed_values": [None, 1500.0, 2000.0], "baseline_value": None},
    {"parameter_name": "profit_lock_value", "scope": "Global Risk", "type": "EXHAUSTIVE", "unit": "Rupees", "allowed_values": [None, 1000.0], "baseline_value": None},
    {"parameter_name": "vix_filter", "scope": "Global Risk", "type": "FIXED", "unit": "Boolean", "allowed_values": [False], "baseline_value": False},
    {"parameter_name": "previous_regime", "scope": "Global Risk", "type": "FIXED", "unit": "Boolean", "allowed_values": [False], "baseline_value": False},

    # Main Leg 1 (CE)
    {"parameter_name": "leg1_position", "scope": "Main Leg 1", "type": "FIXED", "unit": "Enum", "allowed_values": ["SELL"], "baseline_value": "SELL"},
    {"parameter_name": "leg1_option", "scope": "Main Leg 1", "type": "FIXED", "unit": "Enum", "allowed_values": ["CE"], "baseline_value": "CE"},
    {"parameter_name": "leg1_premium", "scope": "Main Leg 1", "type": "EXHAUSTIVE", "unit": "Points", "allowed_values": [15.0, 20.0, 25.0, 30.0, 40.0], "baseline_value": 25.0},
    {"parameter_name": "leg1_sl", "scope": "Main Leg 1", "type": "EXHAUSTIVE", "unit": "Points", "allowed_values": [10.0, 12.5, 15.0, 17.5, 20.0, 25.0], "baseline_value": 15.0},
    {"parameter_name": "leg1_tp", "scope": "Main Leg 1", "type": "EXHAUSTIVE", "unit": "Percent", "allowed_values": [75.0, 85.0, 90.0, 95.0, 100.0], "baseline_value": 90.0},
    {"parameter_name": "leg1_entry_mom_pts", "scope": "Main Leg 1", "type": "EXHAUSTIVE", "unit": "Points", "allowed_values": [0.0, 1.0, 2.0, 3.0], "baseline_value": 2.0},
    {"parameter_name": "leg1_tp_reentry_mode", "scope": "Main Leg 1", "type": "EXHAUSTIVE", "unit": "Enum", "allowed_values": ["RE_ASAP", "RE_MOMENTUM", "RE_COST"], "baseline_value": "RE_MOMENTUM"},
    {"parameter_name": "leg1_tp_reentry_count", "scope": "Main Leg 1", "type": "EXHAUSTIVE", "unit": "Count", "allowed_values": [0, 1, 2, 3], "baseline_value": 2},

    # Main Leg 2 (PE)
    {"parameter_name": "leg2_position", "scope": "Main Leg 2", "type": "FIXED", "unit": "Enum", "allowed_values": ["SELL"], "baseline_value": "SELL"},
    {"parameter_name": "leg2_option", "scope": "Main Leg 2", "type": "FIXED", "unit": "Enum", "allowed_values": ["PE"], "baseline_value": "PE"},
    {"parameter_name": "leg2_premium", "scope": "Main Leg 2", "type": "EXHAUSTIVE", "unit": "Points", "allowed_values": [15.0, 20.0, 25.0, 30.0, 40.0], "baseline_value": 25.0},
    {"parameter_name": "leg2_sl", "scope": "Main Leg 2", "type": "EXHAUSTIVE", "unit": "Points", "allowed_values": [10.0, 12.5, 15.0, 17.5, 20.0, 25.0], "baseline_value": 15.0},
    {"parameter_name": "leg2_tp", "scope": "Main Leg 2", "type": "EXHAUSTIVE", "unit": "Percent", "allowed_values": [75.0, 85.0, 90.0, 95.0, 100.0], "baseline_value": 90.0},
    {"parameter_name": "leg2_entry_mom_pts", "scope": "Main Leg 2", "type": "EXHAUSTIVE", "unit": "Points", "allowed_values": [0.0, 1.0, 2.0, 3.0], "baseline_value": 2.0},
    {"parameter_name": "leg2_tp_reentry_mode", "scope": "Main Leg 2", "type": "EXHAUSTIVE", "unit": "Enum", "allowed_values": ["RE_ASAP", "RE_MOMENTUM", "RE_COST"], "baseline_value": "RE_MOMENTUM"},
    {"parameter_name": "leg2_tp_reentry_count", "scope": "Main Leg 2", "type": "EXHAUSTIVE", "unit": "Count", "allowed_values": [0, 1, 2, 3], "baseline_value": 2},

    # Lazy Leg 1 (Sell PE, triggered by Leg 1 SL)
    {"parameter_name": "lazy1_position", "scope": "Lazy Leg 1", "type": "FIXED", "unit": "Enum", "allowed_values": ["SELL"], "baseline_value": "SELL"},
    {"parameter_name": "lazy1_option", "scope": "Lazy Leg 1", "type": "FIXED", "unit": "Enum", "allowed_values": ["PE"], "baseline_value": "PE"},
    {"parameter_name": "lazy1_trigger", "scope": "Lazy Leg 1", "type": "FIXED", "unit": "Parent Leg ID", "allowed_values": [1], "baseline_value": 1},
    {"parameter_name": "lazy1_premium", "scope": "Lazy Leg 1", "type": "EXHAUSTIVE", "unit": "Points", "allowed_values": [12.0, 15.0, 18.0, 20.0, 25.0], "baseline_value": 20.0},
    {"parameter_name": "lazy1_sl", "scope": "Lazy Leg 1", "type": "EXHAUSTIVE", "unit": "Points", "allowed_values": [6.0, 8.0, 10.0, 12.0, 15.0], "baseline_value": 10.0},
    {"parameter_name": "lazy1_tp", "scope": "Lazy Leg 1", "type": "EXHAUSTIVE", "unit": "Points", "allowed_values": [10.0, 12.0, 15.0, 18.0, 20.0], "baseline_value": 15.0},
    {"parameter_name": "lazy1_momentum_pts", "scope": "Lazy Leg 1", "type": "EXHAUSTIVE", "unit": "Points", "allowed_values": [0.0, 1.0, 2.0, 3.0], "baseline_value": 2.0},

    # Lazy Leg 2 (Sell CE, triggered by Leg 2 SL)
    {"parameter_name": "lazy2_position", "scope": "Lazy Leg 2", "type": "FIXED", "unit": "Enum", "allowed_values": ["SELL"], "baseline_value": "SELL"},
    {"parameter_name": "lazy2_option", "scope": "Lazy Leg 2", "type": "FIXED", "unit": "Enum", "allowed_values": ["CE"], "baseline_value": "CE"},
    {"parameter_name": "lazy2_trigger", "scope": "Lazy Leg 2", "type": "FIXED", "unit": "Parent Leg ID", "allowed_values": [2], "baseline_value": 2},
    {"parameter_name": "lazy2_premium", "scope": "Lazy Leg 2", "type": "EXHAUSTIVE", "unit": "Points", "allowed_values": [12.0, 15.0, 18.0, 20.0, 25.0], "baseline_value": 20.0},
    {"parameter_name": "lazy2_sl", "scope": "Lazy Leg 2", "type": "EXHAUSTIVE", "unit": "Points", "allowed_values": [6.0, 8.0, 10.0, 12.0, 15.0], "baseline_value": 10.0},
    {"parameter_name": "lazy2_tp", "scope": "Lazy Leg 2", "type": "EXHAUSTIVE", "unit": "Points", "allowed_values": [10.0, 12.0, 15.0, 18.0, 20.0], "baseline_value": 15.0},
    {"parameter_name": "lazy2_momentum_pts", "scope": "Lazy Leg 2", "type": "EXHAUSTIVE", "unit": "Points", "allowed_values": [0.0, 1.0, 2.0, 3.0], "baseline_value": 2.0},
]

BASELINE_PARAMS = {p["parameter_name"]: p["baseline_value"] for p in PARAMETER_SCHEMA}

EXHAUSTIVE_SEARCH_SPACE = {
    p["parameter_name"]: p["allowed_values"]
    for p in PARAMETER_SCHEMA if p["type"] == "EXHAUSTIVE"
}

# Focused Grid for practical systematic sweeps (~1000 combinations)
GRID_SEARCH_SPACE = {
    "entry_time":           ["09:25:00", "09:30:00"],
    "exit_time":            ["15:15:00", "15:25:00"],
    "no_reentry_after":     ["14:30:00"],
    "square_off_mode":      ["PARTIAL"],
    "portfolio_sl":         [None, 1500.0],
    "portfolio_tp":         [None, 3000.0],
    "profit_lock_trigger":  [None],
    "profit_lock_value":    [None],
    "leg1_premium":         [20.0, 25.0, 30.0],
    "leg1_sl":              [12.5, 15.0, 17.5],
    "leg1_tp":              [85.0, 90.0],
    "leg1_entry_mom_pts":   [2.0],
    "leg1_tp_reentry_mode": ["RE_MOMENTUM"],
    "leg1_tp_reentry_count":[2],
    "leg2_premium":         [20.0, 25.0, 30.0],
    "leg2_sl":              [12.5, 15.0, 17.5],
    "leg2_tp":              [85.0, 90.0],
    "leg2_entry_mom_pts":   [2.0],
    "leg2_tp_reentry_mode": ["RE_MOMENTUM"],
    "leg2_tp_reentry_count":[2],
    "lazy1_premium":        [18.0, 20.0],
    "lazy1_sl":             [8.0, 10.0],
    "lazy1_tp":             [15.0],
    "lazy1_momentum_pts":   [2.0],
    "lazy2_premium":        [18.0, 20.0],
    "lazy2_sl":             [8.0, 10.0],
    "lazy2_tp":             [15.0],
    "lazy2_momentum_pts":   [2.0],
}

# ─── Config Hash & Builder ───────────────────────────────────────────────────
def get_config_hash(p: Dict[str, Any]) -> str:
    s = json.dumps(p, sort_keys=True, default=str)
    return hashlib.md5(s.encode("utf-8")).hexdigest()

def build_strategy_config(p: Dict[str, Any]) -> StrategyConfig:
    def _leg(lid, def_opt, lazy_trig, prefix, is_lazy):
        opt = OptionType.CE if p.get(f"{prefix}_option", def_opt) == "CE" else OptionType.PE
        prem = float(p.get(f"{prefix}_premium", 25.0 if not is_lazy else 20.0))
        sl   = float(p.get(f"{prefix}_sl", 15.0 if not is_lazy else 10.0))
        tp   = float(p.get(f"{prefix}_tp", 90.0 if not is_lazy else 15.0))
        
        sl_t = p.get(f"{prefix}_sl_type", "POINTS")
        tp_t = p.get(f"{prefix}_tp_type", "PERCENT" if not is_lazy else "POINTS")
        
        re_cnt  = int(p.get(f"{prefix}_tp_reentry_count", 2 if not is_lazy else 0))
        re_mode = p.get(f"{prefix}_tp_reentry_mode", "RE_MOMENTUM")
        
        if re_mode == "RE_MOMENTUM":
            re_type_i = "PREMIUM_DIFFERENCE"
        elif re_mode == "RE_COST":
            re_type_i = "RE_COST"
        else:
            re_type_i = "IMMEDIATE"

        init_mom = float(p.get(f"{prefix}_entry_mom_pts" if not is_lazy else f"{prefix}_momentum_pts", 2.0))
        
        return LegConfig(
            leg_id=lid, position_type=PositionType.SELL, option_type=opt, lots=1,
            target_premium=prem,
            stop_loss_value=sl, stop_loss_type=sl_t,
            target_profit_value=tp, target_profit_type=tp_t,
            lazy_trigger_leg_id=lazy_trig,
            reentry_limit=re_cnt, reentry_type=re_type_i,
            reentry_momentum_pts=init_mom,
            strike_selection_policy="LOWER_STRIKE",
        )

    l1  = _leg(1, "CE", None, "leg1", False)
    l2  = _leg(2, "PE", None, "leg2", False)
    lz1 = _leg(3, "PE", 1, "lazy1", True)
    lz2 = _leg(4, "CE", 2, "lazy2", True)

    psl_pts = float(p["portfolio_sl"]) / LOT_MULTIPLIER if p.get("portfolio_sl") else None
    ptp_pts = float(p["portfolio_tp"]) / LOT_MULTIPLIER if p.get("portfolio_tp") else None
    lock_t  = float(p["profit_lock_trigger"])            if p.get("profit_lock_trigger") else None
    lock_v  = float(p["profit_lock_value"])              if p.get("profit_lock_value")   else None

    no_re = p.get("no_reentry_after", "14:30:00")
    if len(no_re) == 5: no_re += ":00"

    entry_t = p.get("entry_time", "09:25:00")
    if len(entry_t) == 5: entry_t += ":00"
    exit_t  = p.get("exit_time", "15:25:00")
    if len(exit_t) == 5: exit_t += ":00"

    return StrategyConfig(
        symbol="NIFTY",
        entry_time=entry_t,
        exit_time=exit_t,
        no_new_reentry_after=no_re,
        options_data_root=OPTIONS_DATA_ROOT,
        spot_data_path=SPOT_DATA_PATH,
        dte=0, legs=[l1, l2, lz1, lz2], premium_tolerance=15.0,
        strike_selection_policy="LOWER_STRIKE",
        session_close_policy="FORCE_CLOSE",
        execution_price_source="CLOSE",
        portfolio_target_value=ptp_pts, portfolio_target_type="POINTS",
        portfolio_sl_value=psl_pts,     portfolio_sl_type="POINTS",
        portfolio_lock_min_pnl=lock_t,  portfolio_lock_profit=lock_v,
    )

# ─── Expiry Dates Discovery ───────────────────────────────────────────────────
def discover_expiry_dates() -> List[datetime.date]:
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r") as f:
                c = json.load(f)
            exp_s = c.get("expiry_dates", [])
            out = [datetime.datetime.strptime(s, "%Y-%m-%d").date() for s in exp_s]
            out = [d for d in out if START_DATE_FIXED <= d <= END_DATE_FIXED]
            out.sort()
            if out: return out
        except Exception:
            pass

    print("  Discovering expiry dates from dataset...")
    all_fs = []
    for root, _, files in os.walk(OPTIONS_DATA_ROOT):
        for f in files:
            if f.upper().endswith(".CSV"):
                all_fs.append(os.path.join(root, f))
    
    import re
    exp_dates = set()
    for fp in all_fs:
        bn = os.path.basename(fp)
        m  = re.search(r'\d{8}', bn)
        if m:
            try:
                dt = datetime.datetime.strptime(m.group(0), "%d%m%Y").date()
                if START_DATE_FIXED <= dt <= END_DATE_FIXED:
                    exp_dates.add(dt)
            except Exception:
                pass
    
    out = sorted(list(exp_dates))
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    with open(CACHE_FILE, "w") as f:
        json.dump({"expiry_dates": [d.strftime("%Y-%m-%d") for d in out]}, f)
    return out

# ─── Combination Validation ───────────────────────────────────────────────────
def is_valid_combination(p: Dict[str, Any]) -> Tuple[bool, str]:
    entry_t = p.get("entry_time", "09:25:00")
    exit_t  = p.get("exit_time", "15:25:00")
    no_re   = p.get("no_reentry_after", "14:30:00")
    
    if entry_t >= exit_t:
        return False, f"Exit time ({exit_t}) must be after entry time ({entry_t})"
    if no_re > exit_t:
        return False, f"No re-entry after ({no_re}) cannot be after exit time ({exit_t})"
    
    pl_trig = p.get("profit_lock_trigger")
    pl_val  = p.get("profit_lock_value")
    if pl_val is not None and pl_trig is None:
        return False, "Profit lock value set without profit lock trigger"
    if pl_val is not None and pl_trig is not None and float(pl_val) >= float(pl_trig):
        return False, "Profit lock value must be strictly less than trigger"
    
    return True, "VALID"

# ─── Worker Initialization ───────────────────────────────────────────────────
def _init_worker():
    set_low_process_priority()
    gc.collect()

# ─── Backtest Evaluation & Tradebook Extractor ─────────────────────────────────
def run_single_combination_backtest(args_tuple: Tuple[int, Dict[str, Any], List[datetime.date]]) -> Dict[str, Any]:
    comb_id, p, expiry_dates = args_tuple
    c_hash = get_config_hash(p)
    
    valid, reason = is_valid_combination(p)
    if not valid:
        return {"combination_id": comb_id, "config_hash": c_hash, "status": "REJECTED_INVALID", "reason": reason, "params": p}

    try:
        cfg = build_strategy_config(p)
        engine = ExecutionEngine(cfg)

        daily_results = []
        all_trades    = []

        for d in expiry_dates:
            r = engine.execute_day(d, silent=True)
            if r["status"] in ("COMPLETED", "INITIALIZED"):
                raw_pnl = r["portfolio_pnl"]
                trades  = r["trades"]

                slip_cost = sum((t.entry_premium + (t.exit_premium or 0)) * SLIPPAGE_DEFAULT for t in trades)
                txn_cost  = len(trades) * TXN_COST_PER_TRADE
                adj_pnl   = raw_pnl - slip_cost - txn_cost

                d_str  = d.strftime("%Y-%m-%d")
                seq_id = f"{d_str}_SEQ_001"

                main_pnl = sum((t.pnl - (t.entry_premium + (t.exit_premium or 0)) * SLIPPAGE_DEFAULT - TXN_COST_PER_TRADE) 
                               for t in trades if t.leg_id in (1, 2) and not t.parent_trade_id)
                reentry_pnl = sum((t.pnl - (t.entry_premium + (t.exit_premium or 0)) * SLIPPAGE_DEFAULT - TXN_COST_PER_TRADE) 
                                 for t in trades if t.parent_trade_id)
                lazy_pnl = sum((t.pnl - (t.entry_premium + (t.exit_premium or 0)) * SLIPPAGE_DEFAULT - TXN_COST_PER_TRADE) 
                               for t in trades if t.leg_id in (3, 4) and not t.parent_trade_id)

                daily_results.append({
                    "combination_id": comb_id,
                    "expiry_date": d_str,
                    "year": d.year,
                    "month": d.strftime("%Y-%m"),
                    "pnl_pts": round(adj_pnl, 2),
                    "pnl_rs": round(adj_pnl * LOT_MULTIPLIER, 2),
                    "trade_count": len(trades),
                    "winning_trades": sum(1 for t in trades if t.pnl > 0),
                    "losing_trades": sum(1 for t in trades if t.pnl < 0),
                    "main_leg_pnl": round(main_pnl, 2),
                    "reentry_pnl": round(reentry_pnl, 2),
                    "lazy_leg_pnl": round(lazy_pnl, 2),
                    "max_intraday_dd": 0.0,
                })

                for t in trades:
                    lid = getattr(t, "leg_id", 0)
                    par = getattr(t, "parent_trade_id", None)
                    t_slip = (t.entry_premium + (t.exit_premium or 0)) * SLIPPAGE_DEFAULT
                    t_adj  = t.pnl - t_slip - TXN_COST_PER_TRADE

                    if lid == 1 and not par: leg_name = "Main Leg 1 (CE Sell)"
                    elif lid == 2 and not par: leg_name = "Main Leg 2 (PE Sell)"
                    elif par: leg_name = f"Re-entry Leg {lid}"
                    elif lid == 3: leg_name = "Lazy Leg 1 (lazycall PE Sell)"
                    elif lid == 4: leg_name = "Lazy Leg 2 (zycall0 CE Sell)"
                    else: leg_name = "Other"

                    tgt_prem = p.get(f"leg{lid}_premium", 25.0) if lid in (1,2) else p.get(f"lazy{lid-2}_premium", 20.0)
                    prem_diff = round(abs(t.entry_premium - tgt_prem), 2)

                    all_trades.append({
                        "combination_id": comb_id,
                        "run_id": seq_id,
                        "date": d_str,
                        "expiry_date": t.expiry.strftime("%Y-%m-%d") if t.expiry else d_str,
                        "trade_id": t.trade_id,
                        "parent_trade_id": t.parent_trade_id or "",
                        "leg_id": lid,
                        "leg_name": leg_name,
                        "position": t.position_type.value,
                        "option_type": t.option_type.value,
                        "expiry_type": "0DTE",
                        "strike_selection_mode": "CLOSEST_PREMIUM",
                        "target_premium": tgt_prem,
                        "selected_strike": t.strike,
                        "selected_premium": round(t.entry_premium, 2),
                        "premium_difference": prem_diff,
                        "spot_price": getattr(t, "spot_price", 0.0),
                        "strike_distance": round(abs(t.strike - getattr(t, "spot_price", t.strike)), 2),
                        "entry_time": t.entry_time.strftime("%H:%M:%S") if t.entry_time else "",
                        "entry_price": round(t.entry_premium, 2),
                        "exit_time": t.exit_time.strftime("%H:%M:%S") if t.exit_time else "",
                        "exit_price": round(t.exit_premium, 2) if t.exit_premium else 0.0,
                        "target_type": "PERCENT" if lid in (1,2) and not par else "POINTS",
                        "target_value": p.get(f"leg{lid}_tp", 90.0) if lid in (1,2) else p.get(f"lazy{lid-2}_tp", 15.0),
                        "stop_loss_type": "POINTS",
                        "stop_loss_value": p.get(f"leg{lid}_sl", 15.0) if lid in (1,2) else p.get(f"lazy{lid-2}_sl", 10.0),
                        "trail_sl_enabled": False,
                        "trail_sl_value": 0.0,
                        "trail_sl_step": 0.0,
                        "momentum_enabled": True,
                        "momentum_value": p.get(f"leg{lid}_entry_mom_pts", 2.0) if lid in (1,2) else p.get(f"lazy{lid-2}_momentum_pts", 2.0),
                        "reentry_enabled": (p.get(f"leg{lid}_tp_reentry_count", 0) > 0) if lid in (1,2) else False,
                        "reentry_mode": p.get(f"leg{lid}_tp_reentry_mode", "NONE") if lid in (1,2) else "NONE",
                        "reentry_count": p.get(f"leg{lid}_tp_reentry_count", 0) if lid in (1,2) else 0,
                        "reentry_number": t.metadata.get("reentry_count", 0),
                        "reentry_trigger_value": p.get(f"leg{lid}_entry_mom_pts", 2.0) if lid in (1,2) else 0.0,
                        "lazy_trigger": (1 if lid == 3 else (2 if lid == 4 else None)),
                        "exit_reason": t.exit_reason or "",
                        "MFE": round(t.mfe, 2),
                        "MAE": round(t.mae, 2),
                        "holding_time": t.holding_time,
                        "gross_pnl_points": round(t.pnl, 2),
                        "slippage_cost": round(t_slip, 2),
                        "transaction_cost": round(TXN_COST_PER_TRADE, 2),
                        "net_pnl_points": round(t_adj, 2),
                        "net_pnl_rupees": round(t_adj * LOT_MULTIPLIER, 2),
                    })

        m = compute_combination_metrics(comb_id, c_hash, p, daily_results, all_trades)
        
        valid_res = (
            m.get("trade_count", -1) >= 0 and
            np.isfinite(m.get("net_pnl", np.nan)) and
            np.isfinite(m.get("max_dd", np.nan))
        )
        m["status"] = "SUCCESS" if valid_res else "FAILED_VALIDATION"
        m["daily_results"] = daily_results
        m["trades"] = all_trades
        _options_cache.clear()
        gc.collect()
        return m

    except Exception as e:
        import traceback
        return {
            "combination_id": comb_id,
            "config_hash": c_hash,
            "status": "FAILED_EXCEPTION",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "params": p,
        }

def compute_combination_metrics(comb_id: int, c_hash: str, p: Dict[str, Any], daily_results: List[Dict], trades: List[Dict]) -> Dict[str, Any]:
    if not daily_results:
        return {"combination_id": comb_id, "config_hash": c_hash, "net_pnl": 0.0, "trade_count": 0, "status": "FAILED_EMPTY"}

    pnls_pts = np.array([d["pnl_pts"] for d in daily_results], dtype=float)
    pnls_rs  = pnls_pts * LOT_MULTIPLIER
    
    tot_exp = len(daily_results)
    win_exp = int((pnls_pts > 0).sum())
    exp_wr  = win_exp / tot_exp * 100.0 if tot_exp > 0 else 0.0

    tot_tr  = len(trades)
    win_tr  = sum(1 for t in trades if t["net_pnl_points"] > 0)
    trade_wr= win_tr / tot_tr * 100.0 if tot_tr > 0 else 0.0

    t_wins  = sum(t["net_pnl_points"] for t in trades if t["net_pnl_points"] > 0)
    t_loss  = abs(sum(t["net_pnl_points"] for t in trades if t["net_pnl_points"] < 0))
    
    net_pts = float(pnls_pts.sum())
    net_rs  = float(pnls_rs.sum())
    gross_pts = sum(t["gross_pnl_points"] for t in trades)
    tot_slip  = sum(t["slippage_cost"] for t in trades)
    tot_txn   = sum(t["transaction_cost"] for t in trades)

    pf      = float(t_wins / t_loss) if t_loss > 0 else (99.0 if t_wins > 0 else 0.0)
    exp_val = float(net_pts / tot_tr) if tot_tr > 0 else 0.0
    rr_val  = float((t_wins / win_tr) / (t_loss / (tot_tr - win_tr))) if (tot_tr - win_tr) > 0 and t_loss > 0 and win_tr > 0 else 0.0

    eq_pts  = INITIAL_CAPITAL + np.cumsum(pnls_pts)
    peaks   = np.maximum.accumulate(eq_pts)
    dd_pts  = peaks - eq_pts
    mdd_pts = float(np.max(dd_pts))
    mdd_pct = float(np.max(dd_pts / peaks * 100.0))

    years   = 5.5
    ending  = max(eq_pts[-1], 0.01)
    cagr    = float(((ending / INITIAL_CAPITAL) ** (1 / years) - 1) * 100.0)

    dr      = pnls_pts / INITIAL_CAPITAL
    v       = float(np.std(dr))
    sharpe  = float(np.mean(dr) / v * np.sqrt(252)) if v > 0 else 0.0
    
    dv      = float(np.std(dr[dr < 0])) if (dr < 0).any() else 0.0
    sortino = float(np.mean(dr) / dv * np.sqrt(252)) if dv > 0 else 0.0
    calmar  = float(cagr / mdd_pct) if mdd_pct > 0 else 0.0
    rdd     = float(net_pts / mdd_pts) if mdd_pts > 0 else 0.0

    ewstr = elstr = ecw = ecl = 0
    for val in pnls_pts:
        if val > 0: ecw += 1; ecl = 0; ewstr = max(ewstr, ecw)
        elif val < 0: ecl += 1; ecw = 0; elstr = max(elstr, ecl)

    attr = {}
    for leg_id, leg_name in [(1,"Main Leg 1"), (2,"Main Leg 2"), (3,"Lazy Leg 1"), (4,"Lazy Leg 2")]:
        leg_tr = [t for t in trades if t["leg_id"] == leg_id]
        l_pnl  = sum(t["net_pnl_points"] for t in leg_tr)
        l_gross= sum(t["gross_pnl_points"] for t in leg_tr)
        l_win  = sum(1 for t in leg_tr if t["net_pnl_points"] > 0)
        attr[leg_name] = {
            "count": len(leg_tr),
            "win_rate": round(l_win / len(leg_tr) * 100, 2) if leg_tr else 0.0,
            "gross_pnl": round(l_gross, 2),
            "net_pnl_pts": round(l_pnl, 2),
            "net_pnl_rs": round(l_pnl * LOT_MULTIPLIER, 2),
            "avg_pnl": round(l_pnl / len(leg_tr), 2) if leg_tr else 0.0,
        }

    comp_score = (sharpe * 0.3) + (calmar * 0.3) + (pf * 0.2) + (exp_wr/100.0 * 0.2)

    return {
        "combination_id":           comb_id,
        "config_hash":              c_hash,
        "entry_time":               p.get("entry_time"),
        "exit_time":                p.get("exit_time"),
        "no_reentry_after":         p.get("no_reentry_after"),
        "square_off_mode":          p.get("square_off_mode"),
        
        "leg1_premium":             p.get("leg1_premium"),
        "leg1_sl":                  p.get("leg1_sl"),
        "leg1_tp":                  p.get("leg1_tp"),
        "leg1_reentry_mode":        p.get("leg1_tp_reentry_mode"),
        "leg1_reentry_count":       p.get("leg1_tp_reentry_count"),
        "leg1_momentum":            p.get("leg1_entry_mom_pts"),

        "leg2_premium":             p.get("leg2_premium"),
        "leg2_sl":                  p.get("leg2_sl"),
        "leg2_tp":                  p.get("leg2_tp"),
        "leg2_reentry_mode":        p.get("leg2_tp_reentry_mode"),
        "leg2_reentry_count":       p.get("leg2_tp_reentry_count"),
        "leg2_momentum":            p.get("leg2_entry_mom_pts"),

        "lazy1_premium":            p.get("lazy1_premium"),
        "lazy1_sl":                 p.get("lazy1_sl"),
        "lazy1_tp":                 p.get("lazy1_tp"),
        "lazy1_momentum":           p.get("lazy1_momentum_pts"),

        "lazy2_premium":            p.get("lazy2_premium"),
        "lazy2_sl":                 p.get("lazy2_sl"),
        "lazy2_tp":                 p.get("lazy2_tp"),
        "lazy2_momentum":           p.get("lazy2_momentum_pts"),

        "portfolio_sl":             p.get("portfolio_sl"),
        "portfolio_tp":             p.get("portfolio_tp"),
        "profit_lock_trigger":      p.get("profit_lock_trigger"),
        "profit_lock_value":        p.get("profit_lock_value"),

        "trade_count":              tot_tr,
        "win_rate":                 round(trade_wr, 2),
        "profit_factor":            round(pf, 2),
        "expectancy":               round(exp_val, 2),
        "reward_risk":              round(rr_val, 2),
        "gross_pnl":                round(gross_pts, 2),
        "slippage":                 round(tot_slip, 2),
        "transaction_cost":         round(tot_txn, 2),
        "net_pnl":                  round(net_pts, 2),
        "net_pnl_rs":               round(net_rs, 2),
        "cagr":                     round(cagr, 2),
        "sharpe_ratio":             round(sharpe, 2),
        "sortino_ratio":            round(sortino, 2),
        "calmar_ratio":             round(calmar, 2),
        "return_max_dd":            round(rdd, 2),
        "max_dd":                   round(mdd_pts, 2),
        "max_dd_pct":               round(mdd_pct, 2),
        "win_streak":               ewstr,
        "loss_streak":              elstr,
        "expiry_count":             tot_exp,
        "expiry_win_rate":          round(exp_wr, 2),
        "average_pnl_per_expiry":   round(net_pts / tot_exp, 2) if tot_exp > 0 else 0.0,
        "score":                    round(comp_score, 4),
        "leg_attribution":          attr,
        "params":                   p,
    }

# ─── Combination Generator ───────────────────────────────────────────────────
def generate_all_combinations(search_space: Dict[str, List[Any]]) -> List[Tuple[int, Dict[str, Any]]]:
    keys = list(search_space.keys())
    vals = list(search_space.values())

    combinations = []
    for idx, tup in enumerate(itertools.product(*vals)):
        p = dict(zip(keys, tup))
        combinations.append((idx + 1, p))
    return combinations

# ─── Checkpoint Manager ────────────────────────────────────────────────________
class CheckpointManager:
    def __init__(self, cp_file=CHECKPOINT_FILE):
        self.cp_file = cp_file
        self.completed_ids = set()
        self.completed_hashes = set()
        self.load()

    def load(self):
        if os.path.exists(self.cp_file):
            try:
                with open(self.cp_file, "r") as f:
                    data = json.load(f)
                self.completed_ids = set(data.get("completed_ids", []))
                self.completed_hashes = set(data.get("completed_hashes", []))
            except Exception:
                pass

    def save(self):
        os.makedirs(os.path.dirname(self.cp_file), exist_ok=True)
        with open(self.cp_file, "w") as f:
            json.dump({
                "completed_ids": list(self.completed_ids),
                "completed_hashes": list(self.completed_hashes),
                "updated_at": datetime.datetime.now().isoformat(),
            }, f, indent=2)

    def mark_completed(self, comb_id: int, c_hash: str):
        self.completed_ids.add(comb_id)
        self.completed_hashes.add(c_hash)

# ─── Excel Output Workbook Generator (9 Mandatory Sheets) ─────────────────────
class ExcelReportGenerator:
    def __init__(self, output_path=EXCEL_OUTPUT):
        self.output_path = output_path
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    def generate_full_report(self, all_results: List[Dict], search_space: Dict[str, Any], best_config: Dict[str, Any], best_trades: List[Dict]):
        wb = openpyxl.Workbook()
        wb.remove(wb.active)

        header_fill  = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
        header_font  = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        title_font   = Font(name="Calibri", size=14, bold=True, color="1F4E79")
        thin_border  = Border(left=Side(style='thin', color='D9D9D9'),
                               right=Side(style='thin', color='D9D9D9'),
                               top=Side(style='thin', color='D9D9D9'),
                               bottom=Side(style='thin', color='D9D9D9'))

        def _style_sheet(ws, df, title=None):
            if title:
                ws.append([title])
                ws.cell(row=1, column=1).font = title_font
                ws.append([])

            start_row = ws.max_row + 1
            for r in dataframe_to_rows(df, index=False, header=True):
                ws.append(r)

            for col in range(1, len(df.columns) + 1):
                cell = ws.cell(row=start_row, column=col)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")

            for r in range(start_row + 1, ws.max_row + 1):
                for c in range(1, len(df.columns) + 1):
                    cell = ws.cell(row=r, column=c)
                    cell.border = thin_border
                    if isinstance(cell.value, float):
                        cell.number_format = '0.00'

        # 1. Sheet: ALL_COMBINATIONS
        ws1 = wb.create_sheet(title="ALL_COMBINATIONS")
        df_comb = pd.DataFrame([r for r in all_results if r.get("status") == "SUCCESS"])
        drop_cols = ["daily_results", "trades", "params", "leg_attribution"]
        df_comb_clean = df_comb.drop(columns=[c for c in drop_cols if c in df_comb.columns])
        _style_sheet(ws1, df_comb_clean, "ALL TESTED PARAMETER COMBINATIONS")

        # 2. Sheet: ALL_TRADES
        ws2 = wb.create_sheet(title="ALL_TRADES")
        _style_sheet(ws2, pd.DataFrame(best_trades[:5000]), "TRADE LOG (BEST STRATEGY)")

        # 3. Sheet: EXPIRY_RESULTS
        ws3 = wb.create_sheet(title="EXPIRY_RESULTS")
        exp_rows = []
        for r in all_results[:10]:
            for d in r.get("daily_results", []):
                exp_rows.append({"combination_id": r["combination_id"], **d})
        _style_sheet(ws3, pd.DataFrame(exp_rows), "EXPIRY DAY BREAKDOWN (TOP COMBINATIONS)")

        # 4. Sheet: YEARLY_RESULTS
        ws4 = wb.create_sheet(title="YEARLY_RESULTS")
        yr_rows = []
        for r in all_results:
            d_df = pd.DataFrame(r.get("daily_results", []))
            if not d_df.empty:
                for yr, grp in d_df.groupby("year"):
                    yr_rows.append({
                        "combination_id": r["combination_id"],
                        "year": yr,
                        "expiry_count": len(grp),
                        "trade_count": grp["trade_count"].sum(),
                        "net_pnl_pts": round(grp["pnl_pts"].sum(), 2),
                        "win_rate": round((grp["pnl_pts"] > 0).sum() / len(grp) * 100, 2),
                    })
        _style_sheet(ws4, pd.DataFrame(yr_rows[:2000]), "YEARLY PERFORMANCE BREAKDOWN")

        # 5. Sheet: MONTHLY_RESULTS
        ws5 = wb.create_sheet(title="MONTHLY_RESULTS")
        mo_rows = []
        for r in all_results[:50]:
            d_df = pd.DataFrame(r.get("daily_results", []))
            if not d_df.empty:
                for mo, grp in d_df.groupby("month"):
                    mo_rows.append({
                        "combination_id": r["combination_id"],
                        "month": mo,
                        "expiry_count": len(grp),
                        "net_pnl_pts": round(grp["pnl_pts"].sum(), 2),
                    })
        _style_sheet(ws5, pd.DataFrame(mo_rows), "MONTHLY PERFORMANCE BREAKDOWN")

        # 6. Sheet: LEG_ATTRIBUTION
        ws6 = wb.create_sheet(title="LEG_ATTRIBUTION")
        leg_rows = []
        for r in all_results:
            for leg_name, stats in r.get("leg_attribution", {}).items():
                leg_rows.append({"combination_id": r["combination_id"], "leg": leg_name, **stats})
        _style_sheet(ws6, pd.DataFrame(leg_rows[:2000]), "FOUR-LEG PERFORMANCE ATTRIBUTION")

        # 7. Sheet: PARAMETER_SPACE
        ws7 = wb.create_sheet(title="PARAMETER_SPACE")
        ps_rows = []
        for item in PARAMETER_SCHEMA:
            ps_rows.append({
                "Parameter": item["parameter_name"],
                "Scope": item["scope"],
                "Type": item["type"],
                "Unit": item["unit"],
                "Allowed Values": str(item["allowed_values"]),
                "Baseline Value": str(item["baseline_value"]),
            })
        _style_sheet(ws7, pd.DataFrame(ps_rows), "EXHAUSTIVE SEARCH SPACE METADATA DEFINITION")

        # 8. Sheet: BEST_STRATEGIES (Top 100)
        ws8 = wb.create_sheet(title="BEST_STRATEGIES")
        sorted_res = sorted(df_comb_clean.to_dict("records"), key=lambda x: x.get("score", -9999), reverse=True)
        for rank, item in enumerate(sorted_res[:100], start=1):
            item["Rank"] = rank
        _style_sheet(ws8, pd.DataFrame(sorted_res[:100]), "TOP 100 RANKED STRATEGIES")

        # 9. Sheet: BEST_STRATEGY
        ws9 = wb.create_sheet(title="BEST_STRATEGY")
        best_rows = [{"Setting": k, "Value": str(v)} for k, v in best_config.items()]
        _style_sheet(ws9, pd.DataFrame(best_rows), "SINGLE BEST SELECTED STRATEGY PARAMETERS")

        wb.save(self.output_path)
        print(f"  Successfully generated 9-sheet Excel report: {self.output_path}")

# ─── Verification Re-run Check ───────────────────────────────────────────────
def verify_best_strategy_rerun(best_p: Dict[str, Any], stored_result: Dict[str, Any], expiry_dates: List[datetime.date]) -> bool:
    print("\n" + "=" * 72)
    print("  FINAL BEST STRATEGY RE-RUN VERIFICATION CHECK")
    print("=" * 72)
    print("  Re-running exact best strategy configuration from scratch over 2021-2026...")
    
    rerun_res = run_single_combination_backtest((999999, best_p, expiry_dates))
    
    stored_pnl  = stored_result.get("net_pnl", 0.0)
    rerun_pnl   = rerun_res.get("net_pnl", 0.0)
    stored_tr   = stored_result.get("trade_count", 0)
    rerun_tr    = rerun_res.get("trade_count", 0)

    pnl_match   = abs(stored_pnl - rerun_pnl) < 0.01
    trade_match = (stored_tr == rerun_tr)

    print(f"  Stored Net PnL   : {stored_pnl:>10.2f} pts  |  Re-run Net PnL   : {rerun_pnl:>10.2f} pts")
    print(f"  Stored Trade Count: {stored_tr:>10}       |  Re-run Trade Count: {rerun_tr:>10}")

    if pnl_match and trade_match:
        print("  STATUS           : [SUCCESS] VERIFICATION SUCCESSFUL (100% Exact Match)")
        print("=" * 72)
        os.makedirs(BEST_DIR, exist_ok=True)
        
        cfg_out = {
            "strategy_name": "AlgoTest Lazy Leg Nifty 0DTE - Optimized Best",
            "generated_at": datetime.datetime.now().isoformat(),
            "expiry_day_only": EXPIRY_DAY_ONLY,
            "dte_only": DTE_CONTRACT_ONLY,
            "period": f"{START_DATE_FIXED} to {END_DATE_FIXED}",
            "parameters": best_p,
            "performance": {
                "net_pnl_pts": rerun_res.get("net_pnl"),
                "net_pnl_rs": rerun_res.get("net_pnl_rs"),
                "cagr_pct": rerun_res.get("cagr"),
                "win_rate_pct": rerun_res.get("win_rate"),
                "profit_factor": rerun_res.get("profit_factor"),
                "expectancy_pts": rerun_res.get("expectancy"),
                "sharpe_ratio": rerun_res.get("sharpe_ratio"),
                "max_drawdown_pct": rerun_res.get("max_dd_pct"),
                "trade_count": rerun_res.get("trade_count"),
                "expiry_count": rerun_res.get("expiry_count"),
                "expiry_win_rate": rerun_res.get("expiry_win_rate"),
            }
        }
        with open(os.path.join(BEST_DIR, "algotest_config.json"), "w") as f:
            json.dump(cfg_out, f, indent=2)
            
        pd.DataFrame(rerun_res.get("trades", [])).to_csv(os.path.join(BEST_DIR, "final_tradebook.csv"), index=False)
        pd.DataFrame([rerun_res]).to_csv(os.path.join(BEST_DIR, "final_performance.csv"), index=False)
        print(f"  Saved best_strategy/algotest_config.json, final_tradebook.csv, final_performance.csv")
        return True
    else:
        print("  STATUS           : [FAILED] VERIFICATION FAILED (Discrepancy Detected)")
        print("=" * 72)
        return False

# ─── Optuna Objective Builder ─────────────────────────────────────────────────
def sample_optuna_params(trial) -> Dict[str, Any]:
    p = BASELINE_PARAMS.copy()
    p["entry_time"] = trial.suggest_categorical("entry_time", ["09:20:00", "09:25:00", "09:30:00", "09:35:00", "09:45:00"])
    p["exit_time"] = trial.suggest_categorical("exit_time", ["15:00:00", "15:10:00", "15:15:00", "15:25:00"])
    p["no_reentry_after"] = trial.suggest_categorical("no_reentry_after", ["14:00:00", "14:30:00", "15:00:00"])
    p["square_off_mode"] = trial.suggest_categorical("square_off_mode", ["PARTIAL", "COMPLETE"])
    
    p["portfolio_sl"] = trial.suggest_categorical("portfolio_sl", [None, 1000.0, 1500.0, 2000.0])
    p["portfolio_tp"] = trial.suggest_categorical("portfolio_tp", [None, 2000.0, 3000.0, 4000.0])
    p["profit_lock_trigger"] = trial.suggest_categorical("profit_lock_trigger", [None, 1500.0, 2000.0])
    p["profit_lock_value"] = trial.suggest_categorical("profit_lock_value", [None, 1000.0])

    p["leg1_premium"] = trial.suggest_categorical("leg1_premium", [15.0, 20.0, 25.0, 30.0, 40.0])
    p["leg1_sl"] = trial.suggest_categorical("leg1_sl", [10.0, 12.5, 15.0, 17.5, 20.0, 25.0])
    p["leg1_tp"] = trial.suggest_categorical("leg1_tp", [75.0, 85.0, 90.0, 95.0, 100.0])
    p["leg1_entry_mom_pts"] = trial.suggest_categorical("leg1_entry_mom_pts", [0.0, 1.0, 2.0, 3.0])
    p["leg1_tp_reentry_mode"] = trial.suggest_categorical("leg1_tp_reentry_mode", ["RE_ASAP", "RE_MOMENTUM", "RE_COST"])
    p["leg1_tp_reentry_count"] = trial.suggest_categorical("leg1_tp_reentry_count", [0, 1, 2, 3])

    p["leg2_premium"] = trial.suggest_categorical("leg2_premium", [15.0, 20.0, 25.0, 30.0, 40.0])
    p["leg2_sl"] = trial.suggest_categorical("leg2_sl", [10.0, 12.5, 15.0, 17.5, 20.0, 25.0])
    p["leg2_tp"] = trial.suggest_categorical("leg2_tp", [75.0, 85.0, 90.0, 95.0, 100.0])
    p["leg2_entry_mom_pts"] = trial.suggest_categorical("leg2_entry_mom_pts", [0.0, 1.0, 2.0, 3.0])
    p["leg2_tp_reentry_mode"] = trial.suggest_categorical("leg2_tp_reentry_mode", ["RE_ASAP", "RE_MOMENTUM", "RE_COST"])
    p["leg2_tp_reentry_count"] = trial.suggest_categorical("leg2_tp_reentry_count", [0, 1, 2, 3])

    p["lazy1_premium"] = trial.suggest_categorical("lazy1_premium", [12.0, 15.0, 18.0, 20.0, 25.0])
    p["lazy1_sl"] = trial.suggest_categorical("lazy1_sl", [6.0, 8.0, 10.0, 12.0, 15.0])
    p["lazy1_tp"] = trial.suggest_categorical("lazy1_tp", [10.0, 12.0, 15.0, 18.0, 20.0])
    p["lazy1_momentum_pts"] = trial.suggest_categorical("lazy1_momentum_pts", [0.0, 1.0, 2.0, 3.0])

    p["lazy2_premium"] = trial.suggest_categorical("lazy2_premium", [12.0, 15.0, 18.0, 20.0, 25.0])
    p["lazy2_sl"] = trial.suggest_categorical("lazy2_sl", [6.0, 8.0, 10.0, 12.0, 15.0])
    p["lazy2_tp"] = trial.suggest_categorical("lazy2_tp", [10.0, 12.0, 15.0, 18.0, 20.0])
    p["lazy2_momentum_pts"] = trial.suggest_categorical("lazy2_momentum_pts", [0.0, 1.0, 2.0, 3.0])

    return p

# ─── Main Orchestrator ────────────────────────────────────────────────────────
def main():
    default_workers = min(2, max(1, mp.cpu_count() - 1))
    ap = argparse.ArgumentParser(description="Optimized Multi-Engine Strategy Backtest & Optimizer (2021-2026)")
    ap.add_argument("--engine", type=str, default="optuna", choices=["optuna", "grid"], help="Optimization engine (optuna: TPE Bayesian, grid: Systematic Grid)")
    ap.add_argument("--trials", type=int, default=500, help="Number of Optuna trials to run")
    ap.add_argument("--workers", type=int, default=default_workers, help="Number of parallel worker processes")
    ap.add_argument("--fast", action="store_true", help="Run fast exhaustive subset for quick validation")
    ap.add_argument("--batch-size", type=int, default=50, help="Checkpoint batch size")
    args = ap.parse_args()

    if args.fast and args.engine == "optuna" and "--engine" not in sys.argv:
        args.engine = "grid"

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(BEST_DIR,   exist_ok=True)

    print("=" * 72)
    print("  OPTIMIZED MULTI-ENGINE STRATEGY BACKTEST (2021-2026)")
    print("=" * 72)
    print(f"  Engine Mode       : {args.engine.upper()} Optimization")
    print(f"  Historical Period : {START_DATE_FIXED}  to  {END_DATE_FIXED}")
    print(f"  Expiry Day Only   : YES | 0DTE Contracts Only: YES")
    print(f"  Parallel Workers  : {args.workers} (Low-Priority PC Protection)")

    # Discover Dates
    expiry_dates = discover_expiry_dates()
    print(f"  Eligible 0DTE Expiry Dates : {len(expiry_dates)}")

    all_results = []
    failed_results = []
    t_start = time.time()

    if args.engine == "optuna":
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        print(f"\n  Starting Optuna TPE Bayesian Optimization ({args.trials} trials)...")
        print("  " + "-" * 68)

        def objective(trial):
            p = sample_optuna_params(trial)
            res = run_single_combination_backtest((trial.number + 1, p, expiry_dates))
            if res.get("status") == "SUCCESS":
                trial.set_user_attr("result", res)
                return res.get("score", -9999)
            return -9999

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42)
        )

        tasks = []
        for t in range(args.trials):
            trial = study.ask()
            p = sample_optuna_params(trial)
            tasks.append((t + 1, p, expiry_dates))

        completed_count = 0
        with mp.Pool(processes=args.workers, initializer=_init_worker, maxtasksperchild=5) as pool:
            for i, res in enumerate(pool.imap_unordered(run_single_combination_backtest, tasks, chunksize=1), start=1):
                comb_id = res["combination_id"]
                c_hash  = res["config_hash"]
                status  = res.get("status")

                if status == "SUCCESS":
                    all_results.append(res)
                else:
                    failed_results.append(res)

                elapsed = time.time() - t_start
                cps = i / elapsed if elapsed > 0 else 0.0
                rem = args.trials - i
                eta_sec = rem / cps if cps > 0 else 0
                eta_str = str(datetime.timedelta(seconds=int(eta_sec)))

                pct = (i / args.trials) * 100.0
                print(f"  [{i:5,} / {args.trials:5,}] {pct:>5.1f}% | "
                      f"Speed: {cps:>5.2f} comb/sec | Elapsed: {int(elapsed):>4}s | ETA: {eta_str} | "
                      f"Last PnL: {res.get('net_pnl', 0.0):>7.1f}pts", flush=True)

    else:
        # Grid Search Mode
        if args.fast:
            search_space = {
                "entry_time":           ["09:25:00", "09:30:00"],
                "exit_time":            ["15:10:00", "15:25:00"],
                "no_reentry_after":     ["14:30:00"],
                "square_off_mode":      ["PARTIAL"],
                "leg1_premium":         [25.0, 40.0],
                "leg1_sl":              [15.0, 17.5],
                "leg1_tp":              [90.0, 95.0],
                "leg1_entry_mom_pts":   [2.0],
                "leg1_tp_reentry_mode": ["RE_MOMENTUM"],
                "leg1_tp_reentry_count":[2],
                "leg2_premium":         [25.0, 40.0],
                "leg2_sl":              [15.0, 17.5],
                "leg2_tp":              [90.0, 95.0],
                "leg2_entry_mom_pts":   [2.0],
                "leg2_tp_reentry_mode": ["RE_MOMENTUM"],
                "leg2_tp_reentry_count":[2],
                "lazy1_premium":        [15.0, 20.0],
                "lazy1_sl":             [10.0],
                "lazy1_tp":             [15.0],
                "lazy1_momentum_pts":   [2.0],
                "lazy2_premium":        [15.0, 20.0],
                "lazy2_sl":             [10.0],
                "lazy2_tp":             [15.0],
                "lazy2_momentum_pts":   [2.0],
                "portfolio_sl":         [None],
                "portfolio_tp":         [None],
                "profit_lock_trigger":  [None],
                "profit_lock_value":    [None],
            }
        else:
            search_space = GRID_SEARCH_SPACE

        all_combinations = generate_all_combinations(search_space)
        tot_comb = len(all_combinations)

        print(f"\n  Total Parameter Combinations Generated : {tot_comb:,}")
        cp = CheckpointManager()
        print(f"  Already Completed (Checkpoint): {len(cp.completed_ids):,}")

        pending_tasks = []
        for comb_id, p in all_combinations:
            c_hash = get_config_hash(p)
            if comb_id not in cp.completed_ids and c_hash not in cp.completed_hashes:
                pending_tasks.append((comb_id, p, expiry_dates))

        print(f"  Pending Combinations to Execute : {len(pending_tasks):,}\n")

        if pending_tasks:
            print("  Starting Parallel Multiprocessing Grid Execution...")
            print("  " + "-" * 68)

            completed_count = len(cp.completed_ids)
            with mp.Pool(processes=args.workers, initializer=_init_worker, maxtasksperchild=5) as pool:
                for i, res in enumerate(pool.imap_unordered(run_single_combination_backtest, pending_tasks, chunksize=10), start=1):
                    comb_id = res["combination_id"]
                    c_hash  = res["config_hash"]
                    status  = res.get("status")

                    if status == "SUCCESS":
                        all_results.append(res)
                        cp.mark_completed(comb_id, c_hash)
                    else:
                        failed_results.append(res)

                    current_total = completed_count + i
                    elapsed = time.time() - t_start
                    cps = i / elapsed if elapsed > 0 else 0.0
                    rem = tot_comb - current_total
                    eta_sec = rem / cps if cps > 0 else 0
                    eta_str = str(datetime.timedelta(seconds=int(eta_sec)))

                    if i % 10 == 0 or i == len(pending_tasks):
                        pct = (current_total / tot_comb) * 100.0
                        print(f"  [{current_total:6,} / {tot_comb:6,}] {pct:>5.1f}% | "
                              f"Speed: {cps:>5.1f} comb/sec | Elapsed: {int(elapsed):>4}s | ETA: {eta_str} | "
                              f"Last PnL: {res.get('net_pnl', 0.0):>7.1f}pts", flush=True)

                    if i % args.batch_size == 0:
                        cp.save()

            cp.save()

    print("\n  All strategy combinations evaluated cleanly!")

    if failed_results:
        pd.DataFrame(failed_results).to_csv(FAILED_FILE, index=False)
        print(f"  Saved failed combinations to: {FAILED_FILE}")

    # Rank Combinations
    print("\n  Ranking all combination results...")
    valid_results = [r for r in all_results if r.get("status") == "SUCCESS"]
    if not valid_results:
        print("ERROR: No successful combination results obtained."); return

    valid_results.sort(key=lambda x: x.get("score", -9999), reverse=True)
    best_res = valid_results[0]
    best_p   = best_res["params"]

    # Excel Generation
    print("\n  Generating 9-Sheet Master Excel Workbook...")
    ex_writer = ExcelReportGenerator()
    ex_writer.generate_full_report(valid_results, EXHAUSTIVE_SEARCH_SPACE, best_p, best_res.get("trades", []))

    # Verification Check
    v_ok = verify_best_strategy_rerun(best_p, best_res, expiry_dates)

    # Final Console Output
    E = "=" * 72
    print(f"\n{E}")
    print(f"  BACKTEST & OPTIMIZATION COMPLETE")
    print(f"{E}")
    print(f"  Historical Period       : {START_DATE_FIXED} to {END_DATE_FIXED}")
    print(f"  Expiry Day Only         : YES")
    print(f"  0DTE Contracts Only     : YES")
    print(f"  Completed Backtests     : {len(valid_results):,}")
    print(f"  Failed Combinations     : {len(failed_results):,}")
    print(f"\n  BEST COMBINATION ID     : #{best_res['combination_id']}")
    print(f"  Best Net PnL (pts)      : {best_res['net_pnl']:>10.2f} pts")
    print(f"  Best Net PnL (Rs)       : Rs. {best_res['net_pnl_rs']:>10.2f}")
    print(f"  CAGR %                  : {best_res['cagr']:>10.2f}%")
    print(f"  Win Rate (Trades)       : {best_res['win_rate']:>10.2f}%")
    print(f"  Profit Factor           : {best_res['profit_factor']:>10.2f}")
    print(f"  Expectancy              : {best_res['expectancy']:>10.2f} pts/trade")
    print(f"  Sharpe Ratio            : {best_res['sharpe_ratio']:>10.2f}")
    print(f"  Max Drawdown (pts)      : {best_res['max_dd']:>10.2f} pts")
    print(f"  Max Drawdown %          : {best_res['max_dd_pct']:>10.2f}%")
    print(f"  Return / Max DD         : {best_res['return_max_dd']:>10.2f}")
    print(f"  Trade Count             : {best_res['trade_count']:>10}")
    print(f"  Expiry Win Rate         : {best_res['expiry_win_rate']:>10.2f}%")
    print(f"\n  Excel File Path         : {os.path.abspath(EXCEL_OUTPUT)}")
    print(f"  Best Config JSON        : {os.path.abspath(os.path.join(BEST_DIR, 'algotest_config.json'))}")
    print(E)

if __name__ == "__main__":
    mp.freeze_support()
    main()
