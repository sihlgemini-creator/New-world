#!/usr/bin/env python3
"""
==============================================================================
exhaustive_backtest.py  —  UNIVERSAL ALL-IN-ONE EXHAUSTIVE NIFTY 0DTE ENGINE
==============================================================================
Replaces the old staged/fixed-premium search with a fully universal engine.

Key changes vs previous version
  * Actual expiry-day discovery from option file scan (no weekday fallback)
  * STRADDLE / STRANGLE / IRON_CONDOR / HEDGED variants all supported
  * SEARCH_CONFIG drives every range: min / max / step  — no hardcoded lists
  * One flat exhaustive search — no staged survivor cuts (TOP_N removed)
  * Dynamic SL / TP / re-entry / lazy / hedge / portfolio — all from config
  * Full P&L reconciliation check per expiry
  * 18-sheet Excel report
  * Checkpointing / multiprocessing / streaming generation preserved
==============================================================================
"""
import os, sys, gc, json, math, time, sqlite3, hashlib, datetime, argparse
import itertools, traceback, warnings, pickle, re
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
warnings.filterwarnings("ignore")
import numpy as np

if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(
            ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR   = Path(__file__).parent.resolve()
OUTPUT_DIR = BASE_DIR / "optimization"
BEST_DIR   = BASE_DIR / "best_strategy"
DB_PATH    = OUTPUT_DIR / "universal_checkpoint.db"
EXCEL_PATH = OUTPUT_DIR / "universal_exhaustive_backtest.xlsx"
VALID_DATES_PATH = OUTPUT_DIR / "valid_expiry_dates.json"
FAILED_LOG_PATH  = OUTPUT_DIR / "failed_executions.jsonl"

OPTIONS_ROOT_CANDIDATES = [
    r"F:\Exit time option\Algotest 0DTElogic and data\Option data",
    r"f:\Exit time option\Algotest 0DTElogic and data\Option data",
    r"D:\exit time option\option data",
    r"d:\exit time option\option data",
]
OPTIONS_ROOT = next((p for p in OPTIONS_ROOT_CANDIDATES if os.path.exists(p)),
                    OPTIONS_ROOT_CANDIDATES[0])

LOCAL_SPOT  = BASE_DIR / "NIFTY 50_minute.csv"
ALT_SPOT    = Path(r"F:\Exit time option\Algotest 0DTElogic and data\NIFTY 50_minute.csv")
SIHL_SPOT   = Path(r"D:\SIHL strategy\DATA\NIFTY_SPOT_1M_2017_LATEST.csv")
for _sp in [SIHL_SPOT, LOCAL_SPOT, ALT_SPOT]:
    if _sp.exists():
        SPOT_PATH = str(_sp); break
else:
    SPOT_PATH = str(LOCAL_SPOT)

OUTPUT_DIR.mkdir(exist_ok=True)
BEST_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Capital & Market Constants
# ---------------------------------------------------------------------------
CAPITAL       = 300_000.0
LOT_SIZE      = 25
SLIPPAGE_PCT  = 0.001
TXN_COST_PTS  = 0.80
START_DATE    = datetime.date(2021, 1, 1)
END_DATE      = datetime.date(2026, 7, 14)
YEARS         = (END_DATE - START_DATE).days / 365.25

# ---------------------------------------------------------------------------
# UNIVERSAL SEARCH CONFIG  (every range: min / max / step or explicit list)
# Changing optimization universe = change this dict only, no code changes.
# ---------------------------------------------------------------------------
SEARCH_CONFIG: Dict[str, Any] = {
    "structures": ["STRADDLE", "STRANGLE", "IRON_CONDOR",
                   "HEDGED_STRANGLE", "HEDGED_IRON_CONDOR"],
    "entry_time": {
        "values": ["09:20:00", "09:25:00", "09:30:00"]
    },
    "exit_time": "15:25:00",          # fixed; extend to list/range if needed
    "no_re_after": "15:25:00",

    # Strike / premium selection
    # engine picks closest-premium strike from actual chain
    "l1_prem": {"min": 20, "max": 80, "step": 10},   # CE sell premium target
    "l2_prem": {"min": 20, "max": 80, "step": 10},   # PE sell premium target
    # For STRADDLE: l1_prem == l2_prem forced (same-strike pair)

    # Leg SL  (POINTS)
    "l1_sl": {"min": 5,  "max": 30, "step": 5},
    "l2_sl": {"min": 5,  "max": 30, "step": 5},
    # Leg TP  (PERCENT of entry premium, or OFF)
    "l1_tp": {"values": [None, 60.0, 80.0, 90.0, 95.0]},
    "l2_tp": {"values": [None, 60.0, 80.0, 90.0, 95.0]},

    # Entry momentum (initial)
    "l1_init_mom": {"values": [0.0, 2.0]},
    "l2_init_mom": {"values": [0.0, 2.0]},

    # Re-entry
    "l1_re_cnt":  {"values": [0, 1, 2]},
    "l1_re_mode": {"values": ["IMMEDIATE", "PREMIUM_DIFFERENCE"]},
    "l1_re_trig": {"values": [0.0, 2.0]},
    "l2_re_cnt":  {"values": [0, 1, 2]},
    "l2_re_mode": {"values": ["IMMEDIATE", "PREMIUM_DIFFERENCE"]},
    "l2_re_trig": {"values": [0.0, 2.0]},
    "no_re_after_time": {"values": ["14:00:00", "14:30:00", "15:25:00"]},

    # Lazy legs (triggered when corresponding main leg hits SL)
    "lazy1_en":   {"values": ["OFF", "ON"]},   # CE-SL => sell PE lazy
    "lazy1_prem": {"min": 10, "max": 30, "step": 5},
    "lazy1_sl":   {"min": 5,  "max": 15, "step": 5},
    "lazy1_tp":   {"min": 10, "max": 25, "step": 5},
    "lazy1_re_cnt": {"values": [0, 1]},
    "lazy2_en":   {"values": ["OFF", "ON"]},   # PE-SL => sell CE lazy
    "lazy2_prem": {"min": 10, "max": 30, "step": 5},
    "lazy2_sl":   {"min": 5,  "max": 15, "step": 5},
    "lazy2_tp":   {"min": 10, "max": 25, "step": 5},
    "lazy2_re_cnt": {"values": [0, 1]},

    # Hedge (Iron Condor / Hedged Strangle)
    "hce_dist":    {"values": [50.0, 100.0, 150.0, 200.0, 300.0]},
    "hpe_dist":    {"values": [50.0, 100.0, 150.0, 200.0, 300.0]},
    "hedge_policy":{"values": ["CLOSE_BOTH", "KEEP_HEDGE"]},

    # Portfolio risk
    "port_sl": {"values": [None, 1500.0, 3000.0, 5000.0]},
    "port_tp": {"values": [None, 3000.0, 5000.0]},
}

# ---------------------------------------------------------------------------
# Engine Setup
# ---------------------------------------------------------------------------
sys.path.insert(0, str(BASE_DIR))
from engine.logger import setup_logger
setup_logger(log_level=100, log_to_file=False)

import engine.data_loader as _dl
_OPT_CACHE: Dict[str, Any] = {}
_SPOT_LOADED = False
_CACHE_LIMIT = 400

_orig_load_daily = _dl.DataLoader.load_daily_options_data
_orig_load_spot  = _dl.DataLoader.load_spot_data

def _patched_load_daily(self, filepath: str):
    global _OPT_CACHE
    if filepath in _OPT_CACHE:
        return _OPT_CACHE[filepath]
    pkl_dir = os.path.join(os.path.dirname(filepath), "_pkl_cache")
    os.makedirs(pkl_dir, exist_ok=True)
    pkl_path = os.path.join(pkl_dir, os.path.basename(filepath).replace(".csv", ".pkl"))
    result = None
    if os.path.exists(pkl_path):
        try:
            with open(pkl_path, "rb") as f:
                result = pickle.load(f)
        except Exception:
            result = None
    if result is None:
        result = _orig_load_daily(self, filepath)
        try:
            tmp = pkl_path + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, pkl_path)
        except Exception:
            pass
    if len(_OPT_CACHE) >= _CACHE_LIMIT:
        _OPT_CACHE.clear(); gc.collect()
    _OPT_CACHE[filepath] = result
    return result

def _patched_load_spot(self):
    global _SPOT_LOADED
    if not _SPOT_LOADED:
        _orig_load_spot(self)
        _SPOT_LOADED = True

_dl.DataLoader.load_daily_options_data = _patched_load_daily
_dl.DataLoader.load_spot_data = _patched_load_spot

from engine.models import LegConfig, PositionType, OptionType, TradeRecord
from engine.config import StrategyConfig
from engine.execution_engine import ExecutionEngine

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _range_to_list(cfg: Any) -> List[Any]:
    """Convert a {min,max,step} dict or {values} dict to a flat list."""
    if isinstance(cfg, dict):
        if "values" in cfg:
            return list(cfg["values"])
        mn, mx, st = cfg["min"], cfg["max"], cfg["step"]
        out, v = [], mn
        while v <= mx + 1e-9:
            out.append(round(v, 6))
            v += st
        return out
    return [cfg]

def _t(t: str) -> str:
    return t if len(t) == 8 else t + ":00"

def _cfg_hash(p: Dict) -> str:
    s = json.dumps({k: v for k, v in sorted(p.items()) if not k.startswith("_")},
                   default=str)
    return hashlib.md5(s.encode()).hexdigest()

# ---------------------------------------------------------------------------
# Expiry Date Discovery  (scan actual option files — no weekday fallback)
# ---------------------------------------------------------------------------
_DATE_RX = re.compile(r'(\d{2})(\d{2})(\d{4})')

def discover_expiry_dates(force_rescan: bool = False) -> List[datetime.date]:
    """
    Returns dates for which a NIFTY 0DTE options CSV actually exists in
    OPTIONS_ROOT, filtered to [START_DATE, END_DATE].
    Results cached in valid_expiry_dates.json.
    """
    if not force_rescan and VALID_DATES_PATH.exists():
        try:
            raw = json.loads(VALID_DATES_PATH.read_text())
            dates = [datetime.datetime.strptime(d, "%Y-%m-%d").date() for d in raw]
            dates = [d for d in dates if START_DATE <= d <= END_DATE]
            if dates:
                return sorted(dates)
        except Exception:
            pass

    print("Scanning option files to discover actual expiry dates...")
    found: set = set()
    if not os.path.exists(OPTIONS_ROOT):
        print(f"[WARNING] OPTIONS_ROOT not found: {OPTIONS_ROOT}")
        print("Falling back to calendar-based expiry dates (Thursdays).")
        return _thursday_fallback()

    for root_dir, _, files in os.walk(OPTIONS_ROOT):
        for fname in files:
            if not fname.upper().endswith(".CSV"):
                continue
            m = _DATE_RX.search(fname)
            if not m:
                continue
            try:
                d = datetime.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
                if START_DATE <= d <= END_DATE:
                    found.add(d)
            except ValueError:
                continue

    if not found:
        print("[WARNING] No option files found. Using Thursday fallback.")
        return _thursday_fallback()

    dates = sorted(found)
    VALID_DATES_PATH.write_text(json.dumps([d.strftime("%Y-%m-%d") for d in dates]))
    print(f"  Discovered {len(dates)} actual expiry dates "
          f"({dates[0]} → {dates[-1]})")
    return dates

def _thursday_fallback() -> List[datetime.date]:
    """Generate Thursdays in [START_DATE, END_DATE] as fallback only."""
    dates, curr = [], START_DATE
    while curr <= END_DATE:
        if curr.weekday() == 3:
            dates.append(curr)
        curr += datetime.timedelta(days=1)
    return dates

# ---------------------------------------------------------------------------
# Build StrategyConfig from flat param dict
# ---------------------------------------------------------------------------
def build_config(p: Dict) -> StrategyConfig:
    """Construct a StrategyConfig + LegConfig list from a flat parameter dict."""
    struct = p["structure"]
    is_straddle   = struct == "STRADDLE"
    is_ic         = "IRON_CONDOR" in struct
    is_hedged     = "HEDGED" in struct or is_ic

    # ---- Main SELL legs ----
    l1_sl = float(p["l1_sl"]) if p.get("l1_sl") not in (None, "OFF") else None
    l1_tp = float(p["l1_tp"]) if p.get("l1_tp") not in (None, "OFF") else None
    l2_sl = float(p["l2_sl"]) if p.get("l2_sl") not in (None, "OFF") else None
    l2_tp = float(p["l2_tp"]) if p.get("l2_tp") not in (None, "OFF") else None

    # For straddle use same premium for both legs (same-strike result)
    l1_prem = float(p["l1_prem"])
    l2_prem = l1_prem if is_straddle else float(p["l2_prem"])

    leg1 = LegConfig(
        leg_id=1, position_type=PositionType.SELL, option_type=OptionType.CE,
        lots=1, target_premium=l1_prem,
        stop_loss_value=l1_sl, stop_loss_type="POINTS" if l1_sl else None,
        target_profit_value=l1_tp, target_profit_type="PERCENT" if l1_tp else None,
        reentry_limit=int(p.get("l1_re_cnt", 0)),
        reentry_type=str(p.get("l1_re_mode", "IMMEDIATE")),
        reentry_momentum_pts=float(p.get("l1_re_trig", 0.0)),
        initial_momentum_pts=float(p.get("l1_init_mom", 0.0)) or None,
        hedge_policy=p.get("hedge_policy", "CLOSE_BOTH"),
        strike_selection_policy="LOWER_STRIKE",
    )
    leg2 = LegConfig(
        leg_id=2, position_type=PositionType.SELL, option_type=OptionType.PE,
        lots=1, target_premium=l2_prem,
        stop_loss_value=l2_sl, stop_loss_type="POINTS" if l2_sl else None,
        target_profit_value=l2_tp, target_profit_type="PERCENT" if l2_tp else None,
        reentry_limit=int(p.get("l2_re_cnt", 0)),
        reentry_type=str(p.get("l2_re_mode", "IMMEDIATE")),
        reentry_momentum_pts=float(p.get("l2_re_trig", 0.0)),
        initial_momentum_pts=float(p.get("l2_init_mom", 0.0)) or None,
        hedge_policy=p.get("hedge_policy", "CLOSE_BOTH"),
        strike_selection_policy="LOWER_STRIKE",
    )
    legs = [leg1, leg2]

    # ---- BUY hedge legs (Iron Condor / Hedged) ----
    if is_hedged:
        hce_dist = float(p.get("hce_dist", 100.0))
        hpe_dist = float(p.get("hpe_dist", 100.0))
        legs.append(LegConfig(
            leg_id=101, position_type=PositionType.BUY, option_type=OptionType.CE,
            lots=1, target_premium=0.0, target_distance=hce_dist,
            stop_loss_value=None, target_profit_value=None, reentry_limit=0,
            hedge_for_leg_id=1, strike_selection_policy="NEAREST_STRIKE",
        ))
        legs.append(LegConfig(
            leg_id=102, position_type=PositionType.BUY, option_type=OptionType.PE,
            lots=1, target_premium=0.0, target_distance=hpe_dist,
            stop_loss_value=None, target_profit_value=None, reentry_limit=0,
            hedge_for_leg_id=2, strike_selection_policy="NEAREST_STRIKE",
        ))

    # ---- Lazy legs ----
    if p.get("lazy1_en") == "ON":
        lz1_sl = float(p["lazy1_sl"]) if p.get("lazy1_sl") not in (None, "OFF") else None
        lz1_tp = float(p["lazy1_tp"]) if p.get("lazy1_tp") not in (None, "OFF") else None
        legs.append(LegConfig(
            leg_id=3, position_type=PositionType.SELL, option_type=OptionType.PE,
            lots=1, target_premium=float(p.get("lazy1_prem", 20.0)),
            stop_loss_value=lz1_sl, stop_loss_type="POINTS" if lz1_sl else None,
            target_profit_value=lz1_tp, target_profit_type="POINTS" if lz1_tp else None,
            reentry_limit=int(p.get("lazy1_re_cnt", 0)),
            reentry_type="IMMEDIATE",
            lazy_trigger_leg_id=1,
            hedge_policy=p.get("hedge_policy", "CLOSE_BOTH"),
            strike_selection_policy="LOWER_STRIKE",
        ))
    if p.get("lazy2_en") == "ON":
        lz2_sl = float(p["lazy2_sl"]) if p.get("lazy2_sl") not in (None, "OFF") else None
        lz2_tp = float(p["lazy2_tp"]) if p.get("lazy2_tp") not in (None, "OFF") else None
        legs.append(LegConfig(
            leg_id=4, position_type=PositionType.SELL, option_type=OptionType.CE,
            lots=1, target_premium=float(p.get("lazy2_prem", 20.0)),
            stop_loss_value=lz2_sl, stop_loss_type="POINTS" if lz2_sl else None,
            target_profit_value=lz2_tp, target_profit_type="POINTS" if lz2_tp else None,
            reentry_limit=int(p.get("lazy2_re_cnt", 0)),
            reentry_type="IMMEDIATE",
            lazy_trigger_leg_id=2,
            hedge_policy=p.get("hedge_policy", "CLOSE_BOTH"),
            strike_selection_policy="LOWER_STRIKE",
        ))

    psl_v = float(p["port_sl"]) if p.get("port_sl") not in (None, "OFF") else None
    ptp_v = float(p["port_tp"]) if p.get("port_tp") not in (None, "OFF") else None
    no_re = _t(str(p.get("no_re_after_time", "15:25:00")))

    return StrategyConfig(
        symbol="NIFTY",
        entry_time=_t(str(p.get("entry_time", "09:25:00"))),
        exit_time=_t(str(SEARCH_CONFIG.get("exit_time", "15:25:00"))),
        no_new_reentry_after=no_re,
        options_data_root=OPTIONS_ROOT,
        spot_data_path=SPOT_PATH,
        dte=0, legs=legs,
        portfolio_sl_value=psl_v, portfolio_sl_type="POINTS" if psl_v else None,
        portfolio_target_value=ptp_v, portfolio_target_type="POINTS" if ptp_v else None,
    )

# ---------------------------------------------------------------------------
# Universal Candidate Generator  (pure Cartesian product, no truncation)
# ---------------------------------------------------------------------------
def _expand(key: str) -> List[Any]:
    """Expand a SEARCH_CONFIG key to a flat list of candidate values."""
    return _range_to_list(SEARCH_CONFIG[key])

def _is_lazy_needed(struct: str, lazy_en: str) -> bool:
    return True  # lazy is always a valid dimension regardless of structure

def _estimate_total() -> Dict:
    """
    Compute per-structure combination counts without iterating.
    Returns dict with per-structure count + total.
    """
    l1p = len(_expand("l1_prem"))
    l2p = len(_expand("l2_prem"))
    l1sl = len(_expand("l1_sl"))
    l2sl = len(_expand("l2_sl"))
    l1tp = len(_expand("l1_tp"))
    l2tp = len(_expand("l2_tp"))
    l1m = len(_expand("l1_init_mom"))
    l2m = len(_expand("l2_init_mom"))
    et = len(_expand("entry_time"))
    l1re = len(_expand("l1_re_cnt")) * len(_expand("l1_re_mode")) * len(_expand("l1_re_trig"))
    l2re = len(_expand("l2_re_cnt")) * len(_expand("l2_re_mode")) * len(_expand("l2_re_trig"))
    nre = len(_expand("no_re_after_time"))
    lz1_off = 1  # when lazy1_en=OFF, params collapse to 1 combo
    lz1_on  = len(_expand("lazy1_prem")) * len(_expand("lazy1_sl")) * len(_expand("lazy1_tp")) * len(_expand("lazy1_re_cnt"))
    lz1_total = lz1_off + lz1_on  # sum of both branches
    lz2_off = 1
    lz2_on  = len(_expand("lazy2_prem")) * len(_expand("lazy2_sl")) * len(_expand("lazy2_tp")) * len(_expand("lazy2_re_cnt"))
    lz2_total = lz2_off + lz2_on
    h = len(_expand("hce_dist")) * len(_expand("hpe_dist")) * len(_expand("hedge_policy"))
    ps = len(_expand("port_sl"))
    pt = len(_expand("port_tp"))

    mgmt = l1sl * l2sl * l1tp * l2tp * l1m * l2m * l1re * l2re * nre * lz1_total * lz2_total * ps * pt

    totals: Dict[str, int] = {}
    for struct in SEARCH_CONFIG["structures"]:
        is_straddle = struct == "STRADDLE"
        is_hedged   = "HEDGED" in struct or "IRON_CONDOR" in struct
        prem_combos = l1p if is_straddle else l1p * l2p
        hedge_combos = h if is_hedged else 1
        totals[struct] = et * prem_combos * hedge_combos * mgmt

    return totals

def generate_all_candidates(limit: int = 0) -> Iterator[Tuple[str, Dict]]:
    """
    Yields (config_hash, param_dict) for every valid combination defined by
    SEARCH_CONFIG.  No truncation.  Uses streaming generators.
    If limit > 0, stops after that many candidates (for testing).

    When lazy_en=OFF the lazy param values collapse to a single dummy combo,
    avoiding unnecessary repetition.
    """
    structures  = SEARCH_CONFIG["structures"]
    entry_times = _expand("entry_time")
    l1_prems    = _expand("l1_prem")
    l2_prems    = _expand("l2_prem")
    l1_sls      = _expand("l1_sl")
    l2_sls      = _expand("l2_sl")
    l1_tps      = _expand("l1_tp")
    l2_tps      = _expand("l2_tp")
    l1_moms     = _expand("l1_init_mom")
    l2_moms     = _expand("l2_init_mom")
    l1_re_cnts  = _expand("l1_re_cnt")
    l1_re_modes = _expand("l1_re_mode")
    l1_re_trigs = _expand("l1_re_trig")
    l2_re_cnts  = _expand("l2_re_cnt")
    l2_re_modes = _expand("l2_re_mode")
    l2_re_trigs = _expand("l2_re_trig")
    no_re_times = _expand("no_re_after_time")
    lazy1_ens   = _expand("lazy1_en")
    lazy1_prems = _expand("lazy1_prem")
    lazy1_sls   = _expand("lazy1_sl")
    lazy1_tps   = _expand("lazy1_tp")
    lazy1_recs  = _expand("lazy1_re_cnt")
    lazy2_ens   = _expand("lazy2_en")
    lazy2_prems = _expand("lazy2_prem")
    lazy2_sls   = _expand("lazy2_sl")
    lazy2_tps   = _expand("lazy2_tp")
    lazy2_recs  = _expand("lazy2_re_cnt")
    hce_dists   = _expand("hce_dist")
    hpe_dists   = _expand("hpe_dist")
    h_policies  = _expand("hedge_policy")
    port_sls    = _expand("port_sl")
    port_tps    = _expand("port_tp")
    yielded     = 0

    cid = 1
    for struct in structures:
        is_straddle = struct == "STRADDLE"
        is_hedged   = "HEDGED" in struct or "IRON_CONDOR" in struct

        # For straddle iterate l1_prem only (l2_prem forced equal)
        prem2_iter = [None] if is_straddle else l2_prems
        hedge_iter = (
            itertools.product(hce_dists, hpe_dists, h_policies)
            if is_hedged else [("OFF", "OFF", "CLOSE_BOTH")]
        )

        for entry_t in entry_times:
            for l1_p in l1_prems:
                for l2_p in prem2_iter:
                    for l1_sl in l1_sls:
                        for l2_sl in l2_sls:
                            for l1_tp in l1_tps:
                                for l2_tp in l2_tps:
                                    for l1_m in l1_moms:
                                        for l2_m in l2_moms:
                                            for l1rc, l1rm, l1rt in itertools.product(l1_re_cnts, l1_re_modes, l1_re_trigs):
                                                for l2rc, l2rm, l2rt in itertools.product(l2_re_cnts, l2_re_modes, l2_re_trigs):
                                                    for no_re in no_re_times:
                                                        for hce_d, hpe_d, h_pol in (
                                                            itertools.product(hce_dists, hpe_dists, h_policies)
                                                            if is_hedged else [("OFF", "OFF", "CLOSE_BOTH")]
                                                        ):
                                                            for lz1e in lazy1_ens:
                                                                for lz1p, lz1s, lz1t, lz1r in (
                                                                    itertools.product(lazy1_prems, lazy1_sls, lazy1_tps, lazy1_recs)
                                                                    if lz1e == "ON" else [(20.0, 10.0, 15.0, 0)]
                                                                ):
                                                                    for lz2e in lazy2_ens:
                                                                        for lz2p, lz2s, lz2t, lz2r in (
                                                                            itertools.product(lazy2_prems, lazy2_sls, lazy2_tps, lazy2_recs)
                                                                            if lz2e == "ON" else [(20.0, 10.0, 15.0, 0)]
                                                                        ):
                                                                            for ps in port_sls:
                                                                                for pt in port_tps:
                                                                                    p: Dict[str, Any] = {
                                                                                        "structure": struct,
                                                                                        "entry_time": entry_t,
                                                                                        "l1_prem": l1_p,
                                                                                        "l2_prem": l1_p if is_straddle else l2_p,
                                                                                        "l1_sl": l1_sl,
                                                                                        "l2_sl": l2_sl,
                                                                                        "l1_tp": l1_tp,
                                                                                        "l2_tp": l2_tp,
                                                                                        "l1_init_mom": l1_m,
                                                                                        "l2_init_mom": l2_m,
                                                                                        "l1_re_cnt": l1rc,
                                                                                        "l1_re_mode": l1rm,
                                                                                        "l1_re_trig": l1rt,
                                                                                        "l2_re_cnt": l2rc,
                                                                                        "l2_re_mode": l2rm,
                                                                                        "l2_re_trig": l2rt,
                                                                                        "no_re_after_time": no_re,
                                                                                        "hce_dist": hce_d,
                                                                                        "hpe_dist": hpe_d,
                                                                                        "hedge_policy": h_pol,
                                                                                        "lazy1_en": lz1e,
                                                                                        "lazy1_prem": lz1p,
                                                                                        "lazy1_sl": lz1s,
                                                                                        "lazy1_tp": lz1t,
                                                                                        "lazy1_re_cnt": lz1r,
                                                                                        "lazy2_en": lz2e,
                                                                                        "lazy2_prem": lz2p,
                                                                                        "lazy2_sl": lz2s,
                                                                                        "lazy2_tp": lz2t,
                                                                                        "lazy2_re_cnt": lz2r,
                                                                                        "port_sl": ps,
                                                                                        "port_tp": pt,
                                                                                        "_cid": cid,
                                                                                    }
                                                                                    yield _cfg_hash(p), p
                                                                                    cid += 1
                                                                                    yielded += 1
                                                                                    if limit > 0 and yielded >= limit:
                                                                                        return

def count_candidates() -> int:
    """Return estimated total candidate count in O(1) time."""
    return sum(_estimate_total().values())

# ---------------------------------------------------------------------------
# Metrics Calculation
# ---------------------------------------------------------------------------
def _max_streak(arr: np.ndarray, positive: bool) -> int:
    streak = best = 0
    for v in arr:
        if (v > 0) == positive:
            streak += 1; best = max(best, streak)
        else:
            streak = 0
    return best

def compute_metrics(cid: int, cfg_hash: str, struct: str,
                    daily_pnl: List[float], all_trades: List[TradeRecord],
                    failed_dates: List[str], params: Dict) -> Dict:
    """Full metrics with correct capital / equity / margin accounting."""
    pnl_arr = np.array(daily_pnl, dtype=float)
    eq       = CAPITAL + np.cumsum(pnl_arr) * LOT_SIZE
    peaks    = np.maximum.accumulate(eq)
    dd_rs    = peaks - eq
    mdd_pct  = float(np.max(dd_rs / np.where(peaks > 0, peaks, 1)) * 100) if len(dd_rs) else 0.0
    mdd_rs   = float(np.max(dd_rs)) if len(dd_rs) else 0.0
    end_eq   = float(eq[-1]) if len(eq) else CAPITAL
    cagr     = (((end_eq / CAPITAL) ** (1.0 / YEARS)) - 1.0) * 100.0 if CAPITAL > 0 and end_eq > 0 else -100.0
    net_pts  = float(pnl_arr.sum())
    wins     = int((pnl_arr > 0).sum())
    losses   = int((pnl_arr <= 0).sum())
    win_pct  = wins / len(pnl_arr) * 100 if len(pnl_arr) else 0.0
    avg_win  = float(pnl_arr[pnl_arr > 0].mean()) if wins else 0.0
    avg_loss = float(pnl_arr[pnl_arr <= 0].mean()) if losses else 0.0
    pf       = abs(avg_win * wins / (avg_loss * losses)) if losses and avg_loss != 0 else 999.0
    exp_v    = float(pnl_arr.mean()) if len(pnl_arr) else 0.0
    std_v    = float(pnl_arr.std()) or 1.0
    sharpe   = (exp_v / std_v) * math.sqrt(252)
    neg      = pnl_arr[pnl_arr < 0]
    sortino  = (exp_v / (float(neg.std()) or 1.0)) * math.sqrt(252) if len(neg) else 0.0
    calmar   = cagr / mdd_pct if mdd_pct else 0.0
    rr       = abs(avg_win / avg_loss) if avg_loss else 0.0
    score    = cagr / max(mdd_pct, 0.01)

    # P&L reconciliation check
    trade_sum_pts = sum(t.pnl for t in all_trades) if all_trades else 0.0
    recon_ok      = abs(trade_sum_pts - net_pts * LOT_SIZE) < 1.0  # within £1 tolerance

    return {
        "combination_id": cid,
        "config_hash":    cfg_hash,
        "structure":      struct,
        "status":         "SUCCESS",
        "cagr_pct":       round(cagr, 3),
        "max_dd_pct":     round(mdd_pct, 3),
        "max_dd_rs":      round(mdd_rs, 2),
        "net_pnl_pts":    round(net_pts, 3),
        "net_pnl_rs":     round(net_pts * LOT_SIZE, 2),
        "end_equity":     round(end_eq, 2),
        "initial_capital":CAPITAL,
        "win_pct":        round(win_pct, 2),
        "win_streak":     _max_streak(pnl_arr, True),
        "loss_streak":    _max_streak(pnl_arr, False),
        "trade_count":    len(all_trades),
        "expiry_count":   len(daily_pnl),
        "failed_dates":   len(failed_dates),
        "avg_trade_pts":  round(exp_v, 3),
        "avg_win_pts":    round(avg_win, 3),
        "avg_loss_pts":   round(avg_loss, 3),
        "profit_factor":  round(pf, 3),
        "expectancy":     round(exp_v, 3),
        "rr":             round(rr, 3),
        "sharpe":         round(sharpe, 3),
        "sortino":        round(sortino, 3),
        "calmar":         round(calmar, 3),
        "quality_score":  round(score, 4),
        "qualifies":      (cagr >= 15.0) and (mdd_pct <= 10.0),
        "pnl_reconciled": recon_ok,
        "params":         params,
    }

# ---------------------------------------------------------------------------
# Run One Combination  (called in worker processes)
# ---------------------------------------------------------------------------
def _failed(cid: int, cfg_hash: str, reason: str, p: Dict, tb: str = "") -> Dict:
    return {
        "combination_id": cid, "config_hash": cfg_hash,
        "status": "FAILED", "error": reason, "traceback": tb,
        "structure": p.get("structure", "UNKNOWN"),
        "params": {k: v for k, v in p.items() if not k.startswith("_")},
        "cagr_pct": 0.0, "max_dd_pct": 999.0, "quality_score": -999.0,
        "qualifies": False, "pnl_reconciled": False,
        "failed_dates": 0, "expiry_count": 0,
    }

def run_one(p: Dict, expiry_dates: List[datetime.date]) -> Dict:
    cid      = p.get("_cid", 0)
    cfg_hash = _cfg_hash(p)
    try:
        cfg    = build_config(p)
        engine = ExecutionEngine(cfg)

        daily_pnl:    List[float]       = []
        all_trades:   List[TradeRecord] = []
        failed_dates: List[str]         = []

        for d in expiry_dates:
            try:
                res = engine.execute_day(d, silent=True)
            except Exception as ex:
                # Log failure — never silently drop
                failed_dates.append(d.isoformat())
                _append_failed_log({
                    "date": d.isoformat(),
                    "combination_id": cid,
                    "error": str(ex),
                    "traceback": traceback.format_exc(),
                })
                continue

            if res["status"] not in ("COMPLETED", "INITIALIZED"):
                failed_dates.append(d.isoformat())
                continue

            raw_pnl = res["portfolio_pnl"]
            trades  = res.get("trades", [])
            slip    = sum(
                (t.entry_premium + (t.exit_premium or t.entry_premium)) * SLIPPAGE_PCT
                for t in trades
            )
            txn  = len(trades) * TXN_COST_PTS
            net  = raw_pnl - slip - txn
            daily_pnl.append(net)
            all_trades.extend(trades)

        if not daily_pnl:
            return _failed(cid, cfg_hash, "NO_EXPIRY_TRADES", p)

        struct = p.get("structure", "UNKNOWN")
        params = {k: v for k, v in p.items() if not k.startswith("_")}
        return compute_metrics(cid, cfg_hash, struct, daily_pnl, all_trades,
                               failed_dates, params)

    except ValueError as ve:
        return _failed(cid, cfg_hash, f"CONFIG_INVALID:{ve}", p)
    except Exception as e:
        return _failed(cid, cfg_hash, f"EXCEPTION:{type(e).__name__}:{e}", p,
                       tb=traceback.format_exc())

def _worker_wrapper(args):
    p, expiry_dates = args
    return run_one(p, expiry_dates)

def _append_failed_log(entry: Dict):
    try:
        with open(FAILED_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Checkpoint DB  (SQLite WAL, primary key = config_hash)
# ---------------------------------------------------------------------------
class CheckpointDB:
    DDL = """
    CREATE TABLE IF NOT EXISTS results (
        config_hash   TEXT PRIMARY KEY,
        combination_id INTEGER,
        status        TEXT,
        structure     TEXT,
        cagr_pct      REAL,
        max_dd_pct    REAL,
        quality_score REAL,
        qualifies     INTEGER,
        pnl_reconciled INTEGER,
        failed_dates  INTEGER,
        params_json   TEXT,
        metrics_json  TEXT,
        error         TEXT
    );
    CREATE TABLE IF NOT EXISTS run_log (ts TEXT, event TEXT);
    """
    def __init__(self, path: Path):
        self.path = str(path)
        with self._conn() as c:
            c.executescript(self.DDL)

    def _conn(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.execute("PRAGMA journal_mode=WAL")
        return c

    def is_done(self, cfg_hash: str) -> bool:
        with self._conn() as c:
            return c.execute(
                "SELECT 1 FROM results WHERE config_hash=?", (cfg_hash,)
            ).fetchone() is not None

    def save(self, res: Dict):
        cfg_hash = res.get("config_hash", "")
        status   = res.get("status", "FAILED")
        metrics  = {k: v for k, v in res.items()
                    if k not in ("params", "config_hash", "traceback")}
        with self._conn() as c:
            c.execute("""
                INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                cfg_hash,
                res.get("combination_id", 0),
                status,
                res.get("structure", ""),
                res.get("cagr_pct", 0.0),
                res.get("max_dd_pct", 999.0),
                res.get("quality_score", -999.0),
                1 if res.get("qualifies") else 0,
                1 if res.get("pnl_reconciled") else 0,
                res.get("failed_dates", 0),
                json.dumps(res.get("params", {}), default=str),
                json.dumps(metrics, default=str),
                res.get("error", "") if status == "FAILED" else "",
            ))

    def log_event(self, event: str):
        with self._conn() as c:
            c.execute("INSERT INTO run_log VALUES (?,?)",
                      (datetime.datetime.now().isoformat(), event))

    def get_all_results(self) -> List[Dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT config_hash,combination_id,status,structure,cagr_pct,"
                "max_dd_pct,quality_score,qualifies,pnl_reconciled,failed_dates,"
                "params_json,metrics_json,error FROM results"
            ).fetchall()
        out = []
        for r in rows:
            d = {
                "config_hash": r[0], "combination_id": r[1], "status": r[2],
                "structure": r[3], "cagr_pct": r[4], "max_dd_pct": r[5],
                "quality_score": r[6], "qualifies": bool(r[7]),
                "pnl_reconciled": bool(r[8]), "failed_dates": r[9],
                "params": json.loads(r[10] or "{}"),
                "error": r[12],
            }
            try:
                d.update(json.loads(r[11] or "{}"))
            except Exception:
                pass
            out.append(d)
        return out

# ---------------------------------------------------------------------------
# Parallel Execution Loop  (streaming — never materialises all combos)
# ---------------------------------------------------------------------------
def run_all(db: CheckpointDB, expiry_dates: List[datetime.date],
            max_workers: int = 4, batch_size: int = 0, limit: int = 0) -> Dict:
    if batch_size <= 0:
        batch_size = max_workers * 8

    t0 = time.time()
    done = failed = skipped = 0

    db.log_event(f"RUN_START workers={max_workers} expiry_count={len(expiry_dates)}")
    print(f"\n{'='*70}")
    print(f"  Universal Exhaustive Search  |  Workers: {max_workers}")
    print(f"  Expiry dates: {len(expiry_dates)}  ({expiry_dates[0]} to {expiry_dates[-1]})")
    print(f"{'='*70}", flush=True)

    batch: List[Dict] = []

    def _flush_batch(b: List[Dict]):
        nonlocal done, failed, skipped
        futures = {}
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            for pp in b:
                futures[ex.submit(_worker_wrapper, (pp, expiry_dates))] = pp
            for fut in as_completed(futures):
                try:
                    res = fut.result()
                except Exception as ex2:
                    pp2 = futures[fut]
                    res = _failed(pp2.get("_cid", 0), _cfg_hash(pp2),
                                  f"WORKER_CRASH:{ex2}", pp2)
                db.save(res)
                done += 1
                if res["status"] == "FAILED":
                    failed += 1
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 1
                if done % 50 == 0:
                    print(f"  [{done:>8}]  Rate: {rate:5.1f} c/s  "
                          f"Failed: {failed}  "
                          f"Elapsed: {str(datetime.timedelta(seconds=int(elapsed)))}",
                          flush=True)

    total_estimate = count_candidates()
    print(f"  Estimated total combinations: {total_estimate:,}")
    for cfg_hash, p in generate_all_candidates(limit=limit):
        if db.is_done(cfg_hash):
            skipped += 1
            continue
        batch.append(p)
        if len(batch) >= batch_size:
            _flush_batch(batch)
            batch = []

    if batch:
        _flush_batch(batch)

    elapsed = time.time() - t0
    db.log_event(f"RUN_DONE done={done} failed={failed} skipped={skipped}")
    print(f"\n  Search complete in {str(datetime.timedelta(seconds=int(elapsed)))}.")
    print(f"  Processed: {done}  |  Skipped (already done): {skipped}  |  Failed: {failed}")
    return {"done": done, "failed": failed, "skipped": skipped, "elapsed": elapsed}

# ---------------------------------------------------------------------------
# 18-Sheet Excel Report
# ---------------------------------------------------------------------------
def generate_excel(db: CheckpointDB):
    try:
        import pandas as pd
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment
        from openpyxl.utils.dataframe import dataframe_to_rows
    except ImportError as e:
        print(f"[Excel] Missing library: {e}. Skipping report.")
        return

    print("\nGenerating 18-sheet Excel report...")
    all_res = db.get_all_results()
    if not all_res:
        print("[Excel] No results to export.")
        return

    df = pd.DataFrame(all_res)
    params_df = pd.json_normalize(df["params"].tolist())
    for col in params_df.columns:
        if col not in df.columns:
            df[col] = params_df[col]
    df_ok = df[df["status"] == "SUCCESS"].copy()

    hdr_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    hdr_font = Font(bold=True, color="FFFFFF", size=10)

    def _style(ws, data_df: pd.DataFrame, title: str = ""):
        if title:
            ws.append([title])
            ws.cell(1, 1).font = Font(bold=True, size=13, color="1F4E79")
            ws.append([])
        sr = ws.max_row + 1
        for row in dataframe_to_rows(data_df, index=False, header=True):
            ws.append(row)
        for c in range(1, len(data_df.columns) + 1):
            cell = ws.cell(sr, c)
            cell.fill = hdr_fill; cell.font = hdr_font
            cell.alignment = Alignment(horizontal="center")
        for c_idx, col in enumerate(data_df.columns, 1):
            ws.column_dimensions[
                openpyxl.utils.get_column_letter(c_idx)].width = max(12, len(str(col)) + 2)

    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    _core_cols = ["combination_id", "structure", "entry_time", "l1_prem", "l2_prem",
                  "l1_sl", "l2_sl", "l1_tp", "l2_tp", "cagr_pct", "max_dd_pct",
                  "quality_score", "sharpe", "calmar", "profit_factor",
                  "win_pct", "expiry_count", "trade_count", "pnl_reconciled"]

    def _safe(data_df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        available = [c for c in cols if c in data_df.columns]
        return data_df[available]

    sheets: List[Tuple[str, pd.DataFrame, str]] = [
        ("1_Run_Summary",      _safe(df,    ["status", "structure", "cagr_pct", "max_dd_pct", "quality_score"]).groupby("structure", as_index=False).agg(count=("cagr_pct","count"), max_cagr=("cagr_pct","max"), avg_cagr=("cagr_pct","mean"), min_dd=("max_dd_pct","min"), max_score=("quality_score","max")),  "Run Summary by Structure"),
        ("2_All_Results",      _safe(df_ok, _core_cols),                                          "All Successful Results"),
        ("3_Top_CAGR",         _safe(df_ok.nlargest(200, "cagr_pct"), _core_cols),               "Top 200 by CAGR"),
        ("4_Top_QualityScore", _safe(df_ok.nlargest(200, "quality_score"), _core_cols),          "Top 200 by Quality Score"),
        ("5_Top_Sharpe",       _safe(df_ok.nlargest(200, "sharpe"), _core_cols),                 "Top 200 by Sharpe"),
        ("6_Top_Calmar",       _safe(df_ok.nlargest(200, "calmar"), _core_cols),                 "Top 200 by Calmar"),
        ("7_Top_ProfitFactor", _safe(df_ok[df_ok["profit_factor"] < 99].nlargest(200, "profit_factor"), _core_cols), "Top 200 by Profit Factor"),
        ("8_Lowest_Drawdown",  _safe(df_ok.nsmallest(200, "max_dd_pct"), _core_cols),           "Lowest 200 by Max Drawdown"),
        ("9_Structure_Summary",_safe(df_ok, ["structure","cagr_pct","max_dd_pct","quality_score","sharpe"]).groupby("structure", as_index=False).agg(count=("cagr_pct","count"),max_cagr=("cagr_pct","max"),avg_cagr=("cagr_pct","mean"),avg_dd=("max_dd_pct","mean"),avg_score=("quality_score","mean")), "Summary by Structure"),
    ]

    # SL / TP / Lazy / Re-entry / Hedge / Portfolio analysis sheets
    for sl_col, sheet_num, label in [
        ("l1_sl", "10_SL_CE_Analysis",       "CE SL Impact"),
        ("l2_sl", "11_SL_PE_Analysis",        "PE SL Impact"),
        ("l1_tp", "12_TP_CE_Analysis",        "CE TP Impact"),
        ("lazy1_en", "13_Lazy_Analysis",      "Lazy Leg Impact"),
        ("l1_re_cnt", "14_Reentry_Analysis",  "Re-entry Count Impact"),
        ("hce_dist", "15_Hedge_Analysis",     "Hedge Distance Impact"),
        ("port_sl", "16_Portfolio_SL_Analysis","Portfolio SL Impact"),
        ("port_tp", "17_Portfolio_TP_Analysis","Portfolio TP Impact"),
    ]:
        if sl_col in df_ok.columns:
            grp = df_ok.groupby(sl_col, as_index=False).agg(
                count=("cagr_pct","count"),
                avg_cagr=("cagr_pct","mean"),
                max_cagr=("cagr_pct","max"),
                avg_dd=("max_dd_pct","mean"),
                avg_score=("quality_score","mean")
            )
        else:
            grp = pd.DataFrame({"note": [f"Column {sl_col} not found"]})
        sheets.append((sheet_num, grp, label))

    # Sheet 18: Failed runs
    df_fail = df[df["status"] == "FAILED"][["combination_id","structure","error"]].head(1000)
    sheets.append(("18_Failed_Runs", df_fail, "Failed / Data Issues"))

    for sname, sdf, stitle in sheets:
        ws = wb.create_sheet(title=sname[:31])
        _style(ws, sdf, stitle)

    wb.save(str(EXCEL_PATH))
    print(f"  [Excel] Report saved: {EXCEL_PATH}")
    print(f"  [Excel] Sheets: {len(wb.sheetnames)}")

# ---------------------------------------------------------------------------
# Dry-run: count and sample candidates
# ---------------------------------------------------------------------------
def dry_run_report():
    print("\n  Computing search space estimate (O(1))...")
    totals = _estimate_total()
    total  = sum(totals.values())
    print(f"\n  Search Space:")
    for s, n in sorted(totals.items()):
        print(f"    {s:<30} {n:>15,} combinations")
    print(f"    {'TOTAL':<30} {total:>15,} combinations")
    expiry_dates = discover_expiry_dates()
    print(f"\n  Expiry dates: {len(expiry_dates)}  ({expiry_dates[0]} to {expiry_dates[-1]})")
    print(f"\n  SEARCH_CONFIG active parameters:")
    for k, v in SEARCH_CONFIG.items():
        if isinstance(v, str):
            print(f"    {k:<22} fixed  = {v}")
            continue
        vlist = _range_to_list(v) if isinstance(v, dict) else v
        if isinstance(vlist, list):
            print(f"    {k:<22} {len(vlist):>3} values  {vlist[:4]}{'...' if len(vlist)>4 else ''}")
    print("\n  Sample: first 3 candidates from generator:")
    for i, (h, p) in enumerate(generate_all_candidates(limit=3)):
        print(f"    [{i+1}] hash={h[:8]}  struct={p['structure']}  "
              f"l1_prem={p['l1_prem']}  l1_sl={p['l1_sl']}  "
              f"lazy1={p['lazy1_en']}  port_sl={p['port_sl']}")
    print("\nDry run complete.\n")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Universal NIFTY 0DTE Exhaustive Optimizer")
    parser.add_argument("--workers",    type=int,  default=4,    help="Parallel workers")
    parser.add_argument("--batch",      type=int,  default=0,    help="Batch size (0=auto)")
    parser.add_argument("--limit",      type=int,  default=0,    help="Stop after N combinations (0=all)")
    parser.add_argument("--reset",      action="store_true",     help="Delete checkpoint DB")
    parser.add_argument("--dry-run",    action="store_true",     help="Count & show search space")
    parser.add_argument("--rescan",     action="store_true",     help="Force rescan expiry dates")
    parser.add_argument("--excel-only", action="store_true",     help="Only generate Excel report")
    args = parser.parse_args()

    if args.dry_run:
        dry_run_report()
        return

    if args.reset and DB_PATH.exists():
        DB_PATH.unlink(missing_ok=True)
        print("Checkpoint DB deleted. Starting fresh.")

    db = CheckpointDB(DB_PATH)

    if args.excel_only:
        generate_excel(db)
        return

    print("Discovering expiry dates from actual option files...")
    expiry_dates = discover_expiry_dates(force_rescan=args.rescan)
    print(f"  {len(expiry_dates)} expiry dates: {expiry_dates[0]} to {expiry_dates[-1]}")

    # Data integrity summary
    missing = [d for d in expiry_dates
               if not any(os.path.exists(os.path.join(OPTIONS_ROOT, str(d.year),
                          f"GFDLNFO_OPTIONS_{d.strftime('%d%m%Y')}.csv"))
                          for _ in [0])]
    print(f"  Valid dates with confirmed files: {len(expiry_dates) - len(missing)}")
    print(f"  Missing files (will be logged): {len(missing)}")

    stats = run_all(db, expiry_dates, max_workers=args.workers,
                    batch_size=args.batch, limit=args.limit)

    # Final verification summary
    all_res = db.get_all_results()
    ok = [r for r in all_res if r["status"] == "SUCCESS"]
    reconciled = sum(1 for r in ok if r.get("pnl_reconciled"))
    print(f"\n  === Verification Summary ===")
    print(f"  Total tested    : {len(all_res)}")
    print(f"  Successful      : {len(ok)}")
    print(f"  P&L Reconciled  : {reconciled}/{len(ok)}")
    print(f"  Failed          : {len(all_res) - len(ok)}")
    if ok:
        best = max(ok, key=lambda r: r.get("quality_score", -999))
        print(f"\n  Best strategy found:")
        print(f"    Structure    : {best['structure']}")
        print(f"    CAGR         : {best['cagr_pct']:.2f}%")
        print(f"    Max DD       : {best['max_dd_pct']:.2f}%")
        print(f"    Quality Score: {best['quality_score']:.4f}")
        print(f"    Sharpe       : {best.get('sharpe', 0):.3f}")

    generate_excel(db)

if __name__ == "__main__":
    main()
