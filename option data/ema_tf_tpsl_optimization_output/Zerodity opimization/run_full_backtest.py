"""
==============================================================================
AlgoTest Lazy Leg Nifty Strategy - Standalone Full Backtest Engine (2021-2026)
Runs continuous 2021-2026 expiry-day simulation on best optimized strategy
and extracts detailed trade logs, sequence attribution, and performance tables.
==============================================================================
"""
import os, sys, time, json, datetime, warnings, pickle
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional

warnings.filterwarnings("ignore")

# ─── HARD RULES & CONSTANTS ───────────────────────────────────────────────────
EXPIRY_DAY_ONLY   = True
OPTIONS_DATA_ROOT = os.environ.get("OPTIONS_DATA_ROOT", r"f:\Exit time option\Algotest 0DTElogic and data\Option data")
if not os.path.exists(OPTIONS_DATA_ROOT) and os.path.exists(r"d:\exit time option\option data"):
    OPTIONS_DATA_ROOT = r"d:\exit time option\option data"

SPOT_DATA_PATH = os.environ.get("SPOT_DATA_PATH", os.path.join(os.path.dirname(__file__), "NIFTY 50_minute.csv"))
if not os.path.exists(SPOT_DATA_PATH) and os.path.exists(r"f:\Exit time option\Algotest 0DTElogic and data\NIFTY 50_minute.csv"):
    SPOT_DATA_PATH = r"f:\Exit time option\Algotest 0DTElogic and data\NIFTY 50_minute.csv"
LOT_MULTIPLIER    = 50.0
INITIAL_CAPITAL   = 2000.0
SLIPPAGE_DEFAULT  = 0.001        # 0.10% per side
TXN_COST_PER_TRADE = 0.80        # pts = ~Rs40 / 50 lot size
OUTPUT_DIR        = "full_backtest_results"
CONFIG_FILE       = r"best_strategy/algotest_config.json"
CACHE_FILE        = r"optimization/expiry_dates_cache.json"

# ─── Patch engine caches ───────────────────────────────────────────────────────
from engine.logger import setup_logger
setup_logger(log_level=100, log_to_file=False)

_options_cache = {}
_CACHE_MAX     = 800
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

# ─── Load Expiry Dates Cache ───────────────────────────────────────────────────
def get_full_period_expiry_dates() -> List[datetime.date]:
    if not os.path.exists(CACHE_FILE):
        print(f"Error: Expiry cache file {CACHE_FILE} not found. Please run optimize_algotest.py first.")
        sys.exit(1)
    with open(CACHE_FILE, "r") as f:
        cache = json.load(f)
    exp_strs = cache.get("expiry_dates", [])
    out_dates = []
    for ds in exp_strs:
        d = datetime.datetime.strptime(ds, "%Y-%m-%d").date()
        if datetime.date(2021, 1, 1) <= d <= datetime.date(2026, 7, 14):
            out_dates.append(d)
    out_dates.sort()
    return out_dates

# ─── Strategy Config Loader ────────────────────────────────────────────────────
def load_best_config() -> StrategyConfig:
    if not os.path.exists(CONFIG_FILE):
        print(f"Error: Strategy config file {CONFIG_FILE} not found. Please run optimize_algotest.py first.")
        sys.exit(1)
    with open(CONFIG_FILE, "r") as f:
        cfg = json.load(f)

    entry_s = cfg.get("entry_settings", {})
    l1 = cfg.get("leg_1_sell_ce", {})
    l2 = cfg.get("leg_2_sell_pe", {})
    lz1 = cfg.get("lazy_leg_1_lazycall_sell_pe", {})
    lz2 = cfg.get("lazy_leg_2_zycall0_sell_ce", {})
    ov  = cfg.get("overall", {})

    def _parse_leg(leg_dict, leg_id, def_opt, lazy_trig):
        pos_type = PositionType.SELL if leg_dict.get("position", "SELL") == "SELL" else PositionType.BUY
        opt_type = OptionType.CE if leg_dict.get("option", def_opt) == "CE" else OptionType.PE

        prem      = float(leg_dict.get("premium", 25.0))
        sl_val    = float(leg_dict.get("sl", 15.0))
        sl_type   = leg_dict.get("sl_type", "POINTS")
        tp_val    = float(leg_dict.get("tp", 90.0))
        tp_type   = leg_dict.get("tp_type", "PERCENT")

        trail_on  = leg_dict.get("trail_sl", False)
        trail_v   = float(leg_dict.get("trail_sl_val", 0.0)) if trail_on else None
        trail_s   = float(leg_dict.get("trail_sl_step", 0.0)) if trail_on else None

        tp_re_on  = leg_dict.get("tp_reentry", True if leg_id in (1, 2) else False)
        tp_mode   = leg_dict.get("tp_reentry_mode", "RE_MOMENTUM")
        tp_cnt    = int(leg_dict.get("tp_reentry_count", 2 if leg_id in (1, 2) else 0)) if tp_re_on else 0
        tp_mom    = float(leg_dict.get("momentum_pts", 2.0))

        if tp_mode == "RE_MOMENTUM":
            tp_type_i = "PREMIUM_DIFFERENCE"
        elif tp_mode == "RE_COST":
            tp_type_i = "RE_COST"
        else:
            tp_type_i = "IMMEDIATE"

        init_mom_on = leg_dict.get("initial_momentum", True if leg_id in (1, 2) else False)
        init_mom    = float(leg_dict.get("momentum_pts", 2.0)) if init_mom_on else 0.0

        eff_mom = max(init_mom, tp_mom) if tp_cnt > 0 else init_mom
        strike_pol = entry_s.get("strike_selection", "LOWER_STRIKE")
        if strike_pol == "CLOSEST_PREMIUM":
            strike_pol = "LOWER_STRIKE"

        return LegConfig(
            leg_id=leg_id, position_type=pos_type, option_type=opt_type, lots=1,
            target_premium=prem,
            stop_loss_value=sl_val, stop_loss_type=sl_type,
            target_profit_value=tp_val, target_profit_type=tp_type,
            trail_sl_value=trail_v, trail_sl_step=trail_s,
            lazy_trigger_leg_id=lazy_trig,
            reentry_limit=tp_cnt, reentry_type=tp_type_i,
            reentry_momentum_pts=eff_mom,
            strike_selection_policy=strike_pol,
        )

    leg1 = _parse_leg(l1, 1, "CE", None)
    leg2 = _parse_leg(l2, 2, "PE", None)
    lazy1= _parse_leg(lz1, 3, "PE", 1)
    lazy2= _parse_leg(lz2, 4, "CE", 2)

    psl_pts = float(ov["portfolio_sl_rs"]) / LOT_MULTIPLIER if ov.get("portfolio_sl_rs") else None
    ptp_pts = float(ov["portfolio_tp_rs"]) / LOT_MULTIPLIER if ov.get("portfolio_tp_rs") else None
    lock_t  = float(ov["profit_lock_trigger"])            if ov.get("profit_lock_trigger") else None
    lock_v  = float(ov["profit_lock_value"])              if ov.get("profit_lock_value")   else None

    no_re = entry_s.get("no_reentry_after", "14:30:00")
    if no_re == "OFF":
        no_re = "15:29:00"

    entry_t = entry_s.get("entry_time", "09:30")
    if len(entry_t) == 5: entry_t += ":00"
    exit_t  = entry_s.get("exit_time", "15:10")
    if len(exit_t) == 5: exit_t += ":00"

    return StrategyConfig(
        symbol="NIFTY",
        entry_time=entry_t,
        exit_time=exit_t,
        no_new_reentry_after=no_re,
        options_data_root=OPTIONS_DATA_ROOT,
        spot_data_path=SPOT_DATA_PATH,
        dte=0, legs=[leg1, leg2, lazy1, lazy2], premium_tolerance=15.0,
        strike_selection_policy="LOWER_STRIKE",
        session_close_policy="FORCE_CLOSE",
        execution_price_source="CLOSE",
        portfolio_target_value=ptp_pts, portfolio_target_type="POINTS",
        portfolio_sl_value=psl_pts,     portfolio_sl_type="POINTS",
        portfolio_lock_min_pnl=lock_t,  portfolio_lock_profit=lock_v,
    )

# ─── Full Period Backtest Execution ───────────────────────────────────────────
def run_full_backtest():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    t0 = time.time()

    print("=" * 72)
    print("  AlgoTest Lazy Leg Nifty — Standalone Full Backtest Engine (2021–2026)")
    print("=" * 72)

    expiry_dates = get_full_period_expiry_dates()
    print(f"  Total Eligible 0DTE Expiry Dates: {len(expiry_dates)} (2021-01-01 to 2026-07-14)")

    cfg = load_best_config()
    print(f"  Strategy Config Loaded:")
    print(f"    Entry Time   : {cfg.entry_time}")
    print(f"    Exit Time    : {cfg.exit_time}")
    print(f"    No Re-entry  : {cfg.no_new_reentry_after}")
    print(f"    Main Leg 1   : Premium={cfg.legs[0].target_premium}, SL={cfg.legs[0].stop_loss_value}pts, TP={cfg.legs[0].target_profit_value}%")
    print(f"    Main Leg 2   : Premium={cfg.legs[1].target_premium}, SL={cfg.legs[1].stop_loss_value}pts, TP={cfg.legs[1].target_profit_value}%")
    print(f"    Lazy Leg 1   : Premium={cfg.legs[2].target_premium}, SL={cfg.legs[2].stop_loss_value}pts, TP={cfg.legs[2].target_profit_value}pts")
    print(f"    Lazy Leg 2   : Premium={cfg.legs[3].target_premium}, SL={cfg.legs[3].stop_loss_value}pts, TP={cfg.legs[3].target_profit_value}pts")

    engine = ExecutionEngine(cfg)

    daily_rows = []
    trade_rows = []
    seq_rows   = []

    print("\n  Executing continuous minute-by-minute backtest across all expiry dates...")

    for idx, d in enumerate(expiry_dates):
        try:
            r = engine.execute_day(d, silent=True)
            if r["status"] in ("COMPLETED", "INITIALIZED"):
                raw_pnl = r["portfolio_pnl"]
                trades  = r["trades"]

                slip_cost = sum((t.entry_premium + (t.exit_premium or 0)) * SLIPPAGE_DEFAULT for t in trades)
                txn_cost  = len(trades) * TXN_COST_PER_TRADE
                adj_pnl   = raw_pnl - slip_cost - txn_cost

                d_str  = d.strftime("%Y-%m-%d")
                seq_id = f"{d_str}_SEQ_001"

                daily_rows.append({
                    "date": d_str,
                    "year": d.year,
                    "month": d.strftime("%Y-%m"),
                    "day_of_week": d.strftime("%A"),
                    "status": r["status"],
                    "portfolio_pnl_pts": round(adj_pnl, 2),
                    "portfolio_pnl_rs":  round(adj_pnl * LOT_MULTIPLIER, 2),
                    "raw_pnl_pts":       round(raw_pnl, 2),
                    "slippage_pts":      round(slip_cost, 2),
                    "txn_cost_pts":      round(txn_cost, 2),
                    "trade_count":       len(trades),
                    "sequence_id":       seq_id,
                })

                init_ce_pnl = init_pe_pnl = re_pnl = lazy_pe_pnl = lazy_ce_pnl = 0.0
                has_init_ce = has_init_pe = has_re = has_lazy = False

                for t in trades:
                    lid = getattr(t, "leg_id", 0)
                    par = getattr(t, "parent_trade_id", None)
                    t_slip = (t.entry_premium + (t.exit_premium or 0)) * SLIPPAGE_DEFAULT
                    t_adj  = t.pnl - t_slip - TXN_COST_PER_TRADE

                    if lid == 1 and not par:
                        leg_name = "Main Leg 1 (CE Sell)"
                        init_ce_pnl += t_adj; has_init_ce = True
                    elif lid == 2 and not par:
                        leg_name = "Main Leg 2 (PE Sell)"
                        init_pe_pnl += t_adj; has_init_pe = True
                    elif par:
                        leg_name = f"Re-entry Leg {lid}"
                        re_pnl += t_adj; has_re = True
                    elif lid == 3:
                        leg_name = "Lazy Leg 1 (lazycall PE Sell)"
                        lazy_pe_pnl += t_adj; has_lazy = True
                    elif lid == 4:
                        leg_name = "Lazy Leg 2 (zycall0 CE Sell)"
                        lazy_ce_pnl += t_adj; has_lazy = True
                    else:
                        leg_name = "Other"

                    trade_rows.append({
                        "trade_id": t.trade_id,
                        "parent_trade_id": t.parent_trade_id or "",
                        "date": d_str,
                        "leg_id": lid,
                        "leg_name": leg_name,
                        "position": t.position_type.value,
                        "option_type": t.option_type.value,
                        "strike": t.strike,
                        "expiry": t.expiry.strftime("%Y-%m-%d") if t.expiry else "",
                        "entry_time": t.entry_time.strftime("%H:%M:%S") if t.entry_time else "",
                        "exit_time": t.exit_time.strftime("%H:%M:%S") if t.exit_time else "",
                        "entry_premium": round(t.entry_premium, 2),
                        "exit_premium": round(t.exit_premium, 2) if t.exit_premium else 0.0,
                        "exit_reason": t.exit_reason or "",
                        "pnl_pts": round(t_adj, 2),
                        "pnl_rs": round(t_adj * LOT_MULTIPLIER, 2),
                        "mfe_pts": round(t.mfe, 2),
                        "mae_pts": round(t.mae, 2),
                        "holding_mins": t.holding_time,
                        "sequence_id": seq_id,
                    })

                seq_rows.append({
                    "sequence_id": seq_id,
                    "date": d_str,
                    "total_pnl_pts": round(adj_pnl, 2),
                    "total_pnl_rs": round(adj_pnl * LOT_MULTIPLIER, 2),
                    "trade_count": len(trades),
                    "initial_ce_pnl_pts": round(init_ce_pnl, 2),
                    "initial_pe_pnl_pts": round(init_pe_pnl, 2),
                    "reentry_pnl_pts": round(re_pnl, 2),
                    "lazy_pe_pnl_pts": round(lazy_pe_pnl, 2),
                    "lazy_ce_pnl_pts": round(lazy_ce_pnl, 2),
                    "has_initial_ce": has_init_ce,
                    "has_initial_pe": has_init_pe,
                    "has_reentry": has_re,
                    "has_lazy_leg": has_lazy,
                })
        except Exception as e:
            pass

        if (idx + 1) % 50 == 0 or (idx + 1) == len(expiry_dates):
            print(f"    Processed {idx+1}/{len(expiry_dates)} expiry dates...")

    print(f"\n  Backtest completed in {time.time()-t0:.1f} seconds!")

    if not daily_rows:
        print("ERROR: No completed daily records found."); return

    df_daily  = pd.DataFrame(daily_rows)
    df_trades = pd.DataFrame(trade_rows)
    df_seq    = pd.DataFrame(seq_rows)

    df_daily["DateObj"] = pd.to_datetime(df_daily["date"])
    df_daily.set_index("DateObj", inplace=True)
    df_daily.sort_index(inplace=True)

    pnls_pts = df_daily["portfolio_pnl_pts"].astype(float)
    pnls_rs  = df_daily["portfolio_pnl_rs"].astype(float)

    tot_exp = len(df_daily)
    win_exp = (pnls_pts > 0).sum()
    exp_wr  = win_exp / tot_exp * 100.0 if tot_exp > 0 else 0.0

    tot_trades = len(df_trades)
    win_trades = (df_trades["pnl_pts"] > 0).sum()
    trade_wr   = win_trades / tot_trades * 100.0 if tot_trades > 0 else 0.0

    t_wins = df_trades[df_trades["pnl_pts"] > 0]["pnl_pts"]
    t_loss = df_trades[df_trades["pnl_pts"] < 0]["pnl_pts"]
    gp = t_wins.sum()
    gl = abs(t_loss.sum())
    net_pts = pnls_pts.sum()
    net_rs  = pnls_rs.sum()
    pf = gp / gl if gl > 0 else 99.0
    exp_val = net_pts / tot_trades if tot_trades > 0 else 0.0

    eq_pts = INITIAL_CAPITAL + pnls_pts.cumsum()
    peaks  = eq_pts.cummax()
    dd_pts = peaks - eq_pts
    mdd_pts_val = dd_pts.max()
    mdd_pct_val = (dd_pts / peaks * 100.0).max()

    sd  = df_daily.index.min().date()
    ed  = df_daily.index.max().date()
    yrs = max((ed - sd).days / 365.25, 0.01)
    ending = max(eq_pts.iloc[-1], 0.01)
    cagr = ((ending / INITIAL_CAPITAL) ** (1 / yrs) - 1) * 100.0

    dr  = pnls_pts / INITIAL_CAPITAL
    avg_r = dr.mean()
    v     = dr.std()
    sharpe  = avg_r / v * np.sqrt(252) if v > 0 else 0.0
    dv      = dr[dr < 0].std()
    sortino = avg_r / dv * np.sqrt(252) if dv > 0 else 0.0
    calmar  = cagr / mdd_pct_val if mdd_pct_val > 0 else 0.0
    rdd     = net_pts / mdd_pts_val if mdd_pts_val > 0 else 0.0

    ewstr = elstr = ecw = ecl = 0
    for p in pnls_pts:
        if p > 0:
            ecw += 1; ecl = 0; ewstr = max(ewstr, ecw)
        elif p < 0:
            ecl += 1; ecw = 0; elstr = max(elstr, ecl)

    try:
        m_pts = pnls_pts.resample("ME").sum()
    except Exception:
        m_pts = pnls_pts.resample("M").sum()
    
    monthly_rows = []
    for m_dt, val in m_pts.items():
        monthly_rows.append({
            "month": m_dt.strftime("%Y-%m"),
            "year": m_dt.year,
            "pnl_pts": round(val, 2),
            "pnl_rs": round(val * LOT_MULTIPLIER, 2),
            "return_pct": round(val / INITIAL_CAPITAL * 100, 2),
        })
    df_monthly = pd.DataFrame(monthly_rows)

    yearly_rows = []
    for yr, grp in df_daily.groupby(df_daily.index.year):
        y_pts = grp["portfolio_pnl_pts"].sum()
        y_exp = len(grp)
        y_wins = (grp["portfolio_pnl_pts"] > 0).sum()
        y_tr = df_trades[pd.to_datetime(df_trades["date"]).dt.year == yr]
        yearly_rows.append({
            "year": yr,
            "expiry_count": y_exp,
            "trade_count": len(y_tr),
            "expiry_win_rate": round(y_wins / y_exp * 100, 2) if y_exp > 0 else 0.0,
            "pnl_pts": round(y_pts, 2),
            "pnl_rs": round(y_pts * LOT_MULTIPLIER, 2),
            "avg_pnl_per_expiry_pts": round(y_pts / y_exp, 2) if y_exp > 0 else 0.0,
            "cagr_pct": round(y_pts / INITIAL_CAPITAL * 100, 2),
        })
    df_yearly = pd.DataFrame(yearly_rows)

    df_trades.to_csv(os.path.join(OUTPUT_DIR, "full_trade_log.csv"), index=False)
    print(f"  saved {OUTPUT_DIR}/full_trade_log.csv ({len(df_trades)} trades)")

    df_seq.to_csv(os.path.join(OUTPUT_DIR, "sequence_attribution_log.csv"), index=False)
    print(f"  saved {OUTPUT_DIR}/sequence_attribution_log.csv ({len(df_seq)} sequences)")

    df_daily.reset_index(drop=True).to_csv(os.path.join(OUTPUT_DIR, "daily_expiry_log.csv"), index=False)
    print(f"  saved {OUTPUT_DIR}/daily_expiry_log.csv ({len(df_daily)} daily expiries)")

    df_monthly.to_csv(os.path.join(OUTPUT_DIR, "monthly_performance.csv"), index=False)
    print(f"  saved {OUTPUT_DIR}/monthly_performance.csv ({len(df_monthly)} months)")

    df_yearly.to_csv(os.path.join(OUTPUT_DIR, "yearly_performance.csv"), index=False)
    print(f"  saved {OUTPUT_DIR}/yearly_performance.csv ({len(df_yearly)} years)")

    summary_json = {
        "strategy": "AlgoTest Lazy Leg Nifty 0DTE",
        "backtest_period": f"{sd} to {ed}",
        "total_expiry_days": tot_exp,
        "total_trades": tot_trades,
        "performance": {
            "net_profit_pts": round(net_pts, 2),
            "net_profit_rs": round(net_rs, 2),
            "cagr_pct": round(cagr, 2),
            "expiry_win_rate_pct": round(exp_wr, 2),
            "trade_win_rate_pct": round(trade_wr, 2),
            "profit_factor": round(pf, 2),
            "expectancy_pts": round(exp_val, 2),
            "sharpe_ratio": round(sharpe, 2),
            "sortino_ratio": round(sortino, 2),
            "calmar_ratio": round(calmar, 2),
            "max_drawdown_pts": round(mdd_pts_val, 2),
            "max_drawdown_pct": round(mdd_pct_val, 2),
            "return_dd_ratio": round(rdd, 2),
            "avg_pnl_per_expiry_pts": round(net_pts / tot_exp, 2),
            "median_pnl_per_expiry_pts": round(pnls_pts.median(), 2),
            "best_expiry_pts": round(pnls_pts.max(), 2),
            "worst_expiry_pts": round(pnls_pts.min(), 2),
            "max_winning_expiry_streak": ewstr,
            "max_losing_expiry_streak": elstr,
        },
        "yearly_summary": yearly_rows,
    }

    with open(os.path.join(OUTPUT_DIR, "full_backtest_summary.json"), "w") as f:
        json.dump(summary_json, f, indent=2)
    print(f"  saved {OUTPUT_DIR}/full_backtest_summary.json")

    E = "=" * 72
    print(f"\n{E}")
    print(f"  *  UNIFIED FULL PERIOD BACKTEST SUMMARY (2021-2026 CONTINUOUS)  *")
    print(f"{E}")
    print(f"  Date Range                  : {sd}  to  {ed}")
    print(f"  Total 0DTE Expiry Days      : {tot_exp}")
    print(f"  Total Trades Executed       : {tot_trades}")
    print(f"  Net Profit (Points)         : {net_pts:>10.2f} pts")
    print(f"  Net Profit (Rs / 50 Lot)    : Rs. {net_rs:>10.2f}")
    print(f"  CAGR %                      : {cagr:>10.2f}%")
    print(f"  Expiry Win %                : {exp_wr:>10.2f}% ({win_exp}/{tot_exp} Expiries)")
    print(f"  Trade Win %                 : {trade_wr:>10.2f}% ({win_trades}/{tot_trades} Trades)")
    print(f"  Profit Factor               : {pf:>10.2f}")
    print(f"  Expectancy                  : {exp_val:>10.2f} pts/trade")
    print(f"  Sharpe Ratio                : {sharpe:>10.2f}")
    print(f"  Sortino Ratio               : {sortino:>10.2f}")
    print(f"  Calmar Ratio                : {calmar:>10.2f}")
    print(f"  Return / Max DD             : {rdd:>10.2f}")
    print(f"  Max Intraday DD (pts)       : {mdd_pts_val:>10.2f} pts")
    print(f"  Max Intraday DD %           : {mdd_pct_val:>10.2f}%")
    print(f"  Avg PnL / Expiry (pts)      : {net_pts/tot_exp:>10.2f} pts")
    print(f"  Median PnL / Expiry (pts)   : {pnls_pts.median():>10.2f} pts")
    print(f"  Best Single Expiry (pts)    : {pnls_pts.max():>10.2f} pts")
    print(f"  Worst Single Expiry (pts)   : {pnls_pts.min():>10.2f} pts")
    print(f"  Max Winning Expiry Streak   : {ewstr:>10} Expiries in a row")
    print(f"  Max Losing Expiry Streak    : {elstr:>10} Expiries")

    print(f"\n  Year-by-Year Performance Breakdown:")
    for yr_rec in yearly_rows:
        print(f"    {yr_rec['year']}: PnL={yr_rec['pnl_pts']:>8.1f} pts (Rs.{yr_rec['pnl_rs']:>9.0f}) | "
              f"Expiries={yr_rec['expiry_count']:>3} | Trades={yr_rec['trade_count']:>4} | "
              f"ExpWin%={yr_rec['expiry_win_rate']:>5.1f}% | AvgPnL/Exp={yr_rec['avg_pnl_per_expiry_pts']:>6.1f} pts")
    print(E)
    print(f"  All trade log outputs written to: {os.path.abspath(OUTPUT_DIR)}/\n")

if __name__ == "__main__":
    run_full_backtest()
