"""
Exhaustive Historical Optimization Engine for NIFTY Supertrend 3-Leg Options
No Walk-Forward. Full Historical Grid Sweep.
"""

import os
import glob
import json
import logging
import re
import warnings
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from numba import njit

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
CONFIG = {
    "trades_excel": r"C:\Users\dev00\Downloads\trades for testing.xlsx",
    "spot_csv": r"d:\groww\Data\NIFTY_RESAMPLED_1_20M\NIFTY_SPOT_1M_2021_LATEST.csv",
    "option_root": r"d:\exit time option\option data",
    "output_file": r"d:\exit time option\0.40\FULL_SAMPLE_HISTORICAL_OPTIMIZATION_NO_WALK_FORWARD.xlsx",

    "qty": 65,  # FIXED EXACTLY 1 LOT = 65 QTY

    # ONLY two ITM protective distances are allowed: 500 and 1000 points
    "itm_distances": [500, 1000],
    "tp_grid": [500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 3500, 4000, 5000],
    "sl_grid": [500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 3500, 4000, 5000],

    "brokerage_per_side": 20.0,
    "charges_pct": 0.00
}

# Hard limits for the protective ITM leg (points from ATM)
ALLOWED_ITM_DISTANCES = [500, 1000]
MAX_ITM_DISTANCE = 1000

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ExhaustiveBacktest")

# ---------------------------------------------------------------------------
# ITM PROTECTIVE STRIKE SELECTION  (CORRECTED)
# ---------------------------------------------------------------------------
# LONG / UP   : BUY ATM CE + SELL ATM PE + BUY ITM PE  -> protective PE must be
#               a HIGHER strike than ATM  -> target = ATM + itm_dist
# SHORT / DOWN: BUY ATM PE + SELL ATM CE + BUY ITM CE  -> protective CE must be
#               a LOWER strike than ATM   -> target = ATM - itm_dist
# itm_dist may ONLY be 500 or 1000. The result is aligned to the 500-point
# strike grid and validated; invalid combinations return None.
def compute_itm_strike(atm_strike: int, signal: str, itm_dist: int) -> Optional[int]:
    """Return the protective ITM strike, or None if the combination is invalid."""
    if itm_dist not in ALLOWED_ITM_DISTANCES:
        return None

    if signal == "LONG":
        target = atm_strike + itm_dist
    elif signal == "SHORT":
        target = atm_strike - itm_dist
    else:
        return None

    # Align to the 500-point strike grid. Because itm_dist is exactly 500 or
    # 1000 this rounding never changes the intended distance on valid inputs.
    target_strike = int(round(target / 500.0) * 500)

    # Validation: exact distance and correct direction
    distance = abs(target_strike - atm_strike)
    if distance not in ALLOWED_ITM_DISTANCES:
        logger.warning(f"Invalid ITM distance {distance} (ATM={atm_strike}, "
                       f"signal={signal}, itm_dist={itm_dist}) - skipping configuration")
        return None
    if signal == "LONG" and target_strike <= atm_strike:
        logger.warning(f"LONG protective PE not above ATM (ATM={atm_strike}, "
                       f"target={target_strike}) - skipping configuration")
        return None
    if signal == "SHORT" and target_strike >= atm_strike:
        logger.warning(f"SHORT protective CE not below ATM (ATM={atm_strike}, "
                       f"target={target_strike}) - skipping configuration")
        return None

    return target_strike

# ---------------------------------------------------------------------------
# DATA LOADERS
# ---------------------------------------------------------------------------

_OPTION_CACHE: Dict[date, pd.DataFrame] = {}
_EXPIRY_RE = re.compile(r"^NIFTY(\d{2})([A-Z]{3})(\d{2})")
_STRIKE_RE = re.compile(r"^NIFTY\d+[A-Z]{3}\d{2}(\d+)(CE|PE)\.NFO$")
MONTH_MAP = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}

def load_signals(excel_path: str) -> pd.DataFrame:
    df = pd.read_excel(excel_path, sheet_name="Sheet1")
    df.columns = [c.strip().lower() for c in df.columns]
    for col in ["signal_change_dt", "entry_dt", "exit_dt"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df

def load_spot(spot_csv: str) -> pd.DataFrame:
    df = pd.read_csv(spot_csv)
    df.columns = [c.strip().lower() for c in df.columns]
    if "datetime" in df.columns:
        dt = pd.to_datetime(df["datetime"], errors="coerce")
    elif "date" in df.columns and "time" in df.columns:
        dt = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str), format="%d-%m-%Y %H:%M", errors="coerce")
    else:
        dt = pd.to_datetime(df.iloc[:,0], errors="coerce")
    df["datetime"] = dt
    df = df.dropna(subset=["datetime"]).set_index("datetime").sort_index()
    df = df[~df.index.duplicated(keep="first")]
    for col in ["open", "high", "low", "close"]:
        if col in df.columns: df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.ffill()

def find_option_csv(d: date) -> Optional[str]:
    pattern = os.path.join(CONFIG["option_root"], "**", f"*{d.strftime('%d%m%Y')}.csv")
    matches = [m for m in glob.glob(pattern, recursive=True) if not m.endswith(".tmp.csv")]
    return min(matches, key=len) if matches else None

def load_option_day(d: date) -> Optional[pd.DataFrame]:
    if d in _OPTION_CACHE: return _OPTION_CACHE[d]
    path = find_option_csv(d)
    if not path: return None
    try:
        with open(path, "r", encoding="utf-8") as f: first = f.readline()
        has_header = "ticker" in first.lower() or "date" in first.lower() or "open" in first.lower()
        if has_header:
            df = pd.read_csv(path, engine="c", on_bad_lines="skip")
        else:
            df = pd.read_csv(path, header=None, engine="c", on_bad_lines="skip")
            df.columns = ["Ticker", "Date", "Time", "Open", "High", "Low", "Close", "Volume", "OpenInterest"][:len(df.columns)]

        mapping = {}
        for c in df.columns:
            k = str(c).strip().lower().replace(" ","").replace("_","")
            if "ticker" in k or "symbol" in k: mapping[c] = "Ticker"
            elif "date" in k and "time" not in k and "datetime" not in k and "Date" not in mapping.values(): mapping[c] = "Date"
            elif "time" in k and "datetime" not in k and "Time" not in mapping.values(): mapping[c] = "Time"
            elif "open" in k and "interest" not in k and "Open" not in mapping.values(): mapping[c] = "Open"
            elif "high" in k and "High" not in mapping.values(): mapping[c] = "High"
            elif "low" in k and "allow" not in k and "Low" not in mapping.values(): mapping[c] = "Low"
            elif "close" in k and "Close" not in mapping.values(): mapping[c] = "Close"
        df = df.rename(columns=mapping)

        # Ensure Ticker, Date, Time are not duplicated
        df = df.loc[:, ~df.columns.duplicated()]

        if "Ticker" in df.columns: df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
        if "Date" in df.columns and "Time" in df.columns:
            df["timestamp"] = pd.to_datetime(df["Date"].astype(str).str.strip() + " " + df["Time"].astype(str).str.strip(), dayfirst=True, errors="coerce")
        else: return None

        df = df.dropna(subset=["timestamp"])
        for col in ["Open", "High", "Low", "Close"]:
            if col in df.columns: df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df[df["Ticker"].str.startswith("NIFTY")].sort_values(["Ticker", "timestamp"])
        df = df.drop_duplicates(subset=["Ticker", "timestamp"], keep="last")
        _OPTION_CACHE[d] = df
        return df
    except Exception as e:
        logger.error(f"Failed to load {d}: {e}")
        return None

def extract_expiry(ticker: str) -> Optional[date]:
    m = _EXPIRY_RE.match(ticker)
    if not m: return None
    day, month_str, yr = int(m.group(1)), m.group(2), int(m.group(3))
    if month_str not in MONTH_MAP: return None
    return date(2000 + yr, MONTH_MAP[month_str], day)

def extract_strike(ticker: str) -> Optional[Tuple[int, str]]:
    m = _STRIKE_RE.match(ticker)
    if not m: return None
    return int(m.group(1)), m.group(2)

def get_monthly_expiries(option_chain: pd.DataFrame, entry_date: date) -> List[date]:
    expiries = option_chain["Ticker"].apply(extract_expiry).dropna().unique()
    expiries = sorted([d for d in expiries if isinstance(d, date)])

    month_end = {}
    for e in expiries:
        key = (e.year, e.month)
        if key not in month_end or e > month_end[key]:
            month_end[key] = e

    sorted_month_ends = sorted(list(month_end.values()))
    future_month_ends = [e for e in sorted_month_ends if e >= entry_date]
    return future_month_ends[:3]

# ---------------------------------------------------------------------------
# NEXT-CANDLE LOGIC & SYNCHRONIZATION
# ---------------------------------------------------------------------------

def get_next_candle_open(spot_df: pd.DataFrame, signal_time: datetime) -> Tuple[datetime, float]:
    future = spot_df.index[spot_df.index > signal_time]
    if len(future) == 0: return signal_time, float(spot_df["close"].iloc[-1])
    return future[0], float(spot_df["open"].loc[future[0]])

def get_option_series(ticker: str, start: datetime, end: datetime) -> pd.DataFrame:
    rows = []
    curr = start.date()
    while curr <= end.date():
        if curr.weekday() < 5:
            df = load_option_day(curr)
            if df is not None and not df.empty:
                sub = df[df["Ticker"] == ticker]
                if not sub.empty: rows.append(sub[["timestamp", "Open", "High", "Low", "Close"]])
        curr += timedelta(days=1)
    if not rows: return pd.DataFrame(columns=["timestamp", "Open", "High", "Low", "Close"])
    df = pd.concat(rows, ignore_index=True).drop_duplicates("timestamp", keep="last")
    return df[(df["timestamp"] >= start) & (df["timestamp"] <= end)].sort_values("timestamp")

# ---------------------------------------------------------------------------
# NUMBA SWEEP ENGINE
# ---------------------------------------------------------------------------
@njit
def fast_sweep_tp_sl(
    pnl_close: np.ndarray,
    pnl_worst: np.ndarray,
    tp_grid: np.ndarray,
    sl_grid: np.ndarray
) -> np.ndarray:
    # returns: np.ndarray shape (len(tp_grid)*len(sl_grid), 4) -> [exit_idx, pnl, sl_hit, tp_hit]
    out = np.zeros((len(tp_grid) * len(sl_grid), 4), dtype=np.float64)

    n_pts = len(pnl_close)
    n_tp = len(tp_grid)
    n_sl = len(sl_grid)

    if n_pts == 0:
        for i in range(n_tp * n_sl):
            out[i, 0] = -1
            out[i, 1] = np.nan
        return out

    for i_tp in range(n_tp):
        for i_sl in range(n_sl):
            tp = tp_grid[i_tp]
            sl = -sl_grid[i_sl] # Note: sl_grid is positive INR, worst_pnl goes negative

            idx_res = n_pts - 1
            final_pnl = pnl_close[n_pts - 1]
            hit_sl = 0.0
            hit_tp = 0.0

            for t in range(n_pts):
                close = pnl_close[t]
                worst = pnl_worst[t]

                # Check ambiguous SL first (conservative)
                if worst <= sl:
                    idx_res = t
                    final_pnl = close
                    hit_sl = 1.0
                    break
                # Since we don't have best_pnl intrabar precisely, check close against TP
                if close >= tp:
                    idx_res = t
                    final_pnl = close
                    hit_tp = 1.0
                    break

            out_idx = i_tp * n_sl + i_sl
            out[out_idx, 0] = idx_res
            out[out_idx, 1] = final_pnl
            out[out_idx, 2] = hit_sl
            out[out_idx, 3] = hit_tp

    return out

# ---------------------------------------------------------------------------
# MAIN OPTIMIZER
# ---------------------------------------------------------------------------

def run_optimizer():
    logger.info("Starting Exhaustive Backtest Optimizer...")
    signals = load_signals(CONFIG["trades_excel"])
    spot_df = load_spot(CONFIG["spot_csv"])

    results = []
    issues = {"missing_csv": 0, "missing_contract": 0, "missing_obs": 0}

    # Theoretical grid: 2 ITM distances x 12 TP x 12 SL x 3 expiries
    # = 864 configurations per signal (when all 3 expiries are available)
    tp_grid = np.array(CONFIG["tp_grid"], dtype=np.float64)
    sl_grid = np.array(CONFIG["sl_grid"], dtype=np.float64)

    logger.info(f"Processing {len(signals)} signals...")
    for idx, row in signals.iterrows():
        raw_signal = str(row["signal_type"]).strip().upper()
        if raw_signal not in ["UP", "DOWN"]: continue
        signal = "LONG" if raw_signal == "UP" else "SHORT"

        signal_dt = row["signal_change_dt"]
        entry_dt, entry_nifty = get_next_candle_open(spot_df, signal_dt)
        exit_dt, exit_nifty = get_next_candle_open(spot_df, row["exit_dt"])

        chain = load_option_day(entry_dt.date())
        if chain is None or chain.empty:
            issues["missing_csv"] += 1
            continue

        avail_expiries = get_monthly_expiries(chain, entry_dt.date())

        for exp_idx, expiry in enumerate(avail_expiries):
            prefix = expiry.strftime("%d%b%y").upper()
            sub_chain = chain[chain["Ticker"].str.startswith(f"NIFTY{prefix}")]

            if signal == "LONG":
                atm_type, short_type, prot_type = "CE", "PE", "PE"
            else:
                atm_type, short_type, prot_type = "PE", "CE", "CE"

            atm_strikes = sorted({extract_strike(t)[0] for t in sub_chain[sub_chain["Ticker"].str.endswith(f"{atm_type}.NFO")]["Ticker"] if extract_strike(t)})
            if not atm_strikes:
                issues["missing_contract"] += 1
                continue

            atm_strike = min(atm_strikes, key=lambda s: (abs(s - entry_nifty), -s))

            # Only 500-point and 1000-point ITM protective distances are tested
            for itm_dist in CONFIG["itm_distances"]:
                target_500 = compute_itm_strike(atm_strike, signal, itm_dist)
                if target_500 is None:
                    issues["missing_contract"] += 1
                    continue

                ticker_prot = f"NIFTY{prefix}{target_500}{prot_type}.NFO"

                ticker_atm_long = f"NIFTY{prefix}{atm_strike}{atm_type}.NFO"
                ticker_atm_short = f"NIFTY{prefix}{atm_strike}{short_type}.NFO"

                if ticker_prot not in sub_chain["Ticker"].values or ticker_atm_long not in sub_chain["Ticker"].values or ticker_atm_short not in sub_chain["Ticker"].values:
                    issues["missing_contract"] += 1
                    continue

                # Get historical streams
                df1 = get_option_series(ticker_atm_long, entry_dt, exit_dt).set_index("timestamp")
                df2 = get_option_series(ticker_atm_short, entry_dt, exit_dt).set_index("timestamp")
                df3 = get_option_series(ticker_prot, entry_dt, exit_dt).set_index("timestamp")

                idx_common = sorted(set(df1.index).intersection(df2.index).intersection(df3.index))
                idx_common = [t for t in idx_common if entry_dt <= t <= exit_dt]

                if not idx_common:
                    issues["missing_obs"] += 1
                    continue

                df1 = df1.loc[idx_common]
                df2 = df2.loc[idx_common]
                df3 = df3.loc[idx_common]

                entry_prices = {
                    "l1": df1.iloc[0]["Open"],
                    "l2": df2.iloc[0]["Open"],
                    "l3": df3.iloc[0]["Open"],
                }

                qty = CONFIG["qty"]
                # PnL array
                # l1 = BUY ATM, l2 = SELL ATM, l3 = BUY ITM
                # BUY PnL = (curr - entry)*qty
                # SELL PnL = (entry - curr)*qty
                close_pnl = (
                    (df1["Close"].values - entry_prices["l1"]) * qty +
                    (entry_prices["l2"] - df2["Close"].values) * qty +
                    (df3["Close"].values - entry_prices["l3"]) * qty
                )

                # Intrabar worst (Low for bought, High for sold)
                worst_pnl = (
                    (df1["Low"].values - entry_prices["l1"]) * qty +
                    (entry_prices["l2"] - df2["High"].values) * qty +
                    (df3["Low"].values - entry_prices["l3"]) * qty
                )

                sweep_res = fast_sweep_tp_sl(close_pnl, worst_pnl, tp_grid, sl_grid)

                idx_dt = np.array(idx_common)

                base_trade_info = {
                    "trade_id": idx + 1,
                    "signal": signal,
                    "signal_dt": signal_dt,
                    "entry_dt": entry_dt,
                    "expiry_idx": exp_idx,
                    "expiry": expiry,
                    "itm_dist": itm_dist,
                    "atm_strike": atm_strike,
                    "itm_strike": target_500,
                }

                row_idx = 0
                for i_tp, tp in enumerate(tp_grid):
                    for i_sl, sl in enumerate(sl_grid):
                        res = sweep_res[row_idx]
                        row_idx += 1

                        idx_exit = int(res[0])
                        gross_pnl = float(res[1])
                        sl_hit = bool(res[2])
                        tp_hit = bool(res[3])

                        net_pnl = gross_pnl - (2 * 3 * CONFIG["brokerage_per_side"])
                        exit_time = idx_dt[idx_exit]

                        results.append({
                            **base_trade_info,
                            "tp": float(tp),
                            "sl": float(sl),
                            "exit_dt": exit_time,
                            "gross_pnl": gross_pnl,
                            "net_pnl": net_pnl,
                            "sl_hit": sl_hit,
                            "tp_hit": tp_hit,
                            "win": 1 if net_pnl > 0 else 0,
                            "hold_mins": (pd.Timestamp(exit_time) - pd.Timestamp(entry_dt)).total_seconds() / 60.0,
                            "year": pd.Timestamp(entry_dt).year
                        })

        logger.info(f"Processed Trade {idx+1}/{len(signals)} | Combinations so far: {len(results)}")

    if not results:
        logger.error(f"No results generated! Issues: {issues}")
        return

    df_res = pd.DataFrame(results)

    # Pre-aggregate Performance Metrics
    logger.info("Aggregating optimization results...")

    def agg_metrics(df):
        total = len(df)
        wins = df["win"].sum()
        win_rate = wins / total * 100
        net = df["net_pnl"].sum()
        avg = df["net_pnl"].mean()
        pf = df.loc[df["net_pnl"]>0, "net_pnl"].sum() / abs(df.loc[df["net_pnl"]<0, "net_pnl"].sum() - 1e-9)
        max_dd = (df["net_pnl"].cumsum() - df["net_pnl"].cumsum().cummax()).min()
        return pd.Series({
            "Trades": total, "Win Rate %": win_rate, "Net PnL": net, "Avg Trade": avg,
            "Profit Factor": pf, "Expectancy": avg, "Max Drawdown": max_dd
        })

    group_keys = ["expiry_idx", "itm_dist", "tp", "sl"]
    agg_df = df_res.groupby(group_keys).apply(agg_metrics).reset_index()
    agg_df = agg_df.sort_values("Net PnL", ascending=False)

    # Save to Excel
    logger.info(f"Saving to {CONFIG['output_file']}")
    with pd.ExcelWriter(CONFIG["output_file"], engine="xlsxwriter") as writer:
        df_res.head(50000).to_excel(writer, sheet_name="Trade_Log_Sample", index=False)
        agg_df.to_excel(writer, sheet_name="Optimization_All", index=False)
        agg_df.head(100).to_excel(writer, sheet_name="Top_Net_PnL", index=False)
        agg_df.sort_values("Profit Factor", ascending=False).head(100).to_excel(writer, sheet_name="Top_Profit_Factor", index=False)
        agg_df.sort_values("Expectancy", ascending=False).head(100).to_excel(writer, sheet_name="Top_Expectancy", index=False)
        agg_df.sort_values("Max Drawdown", ascending=False).head(100).to_excel(writer, sheet_name="Top_Low_Drawdown", index=False)

        agg_df.groupby("expiry_idx").apply(lambda x: x.loc[x["Net PnL"].idxmax()]).to_excel(writer, sheet_name="Expiry_Comparison")
        agg_df.groupby("itm_dist").apply(lambda x: x.loc[x["Net PnL"].idxmax()]).to_excel(writer, sheet_name="ITM_Distance_Analysis")

        pd.DataFrame([issues]).to_excel(writer, sheet_name="Validation", index=False)

    logger.info("Done.")

if __name__ == "__main__":
    run_optimizer()
