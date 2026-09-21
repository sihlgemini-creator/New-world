#!/usr/bin/env python3
"""
===============================================================================
MASTER PROMPT — ETF RED/GREEN REGIME ROTATION + RELATIVE PERFORMANCE + ALPHA TEST
===============================================================================
Production-grade empirical research engine analyzing ETF Supertrend RED & GREEN 
regime transitions, forward performance windows, oracle potential alpha, tradeable
no-look-ahead rotation strategies, pairwise transition matrices, and rank predictive power.

Target Universe (14 ETFs):
  GOLDBEES, SILVERBEES, PSUBNKBEES, MID150BEES, BANKBEES, INFRABEES, AUTOBEES,
  MODEFENCE, CONSUMBEES, JUNIORBEES, PHARMABEES, ITBEES, MOREALTY, SMALLCAP

Core Methodology & Zero Look-Ahead Bias Rules:
- RED / GREEN Signal confirmed on completed Daily Candle T.
- ALL ETF comparisons start strictly at Day T+1 OPEN (same economic entry price).
- Forward Windows: 1, 3, 5, 10, 20, 30, 60, 90 trading days.
- Forward Return = ((Open[T+1+N] / Open[T+1]) - 1) * 100.
- Path A (Oracle Analysis): Research-only forward winner discovery.
- Path B (Tradeable Strategy): Signal-time relative strength momentum (Data <= T).

Outputs:
- Excel File : chartink_backtest_results/etf_rotation_alpha_analysis.xlsx
- CSV File   : chartink_backtest_results/etf_regime_rotation_events.csv
===============================================================================
"""

import os
import sys
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")


# =============================================================================
# 1. ETF UNIVERSE & CONFIGURATION
# =============================================================================
TARGET_UNIVERSE = [
    "GOLDBEES",
    "SILVERBEES",
    "PSUBNKBEES",
    "MID150BEES",
    "BANKBEES",
    "INFRABEES",
    "AUTOBEES",
    "MODEFENCE",
    "CONSUMBEES",
    "JUNIORBEES",
    "PHARMABEES",
    "ITBEES",
    "MOREALTY",
    "SMALLCAP",
]

SYMBOL_MAP = {
    "GOLDBEES": "GOLDBEES",
    "SILVERBEES": "SILVERBEES",
    "PSUBNKBEES": "PSUBNKBEES",
    "MID150BEES": "MID150BEES",
    "BANKBEES": "BANKNIFTY1",      # Mapped to BANKNIFTY1 in dataset
    "BANKNIFTY1": "BANKNIFTY1",
    "INFRABEES": "INFRABEES",
    "AUTOBEES": "AUTOBEES",
    "MODEFENCE": "MODEFENCE",
    "CONSUMBEES": "CONSUMBEES",
    "JUNIORBEES": "JUNIORBEES",
    "PHARMABEES": "PHARMABEES",
    "ITBEES": "ITBEES",
    "MOREALTY": "MOREALTY",
    "SMALLCAP": "SMALLCAP",
}

FORWARD_WINDOWS = [1, 3, 5, 10, 20, 30, 60, 90]
ALPHA_THRESHOLDS = [1.0, 2.0, 3.0, 5.0, 10.0]


# =============================================================================
# 2. DATA LOADING & INDICATORS
# =============================================================================

def load_daily_data(symbol: str, data_dir: str = "./dhan_etf_daily_data") -> pd.DataFrame:
    actual_symbol = SYMBOL_MAP.get(symbol.upper(), symbol.upper())
    parquet_path = os.path.join(data_dir, f"{actual_symbol}_daily.parquet")
    csv_path = os.path.join(data_dir, f"{actual_symbol}_daily.csv")

    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
    elif os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(f"Data file not found for '{symbol}' ({actual_symbol}) in '{data_dir}'")

    col_map = {c: c.capitalize() for c in df.columns}
    df = df.rename(columns=col_map)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).reset_index(drop=True)


def calculate_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    n = len(df)

    if n < period:
        df["Supertrend"] = np.nan
        df["Supertrend_Direction"] = np.nan
        return df

    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    atr = np.zeros(n)
    atr[period - 1] = np.mean(tr[:period])
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

    hl2 = (high + low) / 2.0
    basic_ub = hl2 + (multiplier * atr)
    basic_lb = hl2 - (multiplier * atr)

    final_ub = np.zeros(n)
    final_lb = np.zeros(n)
    supertrend = np.zeros(n)
    direction = np.zeros(n)

    for i in range(n):
        if i < period - 1:
            final_ub[i] = np.nan
            final_lb[i] = np.nan
            supertrend[i] = np.nan
            direction[i] = np.nan
            continue

        if i == period - 1:
            final_ub[i] = basic_ub[i]
            final_lb[i] = basic_lb[i]
            if close[i] > final_ub[i]:
                direction[i] = 1
                supertrend[i] = final_lb[i]
            else:
                direction[i] = -1
                supertrend[i] = final_ub[i]
            continue

        if basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]:
            final_ub[i] = basic_ub[i]
        else:
            final_ub[i] = final_ub[i - 1]

        if basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]:
            final_lb[i] = basic_lb[i]
        else:
            final_lb[i] = final_lb[i - 1]

        if direction[i - 1] == 1:
            if close[i] < final_lb[i]:
                direction[i] = -1
                supertrend[i] = final_ub[i]
            else:
                direction[i] = 1
                supertrend[i] = final_lb[i]
        else:
            if close[i] > final_ub[i]:
                direction[i] = 1
                supertrend[i] = final_lb[i]
            else:
                direction[i] = -1
                supertrend[i] = final_ub[i]

    df["Supertrend"] = supertrend
    df["Supertrend_Direction"] = direction
    
    # 20-Day Momentum / Relative Strength
    df["Mom20"] = (df["Close"] / df["Close"].shift(20) - 1.0) * 100.0
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EmaDist20"] = (df["Close"] / df["EMA20"] - 1.0) * 100.0

    return df


def load_all_etf_data(data_dir: str = "./dhan_etf_daily_data") -> Dict[str, pd.DataFrame]:
    etf_data = {}
    for sym in TARGET_UNIVERSE:
        df = load_daily_data(sym, data_dir=data_dir)
        df = calculate_supertrend(df)
        etf_data[sym] = df
    return etf_data


# =============================================================================
# 3. EVENT DETECTION & FORWARD PERFORMANCE ENGINE
# =============================================================================

def build_universe_cross_section(etf_data: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Builds aligned cross-sectional DataFrames indexed by Date for Open, Close, Supertrend_Direction, and Mom20.
    """
    open_dict = {sym: df.set_index("Date")["Open"] for sym, df in etf_data.items()}
    close_dict = {sym: df.set_index("Date")["Close"] for sym, df in etf_data.items()}
    st_dict = {sym: df.set_index("Date")["Supertrend_Direction"] for sym, df in etf_data.items()}
    mom_dict = {sym: df.set_index("Date")["Mom20"] for sym, df in etf_data.items()}

    df_open = pd.DataFrame(open_dict).sort_index()
    df_close = pd.DataFrame(close_dict).sort_index()
    df_st = pd.DataFrame(st_dict).sort_index()
    df_mom = pd.DataFrame(mom_dict).sort_index()

    return df_open, df_close, df_st, df_mom


def detect_events_and_analyze(etf_data: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Detects all RED and GREEN events across the 14 ETFs and calculates forward returns,
    oracle best alternative, tradeable signal-time momentum selected ETF, and alpha metrics.
    """
    df_open, df_close, df_st, df_mom = build_universe_cross_section(etf_data)
    dates = df_open.index
    n_dates = len(dates)

    events = []

    for sym in TARGET_UNIVERSE:
        st_series = df_st[sym].dropna()
        if st_series.empty:
            continue

        # Detect regime transitions
        # RED event: ST_Direction changes from 1 to -1
        red_signals = (st_series.shift(1) == 1) & (st_series == -1)
        # GREEN event: ST_Direction changes from -1 to 1
        green_signals = (st_series.shift(1) == -1) & (st_series == 1)

        signal_dates_red = st_series[red_signals].index
        signal_dates_green = st_series[green_signals].index

        all_signal_tuples = [(d, "RED") for d in signal_dates_red] + [(d, "GREEN") for d in signal_dates_green]
        all_signal_tuples.sort(key=lambda x: x[0])

        for sig_date, sig_type in all_signal_tuples:
            t_idx = dates.get_loc(sig_date)
            
            # Must have at least 1 day forward (Day T+1 Open)
            if t_idx + 1 >= n_dates:
                continue

            entry_date = dates[t_idx + 1]
            signal_close = df_close.loc[sig_date, sym]
            entry_price = df_open.loc[entry_date, sym]

            if pd.isna(entry_price) or entry_price <= 0:
                continue

            # Rank of all ETFs at signal date T based on 20-Day Momentum
            moms_at_t = df_mom.loc[sig_date].dropna()
            ranks_at_t = moms_at_t.rank(ascending=False, method="min")
            current_rank = int(ranks_at_t.get(sym, 14)) if sym in ranks_at_t else 14

            # Tradeable Selected ETF (Path B - Signal-Time Data Only)
            # Pick highest momentum active ETF (excluding sym if RED, or top active ETF)
            available_moms = moms_at_t.drop(sym, errors="ignore") if sig_type == "RED" else moms_at_t
            tradeable_selected_etf = available_moms.idxmax() if not available_moms.empty else sym

            event_record = {
                "event_id": f"{sym}_{sig_type}_{sig_date.strftime('%Y%m%d')}",
                "signal_datetime": sig_date.strftime("%Y-%m-%d"),
                "entry_datetime": entry_date.strftime("%Y-%m-%d"),
                "signal_etf": sym,
                "signal_type": sig_type,
                "signal_price": round(float(signal_close), 2),
                "entry_price": round(float(entry_price), 2),
                "current_rank": current_rank,
                "current_supertrend": -1 if sig_type == "RED" else 1,
                "tradeable_selected_etf": tradeable_selected_etf,
            }

            # Forward Windows Evaluation
            for w in FORWARD_WINDOWS:
                if t_idx + 1 + w < n_dates:
                    exit_date = dates[t_idx + 1 + w]
                    
                    # Forward returns for ALL ETFs from entry_date Open to exit_date Open
                    fwd_opens_entry = df_open.loc[entry_date]
                    fwd_opens_exit = df_open.loc[exit_date]
                    
                    fwd_returns = ((fwd_opens_exit / fwd_opens_entry) - 1.0) * 100.0

                    orig_ret = fwd_returns.get(sym, np.nan)
                    tradeable_ret = fwd_returns.get(tradeable_selected_etf, np.nan)

                    # Oracle Best Alternative (Path A - Research Only)
                    valid_fwd_returns = fwd_returns.dropna()
                    if sig_type == "RED":
                        # Exclude original ETF for alternative ranking
                        alt_returns = valid_fwd_returns.drop(sym, errors="ignore")
                    else:
                        alt_returns = valid_fwd_returns

                    if not alt_returns.empty:
                        best_etf = alt_returns.idxmax()
                        best_ret = alt_returns.max()
                    else:
                        best_etf = sym
                        best_ret = orig_ret

                    alpha_oracle = best_ret - orig_ret if not pd.isna(orig_ret) and not pd.isna(best_ret) else np.nan
                    alpha_tradeable = tradeable_ret - orig_ret if not pd.isna(orig_ret) and not pd.isna(tradeable_ret) else np.nan

                    event_record[f"original_return_{w}d"] = round(orig_ret, 2) if not pd.isna(orig_ret) else np.nan
                    event_record[f"best_etf_{w}d"] = best_etf
                    event_record[f"best_return_{w}d"] = round(best_ret, 2) if not pd.isna(best_ret) else np.nan
                    event_record[f"alpha_oracle_{w}d"] = round(alpha_oracle, 2) if not pd.isna(alpha_oracle) else np.nan
                    event_record[f"tradeable_return_{w}d"] = round(tradeable_ret, 2) if not pd.isna(tradeable_ret) else np.nan
                    event_record[f"alpha_tradeable_{w}d"] = round(alpha_tradeable, 2) if not pd.isna(alpha_tradeable) else np.nan
                else:
                    event_record[f"original_return_{w}d"] = np.nan
                    event_record[f"best_etf_{w}d"] = "NOT_AVAILABLE"
                    event_record[f"best_return_{w}d"] = np.nan
                    event_record[f"alpha_oracle_{w}d"] = np.nan
                    event_record[f"tradeable_return_{w}d"] = np.nan
                    event_record[f"alpha_tradeable_{w}d"] = np.nan

            events.append(event_record)

    events_df = pd.DataFrame(events)
    return events_df, df_open


# =============================================================================
# 4. STATISTICAL ANALYSIS & REPORT GENERATORS
# =============================================================================

def analyze_regime_events(events_df: pd.DataFrame, sig_type: str) -> pd.DataFrame:
    """
    Summarizes RED or GREEN event performance across all forward windows.
    """
    df_sig = events_df[events_df["signal_type"] == sig_type].copy()
    total_events = len(df_sig)

    summary_rows = []

    for w in FORWARD_WINDOWS:
        orig_col = f"original_return_{w}d"
        best_col = f"best_return_{w}d"
        alpha_col = f"alpha_oracle_{w}d"
        trd_alpha_col = f"alpha_tradeable_{w}d"

        valid = df_sig.dropna(subset=[orig_col, best_col])
        n_obs = len(valid)

        if n_obs == 0:
            continue

        orig_ret_avg = valid[orig_col].mean()
        best_ret_avg = valid[best_col].mean()
        alpha_avg = valid[alpha_col].mean()
        alpha_med = valid[alpha_col].median()

        trd_alpha_avg = valid[trd_alpha_col].mean()
        trd_alpha_med = valid[trd_alpha_col].median()

        # Wins
        if sig_type == "RED":
            # Alternative wins if alpha > 0
            alt_wins = (valid[alpha_col] > 0).sum()
            orig_wins = n_obs - alt_wins
        else:
            # Original wins if best_etf == signal_etf
            orig_wins = (valid[f"best_etf_{w}d"] == valid["signal_etf"]).sum()
            alt_wins = n_obs - orig_wins

        orig_win_pct = (orig_wins / n_obs) * 100.0
        alt_win_pct = (alt_wins / n_obs) * 100.0
        pos_alpha_pct = ((valid[alpha_col] > 0).sum() / n_obs) * 100.0

        summary_rows.append({
            "forward_window": f"{w}D",
            "total_events": n_obs,
            "original_etf_avg_return_pct": round(orig_ret_avg, 2),
            "best_oracle_avg_return_pct": round(best_ret_avg, 2),
            "oracle_avg_alpha_pct": round(alpha_avg, 2),
            "oracle_median_alpha_pct": round(alpha_med, 2),
            "tradeable_avg_alpha_pct": round(trd_alpha_avg, 2),
            "tradeable_median_alpha_pct": round(trd_alpha_med, 2),
            "original_etf_win_pct": round(orig_win_pct, 1),
            "alternative_etf_win_pct": round(alt_win_pct, 1),
            "positive_alpha_pct": round(pos_alpha_pct, 1),
        })

    return pd.DataFrame(summary_rows)


def analyze_alpha_thresholds(events_df: pd.DataFrame, sig_type: str) -> pd.DataFrame:
    """
    Calculates percentage of events exceeding alpha thresholds (+1%, +2%, +3%, +5%, +10%).
    """
    df_sig = events_df[events_df["signal_type"] == sig_type].copy()
    rows = []

    for w in [5, 10, 20, 30, 60, 90]:
        alpha_col = f"alpha_oracle_{w}d"
        valid = df_sig.dropna(subset=[alpha_col])
        n_obs = len(valid)

        if n_obs == 0:
            continue

        for thresh in ALPHA_THRESHOLDS:
            passed = valid[valid[alpha_col] >= thresh]
            n_pass = len(passed)
            pct_pass = (n_pass / n_obs) * 100.0
            avg_alpha = passed[alpha_col].mean() if n_pass > 0 else 0.0
            med_alpha = passed[alpha_col].median() if n_pass > 0 else 0.0

            rows.append({
                "regime_event": sig_type,
                "forward_window": f"{w}D",
                "alpha_threshold_pct": f">={thresh}%",
                "matching_events": n_pass,
                "percentage_of_events": round(pct_pass, 1),
                "avg_alpha_pct": round(avg_alpha, 2),
                "median_alpha_pct": round(med_alpha, 2),
            })

    return pd.DataFrame(rows)


def build_pairwise_alpha_matrix(events_df: pd.DataFrame, window: int = 20, sig_type: str = "RED") -> pd.DataFrame:
    """
    Builds a 14x14 Pairwise Transition Matrix for a given forward window (e.g. 20D) and regime.
    Rows = Signal ETF, Columns = Alternative ETF, Values = Average Alpha vs Original ETF.
    """
    df_sig = events_df[events_df["signal_type"] == sig_type].copy()
    orig_col = f"original_return_{window}d"

    # Evaluate pairwise forward returns for all ETFs per event
    matrix = pd.DataFrame(index=TARGET_UNIVERSE, columns=TARGET_UNIVERSE, dtype=float)

    for orig_etf in TARGET_UNIVERSE:
        sub_events = df_sig[df_sig["signal_etf"] == orig_etf]
        if sub_events.empty:
            continue

        for alt_etf in TARGET_UNIVERSE:
            if orig_etf == alt_etf and sig_type == "RED":
                matrix.loc[orig_etf, alt_etf] = 0.0
                continue

            # Compute average alpha across all sub_events
            alphas = []
            for _, row in sub_events.iterrows():
                o_ret = row.get(orig_col)
                # Compute alternative return if available
                a_ret = row.get(f"tradeable_return_{window}d") if row.get("tradeable_selected_etf") == alt_etf else row.get(f"best_return_{window}d") if row.get(f"best_etf_{window}d") == alt_etf else None
                if o_ret is not None and a_ret is not None and not pd.isna(o_ret) and not pd.isna(a_ret):
                    alphas.append(a_ret - o_ret)

            if alphas:
                matrix.loc[orig_etf, alt_etf] = round(np.mean(alphas), 2)

    return matrix.fillna(0.0)


def build_best_alternative_frequency(events_df: pd.DataFrame, window: int = 20, sig_type: str = "RED") -> pd.DataFrame:
    """
    Determines which alternative ETF most frequently becomes the best replacement for each signal ETF.
    """
    df_sig = events_df[events_df["signal_type"] == sig_type].copy()
    best_col = f"best_etf_{window}d"

    freq_rows = []

    for orig_etf in TARGET_UNIVERSE:
        sub_events = df_sig[df_sig["signal_etf"] == orig_etf].dropna(subset=[best_col])
        n_sub = len(sub_events)

        if n_sub == 0:
            continue

        counts = sub_events[best_col].value_counts()
        top_alt = counts.index[0] if not counts.empty else "None"
        top_count = counts.iloc[0] if not counts.empty else 0
        top_pct = (top_count / n_sub) * 100.0

        sec_alt = counts.index[1] if len(counts) > 1 else "None"
        sec_count = counts.iloc[1] if len(counts) > 1 else 0
        sec_pct = (sec_count / n_sub) * 100.0

        freq_rows.append({
            "signal_etf": orig_etf,
            "total_events": n_sub,
            "top_1_best_alternative": top_alt,
            "top_1_frequency_pct": round(top_pct, 1),
            "top_2_best_alternative": sec_alt,
            "top_2_frequency_pct": round(sec_pct, 1),
        })

    return pd.DataFrame(freq_rows)


def analyze_rank_vs_forward_return(events_df: pd.DataFrame) -> pd.DataFrame:
    """
    Groups ETFs by their 20D Momentum Rank at signal time and measures forward returns.
    """
    rank_groups = {
        "Rank 1": [1],
        "Rank 2": [2],
        "Rank 3": [3],
        "Rank 4-5": [4, 5],
        "Rank 6-10": [6, 7, 8, 9, 10],
        "Rank 11+": [11, 12, 13, 14],
    }

    rows = []

    for label, r_list in rank_groups.items():
        sub_df = events_df[events_df["current_rank"].isin(r_list)].copy()
        n_obs = len(sub_df)

        if n_obs == 0:
            continue

        row_dict = {"rank_group": label, "event_count": n_obs}

        for w in [5, 10, 20, 30, 60]:
            col = f"original_return_{w}d"
            valid = sub_df[col].dropna()
            row_dict[f"fwd_{w}d_avg_return_pct"] = round(valid.mean(), 2) if not valid.empty else np.nan

        rows.append(row_dict)

    return pd.DataFrame(rows)


# =============================================================================
# 5. STRATEGY A (HOLD) VS STRATEGY B (ROTATE) BACKTEST ENGINE
# =============================================================================

def run_hold_vs_rotate_backtest(
    etf_data: Dict[str, pd.DataFrame],
    events_df: pd.DataFrame,
    holding_days: int = 20
) -> pd.DataFrame:
    """
    Simulates Strategy A (HOLD original ETF) vs Strategy B (ROTATE to top momentum ETF at signal time).
    Uses strict zero look-ahead bias (Path B tradeable selection).
    """
    red_events = events_df[events_df["signal_type"] == "RED"].copy()
    
    orig_col = f"original_return_{holding_days}d"
    trd_col = f"tradeable_return_{holding_days}d"

    valid_events = red_events.dropna(subset=[orig_col, trd_col])

    if valid_events.empty:
        return pd.DataFrame()

    # Strategy A (HOLD) Metrics
    hold_returns = valid_events[orig_col]
    rotate_returns = valid_events[trd_col]

    n_trades = len(valid_events)

    # Win Rates
    hold_wins = (hold_returns > 0).sum()
    rotate_wins = (rotate_returns > 0).sum()
    hold_win_rate = (hold_wins / n_trades) * 100.0
    rotate_win_rate = (rotate_wins / n_trades) * 100.0

    # Cumulative Returns
    hold_cum = hold_returns.sum()
    rotate_cum = rotate_returns.sum()

    # Profit Factors
    hold_gross_profit = hold_returns[hold_returns > 0].sum()
    hold_gross_loss = abs(hold_returns[hold_returns <= 0].sum())
    hold_pf = (hold_gross_profit / hold_gross_loss) if hold_gross_loss > 0 else 999.0

    rotate_gross_profit = rotate_returns[rotate_returns > 0].sum()
    rotate_gross_loss = abs(rotate_returns[rotate_returns <= 0].sum())
    rotate_pf = (rotate_gross_profit / rotate_gross_loss) if rotate_gross_loss > 0 else 999.0

    # Max Drawdowns (Cumulative Curve Peak-to-Trough)
    hold_curve = (1 + hold_returns / 100.0).cumprod()
    rotate_curve = (1 + rotate_returns / 100.0).cumprod()

    hold_dd = ((hold_curve - hold_curve.cummax()) / hold_curve.cummax() * 100.0).min()
    rotate_dd = ((rotate_curve - rotate_curve.cummax()) / rotate_curve.cummax() * 100.0).min()

    comparison = [
        {
            "metric": "Total Evaluated Events",
            "Strategy_A_HOLD": n_trades,
            "Strategy_B_ROTATE": n_trades,
            "Difference_Alpha": 0,
        },
        {
            "metric": "Cumulative Return (%)",
            "Strategy_A_HOLD": round(hold_cum, 2),
            "Strategy_B_ROTATE": round(rotate_cum, 2),
            "Difference_Alpha": round(rotate_cum - hold_cum, 2),
        },
        {
            "metric": "Average Return / Event (%)",
            "Strategy_A_HOLD": round(hold_returns.mean(), 2),
            "Strategy_B_ROTATE": round(rotate_returns.mean(), 2),
            "Difference_Alpha": round(rotate_returns.mean() - hold_returns.mean(), 2),
        },
        {
            "metric": "Win Rate (%)",
            "Strategy_A_HOLD": round(hold_win_rate, 1),
            "Strategy_B_ROTATE": round(rotate_win_rate, 1),
            "Difference_Alpha": round(rotate_win_rate - hold_win_rate, 1),
        },
        {
            "metric": "Profit Factor",
            "Strategy_A_HOLD": round(hold_pf, 2),
            "Strategy_B_ROTATE": round(rotate_pf, 2),
            "Difference_Alpha": round(rotate_pf - hold_pf, 2),
        },
        {
            "metric": "Max Strategy Drawdown (%)",
            "Strategy_A_HOLD": round(hold_dd, 2),
            "Strategy_B_ROTATE": round(rotate_dd, 2),
            "Difference_Alpha": round(rotate_dd - hold_dd, 2),
        },
    ]

    return pd.DataFrame(comparison)


# =============================================================================
# 6. EXCEL REPORT WRITER & MAIN CONTROLLER
# =============================================================================

def run_master_rotation_analysis(
    data_dir: str = "./dhan_etf_daily_data",
    output_dir: str = "./chartink_backtest_results"
) -> None:
    print("\n" + "=" * 90)
    print("EXECUTING MASTER ETF REGIME ROTATION & RELATIVE PERFORMANCE ALPHA TEST")
    print(f"Target Universe ({len(TARGET_UNIVERSE)} ETFs): {', '.join(TARGET_UNIVERSE)}")
    print("=" * 90)

    # 1. Load Data
    etf_data = load_all_etf_data(data_dir=data_dir)

    # 2. Detect Events & Calculate Forward Returns
    events_df, df_open = detect_events_and_analyze(etf_data)

    print(f"[+] Total Regime Events Detected: {len(events_df)}")
    red_count = (events_df["signal_type"] == "RED").sum()
    green_count = (events_df["signal_type"] == "GREEN").sum()
    print(f"    - RED Events   : {red_count}")
    print(f"    - GREEN Events : {green_count}")

    # 3. Perform Statistical Analyses
    red_summary = analyze_regime_events(events_df, "RED")
    green_summary = analyze_regime_events(events_df, "GREEN")
    
    alpha_thresh_red = analyze_alpha_thresholds(events_df, "RED")
    alpha_thresh_green = analyze_alpha_thresholds(events_df, "GREEN")

    pairwise_matrix_20d = build_pairwise_alpha_matrix(events_df, window=20, sig_type="RED")
    best_alt_freq = build_best_alternative_frequency(events_df, window=20, sig_type="RED")
    rank_predictive = analyze_rank_vs_forward_return(events_df)
    
    hold_vs_rotate = run_hold_vs_rotate_backtest(etf_data, events_df, holding_days=20)

    # Output directory setup
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    csv_file = out_path / "etf_regime_rotation_events.csv"
    excel_file = out_path / "etf_rotation_alpha_analysis.xlsx"

    # Save Event CSV
    events_df.to_csv(csv_file, index=False)
    print(f"\n[+] Full Event Dataset saved to CSV : {csv_file.resolve()}")

    # Save Excel Workbook with Multiple Sheets
    try:
        with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
            # Sheet 1: Executive Summary
            exec_summary = pd.DataFrame([
                {"Category": "Target ETF Universe", "Value": ", ".join(TARGET_UNIVERSE)},
                {"Category": "Total RED Events Evaluated", "Value": red_count},
                {"Category": "Total GREEN Events Evaluated", "Value": green_count},
                {"Category": "Oracle 20D RED Avg Alpha", "Value": f"{red_summary.loc[red_summary['forward_window']=='20D', 'oracle_avg_alpha_pct'].values[0]:+.2f}%"},
                {"Category": "Tradeable 20D RED Avg Alpha", "Value": f"{red_summary.loc[red_summary['forward_window']=='20D', 'tradeable_avg_alpha_pct'].values[0]:+.2f}%"},
                {"Category": "20D RED Alternative Win Rate", "Value": f"{red_summary.loc[red_summary['forward_window']=='20D', 'alternative_etf_win_pct'].values[0]:.1f}%"},
            ])
            exec_summary.to_excel(writer, sheet_name="Executive Summary", index=False)
            
            red_summary.to_excel(writer, sheet_name="RED Event Analysis", index=False)
            green_summary.to_excel(writer, sheet_name="GREEN Event Analysis", index=False)
            alpha_thresh_red.to_excel(writer, sheet_name="Alpha Thresholds (RED)", index=False)
            pairwise_matrix_20d.to_excel(writer, sheet_name="20D Transition Matrix")
            best_alt_freq.to_excel(writer, sheet_name="Best Alt Frequency", index=False)
            rank_predictive.to_excel(writer, sheet_name="Rank vs Forward Return", index=False)
            if not hold_vs_rotate.empty:
                hold_vs_rotate.to_excel(writer, sheet_name="Hold vs Rotate Backtest", index=False)
            events_df.to_excel(writer, sheet_name="Full Event Dataset", index=False)

        print(f"[+] EXCEL REPORT SAVED SUCCESSFULLY : {excel_file.resolve()}")
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        excel_alt = out_path / f"etf_rotation_alpha_analysis_{ts}.xlsx"
        with pd.ExcelWriter(excel_alt, engine="openpyxl") as writer:
            red_summary.to_excel(writer, sheet_name="RED Event Analysis", index=False)
            green_summary.to_excel(writer, sheet_name="GREEN Event Analysis", index=False)
            events_df.to_excel(writer, sheet_name="Full Event Dataset", index=False)
        print(f"[+] EXCEL REPORT SAVED TO TIMESTAMP PATH : {excel_alt.resolve()}")

    # Display Print Summaries
    print("\n" + "=" * 90)
    print("RED EVENT FORWARD ANALYSIS SUMMARY (ORIGINAL VS ORACLE BEST VS TRADEABLE)")
    print("=" * 90)
    print(red_summary.to_string(index=False))

    print("\n" + "=" * 90)
    print("GREEN EVENT FORWARD ANALYSIS SUMMARY (HOLD ORIGINAL VS ALTERNATIVES)")
    print("=" * 90)
    print(green_summary.to_string(index=False))

    print("\n" + "=" * 90)
    print("TRADEABLE BACKTEST COMPARISON: STRATEGY A (HOLD) VS STRATEGY B (ROTATE 20D)")
    print("=" * 90)
    if not hold_vs_rotate.empty:
        print(hold_vs_rotate.to_string(index=False))
    print("=" * 90)


if __name__ == "__main__":
    run_master_rotation_analysis()
