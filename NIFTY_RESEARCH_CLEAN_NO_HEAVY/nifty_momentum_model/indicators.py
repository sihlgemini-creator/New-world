"""Indicator computation — all indicators computed on FULL dataset (causal only).

Every indicator uses only information available at or before bar T.
Returns a DataFrame with all indicator columns appended to the original OHLCV.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import talib

warnings.filterwarnings("ignore")

from config import (
    ATR_PERIOD, RSI_PERIOD, MACD_FAST, MACD_SLOW, MACD_SIG,
    BB_PERIOD, BB_STD, EMA_FAST, EMA_SLOW, ADX_PERIOD,
    MFI_PERIOD, CMF_PERIOD, VOL_MA_PERIOD,
)


def _safe_div(a, b, fill=0.0):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(b) > 1e-9, a / b, fill)


def compute_all(df: pd.DataFrame) -> pd.DataFrame:
    """Add all indicator columns to df. Returns new DataFrame."""
    df = df.copy()
    o  = df["open"].values
    h  = df["high"].values
    l  = df["low"].values
    c  = df["close"].values
    v  = df["volume"].values.astype(float)

    # ── Trend ──────────────────────────────────────────────────────────────
    df["ema9"]   = talib.EMA(c, 9)
    df["ema20"]  = talib.EMA(c, 20)
    df["ema50"]  = talib.EMA(c, 50)
    df["sma20"]  = talib.SMA(c, 20)
    df["adx"]    = talib.ADX(h, l, c, ADX_PERIOD)
    df["plus_di"]  = talib.PLUS_DI(h, l, c, ADX_PERIOD)
    df["minus_di"] = talib.MINUS_DI(h, l, c, ADX_PERIOD)

    # ── Momentum ────────────────────────────────────────────────────────────
    df["rsi"]  = talib.RSI(c, RSI_PERIOD)
    macd, macd_sig, macd_hist = talib.MACD(c, MACD_FAST, MACD_SLOW, MACD_SIG)
    df["macd"]      = macd
    df["macd_sig"]  = macd_sig
    df["macd_hist"] = macd_hist
    df["roc10"]     = talib.ROC(c, 10)
    df["cci"]       = talib.CCI(h, l, c, 20)

    # ── Volatility ──────────────────────────────────────────────────────────
    df["atr"]  = talib.ATR(h, l, c, ATR_PERIOD)
    ub, mb, lb = talib.BBANDS(c, BB_PERIOD, BB_STD, BB_STD)
    df["bb_upper"] = ub
    df["bb_lower"] = lb
    df["bb_width"] = _safe_div(ub - lb, mb)
    df["bb_pct_b"] = _safe_div(c - lb, ub - lb)

    # ── Volume (core) ────────────────────────────────────────────────────────
    vs = pd.Series(v)
    vol_ma = vs.rolling(VOL_MA_PERIOD, min_periods=2).mean().values
    df["rel_vol"]  = _safe_div(v, vol_ma + 1e-3)          # relative volume

    df["obv"]    = talib.OBV(c, v)
    df["obv_ema9"]  = talib.EMA(df["obv"].values, 9)
    df["obv_ema21"] = talib.EMA(df["obv"].values, 21)
    df["ad"]     = talib.AD(h, l, c, v)
    df["adosc"]  = talib.ADOSC(h, l, c, v, fastperiod=3, slowperiod=10)
    df["mfi"]    = talib.MFI(h, l, c, v, MFI_PERIOD)

    # CMF (Chaikin Money Flow) — manual, causal rolling window
    clv = _safe_div(2*c - h - l, h - l)
    mfv = clv * v
    mfv_roll = pd.Series(mfv).rolling(CMF_PERIOD, min_periods=5).sum().values
    vol_roll = vs.rolling(CMF_PERIOD, min_periods=5).sum().values
    df["cmf"] = _safe_div(mfv_roll, vol_roll + 1e-3)

    # ── VWAP (session-reset, causal cumulative) ──────────────────────────────
    tp  = (h + l + c) / 3.0
    tpv = tp * v
    dates = df["_date"].values

    vwap_arr  = np.full(len(df), np.nan)
    vstd_arr  = np.full(len(df), np.nan)
    for d in pd.Series(dates).unique():
        idx = np.where(dates == d)[0]
        cum_tpv = np.cumsum(tpv[idx])
        cum_vol = np.cumsum(v[idx])
        cum_vol = np.where(cum_vol == 0, 1e-10, cum_vol)
        vd = cum_tpv / cum_vol
        vwap_arr[idx] = vd
        dev = tp[idx] - vd
        vstd_arr[idx] = np.sqrt(np.cumsum(dev**2) / np.arange(1, len(idx)+1))

    df["vwap"]       = vwap_arr
    df["vwap_std"]   = vstd_arr
    df["vwap_upper"] = vwap_arr + vstd_arr
    df["vwap_lower"] = vwap_arr - vstd_arr
    df["dist_vwap"]  = _safe_div(c - vwap_arr, vwap_arr)   # fractional distance

    # ── Precomputed signal booleans (used in signal_rules.py) ────────────────
    df["c_above_ema9"]  = (c > df["ema9"].values).astype(np.int8)
    df["c_above_ema20"] = (c > df["ema20"].values).astype(np.int8)
    df["c_above_vwap"]  = (c > vwap_arr).astype(np.int8)
    df["ema9_gt_ema20"] = (df["ema9"].values > df["ema20"].values).astype(np.int8)
    df["obv_gt_ema9"]   = (df["obv"].values  > df["obv_ema9"].values).astype(np.int8)
    df["obv_gt_ema21"]  = (df["obv"].values  > df["obv_ema21"].values).astype(np.int8)

    # Prior-bar values for cross detection (shift 1)
    prev_macd_hist = pd.Series(df["macd_hist"].values).shift(1).values
    prev_rsi       = pd.Series(df["rsi"].values).shift(1).values
    prev_c         = pd.Series(c).shift(1).values
    prev_obv       = pd.Series(df["obv"].values).shift(1).values
    prev_vwap      = pd.Series(vwap_arr).shift(1).values

    df["macd_cross_up"]  = ((df["macd_hist"].values > 0) & (prev_macd_hist <= 0)).astype(np.int8)
    df["macd_cross_dn"]  = ((df["macd_hist"].values < 0) & (prev_macd_hist >= 0)).astype(np.int8)
    df["rsi_cross50_up"] = ((df["rsi"].values > 50) & (prev_rsi <= 50)).astype(np.int8)
    df["rsi_cross50_dn"] = ((df["rsi"].values < 50) & (prev_rsi >= 50)).astype(np.int8)
    df["vwap_cross_up"]  = ((c > vwap_arr) & (prev_c <= prev_vwap)).astype(np.int8)
    df["vwap_cross_dn"]  = ((c < vwap_arr) & (prev_c >= prev_vwap)).astype(np.int8)
    df["obv_cross_ema9_up"] = ((df["obv"].values > df["obv_ema9"].values) &
                                (prev_obv <= pd.Series(df["obv_ema9"].values).shift(1).values)).astype(np.int8)

    # High-volume bar flag
    df["high_vol_1_2"] = (df["rel_vol"].values > 1.2).astype(np.int8)
    df["high_vol_1_5"] = (df["rel_vol"].values > 1.5).astype(np.int8)

    return df


if __name__ == "__main__":
    import sys; sys.path.insert(0, ".")
    from data_loader import load_tf
    df = load_tf(5)
    df = compute_all(df)
    ind_cols = [c for c in df.columns if c not in ["datetime","open","high","low","close","volume","_min","_date"]]
    print(f"TF=5m  rows={len(df)}  indicators={len(ind_cols)}")
    print(df[["datetime","close","vwap","rsi","cmf","rel_vol","adosc"]].tail(10))
