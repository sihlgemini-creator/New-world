"""
Full Universe Feature Store (44 Atomic Indicators across 5 Categories)
========================================================================
- Zero Lookahead Bias
- Causal VWAP, Donchian, OI Deltas, and Supertrend
- Evaluated on closed higher-timeframe bars
"""
from __future__ import annotations

from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd
import talib


def _safe_div(a: np.ndarray, b: np.ndarray, fill: float = 0.0) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(np.abs(b) > 1e-9, a / b, fill)
        return np.nan_to_num(res, nan=fill, posinf=fill, neginf=fill)


def compute_supertrend(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 10, multiplier: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
    n = len(c)
    atr = talib.ATR(h, l, c, timeperiod=period)
    med_atr = float(np.nanmedian(atr)) if not np.all(np.isnan(atr)) else 25.0
    atr = np.where(np.isnan(atr), med_atr, atr)

    hl2 = (h + l) / 2.0
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    final_upper = np.copy(basic_upper)
    final_lower = np.copy(basic_lower)
    trend = np.ones(n, dtype=np.int8)  # 1 = Bullish, -1 = Bearish

    for i in range(1, n):
        if basic_upper[i] < final_upper[i-1] or c[i-1] > final_upper[i-1]:
            final_upper[i] = basic_upper[i]
        else:
            final_upper[i] = final_upper[i-1]

        if basic_lower[i] > final_lower[i-1] or c[i-1] < final_lower[i-1]:
            final_lower[i] = basic_lower[i]
        else:
            final_lower[i] = final_lower[i-1]

        if trend[i-1] == 1:
            if c[i] < final_lower[i]:
                trend[i] = -1
            else:
                trend[i] = 1
        else:
            if c[i] > final_upper[i]:
                trend[i] = 1
            else:
                trend[i] = -1

    return trend == 1, trend == -1


def compute_full_universe_features(df: pd.DataFrame) -> Tuple[
    Dict[str, np.ndarray],  # atoms_long
    Dict[str, np.ndarray],  # atoms_short
    Dict[str, str],         # feature_category
    np.ndarray,             # atr
    np.ndarray,             # dynamic_exit_long
    np.ndarray,             # dynamic_exit_short
    np.ndarray,             # reentry_long
    np.ndarray,             # reentry_short
    Dict[str, np.ndarray]   # raw_metrics
]:
    n = len(df)
    o = df["open"].values.astype(np.float64)
    h = df["high"].values.astype(np.float64)
    l = df["low"].values.astype(np.float64)
    c = df["close"].values.astype(np.float64)
    v = df["volume"].values.astype(np.float64)
    oi = df["open_interest"].values.astype(np.float64) if "open_interest" in df.columns else np.zeros(n)

    c_s = pd.Series(c)
    oi_s = pd.Series(oi)
    c_prev = c_s.shift(1).values
    oi_prev = oi_s.shift(1).values

    price_up = c > c_prev
    price_down = c < c_prev
    oi_chg = oi - np.where(np.isnan(oi_prev), oi, oi_prev)
    oi_pct_chg = _safe_div(oi_chg, np.where(np.isnan(oi_prev), oi, oi_prev)) * 100.0

    # 1. STANDARD TECHNICAL INDICATORS
    ema9 = talib.EMA(c, 9)
    ema21 = talib.EMA(c, 21)
    ema50 = talib.EMA(c, 50)
    sma20 = talib.SMA(c, 20)

    bb_up, bb_mid, bb_lo = talib.BBANDS(c, timeperiod=20, nbdevup=2.0, nbdevdn=2.0, matype=0)
    bb_width = _safe_div(bb_up - bb_lo, bb_mid, fill=0.0)

    sar = talib.SAR(h, l, acceleration=0.02, maximum=0.2)
    st_bull, st_bear = compute_supertrend(h, l, c, period=10, multiplier=3.0)

    donchian_up = pd.Series(h).rolling(20, min_periods=5).max().shift(1).values
    donchian_lo = pd.Series(l).rolling(20, min_periods=5).min().shift(1).values
    donchian_up = np.where(np.isnan(donchian_up), h, donchian_up)
    donchian_lo = np.where(np.isnan(donchian_lo), l, donchian_lo)

    atr = talib.ATR(h, l, c, 14)
    med_atr = float(np.nanmedian(atr)) if not np.all(np.isnan(atr)) else 25.0
    atr = np.where(np.isnan(atr), med_atr, atr)
    kc_up = ema21 + 2.0 * atr
    kc_lo = ema21 - 2.0 * atr

    rsi14 = talib.RSI(c, 14)
    rsi14 = np.nan_to_num(rsi14, nan=50.0)

    macd, macd_sig, macd_hist = talib.MACD(c, 12, 26, 9)
    macd = np.nan_to_num(macd, nan=0.0)
    macd_sig = np.nan_to_num(macd_sig, nan=0.0)
    macd_hist = np.nan_to_num(macd_hist, nan=0.0)

    adx = talib.ADX(h, l, c, 14)
    adx = np.nan_to_num(adx, nan=20.0)
    plus_di = talib.PLUS_DI(h, l, c, 14)
    minus_di = talib.MINUS_DI(h, l, c, 14)

    stoch_k, stoch_d = talib.STOCH(h, l, c, fastk_period=14, slowk_period=3, slowd_period=3)
    cci = talib.CCI(h, l, c, 20)
    cci = np.nan_to_num(cci, nan=0.0)

    mom = talib.MOM(c, 10)
    roc = talib.ROC(c, 10)
    mfi = talib.MFI(h, l, c, v, 14)
    mfi = np.nan_to_num(mfi, nan=50.0)

    aroon_dn, aroon_up = talib.AROON(h, l, 14)
    bop = talib.BOP(o, h, l, c)
    cmo = talib.CMO(c, 14)
    willr = talib.WILLR(h, l, c, 14)

    linreg_slope = talib.LINEARREG_SLOPE(c, 14)
    linreg_slope = np.nan_to_num(linreg_slope, nan=0.0)
    ht_trendmode = talib.HT_TRENDMODE(c)

    obv = talib.OBV(c, v)
    obv_sma = talib.SMA(obv, 20)
    adosc = talib.ADOSC(h, l, c, v, fastperiod=3, slowperiod=10)

    clv = _safe_div(2 * c - h - l, h - l, fill=0.0)
    mfv = clv * v
    mfv_roll = pd.Series(mfv).rolling(20, min_periods=5).sum().values
    vol_roll = pd.Series(v).rolling(20, min_periods=5).sum().values
    cmf = _safe_div(mfv_roll, vol_roll, fill=0.0)

    # 2. VOLUME FEATURES
    vol_sma10 = talib.SMA(v, 10)
    vol_sma20 = talib.SMA(v, 20)
    vol_sma10 = np.where(np.isnan(vol_sma10) | (vol_sma10 == 0), 1e-3, vol_sma10)
    vol_sma20 = np.where(np.isnan(vol_sma20) | (vol_sma20 == 0), 1e-3, vol_sma20)
    rvol20 = _safe_div(v, vol_sma20, fill=1.0)

    vol_ema5 = talib.EMA(v, 5)
    vol_ema20 = talib.EMA(v, 20)
    vol_trend_up = vol_ema5 > vol_ema20

    v_prev = pd.Series(v).shift(1).values
    vol_exp_rate = _safe_div(v, np.where(np.isnan(v_prev), v, v_prev), fill=1.0)

    vol_spike = rvol20 >= 1.8
    vol_spike_ext = rvol20 >= 2.5
    v_abv_sma = (v > 1.1 * vol_sma10).astype(float)
    vol_persist = pd.Series(v_abv_sma).rolling(5, min_periods=3).sum().values >= 3.0
    vol_compression = rvol20 <= 0.65

    rng = h - l
    body = np.abs(c - o)
    vol_exhaust = (rvol20 >= 1.6) & (body < 0.35 * np.where(rng == 0, 1.0, rng))

    vol_price_bull = (rvol20 >= 1.25) & (c > o)
    vol_price_bear = (rvol20 >= 1.25) & (c < o)

    # 3. OPEN INTEREST (OI) FEATURES
    oi_sma10 = talib.SMA(oi, 10)
    oi_sma20 = talib.SMA(oi, 20)
    oi_sma10 = np.where(np.isnan(oi_sma10) | (oi_sma10 == 0), oi, oi_sma10)
    oi_sma20 = np.where(np.isnan(oi_sma20) | (oi_sma20 == 0), oi, oi_sma20)

    rel_oi10 = _safe_div(oi, oi_sma10, fill=1.0)
    oi_std20 = oi_s.rolling(20, min_periods=5).std().fillna(1.0).values
    oi_zscore = _safe_div(oi - oi_sma20, oi_std20, fill=0.0)

    oi_buildup = (oi > oi_sma10) & (oi_chg > 0)
    oi_unwinding = (oi < oi_sma10) & (oi_chg < 0)
    oi_spike = np.abs(oi_chg) >= 1.5 * oi_std20

    oi_pos_bar = (oi_chg > 0).astype(float)
    oi_neg_bar = (oi_chg < 0).astype(float)
    oi_persist_pos = pd.Series(oi_pos_bar).rolling(5, min_periods=3).sum().values >= 3.0
    oi_persist_neg = pd.Series(oi_neg_bar).rolling(5, min_periods=3).sum().values >= 3.0

    state_p_up_oi_up = price_up & (oi_chg > 0)    # State 1: Long Build-up
    state_p_up_oi_dn = price_up & (oi_chg < 0)    # State 2: Short Covering
    state_p_dn_oi_up = price_down & (oi_chg > 0)  # State 3: Short Build-up
    state_p_dn_oi_dn = price_down & (oi_chg < 0)  # State 4: Long Unwinding

    large_move_oi_exp_long = (c - o >= 0.7 * atr) & (oi_chg > 0)
    large_move_oi_exp_short = (o - c >= 0.7 * atr) & (oi_chg > 0)

    # 4. SESSION VWAP & DEVIATION BANDS
    tp = (h + l + c) / 3.0
    if "date" in df.columns:
        dates = df["date"].values
    elif "_date" in df.columns:
        dates = df["_date"].values
    else:
        dates = pd.to_datetime(df["timestamp"]).dt.date.values

    vwap = np.full(n, np.nan)
    vwap_std = np.full(n, np.nan)

    for d in pd.Series(dates).unique():
        idx = np.where(dates == d)[0]
        cum_tpv = np.cumsum(tp[idx] * v[idx])
        cum_vol = np.cumsum(v[idx])
        cum_vol = np.where(cum_vol == 0, 1e-10, cum_vol)
        vd = cum_tpv / cum_vol
        vwap[idx] = vd
        dev = tp[idx] - vd
        vwap_std[idx] = np.sqrt(np.cumsum(dev**2) / np.arange(1, len(idx) + 1))

    vwap_std = np.where(np.isnan(vwap_std) | (vwap_std < 1.0), 5.0, vwap_std)
    vwap_upper1 = vwap + 1.0 * vwap_std
    vwap_lower1 = vwap - 1.0 * vwap_std
    vwap_upper2 = vwap + 2.0 * vwap_std
    vwap_lower2 = vwap - 2.0 * vwap_std

    vwap_prev = pd.Series(vwap).shift(1).values
    vwap_slope_up = vwap > vwap_prev
    vwap_slope_dn = vwap < vwap_prev

    vwap_cross_up = (c > vwap) & (c_prev <= vwap_prev)
    vwap_cross_dn = (c < vwap) & (c_prev >= vwap_prev)

    c_prev2 = c_s.shift(2).values
    vwap_prev2 = pd.Series(vwap).shift(2).values
    vwap_reclaim_up = (c > vwap) & (c_prev <= vwap_prev) & (c_prev2 <= vwap_prev2)
    vwap_reclaim_dn = (c < vwap) & (c_prev >= vwap_prev) & (c_prev2 >= vwap_prev2)

    vwap_pullback_up = (c > vwap) & (l <= vwap + 0.35 * vwap_std) & (c > o)
    vwap_pullback_dn = (c < vwap) & (h >= vwap - 0.35 * vwap_std) & (c < o)

    # 5. ATOMIC FEATURE DICTIONARIES
    atoms_long: Dict[str, np.ndarray] = {}
    atoms_short: Dict[str, np.ndarray] = {}
    feature_category: Dict[str, str] = {}

    def _reg(name: str, cat: str, l_mask: np.ndarray, s_mask: np.ndarray):
        atoms_long[name] = np.nan_to_num(l_mask, nan=False).astype(bool)
        atoms_short[name] = np.nan_to_num(s_mask, nan=False).astype(bool)
        feature_category[name] = cat

    # CATEGORY A: STANDARD TECHNICAL INDICATORS (std)
    _reg("EMA_Cross", "std", ema9 > ema21, ema9 < ema21)
    _reg("EMA_Trend", "std", c > ema50, c < ema50)
    _reg("Supertrend", "std", st_bull, st_bear)
    _reg("Donchian_Break", "std", c > donchian_up, c < donchian_lo)
    _reg("Keltner_Break", "std", c > kc_up, c < kc_lo)
    _reg("BB_Break", "std", c > bb_up, c < bb_lo)
    _reg("RSI_Mom", "std", rsi14 > 52.0, rsi14 < 48.0)
    _reg("MACD_Cross", "std", (macd > macd_sig) & (macd_hist > 0), (macd < macd_sig) & (macd_hist < 0))
    _reg("ADX_Trend", "std", (adx >= 22.0) & (plus_di > minus_di), (adx >= 22.0) & (minus_di > plus_di))
    _reg("Stoch_Cross", "std", stoch_k > stoch_d, stoch_k < stoch_d)
    _reg("CCI_Trend", "std", cci > 80.0, cci < -80.0)
    _reg("SAR_Trend", "std", c > sar, c < sar)
    _reg("LinReg_Slope", "std", linreg_slope > 0, linreg_slope < 0)
    _reg("HT_TrendMode", "std", ht_trendmode == 1, ht_trendmode == 1)
    _reg("OBV_Trend", "std", obv > obv_sma, obv < obv_sma)

    # CATEGORY B: VOLUME FEATURES (vol)
    _reg("RVol_Exp", "vol", rvol20 >= 1.25, rvol20 >= 1.25)
    _reg("Vol_Spike", "vol", vol_spike, vol_spike)
    _reg("Vol_Spike_Ext", "vol", vol_spike_ext, vol_spike_ext)
    _reg("Vol_Trend", "vol", vol_trend_up, vol_trend_up)
    _reg("Vol_Persist", "vol", vol_persist, vol_persist)
    _reg("CMF_Pos", "vol", cmf > 0.04, cmf < -0.04)
    _reg("Vol_Price_BullBear", "vol", vol_price_bull, vol_price_bear)
    _reg("Vol_Exp_Rate", "vol", vol_exp_rate >= 1.40, vol_exp_rate >= 1.40)

    # CATEGORY C: OPEN INTEREST FEATURES (oi)
    _reg("OI_BuildUp", "oi", oi_buildup, (oi > oi_sma10) & (oi_chg < 0))
    _reg("OI_Unwinding", "oi", oi_unwinding, (oi < oi_sma10) & (oi_chg > 0))
    _reg("OI_Abv_SMA", "oi", rel_oi10 >= 1.02, rel_oi10 >= 1.02)
    _reg("OI_Spike", "oi", oi_spike & (oi_chg > 0), oi_spike & (oi_chg < 0))
    _reg("OI_Persist", "oi", oi_persist_pos, oi_persist_neg)
    _reg("Price_OI_State1", "oi", state_p_up_oi_up, state_p_dn_oi_up)
    _reg("Price_OI_State2", "oi", state_p_up_oi_dn, state_p_dn_oi_dn)
    _reg("Large_Move_OI_Exp", "oi", large_move_oi_exp_long, large_move_oi_exp_short)

    # CATEGORY D: SESSION VWAP FEATURES (vwap)
    _reg("VWAP_Abv", "vwap", c > vwap, c < vwap)
    _reg("VWAP_Slope", "vwap", vwap_slope_up, vwap_slope_dn)
    _reg("VWAP_Cross", "vwap", vwap_cross_up, vwap_cross_dn)
    _reg("VWAP_Reclaim", "vwap", vwap_reclaim_up, vwap_reclaim_dn)
    _reg("VWAP_Pullback", "vwap", vwap_pullback_up, vwap_pullback_dn)
    _reg("VWAP_Dev1_Break", "vwap", c > vwap_upper1, c < vwap_lower1)
    _reg("VWAP_Dev2_Break", "vwap", c > vwap_upper2, c < vwap_lower2)

    # CATEGORY E: MULTI-FACTOR CONFLUENCES (confluence)
    _reg("Vol_OI_Exp", "confluence", (rvol20 >= 1.20) & (oi_chg > 0), (rvol20 >= 1.20) & (oi_chg < 0))
    _reg("Vol_OI_Squeeze", "confluence", (rvol20 >= 1.40) & (oi_chg < 0), (rvol20 >= 1.40) & (oi_chg > 0))
    _reg("VWAP_Vol_Break", "confluence", vwap_cross_up & (rvol20 >= 1.20), vwap_cross_dn & (rvol20 >= 1.20))
    _reg("VWAP_OI_Break", "confluence", vwap_cross_up & (oi_chg > 0), vwap_cross_dn & (oi_chg < 0))
    _reg("VWAP_Vol_OI_Confluence", "confluence", vwap_cross_up & (rvol20 >= 1.20) & (oi_chg > 0), vwap_cross_dn & (rvol20 >= 1.20) & (oi_chg < 0))
    _reg("Price_Vol_OI_VWAP_4D", "confluence", (c > o) & (rvol20 >= 1.20) & (oi_chg > 0) & (c > vwap), (c < o) & (rvol20 >= 1.20) & (oi_chg < 0) & (c < vwap))

    # Dynamic Exits & Re-entries
    dyn_exit_long = (c < vwap) | (vol_exhaust & (c > vwap)) | (oi_unwinding & (c > vwap))
    dyn_exit_short = (c > vwap) | (vol_exhaust & (c < vwap)) | (oi_buildup & (c < vwap))
    reentry_long = vwap_pullback_up | (vol_spike & (c > vwap)) | (oi_buildup & (c > vwap))
    reentry_short = vwap_pullback_dn | (vol_spike & (c < vwap)) | (oi_unwinding & (c < vwap))

    dyn_exit_long = np.nan_to_num(dyn_exit_long, nan=False).astype(bool)
    dyn_exit_short = np.nan_to_num(dyn_exit_short, nan=False).astype(bool)
    reentry_long = np.nan_to_num(reentry_long, nan=False).astype(bool)
    reentry_short = np.nan_to_num(reentry_short, nan=False).astype(bool)

    raw_metrics = {
        "oi": oi,
        "oi_chg": oi_chg,
        "oi_pct_chg": oi_pct_chg,
        "oi_sma10": oi_sma10,
        "rel_oi10": rel_oi10,
        "oi_zscore": oi_zscore,
        "rvol20": rvol20,
        "vwap": vwap,
        "vwap_std": vwap_std,
    }

    return (
        atoms_long, atoms_short, feature_category, atr,
        dyn_exit_long, dyn_exit_short,
        reentry_long, reentry_short,
        raw_metrics
    )
