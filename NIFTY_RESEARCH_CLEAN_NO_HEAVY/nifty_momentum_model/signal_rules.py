"""Signal Rules — pure indicator-based LONG/SHORT signal generation.

Each rule returns:
  signal array: 1=LONG, -1=SHORT, 0=NO TRADE

Rules are designed in pairs (symmetric long/short logic).
All conditions use only current or prior bar data (no lookahead).

Entry signal is at bar T → actual entry at bar T+1 OPEN (handled in backtest).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Each rule function signature: f(df) -> np.ndarray of {1, -1, 0}
# ─────────────────────────────────────────────────────────────────────────────


def _sig(long_cond: np.ndarray, short_cond: np.ndarray) -> np.ndarray:
    """Merge boolean arrays into signal. Long takes priority when both true."""
    s = np.zeros(len(long_cond), dtype=np.int8)
    s[short_cond] = -1
    s[long_cond]  =  1
    return s


# ══ GROUP 1: EMA-based trend rules ═══════════════════════════════════════════

def rule_ema_cross(df: pd.DataFrame) -> np.ndarray:
    """EMA9 crosses EMA20 — trend-following."""
    e9  = df["ema9"].values
    e20 = df["ema20"].values
    pe9 = pd.Series(e9).shift(1).values
    pe20= pd.Series(e20).shift(1).values
    long  = (e9 > e20) & (pe9 <= pe20)
    short = (e9 < e20) & (pe9 >= pe20)
    return _sig(long, short)


def rule_price_ema20(df: pd.DataFrame) -> np.ndarray:
    """Price crosses EMA20."""
    c   = df["close"].values
    e20 = df["ema20"].values
    pc  = pd.Series(c).shift(1).values
    pe20= pd.Series(e20).shift(1).values
    long  = (c > e20) & (pc <= pe20)
    short = (c < e20) & (pc >= pe20)
    return _sig(long, short)


def rule_price_ema50(df: pd.DataFrame) -> np.ndarray:
    """Price crosses EMA50."""
    c   = df["close"].values
    e50 = df["ema50"].values
    pc  = pd.Series(c).shift(1).values
    pe50= pd.Series(e50).shift(1).values
    long  = (c > e50) & (pc <= pe50)
    short = (c < e50) & (pc >= pe50)
    return _sig(long, short)


def rule_ema_alignment(df: pd.DataFrame) -> np.ndarray:
    """Full EMA9>EMA20>EMA50 bull / bear alignment signal (state-based)."""
    c   = df["close"].values
    e9  = df["ema9"].values
    e20 = df["ema20"].values
    e50 = df["ema50"].values
    long  = (c > e9) & (e9 > e20) & (e20 > e50)
    short = (c < e9) & (e9 < e20) & (e20 < e50)
    return _sig(long, short)


# ══ GROUP 2: RSI rules ═══════════════════════════════════════════════════════

def rule_rsi_50_cross(df: pd.DataFrame) -> np.ndarray:
    """RSI crosses 50."""
    return _sig(df["rsi_cross50_up"].values.astype(bool),
                df["rsi_cross50_dn"].values.astype(bool))


def rule_rsi_zone(df: pd.DataFrame) -> np.ndarray:
    """RSI exits oversold/overbought: <30 then crosses up / >70 then crosses dn."""
    rsi = df["rsi"].values
    prev_rsi = pd.Series(rsi).shift(1).values
    long  = (prev_rsi <= 30) & (rsi > 30)
    short = (prev_rsi >= 70) & (rsi < 70)
    return _sig(long, short)


def rule_rsi_trend(df: pd.DataFrame) -> np.ndarray:
    """RSI > 55 = bull momentum, RSI < 45 = bear (state signal)."""
    rsi = df["rsi"].values
    return _sig(rsi > 55, rsi < 45)


# ══ GROUP 3: MACD rules ══════════════════════════════════════════════════════

def rule_macd_cross(df: pd.DataFrame) -> np.ndarray:
    """MACD histogram zero cross."""
    return _sig(df["macd_cross_up"].values.astype(bool),
                df["macd_cross_dn"].values.astype(bool))


def rule_macd_state(df: pd.DataFrame) -> np.ndarray:
    """MACD histogram positive/negative state signal."""
    h = df["macd_hist"].values
    return _sig(h > 0, h < 0)


# ══ GROUP 4: VWAP rules ══════════════════════════════════════════════════════

def rule_vwap_cross(df: pd.DataFrame) -> np.ndarray:
    """Price crosses daily VWAP."""
    return _sig(df["vwap_cross_up"].values.astype(bool),
                df["vwap_cross_dn"].values.astype(bool))


def rule_vwap_state(df: pd.DataFrame) -> np.ndarray:
    """Price above/below VWAP state signal."""
    return _sig(df["c_above_vwap"].values.astype(bool),
                (~df["c_above_vwap"].values.astype(bool)))


def rule_vwap_band(df: pd.DataFrame) -> np.ndarray:
    """Price bounces off VWAP ±1 std band."""
    c    = df["close"].values
    vwap = df["vwap"].values
    vu   = df["vwap_upper"].values
    vl   = df["vwap_lower"].values
    pc   = pd.Series(c).shift(1).values
    # Long: was below lower band, now crossing back above
    long  = (pc <= vl) & (c > vl)
    # Short: was above upper band, now crossing back below
    short = (pc >= vu) & (c < vu)
    return _sig(long, short)


# ══ GROUP 5: OBV rules ═══════════════════════════════════════════════════════

def rule_obv_ema(df: pd.DataFrame) -> np.ndarray:
    """OBV crosses its 9-period EMA."""
    return _sig(df["obv_cross_ema9_up"].values.astype(bool),
                ~df["obv_cross_ema9_up"].values.astype(bool))


def rule_obv_state(df: pd.DataFrame) -> np.ndarray:
    """OBV above EMA9 = accumulation, below = distribution."""
    obv  = df["obv"].values
    e9   = df["obv_ema9"].values
    e21  = df["obv_ema21"].values
    long  = (obv > e9) & (e9 > e21)
    short = (obv < e9) & (e9 < e21)
    return _sig(long, short)


# ══ GROUP 6: CMF rules ═══════════════════════════════════════════════════════

def rule_cmf(df: pd.DataFrame) -> np.ndarray:
    """CMF positive/negative — money flow direction."""
    cmf = df["cmf"].values
    prev_cmf = pd.Series(cmf).shift(1).values
    long  = (cmf > 0) & (prev_cmf <= 0)
    short = (cmf < 0) & (prev_cmf >= 0)
    return _sig(long, short)


def rule_cmf_state(df: pd.DataFrame) -> np.ndarray:
    """CMF state: >0.1 strong inflow, <-0.1 strong outflow."""
    cmf = df["cmf"].values
    return _sig(cmf > 0.05, cmf < -0.05)


# ══ GROUP 7: ADOSC rules ══════════════════════════════════════════════════════

def rule_adosc(df: pd.DataFrame) -> np.ndarray:
    """Chaikin AD Oscillator zero-line cross."""
    adosc = df["adosc"].values
    prev  = pd.Series(adosc).shift(1).values
    long  = (adosc > 0) & (prev <= 0)
    short = (adosc < 0) & (prev >= 0)
    return _sig(long, short)


def rule_adosc_state(df: pd.DataFrame) -> np.ndarray:
    """ADOSC above/below zero."""
    adosc = df["adosc"].values
    return _sig(adosc > 0, adosc < 0)


# ══ GROUP 8: MFI rules ═══════════════════════════════════════════════════════

def rule_mfi(df: pd.DataFrame) -> np.ndarray:
    """MFI reversal from extremes (< 20 oversold, > 80 overbought)."""
    mfi  = df["mfi"].values
    prev = pd.Series(mfi).shift(1).values
    long  = (prev <= 20) & (mfi > 20)
    short = (prev >= 80) & (mfi < 80)
    return _sig(long, short)


def rule_mfi_state(df: pd.DataFrame) -> np.ndarray:
    """MFI trending: > 55 bullish money flow, < 45 bearish."""
    mfi = df["mfi"].values
    return _sig(mfi > 55, mfi < 45)


# ══ GROUP 9: ADX + DI rules ══════════════════════════════════════════════════

def rule_adx_di(df: pd.DataFrame) -> np.ndarray:
    """ADX > 20 (trend exists) AND +DI/-DI cross."""
    adx  = df["adx"].values
    pdi  = df["plus_di"].values
    mdi  = df["minus_di"].values
    ppdi = pd.Series(pdi).shift(1).values
    pmdi = pd.Series(mdi).shift(1).values
    trending = adx > 20
    long  = trending & (pdi > mdi) & (ppdi <= pmdi)
    short = trending & (mdi > pdi) & (pmdi <= ppdi)
    return _sig(long, short)


def rule_adx_state(df: pd.DataFrame) -> np.ndarray:
    """ADX > 25 strong trend AND DI direction state signal."""
    adx = df["adx"].values
    pdi = df["plus_di"].values
    mdi = df["minus_di"].values
    strong = adx > 25
    long  = strong & (pdi > mdi)
    short = strong & (mdi > pdi)
    return _sig(long, short)


# ══ GROUP 10: Combo rules (Volume + Trend) ═══════════════════════════════════

def rule_ema_vol(df: pd.DataFrame) -> np.ndarray:
    """EMA9 > EMA20 trend + high relative volume confirmation."""
    e9   = df["ema9"].values
    e20  = df["ema20"].values
    pe9  = pd.Series(e9).shift(1).values
    pe20 = pd.Series(e20).shift(1).values
    rv   = df["rel_vol"].values
    high_vol = rv > 1.0
    long  = (e9 > e20) & (pe9 <= pe20) & high_vol
    short = (e9 < e20) & (pe9 >= pe20) & high_vol
    return _sig(long, short)


def rule_vwap_ema_vol(df: pd.DataFrame) -> np.ndarray:
    """Price above VWAP + EMA alignment + volume spike."""
    c    = df["close"].values
    e9   = df["ema9"].values
    e20  = df["ema20"].values
    vwap = df["vwap"].values
    rv   = df["rel_vol"].values
    pc   = pd.Series(c).shift(1).values
    pv   = pd.Series(vwap).shift(1).values
    # Long: VWAP cross-up + EMA bullish + high vol
    long  = (c > vwap) & (pc <= pv) & (e9 > e20) & (rv > 1.0)
    # Short: VWAP cross-down + EMA bearish + high vol
    short = (c < vwap) & (pc >= pv) & (e9 < e20) & (rv > 1.0)
    return _sig(long, short)


def rule_rsi_vwap_vol(df: pd.DataFrame) -> np.ndarray:
    """RSI50 cross + price above VWAP + volume confirmation."""
    rsi  = df["rsi"].values
    prsi = pd.Series(rsi).shift(1).values
    c_above_vwap = df["c_above_vwap"].values
    rv   = df["rel_vol"].values
    long  = (rsi > 50) & (prsi <= 50) & (c_above_vwap == 1) & (rv > 0.8)
    short = (rsi < 50) & (prsi >= 50) & (c_above_vwap == 0) & (rv > 0.8)
    return _sig(long, short)


def rule_macd_vwap(df: pd.DataFrame) -> np.ndarray:
    """MACD histogram cross + VWAP side filter."""
    mu = df["macd_cross_up"].values.astype(bool)
    md = df["macd_cross_dn"].values.astype(bool)
    av = df["c_above_vwap"].values.astype(bool)
    long  = mu & av
    short = md & (~av)
    return _sig(long, short)


def rule_cmf_ema(df: pd.DataFrame) -> np.ndarray:
    """CMF > 0 money flow + EMA alignment signal."""
    cmf  = df["cmf"].values
    e9   = df["ema9"].values
    e20  = df["ema20"].values
    pe9  = pd.Series(e9).shift(1).values
    pe20 = pd.Series(e20).shift(1).values
    long  = (cmf > 0) & (e9 > e20) & (pe9 <= pe20)
    short = (cmf < 0) & (e9 < e20) & (pe9 >= pe20)
    return _sig(long, short)


def rule_obv_vwap(df: pd.DataFrame) -> np.ndarray:
    """OBV rising above EMA9 + price above VWAP."""
    obv  = df["obv"].values
    e9   = df["obv_ema9"].values
    av   = df["c_above_vwap"].values
    prev_obv = pd.Series(obv).shift(1).values
    prev_e9  = pd.Series(e9).shift(1).values
    cross_up = (obv > e9) & (prev_obv <= prev_e9)
    cross_dn = (obv < e9) & (prev_obv >= prev_e9)
    long  = cross_up & (av == 1)
    short = cross_dn & (av == 0)
    return _sig(long, short)


def rule_mfi_vwap(df: pd.DataFrame) -> np.ndarray:
    """MFI oversold/overbought exit + VWAP side."""
    mfi  = df["mfi"].values
    prev = pd.Series(mfi).shift(1).values
    av   = df["c_above_vwap"].values
    long  = (prev <= 25) & (mfi > 25) & (av == 1)
    short = (prev >= 75) & (mfi < 75) & (av == 0)
    return _sig(long, short)


def rule_adosc_ema(df: pd.DataFrame) -> np.ndarray:
    """ADOSC zero-cross + EMA alignment."""
    adosc = df["adosc"].values
    prev  = pd.Series(adosc).shift(1).values
    e9    = df["ema9"].values
    e20   = df["ema20"].values
    long  = (adosc > 0) & (prev <= 0) & (e9 > e20)
    short = (adosc < 0) & (prev >= 0) & (e9 < e20)
    return _sig(long, short)


def rule_triple_confirm(df: pd.DataFrame) -> np.ndarray:
    """Triple confirmation: EMA trend + CMF inflow + OBV above EMA9."""
    e9   = df["ema9"].values
    e20  = df["ema20"].values
    cmf  = df["cmf"].values
    obv_gt = df["obv_gt_ema9"].values
    av   = df["c_above_vwap"].values
    long  = (e9 > e20) & (cmf > 0) & (obv_gt == 1) & (av == 1)
    short = (e9 < e20) & (cmf < 0) & (obv_gt == 0) & (av == 0)
    return _sig(long, short)


def rule_volume_breakout(df: pd.DataFrame) -> np.ndarray:
    """Price breaks prior-bar high/low with volume spike (breakout)."""
    c    = df["close"].values
    h    = df["high"].values
    l    = df["low"].values
    rv   = df["rel_vol"].values
    prev_h = pd.Series(h).shift(1).values
    prev_l = pd.Series(l).shift(1).values
    long  = (c > prev_h) & (rv > 1.3)
    short = (c < prev_l) & (rv > 1.3)
    return _sig(long, short)


# ── Registry ──────────────────────────────────────────────────────────────────
# All available rules
ALL_RULES = {
    # Trend
    "EMA_Cross":         rule_ema_cross,
    "Price_EMA20":       rule_price_ema20,
    "Price_EMA50":       rule_price_ema50,
    "EMA_Alignment":     rule_ema_alignment,
    # Momentum
    "RSI_50_Cross":      rule_rsi_50_cross,
    "RSI_Zone":          rule_rsi_zone,
    "RSI_Trend":         rule_rsi_trend,
    "MACD_Cross":        rule_macd_cross,
    "MACD_State":        rule_macd_state,
    # VWAP
    "VWAP_Cross":        rule_vwap_cross,
    "VWAP_State":        rule_vwap_state,
    "VWAP_Band":         rule_vwap_band,
    # Volume
    "OBV_EMA":           rule_obv_ema,
    "OBV_State":         rule_obv_state,
    "CMF_Cross":         rule_cmf,
    "CMF_State":         rule_cmf_state,
    "ADOSC_Cross":       rule_adosc,
    "ADOSC_State":       rule_adosc_state,
    "MFI_Reversal":      rule_mfi,
    "MFI_State":         rule_mfi_state,
    # ADX
    "ADX_DI_Cross":      rule_adx_di,
    "ADX_State":         rule_adx_state,
    # Combos
    "EMA_Vol":           rule_ema_vol,
    "VWAP_EMA_Vol":      rule_vwap_ema_vol,
    "RSI_VWAP_Vol":      rule_rsi_vwap_vol,
    "MACD_VWAP":         rule_macd_vwap,
    "CMF_EMA":           rule_cmf_ema,
    "OBV_VWAP":          rule_obv_vwap,
    "MFI_VWAP":          rule_mfi_vwap,
    "ADOSC_EMA":         rule_adosc_ema,
    "Triple_Confirm":    rule_triple_confirm,
    "Volume_Breakout":   rule_volume_breakout,
}


def apply_rvol_filter(signals: np.ndarray, df: pd.DataFrame,
                       rvol_min: float) -> np.ndarray:
    """Zero-out signals where relative volume is below rvol_min."""
    if rvol_min <= 0:
        return signals
    mask = df["rel_vol"].values < rvol_min
    out  = signals.copy()
    out[mask] = 0
    return out
