"""
advanced_indicators.py

Advanced technical-analysis, statistical, market-structure, smart-money,
and intraday research features for OHLCV data.

Expected columns:
    timestamp (optional for session-aware functions)
    open, high, low, close, volume

Dependencies:
    pandas, numpy

Design notes:
- This file complements the earlier `technical_indicators.py`.
- Some concepts (Order Blocks, FVG, BOS/CHoCH, liquidity sweeps, etc.) have
  multiple community definitions. These functions use explicit, deterministic
  rule sets and should be validated against the definition used by your
  strategy/Pine script.
- Vendor/platform parity is NOT assumed. Validate against TradingView if
  exact parity is required.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ============================================================
# Helpers
# ============================================================

def _s(x, name=None):
    s = pd.Series(x, copy=False).astype(float)
    return s.rename(name) if name else s


def _hl2(df):
    return (df["high"] + df["low"]) / 2.0


def _hlc3(df):
    return (df["high"] + df["low"] + df["close"]) / 3.0


def true_range(df):
    prev = df["close"].shift(1)
    return pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev).abs(),
            (df["low"] - prev).abs(),
        ],
        axis=1,
    ).max(axis=1).rename("TR")


def rma(series, length):
    return _s(series).ewm(alpha=1 / length, adjust=False, min_periods=length).mean()


def sma(series, length):
    return _s(series).rolling(length, min_periods=length).mean()


def ema(series, length):
    return _s(series).ewm(span=length, adjust=False, min_periods=length).mean()


def wma(series, length):
    x = _s(series)
    w = np.arange(1, length + 1, dtype=float)
    return x.rolling(length, min_periods=length).apply(
        lambda a: np.dot(a, w) / w.sum(), raw=True
    )


def _rolling_percentile(a, q):
    if len(a) == 0:
        return np.nan
    return np.percentile(a, q)


def _safe_log(x):
    return np.log(np.maximum(x, 1e-12))


# ============================================================
# Advanced moving averages / filters
# ============================================================

def t3(series, length=5, volume_factor=0.7):
    """Tillson T3."""
    e1 = ema(series, length)
    e2 = ema(e1, length)
    e3 = ema(e2, length)
    e4 = ema(e3, length)
    e5 = ema(e4, length)
    e6 = ema(e5, length)

    v = volume_factor
    c1 = -v**3
    c2 = 3*v**2 + 3*v**3
    c3 = -6*v**2 - 3*v - 3*v**3
    c4 = 1 + 3*v + 3*v**2 + v**3

    return (c1*e6 + c2*e5 + c3*e4 + c4*e3).rename("T3")


def kama(series, length=10, fast=2, slow=30):
    """Kaufman Adaptive Moving Average."""
    x = _s(series)
    change = (x - x.shift(length)).abs()
    volatility = x.diff().abs().rolling(length).sum()
    er = (change / volatility.replace(0, np.nan)).clip(0, 1)

    fast_sc = 2 / (fast + 1)
    slow_sc = 2 / (slow + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

    out = pd.Series(np.nan, index=x.index, dtype=float)
    if len(x):
        out.iloc[0] = x.iloc[0]

    for i in range(1, len(x)):
        if pd.isna(x.iloc[i]):
            out.iloc[i] = out.iloc[i - 1]
        elif pd.isna(sc.iloc[i]):
            out.iloc[i] = out.iloc[i - 1]
        else:
            prev = out.iloc[i - 1]
            if pd.isna(prev):
                prev = x.iloc[i - 1]
            out.iloc[i] = prev + sc.iloc[i] * (x.iloc[i] - prev)

    return out.rename("KAMA")


def mcginley_dynamic(series, length=14, k=0.6):
    """McGinley Dynamic."""
    x = _s(series)
    out = pd.Series(np.nan, index=x.index, dtype=float)
    if len(x):
        out.iloc[0] = x.iloc[0]

    for i in range(1, len(x)):
        prev = out.iloc[i - 1]
        if pd.isna(prev) or pd.isna(x.iloc[i]):
            out.iloc[i] = prev
        else:
            ratio = x.iloc[i] / prev if prev != 0 else 1.0
            out.iloc[i] = prev + (x.iloc[i] - prev) / (k * length * ratio**4)

    return out.rename("McGinley")


def zlema(series, length=20):
    x = _s(series)
    lag = max(1, (length - 1) // 2)
    adjusted = x + (x - x.shift(lag))
    return ema(adjusted, length).rename("ZLEMA")


def vidya(series, length=14, alpha=0.2):
    """VIDYA using normalized absolute Chande Momentum as the adaptive factor."""
    x = _s(series)
    d = x.diff()
    up = d.clip(lower=0).rolling(length).sum()
    down = (-d.clip(upper=0)).rolling(length).sum()
    cmo_abs = ((up - down).abs() / (up + down).replace(0, np.nan)).fillna(0)
    out = pd.Series(np.nan, index=x.index, dtype=float)

    if len(x):
        out.iloc[0] = x.iloc[0]

    for i in range(1, len(x)):
        prev = out.iloc[i - 1]
        if pd.isna(prev):
            prev = x.iloc[i - 1]
        a = alpha * cmo_abs.iloc[i]
        out.iloc[i] = prev + a * (x.iloc[i] - prev)

    return out.rename("VIDYA")


def lsma(series, length=25):
    """Least-squares moving-average / end-point linear regression."""
    x = _s(series)
    t = np.arange(length, dtype=float)

    def endpoint(y):
        slope, intercept = np.polyfit(t, y, 1)
        return intercept + slope * (length - 1)

    return x.rolling(length, min_periods=length).apply(endpoint, raw=True).rename("LSMA")


def ehlers_super_smoother(series, period=10):
    """Two-pole Ehlers Super Smoother approximation."""
    x = _s(series)
    a1 = np.exp(-1.414 * np.pi / period)
    b1 = 2 * a1 * np.cos(1.414 * np.pi / period)
    c2 = b1
    c3 = -a1 * a1
    c1 = 1 - c2 - c3

    out = pd.Series(np.nan, index=x.index, dtype=float)
    for i in range(len(x)):
        if i < 2 or pd.isna(x.iloc[i]):
            out.iloc[i] = x.iloc[i]
        else:
            xavg = (x.iloc[i] + x.iloc[i - 1]) / 2
            out.iloc[i] = c1 * xavg + c2 * out.iloc[i - 1] + c3 * out.iloc[i - 2]
    return out.rename("Ehlers_Super_Smoother")


def ehlers_roofing_filter(series, hp_period=48, ss_period=10):
    """Ehlers-style high-pass + super-smoother roofing filter."""
    x = _s(series)
    n = len(x)

    # 2-pole high-pass filter
    alpha = (
        np.cos(0.707 * 2 * np.pi / hp_period)
        + np.sin(0.707 * 2 * np.pi / hp_period)
        - 1
    ) / np.cos(0.707 * 2 * np.pi / hp_period)

    hp = pd.Series(np.zeros(n), index=x.index, dtype=float)
    for i in range(2, n):
        hp.iloc[i] = (
            (1 - alpha / 2) ** 2 * (x.iloc[i] - 2*x.iloc[i-1] + x.iloc[i-2])
            + 2*(1-alpha)*hp.iloc[i-1]
            - (1-alpha)**2*hp.iloc[i-2]
        )

    return ehlers_super_smoother(hp, ss_period).rename("Ehlers_Roofing")


# ============================================================
# Advanced trend / cycle indicators
# ============================================================

def vortex_indicator(df, length=14):
    vm = (df["high"] - df["low"].shift(1)).abs() - (
        df["low"] - df["high"].shift(1)
    ).abs()
    vm = vm.abs()
    tr_sum = true_range(df).rolling(length).sum()
    vi_plus = vm.rolling(length).sum() / tr_sum.replace(0, np.nan)
    vi_minus = (
        (df["low"] - df["high"].shift(1)).abs()
        .rolling(length).sum()
        / tr_sum.replace(0, np.nan)
    )
    return pd.DataFrame({"VI_plus": vi_plus, "VI_minus": vi_minus})


def trix(series, length=15, signal=9):
    e1 = ema(series, length)
    e2 = ema(e1, length)
    e3 = ema(e2, length)
    line = 100 * e3.pct_change()
    sig = ema(line, signal)
    return pd.DataFrame({"TRIX": line, "TRIX_signal": sig})


def ppo(series, fast=12, slow=26, signal=9):
    ef = ema(series, fast)
    es = ema(series, slow)
    line = 100 * (ef - es) / es.replace(0, np.nan)
    sig = ema(line, signal)
    hist = line - sig
    return pd.DataFrame({"PPO": line, "PPO_signal": sig, "PPO_hist": hist})


def dpo(series, length=20):
    x = _s(series)
    shift = length // 2 + 1
    return (x.shift(shift) - sma(x, length)).rename("DPO")


def mass_index(df, ema_length=9, sum_length=25):
    rng = df["high"] - df["low"]
    e1 = ema(rng, ema_length)
    e2 = ema(e1, ema_length)
    ratio = e1 / e2.replace(0, np.nan)
    return ratio.rolling(sum_length).sum().rename("Mass_Index")


def qstick(df, length=14):
    return ema(df["close"] - df["open"], length).rename("Qstick")


def trend_intensity_index(series, length=30):
    ma = sma(series, length)
    dev = (series - ma).abs()
    positive = (series > ma).astype(float) * dev
    return (100 * positive.rolling(length).sum()
            / dev.rolling(length).sum().replace(0, np.nan)).rename("TII")


def chande_forecast_oscillator(series, length=14):
    x = _s(series)
    t = np.arange(length, dtype=float)

    def forecast(y):
        slope, intercept = np.polyfit(t, y, 1)
        return intercept + slope * (length - 1)

    fitted = x.rolling(length, min_periods=length).apply(forecast, raw=True)
    return (100 * (x - fitted) / x.replace(0, np.nan)).rename("CFO")


def schaff_trend_cycle(series, fast=23, slow=50, cycle=10):
    """
    STC implementation using double stochastic smoothing of MACD.
    """
    macd_line = ema(series, fast) - ema(series, slow)

    low1 = macd_line.rolling(cycle).min()
    high1 = macd_line.rolling(cycle).max()
    k1 = 100 * (macd_line - low1) / (high1 - low1).replace(0, np.nan)
    d1 = ema(k1, 3)

    low2 = d1.rolling(cycle).min()
    high2 = d1.rolling(cycle).max()
    k2 = 100 * (d1 - low2) / (high2 - low2).replace(0, np.nan)
    stc = ema(k2, 3)

    return stc.rename("STC")


def kst(
    series,
    roc1=10, roc2=15, roc3=20, roc4=30,
    sma1=10, sma2=10, sma3=10, sma4=15,
    signal=9,
):
    r1 = 100 * (_s(series) / _s(series).shift(roc1) - 1)
    r2 = 100 * (_s(series) / _s(series).shift(roc2) - 1)
    r3 = 100 * (_s(series) / _s(series).shift(roc3) - 1)
    r4 = 100 * (_s(series) / _s(series).shift(roc4) - 1)
    line = (
        sma(r1, sma1)
        + 2*sma(r2, sma2)
        + 3*sma(r3, sma3)
        + 4*sma(r4, sma4)
    )
    sig = sma(line, signal)
    return pd.DataFrame({"KST": line, "KST_signal": sig})


def rolling_regression(series, length=50):
    x = _s(series)
    t = np.arange(length, dtype=float)

    def calc(y):
        slope, intercept = np.polyfit(t, y, 1)
        fitted = intercept + slope * t
        ss_res = np.sum((y - fitted) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = np.nan if ss_tot == 0 else 1 - ss_res / ss_tot
        endpoint = fitted[-1]
        return endpoint

    return x.rolling(length, min_periods=length).apply(calc, raw=True).rename("Regression")


def regression_slope(series, length=50):
    x = _s(series)
    t = np.arange(length, dtype=float)

    def slope(y):
        return np.polyfit(t, y, 1)[0]

    return x.rolling(length, min_periods=length).apply(slope, raw=True).rename("Regression_Slope")


def regression_r2(series, length=50):
    x = _s(series)
    t = np.arange(length, dtype=float)

    def r2(y):
        slope, intercept = np.polyfit(t, y, 1)
        fitted = intercept + slope*t
        ss_res = np.sum((y-fitted)**2)
        ss_tot = np.sum((y-np.mean(y))**2)
        return np.nan if ss_tot == 0 else 1 - ss_res/ss_tot

    return x.rolling(length, min_periods=length).apply(r2, raw=True).rename("Regression_R2")


# ============================================================
# Advanced momentum / oscillators
# ============================================================

def rmi(series, length=14, momentum=5):
    d = _s(series) - _s(series).shift(momentum)
    up = d.clip(lower=0)
    down = (-d.clip(upper=0))
    au = rma(up, length)
    ad = rma(down, length)
    rs = au / ad.replace(0, np.nan)
    out = 100 - 100/(1+rs)
    return out.rename("RMI")


def connors_rsi(series, rsi_length=3, streak_rsi_length=2, rank_length=100):
    x = _s(series)
    d = x.diff()

    streak = pd.Series(np.zeros(len(x)), index=x.index, dtype=float)
    for i in range(1, len(x)):
        if d.iloc[i] > 0:
            streak.iloc[i] = streak.iloc[i-1] + 1 if streak.iloc[i-1] > 0 else 1
        elif d.iloc[i] < 0:
            streak.iloc[i] = streak.iloc[i-1] - 1 if streak.iloc[i-1] < 0 else -1
        else:
            streak.iloc[i] = 0

    def local_rsi(s, length):
        delta = s.diff()
        gain = rma(delta.clip(lower=0), length)
        loss = rma(-delta.clip(upper=0), length)
        rs = gain / loss.replace(0, np.nan)
        return 100 - 100/(1+rs)

    price_rsi = local_rsi(x, rsi_length)
    streak_rsi = local_rsi(streak, streak_rsi_length)

    rank = x.rolling(rank_length).apply(
        lambda a: 100 * (a[-1] > a[:-1]).sum() / max(1, len(a)-1),
        raw=True,
    )

    return ((price_rsi + streak_rsi + rank) / 3).rename("Connors_RSI")


def smi(df, length=14, smooth=3, signal=3):
    hh = df["high"].rolling(length).max()
    ll = df["low"].rolling(length).min()
    mid = (hh + ll) / 2
    rel = df["close"] - mid
    half = (hh - ll) / 2
    d1 = ema(ema(rel, smooth), smooth)
    d2 = ema(ema(half, smooth), smooth)
    line = 100 * d1 / d2.replace(0, np.nan)
    sig = ema(line, signal)
    return pd.DataFrame({"SMI": line, "SMI_signal": sig})


def relative_vigor_index(df, length=10, signal=4):
    numerator = sma(df["close"] - df["open"], length)
    denominator = sma(df["high"] - df["low"], length).replace(0, np.nan)
    line = numerator / denominator
    sig = sma(line, signal)
    return pd.DataFrame({"RVI": line, "RVI_signal": sig})


def ergodic_oscillator(series, long=32, short=5, signal=5):
    x = _s(series)
    momentum = x.diff()
    num = ema(ema(momentum, long), short)
    den = ema(ema(momentum.abs(), long), short)
    line = num / den.replace(0, np.nan)
    sig = ema(line, signal)
    return pd.DataFrame({"Ergodic": line, "Ergodic_signal": sig})


def inverse_fisher(series, length=10):
    # Fisher-transform-like bounded signal.
    z = (_s(series) - sma(series, length)) / _s(series).rolling(length).std()
    return ((np.exp(2*z) - 1) / (np.exp(2*z) + 1)).rename("Inverse_Fisher")


def qqe(series, rsi_length=14, smooth=5, factor=4.236):
    x = _s(series)
    r = rsi(x, rsi_length)
    rsima = ema(r, smooth)
    atr_rsi = ema((rsima - rsima.shift(1)).abs(), rsi_length)
    dar = atr_rsi * factor

    upper = rsima + dar
    lower = rsima - dar

    trend = pd.Series(1, index=x.index, dtype=int)
    qqe_line = pd.Series(np.nan, index=x.index, dtype=float)

    for i in range(1, len(x)):
        if pd.isna(rsima.iloc[i]):
            continue
        if rsima.iloc[i] > upper.iloc[i-1]:
            trend.iloc[i] = 1
        elif rsima.iloc[i] < lower.iloc[i-1]:
            trend.iloc[i] = -1
        else:
            trend.iloc[i] = trend.iloc[i-1]
        qqe_line.iloc[i] = rsima.iloc[i]

    return pd.DataFrame({"QQE": qqe_line, "QQE_trend": trend})


def elder_impulse(df, ema_length=13, macd_fast=12, macd_slow=26, macd_signal=9):
    e = ema(df["close"], ema_length)
    m = ema(df["close"], macd_fast) - ema(df["close"], macd_slow)
    ms = ema(m, macd_signal)
    slope = e.diff()

    state = pd.Series(0, index=df.index, dtype=int)
    # +1 bullish, -1 bearish, 0 neutral
    state[(slope > 0) & (m > ms)] = 1
    state[(slope < 0) & (m < ms)] = -1

    return pd.DataFrame({"Impulse_EMA": e, "Impulse_MACD": m, "Impulse_State": state})


# ============================================================
# Volatility estimators / regime
# ============================================================

def historical_volatility(df, length=20, annualization=252):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    return (log_ret.rolling(length).std() * np.sqrt(annualization)).rename("Historical_Vol")


def parkinson_volatility(df, length=20, annualization=252):
    log_hl = np.log(df["high"] / df["low"])
    var = log_hl.pow(2).rolling(length).mean() / (4*np.log(2))
    return np.sqrt(var * annualization).rename("Parkinson_Vol")


def garman_klass_volatility(df, length=20, annualization=252):
    log_hl = np.log(df["high"] / df["low"])
    log_co = np.log(df["close"] / df["open"])
    var = (
        0.5 * log_hl.pow(2)
        - (2*np.log(2)-1) * log_co.pow(2)
    ).rolling(length).mean()
    return np.sqrt(var.clip(lower=0) * annualization).rename("Garman_Klass_Vol")


def rogers_satchell_volatility(df, length=20, annualization=252):
    term = (
        np.log(df["high"] / df["close"]) * np.log(df["high"] / df["open"])
        + np.log(df["low"] / df["close"]) * np.log(df["low"] / df["open"])
    )
    var = term.rolling(length).mean()
    return np.sqrt(var.clip(lower=0) * annualization).rename("Rogers_Satchell_Vol")


def yang_zhang_volatility(df, length=20, annualization=252):
    log_o = np.log(df["open"] / df["close"].shift(1))
    log_c = np.log(df["close"] / df["open"])

    rs = (
        np.log(df["high"] / df["close"]) * np.log(df["high"] / df["open"])
        + np.log(df["low"] / df["close"]) * np.log(df["low"] / df["open"])
    )

    vo = log_o.rolling(length).var()
    vc = log_c.rolling(length).var()
    vrs = rs.rolling(length).mean()

    k = 0.34 / (1.34 + (length + 1) / (length - 1))
    yz = vo + k*vc + (1-k)*vrs
    return np.sqrt(yz.clip(lower=0) * annualization).rename("Yang_Zhang_Vol")


def atr_percent(df, length=14):
    tr = true_range(df)
    atrv = rma(tr, length)
    return (100 * atrv / df["close"].replace(0, np.nan)).rename("ATR_Percent")


def normalized_atr(df, length=14):
    return (rma(true_range(df), length) / df["close"].replace(0, np.nan)).rename("NATR")


def volatility_ratio(df, short=5, long=20):
    s = historical_volatility(df, short)
    l = historical_volatility(df, long)
    return (s / l.replace(0, np.nan)).rename("Volatility_Ratio")


def squeeze_momentum(df, bb_length=20, bb_mult=2.0, kc_length=20, kc_mult=1.5):
    mid = sma(df["close"], bb_length)
    std = df["close"].rolling(bb_length).std(ddof=0)
    bb_u = mid + bb_mult*std
    bb_l = mid - bb_mult*std

    kc_mid = ema(df["close"], kc_length)
    kc_atr = rma(true_range(df), kc_length)
    kc_u = kc_mid + kc_mult*kc_atr
    kc_l = kc_mid - kc_mult*kc_atr

    squeeze_on = (bb_l > kc_l) & (bb_u < kc_u)
    momentum = regression_slope(df["close"], bb_length)

    return pd.DataFrame(
        {
            "Squeeze_On": squeeze_on,
            "Squeeze_Momentum": momentum,
        }
    )


def volatility_stop(df, atr_length=14, multiplier=3.0):
    a = rma(true_range(df), atr_length)
    long_stop = df["high"].cummax() - multiplier*a
    short_stop = df["low"].cummin() + multiplier*a
    return pd.DataFrame(
        {"Vol_Stop_Long": long_stop, "Vol_Stop_Short": short_stop}
    )


def coefficient_of_variation(series, length=20):
    x = _s(series)
    return (x.rolling(length).std() / x.rolling(length).mean().abs().replace(0, np.nan)).rename("CV")


# ============================================================
# Volume / flow
# ============================================================

def force_index(df, length=13):
    raw = df["close"].diff() * df["volume"]
    return ema(raw, length).rename("Force_Index")


def ease_of_movement(df, length=14):
    midpoint_move = ((df["high"] + df["low"]) / 2).diff()
    box_ratio = (
        df["volume"] / (df["high"] - df["low"]).replace(0, np.nan)
    )
    raw = midpoint_move / box_ratio.replace(0, np.nan)
    return sma(raw, length).rename("EOM")


def volume_oscillator(df, fast=5, slow=20):
    return (
        100 * (ema(df["volume"], fast) - ema(df["volume"], slow))
        / ema(df["volume"], slow).replace(0, np.nan)
    ).rename("Volume_Oscillator")


def volume_roc(df, length=14):
    return (100 * df["volume"].pct_change(length)).rename("Volume_ROC")


def positive_volume_index(df):
    close_ret = df["close"].pct_change()
    volume_ret = df["volume"].pct_change()
    out = pd.Series(np.nan, index=df.index, dtype=float)
    if len(df):
        out.iloc[0] = 1000
    for i in range(1, len(df)):
        prev = out.iloc[i-1]
        if pd.isna(prev):
            prev = 1000
        out.iloc[i] = (
            prev * (1 + close_ret.iloc[i])
            if volume_ret.iloc[i] > 0
            else prev
        )
    return out.rename("PVI")


def negative_volume_index(df):
    close_ret = df["close"].pct_change()
    volume_ret = df["volume"].pct_change()
    out = pd.Series(np.nan, index=df.index, dtype=float)
    if len(df):
        out.iloc[0] = 1000
    for i in range(1, len(df)):
        prev = out.iloc[i-1]
        if pd.isna(prev):
            prev = 1000
        out.iloc[i] = (
            prev * (1 + close_ret.iloc[i])
            if volume_ret.iloc[i] < 0
            else prev
        )
    return out.rename("NVI")


def price_volume_trend(df):
    return (df["volume"] * df["close"].pct_change()).fillna(0).cumsum().rename("PVT")


def rolling_vwap(df, length=20):
    tp = _hlc3(df)
    return (
        (tp*df["volume"]).rolling(length).sum()
        / df["volume"].rolling(length).sum().replace(0, np.nan)
    ).rename("Rolling_VWAP")


def anchored_vwap(df, anchor_timestamp):
    if "timestamp" not in df.columns:
        raise ValueError("anchored_vwap requires a timestamp column.")
    ts = pd.to_datetime(df["timestamp"])
    mask = ts >= pd.Timestamp(anchor_timestamp)
    tp = _hlc3(df)
    pv = (tp*df["volume"]).where(mask)
    vol = df["volume"].where(mask)

    result = pd.Series(np.nan, index=df.index, dtype=float)
    result.loc[mask] = pv.loc[mask].cumsum() / vol.loc[mask].cumsum()
    return result.rename("Anchored_VWAP")


def vwap_deviation(df, length=20):
    vw = rolling_vwap(df, length)
    return ((df["close"] - vw) / vw.replace(0, np.nan) * 100).rename("VWAP_Deviation")


# ============================================================
# Statistical / quant features
# ============================================================

def zscore(series, length=20):
    x = _s(series)
    mu = x.rolling(length).mean()
    sd = x.rolling(length).std(ddof=0)
    return ((x-mu)/sd.replace(0, np.nan)).rename("Z_Score")


def rolling_percentile(series, length=100, percentile=50):
    return _s(series).rolling(length).apply(
        lambda a: _rolling_percentile(a, percentile), raw=True
    ).rename("Rolling_Percentile")


def percentile_rank(series, length=100):
    x = _s(series)
    return x.rolling(length).apply(
        lambda a: 100 * np.sum(a <= a[-1]) / len(a), raw=True
    ).rename("Percentile_Rank")


def rolling_skew(series, length=50):
    return _s(series).rolling(length).skew().rename("Rolling_Skew")


def rolling_kurtosis(series, length=50):
    return _s(series).rolling(length).kurt().rename("Rolling_Kurtosis")


def autocorrelation(series, length=50, lag=1):
    x = _s(series)

    def ac(y):
        a = y[lag:]
        b = y[:-lag]
        if len(a) < 2:
            return np.nan
        return np.corrcoef(a, b)[0, 1]

    return x.rolling(length).apply(ac, raw=True).rename("Autocorrelation")


def rolling_correlation(series_a, series_b, length=50):
    return _s(series_a).rolling(length).corr(_s(series_b)).rename("Rolling_Correlation")


def rolling_beta(asset_returns, benchmark_returns, length=60):
    a = _s(asset_returns)
    b = _s(benchmark_returns)
    cov = a.rolling(length).cov(b)
    var = b.rolling(length).var()
    return (cov / var.replace(0, np.nan)).rename("Rolling_Beta")


def rolling_alpha(asset_returns, benchmark_returns, length=60):
    a = _s(asset_returns)
    b = _s(benchmark_returns)

    beta = rolling_beta(a, b, length)
    a_mean = a.rolling(length).mean()
    b_mean = b.rolling(length).mean()
    return (a_mean - beta*b_mean).rename("Rolling_Alpha")


def rolling_sharpe(returns, length=60, periods_per_year=252):
    r = _s(returns)
    return (
        r.rolling(length).mean()
        / r.rolling(length).std(ddof=0).replace(0, np.nan)
        * np.sqrt(periods_per_year)
    ).rename("Rolling_Sharpe")


def rolling_downside_deviation(returns, length=60, target=0.0):
    r = _s(returns)
    downside = np.minimum(r-target, 0.0)
    return pd.Series(downside, index=r.index).pow(2).rolling(length).mean().pow(0.5).rename("Downside_Deviation")


def rolling_sortino(returns, length=60, periods_per_year=252, target=0.0):
    r = _s(returns)
    excess = r - target
    dd = rolling_downside_deviation(r, length, target)
    return (
        excess.rolling(length).mean()
        / dd.replace(0, np.nan)
        * np.sqrt(periods_per_year)
    ).rename("Rolling_Sortino")


def rolling_max_drawdown(series, length=100):
    x = _s(series)
    running_max = x.rolling(length).max()
    dd = x / running_max.replace(0, np.nan) - 1
    return dd.rolling(length).min().rename("Rolling_Max_Drawdown")


def hurst_exponent(series, length=100):
    """Rolling Hurst estimate via log-log rescaled-range regression."""
    x = _s(series)

    def hurst(y):
        y = np.asarray(y, dtype=float)
        if len(y) < 20:
            return np.nan
        lags = np.arange(2, max(5, len(y)//2))
        tau = []
        for lag in lags:
            diff = y[lag:] - y[:-lag]
            tau.append(np.std(diff))
        tau = np.asarray(tau)
        valid = (tau > 0) & np.isfinite(tau)
        if valid.sum() < 5:
            return np.nan
        slope = np.polyfit(np.log(lags[valid]), np.log(tau[valid]), 1)[0]
        return slope

    return x.rolling(length, min_periods=length).apply(hurst, raw=True).rename("Hurst")


def fractal_dimension(series, length=50):
    """Katz-style fractal dimension."""
    x = _s(series)

    def fd(y):
        y = np.asarray(y, dtype=float)
        n = len(y)
        if n < 3:
            return np.nan
        d = np.sum(np.sqrt(1 + np.diff(y)**2))
        L = np.max(np.abs(y-y[0]))
        if L <= 0 or d <= 0:
            return np.nan
        return np.log10(n) / (np.log10(n) + np.log10(L/d))

    return x.rolling(length).apply(fd, raw=True).rename("Fractal_Dimension")


def sample_entropy(series, length=50, m=2, r=0.2):
    """Simple rolling sample entropy. Intended for research, not HFT hot paths."""
    x = _s(series)

    def sampen(y):
        y = np.asarray(y, dtype=float)
        if len(y) <= m + 2 or np.std(y) == 0:
            return 0.0
        tol = r * np.std(y)

        def count(mm):
            templates = np.array([y[i:i+mm] for i in range(len(y)-mm+1)])
            c = 0
            for i in range(len(templates)):
                dist = np.max(np.abs(templates - templates[i]), axis=1)
                c += np.sum(dist <= tol) - 1
            return c

        b = count(m)
        a = count(m+1)
        if b == 0 or a == 0:
            return np.inf
        return -np.log(a/b)

    return x.rolling(length).apply(sampen, raw=True).rename("Sample_Entropy")


# ============================================================
# Market structure / swing logic
# ============================================================

def swing_points(df, left=2, right=2):
    """Confirmed pivot/swing highs and lows."""
    n = len(df)
    sh = pd.Series(False, index=df.index)
    sl = pd.Series(False, index=df.index)

    for i in range(left, n-right):
        h = df["high"].iloc[i]
        l = df["low"].iloc[i]
        if h >= df["high"].iloc[i-left:i].max() and h > df["high"].iloc[i+1:i+right+1].max():
            sh.iloc[i] = True
        if l <= df["low"].iloc[i-left:i].min() and l < df["low"].iloc[i+1:i+right+1].min():
            sl.iloc[i] = True

    return pd.DataFrame({"Swing_High": sh, "Swing_Low": sl})


def market_structure(df, left=2, right=2):
    piv = swing_points(df, left, right)
    sh_idx = np.where(piv["Swing_High"].to_numpy())[0]
    sl_idx = np.where(piv["Swing_Low"].to_numpy())[0]

    hh = pd.Series(False, index=df.index)
    hl = pd.Series(False, index=df.index)
    lh = pd.Series(False, index=df.index)
    ll = pd.Series(False, index=df.index)

    prev_h = None
    prev_l = None

    for i in sh_idx:
        value = df["high"].iloc[i]
        if prev_h is not None:
            if value > prev_h:
                hh.iloc[i] = True
            elif value < prev_h:
                lh.iloc[i] = True
        prev_h = value

    for i in sl_idx:
        value = df["low"].iloc[i]
        if prev_l is not None:
            if value > prev_l:
                hl.iloc[i] = True
            elif value < prev_l:
                ll.iloc[i] = True
        prev_l = value

    return pd.concat([piv, pd.DataFrame({"HH": hh, "HL": hl, "LH": lh, "LL": ll})], axis=1)


def previous_high_low(df):
    return pd.DataFrame(
        {
            "Previous_High": df["high"].shift(1),
            "Previous_Low": df["low"].shift(1),
            "Previous_Close": df["close"].shift(1),
        }
    )


def break_of_structure(df, left=2, right=2, use_close=True):
    piv = swing_points(df, left, right)
    out = pd.Series(0, index=df.index, dtype=int)

    last_high = np.nan
    last_low = np.nan

    for i in range(len(df)):
        if piv["Swing_High"].iloc[i]:
            last_high = df["high"].iloc[i]
        if piv["Swing_Low"].iloc[i]:
            last_low = df["low"].iloc[i]

        bull_price = df["close"].iloc[i] if use_close else df["high"].iloc[i]
        bear_price = df["close"].iloc[i] if use_close else df["low"].iloc[i]

        if pd.notna(last_high) and bull_price > last_high:
            out.iloc[i] = 1
            last_high = np.nan
        elif pd.notna(last_low) and bear_price < last_low:
            out.iloc[i] = -1
            last_low = np.nan

    return out.rename("BOS")


def choch(df, left=2, right=2):
    """
    Simplified Change of Character:
    - detects reversal break against the most recent inferred swing trend.
    """
    piv = market_structure(df, left, right)
    bos = break_of_structure(df, left, right)
    trend = pd.Series(0, index=df.index, dtype=int)
    out = pd.Series(0, index=df.index, dtype=int)

    for i in range(len(df)):
        if bos.iloc[i] == 1:
            if trend.iloc[i-1] == -1 if i > 0 else False:
                out.iloc[i] = 1
            trend.iloc[i] = 1
        elif bos.iloc[i] == -1:
            if trend.iloc[i-1] == 1 if i > 0 else False:
                out.iloc[i] = -1
            trend.iloc[i] = -1
        elif i > 0:
            trend.iloc[i] = trend.iloc[i-1]

    return out.rename("CHoCH")


def market_structure_shift(df, left=2, right=2):
    c = choch(df, left, right)
    return c.rename("MSS")


def equal_highs_lows(df, tolerance=0.001, lookback=20):
    """Marks current bars whose high/low is near the previous swing level."""
    eqh = pd.Series(False, index=df.index)
    eql = pd.Series(False, index=df.index)

    for i in range(1, len(df)):
        href = df["high"].iloc[max(0, i-lookback):i].max()
        lref = df["low"].iloc[max(0, i-lookback):i].min()

        if href != 0 and abs(df["high"].iloc[i]-href)/abs(href) <= tolerance:
            eqh.iloc[i] = True
        if lref != 0 and abs(df["low"].iloc[i]-lref)/abs(lref) <= tolerance:
            eql.iloc[i] = True

    return pd.DataFrame({"Equal_High": eqh, "Equal_Low": eql})


def liquidity_sweep(df, lookback=20, tolerance=0.0):
    """
    High/low sweep:
    bullish sweep = low pierces prior rolling low but closes back above it.
    bearish sweep = high pierces prior rolling high but closes back below it.
    """
    prev_high = df["high"].rolling(lookback).max().shift(1)
    prev_low = df["low"].rolling(lookback).min().shift(1)

    sell_side_sweep = (
        (df["low"] < prev_low - tolerance)
        & (df["close"] > prev_low)
    )
    buy_side_sweep = (
        (df["high"] > prev_high + tolerance)
        & (df["close"] < prev_high)
    )

    return pd.DataFrame(
        {
            "Sell_Side_Liquidity_Sweep": sell_side_sweep,
            "Buy_Side_Liquidity_Sweep": buy_side_sweep,
        }
    )


def swing_failure_pattern(df, lookback=20):
    hi = df["high"].rolling(lookback).max().shift(1)
    lo = df["low"].rolling(lookback).min().shift(1)
    bearish = (df["high"] > hi) & (df["close"] < hi)
    bullish = (df["low"] < lo) & (df["close"] > lo)
    return pd.DataFrame({"SFP_Bullish": bullish, "SFP_Bearish": bearish})


# ============================================================
# FVG / imbalance / displacement
# ============================================================

def fair_value_gap(df, min_gap=0.0):
    """
    Three-candle FVG definition:
    Bullish: current low > high two bars ago.
    Bearish: current high < low two bars ago.
    """
    bull_gap = df["low"] - df["high"].shift(2)
    bear_gap = df["low"].shift(2) - df["high"]

    bull = bull_gap > min_gap
    bear = bear_gap > min_gap

    out = pd.DataFrame(
        {
            "Bullish_FVG": bull,
            "Bearish_FVG": bear,
            "Bullish_FVG_Size": bull_gap.where(bull),
            "Bearish_FVG_Size": bear_gap.where(bear),
            "Bullish_FVG_Low": df["high"].shift(2).where(bull),
            "Bullish_FVG_High": df["low"].where(bull),
            "Bearish_FVG_Low": df["high"].where(bear),
            "Bearish_FVG_High": df["low"].shift(2).where(bear),
        }
    )
    return out


def fvg_fill(df, min_gap=0.0):
    fvg = fair_value_gap(df, min_gap)
    bull_fill = pd.Series(False, index=df.index)
    bear_fill = pd.Series(False, index=df.index)

    bull_levels = {}
    bear_levels = {}

    for i in range(len(df)):
        if fvg["Bullish_FVG"].iloc[i]:
            bull_levels[i] = (fvg["Bullish_FVG_Low"].iloc[i],
                              fvg["Bullish_FVG_High"].iloc[i])
        if fvg["Bearish_FVG"].iloc[i]:
            bear_levels[i] = (fvg["Bearish_FVG_Low"].iloc[i],
                              fvg["Bearish_FVG_High"].iloc[i])

        # Any later candle touching the opposite edge is considered filled.
        for key, (lo, hi) in list(bull_levels.items()):
            if i > key and df["low"].iloc[i] <= hi:
                bull_fill.iloc[i] = True
                del bull_levels[key]

        for key, (lo, hi) in list(bear_levels.items()):
            if i > key and df["high"].iloc[i] >= lo:
                bear_fill.iloc[i] = True
                del bear_levels[key]

    return pd.DataFrame({"Bullish_FVG_Filled": bull_fill, "Bearish_FVG_Filled": bear_fill})


def fvg_mitigation(df, min_gap=0.0):
    """
    Returns mitigation events. The active gap state is intentionally kept
    simple so it is easy to modify for a strategy's exact definition.
    """
    fvg = fair_value_gap(df, min_gap)
    bull_mitigated = pd.Series(False, index=df.index)
    bear_mitigated = pd.Series(False, index=df.index)

    active_bull = []
    active_bear = []

    for i in range(len(df)):
        if fvg["Bullish_FVG"].iloc[i]:
            active_bull.append((
                fvg["Bullish_FVG_Low"].iloc[i],
                fvg["Bullish_FVG_High"].iloc[i]
            ))
        if fvg["Bearish_FVG"].iloc[i]:
            active_bear.append((
                fvg["Bearish_FVG_Low"].iloc[i],
                fvg["Bearish_FVG_High"].iloc[i]
            ))

        remaining = []
        for lo, hi in active_bull:
            if df["low"].iloc[i] <= hi:
                bull_mitigated.iloc[i] = True
            else:
                remaining.append((lo, hi))
        active_bull = remaining

        remaining = []
        for lo, hi in active_bear:
            if df["high"].iloc[i] >= lo:
                bear_mitigated.iloc[i] = True
            else:
                remaining.append((lo, hi))
        active_bear = remaining

    return pd.DataFrame(
        {"Bullish_FVG_Mitigated": bull_mitigated,
         "Bearish_FVG_Mitigated": bear_mitigated}
    )


def displacement_candle(df, atr_length=14, atr_multiplier=1.5):
    body = (df["close"] - df["open"]).abs()
    a = rma(true_range(df), atr_length)
    bullish = (df["close"] > df["open"]) & (body > atr_multiplier*a)
    bearish = (df["close"] < df["open"]) & (body > atr_multiplier*a)
    return pd.DataFrame(
        {"Bullish_Displacement": bullish, "Bearish_Displacement": bearish}
    )


def imbalance_ratio(df):
    body = (df["close"] - df["open"]).abs()
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    return (body / rng).rename("Body_Range_Ratio")


# ============================================================
# Order block / breaker style heuristic features
# ============================================================

def order_blocks(df, lookback=20, atr_length=14, displacement_mult=1.5):
    """
    Heuristic OB:
    - bullish OB = last bearish candle before a bullish displacement that
      breaks the recent rolling high.
    - bearish OB = last bullish candle before a bearish displacement that
      breaks the recent rolling low.
    """
    tr = true_range(df)
    a = rma(tr, atr_length)
    body = (df["close"] - df["open"]).abs()

    bull_ob = pd.Series(False, index=df.index)
    bear_ob = pd.Series(False, index=df.index)

    for i in range(2, len(df)):
        recent_high = df["high"].iloc[max(0, i-lookback):i].max()
        recent_low = df["low"].iloc[max(0, i-lookback):i].min()

        bull_disp = (
            df["close"].iloc[i] > df["open"].iloc[i]
            and body.iloc[i] > displacement_mult*a.iloc[i]
            and df["close"].iloc[i] > recent_high
        )
        bear_disp = (
            df["close"].iloc[i] < df["open"].iloc[i]
            and body.iloc[i] > displacement_mult*a.iloc[i]
            and df["close"].iloc[i] < recent_low
        )

        if bull_disp and df["close"].iloc[i-1] < df["open"].iloc[i-1]:
            bull_ob.iloc[i-1] = True
        if bear_disp and df["close"].iloc[i-1] > df["open"].iloc[i-1]:
            bear_ob.iloc[i-1] = True

    return pd.DataFrame({"Bullish_Order_Block": bull_ob, "Bearish_Order_Block": bear_ob})


def breaker_blocks(df, lookback=20):
    obs = order_blocks(df, lookback=lookback)
    bull_breaker = pd.Series(False, index=df.index)
    bear_breaker = pd.Series(False, index=df.index)

    active_bull = []
    active_bear = []

    for i in range(len(df)):
        if obs["Bullish_Order_Block"].iloc[i]:
            active_bull.append(df["low"].iloc[i])
        if obs["Bearish_Order_Block"].iloc[i]:
            active_bear.append(df["high"].iloc[i])

        if active_bull and df["close"].iloc[i] < min(active_bull):
            bear_breaker.iloc[i] = True
            active_bull = []

        if active_bear and df["close"].iloc[i] > max(active_bear):
            bull_breaker.iloc[i] = True
            active_bear = []

    return pd.DataFrame(
        {"Bullish_Breaker": bull_breaker, "Bearish_Breaker": bear_breaker}
    )


def premium_discount(df, lookback=50):
    hi = df["high"].rolling(lookback).max()
    lo = df["low"].rolling(lookback).min()
    eq = (hi + lo) / 2
    position = (df["close"] - lo) / (hi-lo).replace(0, np.nan)
    zone = pd.Series(np.where(position > 0.5, "premium", "discount"), index=df.index)
    return pd.DataFrame(
        {
            "Range_High": hi,
            "Range_Low": lo,
            "Equilibrium": eq,
            "Range_Position": position,
            "Premium_Discount": zone,
        }
    )


# ============================================================
# Pivot / CPR / Fibonacci / Camarilla
# ============================================================

def classic_pivots(df):
    h = df["high"].shift(1)
    l = df["low"].shift(1)
    c = df["close"].shift(1)
    pp = (h+l+c)/3
    r1 = 2*pp-l
    s1 = 2*pp-h
    r2 = pp+(h-l)
    s2 = pp-(h-l)
    r3 = h+2*(pp-l)
    s3 = l-2*(h-pp)
    return pd.DataFrame({"PP": pp, "R1": r1, "R2": r2, "R3": r3, "S1": s1, "S2": s2, "S3": s3})


def cpr(df):
    h = df["high"].shift(1)
    l = df["low"].shift(1)
    c = df["close"].shift(1)
    pp = (h+l+c)/3
    bc = (h+l)/2
    tc = 2*pp-bc
    return pd.DataFrame({"CPR_PP": pp, "CPR_BC": bc, "CPR_TC": tc})


def camarilla(df):
    h = df["high"].shift(1)
    l = df["low"].shift(1)
    c = df["close"].shift(1)
    r = h-l
    return pd.DataFrame(
        {
            "H3": c + r*1.1/4,
            "H4": c + r*1.1/2,
            "H5": c + r*1.1*1.0,
            "L3": c - r*1.1/4,
            "L4": c - r*1.1/2,
            "L5": c - r*1.1*1.0,
        }
    )


def fibonacci_levels(df, lookback=20):
    hi = df["high"].rolling(lookback).max()
    lo = df["low"].rolling(lookback).min()
    r = hi-lo
    return pd.DataFrame(
        {
            "Fib_0": lo,
            "Fib_236": lo+0.236*r,
            "Fib_382": lo+0.382*r,
            "Fib_500": lo+0.5*r,
            "Fib_618": lo+0.618*r,
            "Fib_786": lo+0.786*r,
            "Fib_100": hi,
        }
    )


# ============================================================
# Intraday / session-aware NIFTY-style features
# ============================================================

def _require_timestamp(df):
    if "timestamp" not in df.columns:
        raise ValueError("This function requires a 'timestamp' column.")


def add_session_fields(df, timezone=None):
    _require_timestamp(df)
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    if timezone:
        out["timestamp"] = out["timestamp"].dt.tz_convert(timezone) if out["timestamp"].dt.tz is not None else out["timestamp"].dt.tz_localize(timezone)
    out["session_date"] = out["timestamp"].dt.date
    out["time"] = out["timestamp"].dt.time
    return out


def session_vwap(df):
    _require_timestamp(df)
    tp = _hlc3(df)
    day = pd.to_datetime(df["timestamp"]).dt.date
    pv = tp * df["volume"]
    return (
        pv.groupby(day).cumsum() / df["volume"].groupby(day).cumsum().replace(0, np.nan)
    ).rename("Session_VWAP")


def session_high_low(df):
    _require_timestamp(df)
    day = pd.to_datetime(df["timestamp"]).dt.date
    return pd.DataFrame(
        {
            "Session_High": df["high"].groupby(day).cummax(),
            "Session_Low": df["low"].groupby(day).cummin(),
        }
    )


def opening_range(df, start="09:15", minutes=15):
    _require_timestamp(df)
    ts = pd.to_datetime(df["timestamp"])
    date = ts.dt.date
    start_t = pd.to_datetime(start).time()
    end_t = (pd.Timestamp("1900-01-01") + pd.Timedelta(
        hours=int(start[:2]), minutes=int(start[3:]) + minutes
    )).time()

    in_range = (ts.dt.time >= start_t) & (ts.dt.time < end_t)

    hi = df["high"].where(in_range).groupby(date).transform("max")
    lo = df["low"].where(in_range).groupby(date).transform("min")
    return pd.DataFrame({"Opening_Range_High": hi, "Opening_Range_Low": lo})


def previous_session_levels(df):
    _require_timestamp(df)
    ts = pd.to_datetime(df["timestamp"])
    day = ts.dt.date

    daily = df.assign(_day=day).groupby("_day").agg(
        session_high=("high", "max"),
        session_low=("low", "min"),
        session_close=("close", "last"),
    )

    previous = daily.shift(1)
    mapped = pd.DataFrame(index=df.index)
    mapped["Previous_Day_High"] = day.map(previous["session_high"])
    mapped["Previous_Day_Low"] = day.map(previous["session_low"])
    mapped["Previous_Day_Close"] = day.map(previous["session_close"])
    return mapped


def gap_features(df):
    _require_timestamp(df)
    ts = pd.to_datetime(df["timestamp"])
    day = ts.dt.date
    first = df.groupby(day).first()
    prev_close = first["close"].shift(1)
    day_open = first["open"]
    gap_pct = (day_open/prev_close.replace(0, np.nan)-1)*100

    out = pd.DataFrame(index=df.index)
    out["Gap_Pct"] = day.map(gap_pct)
    out["Gap_Up"] = out["Gap_Pct"] > 0
    out["Gap_Down"] = out["Gap_Pct"] < 0
    return out


def intraday_range_features(df):
    out = pd.DataFrame(index=df.index)
    out["Bar_Range"] = df["high"] - df["low"]
    out["Bar_Range_Pct"] = 100 * out["Bar_Range"] / df["close"].replace(0, np.nan)
    out["Body"] = (df["close"] - df["open"]).abs()
    out["Body_Pct_of_Range"] = out["Body"] / out["Bar_Range"].replace(0, np.nan)
    return out


def time_of_day_features(df):
    _require_timestamp(df)
    ts = pd.to_datetime(df["timestamp"])
    out = pd.DataFrame(index=df.index)
    out["Minute_Of_Day"] = ts.dt.hour*60 + ts.dt.minute
    out["Minutes_Since_915"] = out["Minute_Of_Day"] - (9*60+15)
    out["Minutes_To_1530"] = (15*60+30) - out["Minute_Of_Day"]
    return out


def relative_volume(df, length=20):
    _require_timestamp(df)
    ts = pd.to_datetime(df["timestamp"])
    minute_key = ts.dt.strftime("%H:%M")
    baseline = df["volume"].groupby(minute_key).transform(
        lambda x: x.shift(1).rolling(length, min_periods=max(3, min(length, 3))).mean()
    )
    return (df["volume"]/baseline.replace(0, np.nan)).rename("Relative_Volume")


def distance_from_level(price, level):
    return ((price-level)/level.replace(0, np.nan)*100).rename("Distance_Pct")


def orb_breakout(df, start="09:15", minutes=15):
    orb = opening_range(df, start=start, minutes=minutes)
    bull = df["close"] > orb["Opening_Range_High"]
    bear = df["close"] < orb["Opening_Range_Low"]
    return pd.DataFrame({"ORB_Bullish": bull, "ORB_Bearish": bear})


# ============================================================
# Composite research features
# ============================================================

def regime_score(df):
    """
    A simple deterministic regime score:
      + trend direction via EMA slope/cross
      + momentum via RSI
      + volatility via ATR percentile
    This is a feature, NOT a trading system.
    """
    e20 = ema(df["close"], 20)
    e50 = ema(df["close"], 50)
    r = rsi_local(df["close"], 14)

    score = pd.Series(0, index=df.index, dtype=float)
    score += np.where(e20 > e50, 1, -1)
    score += np.where(r > 55, 1, np.where(r < 45, -1, 0))
    score += np.sign(e20.diff()).fillna(0)

    return score.rename("Regime_Score")


def rsi_local(series, length=14):
    x = _s(series)
    d = x.diff()
    g = rma(d.clip(lower=0), length)
    l = rma(-d.clip(upper=0), length)
    rs = g/l.replace(0, np.nan)
    return (100-100/(1+rs)).rename("RSI")


def add_advanced_features(df, include_intraday=False):
    """
    Broad feature-engineering convenience function.

    It deliberately focuses on research features rather than adding every
    possible parameter variation. Call individual functions when you need
    exact settings.
    """
    out = df.copy()

    out["T3_5"] = t3(out["close"], 5)
    out["KAMA_10"] = kama(out["close"], 10)
    out["McGinley_14"] = mcginley_dynamic(out["close"], 14)
    out["ZLEMA_20"] = zlema(out["close"], 20)
    out["VIDYA_14"] = vidya(out["close"], 14)
    out["LSMA_25"] = lsma(out["close"], 25)

    vi = vortex_indicator(out, 14)
    out = pd.concat([out, vi], axis=1)

    tx = trix(out["close"], 15, 9)
    out = pd.concat([out, tx], axis=1)

    pp = ppo(out["close"])
    out = pd.concat([out, pp], axis=1)

    out["DPO"] = dpo(out["close"], 20)
    out["TII"] = trend_intensity_index(out["close"], 30)

    out["RMI"] = rmi(out["close"], 14, 5)
    out["Connors_RSI"] = connors_rsi(out["close"])
    out["SMI"] = smi(out, 14, 3, 3)["SMI"]
    out["RVI"] = relative_vigor_index(out)["RVI"]

    out["Historical_Vol"] = historical_volatility(out, 20)
    out["Parkinson_Vol"] = parkinson_volatility(out, 20)
    out["Garman_Klass_Vol"] = garman_klass_volatility(out, 20)
    out["Rogers_Satchell_Vol"] = rogers_satchell_volatility(out, 20)
    out["Yang_Zhang_Vol"] = yang_zhang_volatility(out, 20)
    out["ATR_Percent"] = atr_percent(out, 14)

    out["Force_Index"] = force_index(out, 13)
    out["Volume_Oscillator"] = volume_oscillator(out, 5, 20)
    out["PVT"] = price_volume_trend(out)

    out["Z_Score"] = zscore(out["close"], 20)
    out["Percentile_Rank"] = percentile_rank(out["close"], 100)
    out["Rolling_Skew"] = rolling_skew(out["close"], 50)

    ms = market_structure(out, 2, 2)
    out = pd.concat([out, ms], axis=1)
    out["BOS"] = break_of_structure(out, 2, 2)
    out["CHoCH"] = choch(out, 2, 2)

    fvg = fair_value_gap(out)
    out = pd.concat([out, fvg], axis=1)

    ls = liquidity_sweep(out)
    out = pd.concat([out, ls], axis=1)

    disp = displacement_candle(out)
    out = pd.concat([out, disp], axis=1)

    ob = order_blocks(out)
    out = pd.concat([out, ob], axis=1)

    if include_intraday and "timestamp" in out.columns:
        out["Session_VWAP"] = session_vwap(out)
        sr = session_high_low(out)
        out = pd.concat([out, sr], axis=1)
        prev = previous_session_levels(out)
        out = pd.concat([out, prev], axis=1)
        gap = gap_features(out)
        out = pd.concat([out, gap], axis=1)
        or15 = opening_range(out, "09:15", 15)
        out = pd.concat([out, or15], axis=1)
        out["Relative_Volume"] = relative_volume(out)

    return out


__all__ = [
    # moving averages / filters
    "t3", "kama", "mcginley_dynamic", "zlema", "vidya", "lsma",
    "ehlers_super_smoother", "ehlers_roofing_filter",

    # trend / cycle
    "vortex_indicator", "trix", "ppo", "dpo", "mass_index", "qstick",
    "trend_intensity_index", "chande_forecast_oscillator",
    "schaff_trend_cycle", "kst", "rolling_regression",
    "regression_slope", "regression_r2",

    # momentum
    "rmi", "connors_rsi", "smi", "relative_vigor_index",
    "ergodic_oscillator", "inverse_fisher", "qqe", "elder_impulse",

    # volatility
    "historical_volatility", "parkinson_volatility",
    "garman_klass_volatility", "rogers_satchell_volatility",
    "yang_zhang_volatility", "atr_percent", "normalized_atr",
    "volatility_ratio", "squeeze_momentum", "volatility_stop",
    "coefficient_of_variation",

    # volume / flow
    "force_index", "ease_of_movement", "volume_oscillator",
    "volume_roc", "positive_volume_index", "negative_volume_index",
    "price_volume_trend", "rolling_vwap", "anchored_vwap",
    "vwap_deviation",

    # statistics / quant
    "zscore", "rolling_percentile", "percentile_rank", "rolling_skew",
    "rolling_kurtosis", "autocorrelation", "rolling_correlation",
    "rolling_beta", "rolling_alpha", "rolling_sharpe",
    "rolling_downside_deviation", "rolling_sortino",
    "rolling_max_drawdown", "hurst_exponent", "fractal_dimension",
    "sample_entropy",

    # market structure
    "swing_points", "market_structure", "previous_high_low",
    "break_of_structure", "choch", "market_structure_shift",
    "equal_highs_lows", "liquidity_sweep", "swing_failure_pattern",

    # SMC / price action
    "fair_value_gap", "fvg_fill", "fvg_mitigation",
    "displacement_candle", "imbalance_ratio", "order_blocks",
    "breaker_blocks", "premium_discount",

    # levels
    "classic_pivots", "cpr", "camarilla", "fibonacci_levels",

    # intraday
    "add_session_fields", "session_vwap", "session_high_low",
    "opening_range", "previous_session_levels", "gap_features",
    "intraday_range_features", "time_of_day_features",
    "relative_volume", "distance_from_level", "orb_breakout",

    # composite
    "regime_score", "add_advanced_features",
]


if __name__ == "__main__":
    print("advanced_indicators.py loaded successfully.")
