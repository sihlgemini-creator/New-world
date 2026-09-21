"""
technical_indicators.py

A dependency-light collection of common technical indicators for OHLCV data.

Expected DataFrame columns:
    open, high, low, close, volume

All functions return pandas Series/DataFrames and are designed to work
without TA-Lib. Dependency: pandas, numpy.

Important:
- Indicator implementations can differ subtly across platforms because of
  smoothing, initialization, source price, NaN handling, and edge conventions.
- For exact TradingView parity, validate each indicator against TradingView
  on the same symbol, timeframe, session rules, and inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _s(x: pd.Series, name: str | None = None) -> pd.Series:
    x = pd.Series(x, copy=False).astype(float)
    if name is not None:
        x = x.rename(name)
    return x


def _hlc3(df: pd.DataFrame) -> pd.Series:
    return (df["high"] + df["low"] + df["close"]) / 3.0


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rename("TR")


def rma(series: pd.Series, length: int) -> pd.Series:
    """Wilder's moving average (RMA)."""
    x = _s(series)
    return x.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()


# ---------------------------------------------------------------------
# Moving averages
# ---------------------------------------------------------------------

def sma(series: pd.Series, length: int = 14) -> pd.Series:
    return _s(series, "SMA").rolling(length, min_periods=length).mean()


def ema(series: pd.Series, length: int = 14) -> pd.Series:
    return _s(series, "EMA").ewm(span=length, adjust=False, min_periods=length).mean()


def wma(series: pd.Series, length: int = 14) -> pd.Series:
    x = _s(series)
    weights = np.arange(1, length + 1, dtype=float)
    return x.rolling(length, min_periods=length).apply(
        lambda a: np.dot(a, weights) / weights.sum(), raw=True
    ).rename("WMA")


def vwma(df: pd.DataFrame, length: int = 20) -> pd.Series:
    pv = df["close"] * df["volume"]
    return (
        pv.rolling(length, min_periods=length).sum()
        / df["volume"].rolling(length, min_periods=length).sum()
    ).rename("VWMA")


def hma(series: pd.Series, length: int = 20) -> pd.Series:
    half = max(1, length // 2)
    root = max(1, int(np.sqrt(length)))
    raw = 2 * wma(series, half) - wma(series, length)
    return wma(raw, root).rename("HMA")


def dema(series: pd.Series, length: int = 20) -> pd.Series:
    e1 = ema(series, length)
    e2 = ema(e1, length)
    return (2 * e1 - e2).rename("DEMA")


def tema(series: pd.Series, length: int = 20) -> pd.Series:
    e1 = ema(series, length)
    e2 = ema(e1, length)
    e3 = ema(e2, length)
    return (3 * e1 - 3 * e2 + e3).rename("TEMA")


def smma(series: pd.Series, length: int = 14) -> pd.Series:
    return rma(series, length).rename("SMMA")


def alma(series: pd.Series, length: int = 9, offset: float = 0.85, sigma: float = 6.0) -> pd.Series:
    x = _s(series)
    m = offset * (length - 1)
    s = length / sigma
    w = np.exp(-((np.arange(length) - m) ** 2) / (2 * s * s))
    w = w / w.sum()
    return x.rolling(length, min_periods=length).apply(
        lambda a: np.dot(a, w), raw=True
    ).rename("ALMA")


# ---------------------------------------------------------------------
# Trend indicators
# ---------------------------------------------------------------------

def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    ef = ema(series, fast)
    es = ema(series, slow)
    line = ef - es
    sig = ema(line, signal)
    hist = line - sig
    return pd.DataFrame({"MACD": line, "MACD_signal": sig, "MACD_hist": hist})


def adx(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    high, low, close = df["high"], df["low"], df["close"]

    up = high.diff()
    down = -low.diff()

    plus_dm = pd.Series(
        np.where((up > down) & (up > 0), up, 0.0), index=df.index, dtype=float
    )
    minus_dm = pd.Series(
        np.where((down > up) & (down > 0), down, 0.0), index=df.index, dtype=float
    )

    tr = true_range(df)
    atr_rma = rma(tr, length)

    plus_di = 100 * rma(plus_dm, length) / atr_rma
    minus_di = 100 * rma(minus_dm, length) / atr_rma

    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / denom
    adx_line = rma(dx, length)

    return pd.DataFrame(
        {
            "ADX": adx_line,
            "+DI": plus_di,
            "-DI": minus_di,
        }
    )


def aroon(df: pd.DataFrame, length: int = 25) -> pd.DataFrame:
    up = 100 * (
        length - df["high"].rolling(length, min_periods=length)
        .apply(lambda x: length - 1 - np.argmax(x), raw=True)
    ) / length

    down = 100 * (
        length - df["low"].rolling(length, min_periods=length)
        .apply(lambda x: length - 1 - np.argmin(x), raw=True)
    ) / length

    return pd.DataFrame({"Aroon_up": up, "Aroon_down": down, "Aroon_osc": up - down})


def supertrend(
    df: pd.DataFrame,
    length: int = 10,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    tr = true_range(df)
    atr = rma(tr, length)
    hl2 = (df["high"] + df["low"]) / 2.0

    upper_basic = hl2 + multiplier * atr
    lower_basic = hl2 - multiplier * atr

    upper = upper_basic.copy()
    lower = lower_basic.copy()
    trend = pd.Series(index=df.index, dtype=int)
    st = pd.Series(index=df.index, dtype=float)

    for i in range(len(df)):
        if i == 0:
            upper.iloc[i] = upper_basic.iloc[i]
            lower.iloc[i] = lower_basic.iloc[i]
            trend.iloc[i] = 1
            st.iloc[i] = lower.iloc[i]
            continue

        prev_close = df["close"].iloc[i - 1]

        if upper_basic.iloc[i] < upper.iloc[i - 1] or prev_close > upper.iloc[i - 1]:
            upper.iloc[i] = upper_basic.iloc[i]
        else:
            upper.iloc[i] = upper.iloc[i - 1]

        if lower_basic.iloc[i] > lower.iloc[i - 1] or prev_close < lower.iloc[i - 1]:
            lower.iloc[i] = lower_basic.iloc[i]
        else:
            lower.iloc[i] = lower.iloc[i - 1]

        if df["close"].iloc[i] > upper.iloc[i - 1]:
            trend.iloc[i] = 1
        elif df["close"].iloc[i] < lower.iloc[i - 1]:
            trend.iloc[i] = -1
        else:
            trend.iloc[i] = trend.iloc[i - 1]

        st.iloc[i] = lower.iloc[i] if trend.iloc[i] == 1 else upper.iloc[i]

    return pd.DataFrame(
        {"Supertrend": st, "Supertrend_direction": trend}
    )


def parabolic_sar(
    df: pd.DataFrame,
    step: float = 0.02,
    max_step: float = 0.20,
) -> pd.Series:
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)

    psar = np.zeros(len(df), dtype=float)
    bull = True
    af = step
    ep = high[0]
    psar[0] = low[0]

    for i in range(1, len(df)):
        prev_psar = psar[i - 1]

        if bull:
            psar[i] = prev_psar + af * (ep - prev_psar)
            psar[i] = min(psar[i], low[i - 1])
            if i >= 2:
                psar[i] = min(psar[i], low[i - 2])

            if low[i] < psar[i]:
                bull = False
                psar[i] = ep
                ep = low[i]
                af = step
            elif high[i] > ep:
                ep = high[i]
                af = min(af + step, max_step)
        else:
            psar[i] = prev_psar + af * (ep - prev_psar)
            psar[i] = max(psar[i], high[i - 1])
            if i >= 2:
                psar[i] = max(psar[i], high[i - 2])

            if high[i] > psar[i]:
                bull = True
                psar[i] = ep
                ep = high[i]
                af = step
            elif low[i] < ep:
                ep = low[i]
                af = min(af + step, max_step)

    return pd.Series(psar, index=df.index, name="PSAR")


# ---------------------------------------------------------------------
# Volatility / bands
# ---------------------------------------------------------------------

def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    return rma(true_range(df), length).rename("ATR")


def bollinger_bands(
    series: pd.Series,
    length: int = 20,
    std_mult: float = 2.0,
) -> pd.DataFrame:
    mid = sma(series, length)
    std = _s(series).rolling(length, min_periods=length).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    pct_b = (_s(series) - lower) / (upper - lower)
    bandwidth = (upper - lower) / mid
    return pd.DataFrame(
        {
            "BB_basis": mid,
            "BB_upper": upper,
            "BB_lower": lower,
            "BB_%b": pct_b,
            "BB_width": bandwidth,
        }
    )


def keltner_channel(
    df: pd.DataFrame,
    ema_length: int = 20,
    atr_length: int = 10,
    multiplier: float = 2.0,
) -> pd.DataFrame:
    mid = ema(df["close"], ema_length)
    a = atr(df, atr_length)
    return pd.DataFrame(
        {
            "KC_basis": mid,
            "KC_upper": mid + multiplier * a,
            "KC_lower": mid - multiplier * a,
        }
    )


def donchian_channel(df: pd.DataFrame, length: int = 20) -> pd.DataFrame:
    upper = df["high"].rolling(length, min_periods=length).max()
    lower = df["low"].rolling(length, min_periods=length).min()
    mid = (upper + lower) / 2
    return pd.DataFrame(
        {"Donchian_upper": upper, "Donchian_middle": mid, "Donchian_lower": lower}
    )


def choppiness_index(df: pd.DataFrame, length: int = 14) -> pd.Series:
    tr_sum = true_range(df).rolling(length, min_periods=length).sum()
    hh = df["high"].rolling(length, min_periods=length).max()
    ll = df["low"].rolling(length, min_periods=length).min()
    return (
        100
        * np.log10(tr_sum / (hh - ll))
        / np.log10(length)
    ).rename("CHOP")


def chandelier_exit(
    df: pd.DataFrame,
    length: int = 22,
    atr_length: int = 22,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    a = atr(df, atr_length)
    long_stop = (
        df["high"].rolling(length, min_periods=length).max() - multiplier * a
    )
    short_stop = (
        df["low"].rolling(length, min_periods=length).min() + multiplier * a
    )
    return pd.DataFrame(
        {"Chandelier_long": long_stop, "Chandelier_short": short_stop}
    )


# ---------------------------------------------------------------------
# Momentum oscillators
# ---------------------------------------------------------------------

def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = _s(series).diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = rma(gain, length)
    avg_loss = rma(loss, length)

    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    out = out.where(avg_loss != 0, 100)
    return out.rename("RSI")


def stochastic(
    df: pd.DataFrame,
    k_length: int = 14,
    k_smoothing: int = 3,
    d_smoothing: int = 3,
) -> pd.DataFrame:
    lowest = df["low"].rolling(k_length, min_periods=k_length).min()
    highest = df["high"].rolling(k_length, min_periods=k_length).max()
    raw_k = 100 * (df["close"] - lowest) / (highest - lowest)
    k = sma(raw_k, k_smoothing)
    d = sma(k, d_smoothing)
    return pd.DataFrame({"Stoch_%K": k, "Stoch_%D": d})


def stoch_rsi(
    series: pd.Series,
    rsi_length: int = 14,
    stoch_length: int = 14,
    k_length: int = 3,
    d_length: int = 3,
) -> pd.DataFrame:
    r = rsi(series, rsi_length)
    lo = r.rolling(stoch_length, min_periods=stoch_length).min()
    hi = r.rolling(stoch_length, min_periods=stoch_length).max()
    srsi = 100 * (r - lo) / (hi - lo)
    k = sma(srsi, k_length)
    d = sma(k, d_length)
    return pd.DataFrame({"StochRSI": srsi, "StochRSI_K": k, "StochRSI_D": d})


def williams_r(df: pd.DataFrame, length: int = 14) -> pd.Series:
    hh = df["high"].rolling(length, min_periods=length).max()
    ll = df["low"].rolling(length, min_periods=length).min()
    return (-100 * (hh - df["close"]) / (hh - ll)).rename("Williams_%R")


def cci(df: pd.DataFrame, length: int = 20) -> pd.Series:
    tp = _hlc3(df)
    ma = sma(tp, length)
    md = tp.rolling(length, min_periods=length).apply(
        lambda x: np.mean(np.abs(x - np.mean(x))), raw=True
    )
    return ((tp - ma) / (0.015 * md)).rename("CCI")


def roc(series: pd.Series, length: int = 12) -> pd.Series:
    x = _s(series)
    return (100 * (x / x.shift(length) - 1)).rename("ROC")


def momentum(series: pd.Series, length: int = 10) -> pd.Series:
    x = _s(series)
    return (x - x.shift(length)).rename("Momentum")


def awesome_oscillator(
    df: pd.DataFrame,
    fast: int = 5,
    slow: int = 34,
) -> pd.Series:
    median = (df["high"] + df["low"]) / 2
    return (sma(median, fast) - sma(median, slow)).rename("AO")


def ultimate_oscillator(
    df: pd.DataFrame,
    short: int = 7,
    medium: int = 14,
    long: int = 28,
) -> pd.Series:
    prev_close = df["close"].shift(1)
    bp = df["close"] - pd.concat(
        [df["low"], prev_close], axis=1
    ).min(axis=1)
    tr = pd.concat(
        [df["high"], prev_close], axis=1
    ).max(axis=1) - pd.concat(
        [df["low"], prev_close], axis=1
    ).min(axis=1)

    avg1 = bp.rolling(short).sum() / tr.rolling(short).sum()
    avg2 = bp.rolling(medium).sum() / tr.rolling(medium).sum()
    avg3 = bp.rolling(long).sum() / tr.rolling(long).sum()

    return (100 * (4 * avg1 + 2 * avg2 + avg3) / 7).rename("UO")


def cmo(series: pd.Series, length: int = 14) -> pd.Series:
    d = _s(series).diff()
    up = d.clip(lower=0)
    down = -d.clip(upper=0)
    s_up = up.rolling(length).sum()
    s_down = down.rolling(length).sum()
    return (100 * (s_up - s_down) / (s_up + s_down)).rename("CMO")


# ---------------------------------------------------------------------
# Volume indicators
# ---------------------------------------------------------------------

def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["close"].diff()).fillna(0)
    return (direction * df["volume"]).cumsum().rename("OBV")


def vwap(df: pd.DataFrame) -> pd.Series:
    """
    Cumulative/session VWAP from the first row.
    For intraday session VWAP, reset cumulative sums at each session.
    """
    tp = _hlc3(df)
    return (tp * df["volume"]).cumsum() / df["volume"].cumsum()


def mfi(df: pd.DataFrame, length: int = 14) -> pd.Series:
    tp = _hlc3(df)
    raw_flow = tp * df["volume"]
    direction = np.sign(tp.diff()).fillna(0)

    pos = raw_flow.where(direction > 0, 0.0)
    neg = raw_flow.where(direction < 0, 0.0)

    pos_sum = pos.rolling(length, min_periods=length).sum()
    neg_sum = neg.rolling(length, min_periods=length).sum().abs()

    ratio = pos_sum / neg_sum.replace(0, np.nan)
    out = 100 - (100 / (1 + ratio))
    return out.rename("MFI")


def accumulation_distribution(df: pd.DataFrame) -> pd.Series:
    hl_range = (df["high"] - df["low"]).replace(0, np.nan)
    mfm = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / hl_range
    mfv = mfm.fillna(0) * df["volume"]
    return mfv.cumsum().rename("ADL")


def chaikin_money_flow(df: pd.DataFrame, length: int = 20) -> pd.Series:
    hl_range = (df["high"] - df["low"]).replace(0, np.nan)
    money_flow_multiplier = (
        (2 * df["close"] - df["low"] - df["high"]) / hl_range
    )
    money_flow_volume = money_flow_multiplier.fillna(0) * df["volume"]
    return (
        money_flow_volume.rolling(length).sum()
        / df["volume"].rolling(length).sum()
    ).rename("CMF")


def chaikin_oscillator(
    df: pd.DataFrame,
    fast: int = 3,
    slow: int = 10,
) -> pd.Series:
    adl = accumulation_distribution(df)
    return (ema(adl, fast) - ema(adl, slow)).rename("Chaikin_Osc")


# ---------------------------------------------------------------------
# Support/resistance / levels
# ---------------------------------------------------------------------

def pivot_points(df: pd.DataFrame) -> pd.DataFrame:
    """
    Classic floor pivots using previous bar's H/L/C.
    For daily pivots on intraday data, resample or session-group first.
    """
    pp = (df["high"].shift(1) + df["low"].shift(1) + df["close"].shift(1)) / 3
    r1 = 2 * pp - df["low"].shift(1)
    s1 = 2 * pp - df["high"].shift(1)
    r2 = pp + (df["high"].shift(1) - df["low"].shift(1))
    s2 = pp - (df["high"].shift(1) - df["low"].shift(1))
    r3 = df["high"].shift(1) + 2 * (pp - df["low"].shift(1))
    s3 = df["low"].shift(1) - 2 * (df["high"].shift(1) - pp)

    return pd.DataFrame(
        {
            "PP": pp,
            "R1": r1,
            "R2": r2,
            "R3": r3,
            "S1": s1,
            "S2": s2,
            "S3": s3,
        }
    )


def ichimoku(
    df: pd.DataFrame,
    conversion_length: int = 9,
    base_length: int = 26,
    lagging_length: int = 52,
    displacement: int = 26,
) -> pd.DataFrame:
    conv = (
        df["high"].rolling(conversion_length).max()
        + df["low"].rolling(conversion_length).min()
    ) / 2

    base = (
        df["high"].rolling(base_length).max()
        + df["low"].rolling(base_length).min()
    ) / 2

    span_a = ((conv + base) / 2).shift(displacement)
    span_b = (
        (df["high"].rolling(lagging_length).max()
         + df["low"].rolling(lagging_length).min()) / 2
    ).shift(displacement)

    chikou = df["close"].shift(-displacement)

    return pd.DataFrame(
        {
            "Ichimoku_conversion": conv,
            "Ichimoku_base": base,
            "Ichimoku_span_A": span_a,
            "Ichimoku_span_B": span_b,
            "Ichimoku_chikou": chikou,
        }
    )


# ---------------------------------------------------------------------
# Specialized indicators
# ---------------------------------------------------------------------

def bull_bear_power(df: pd.DataFrame, length: int = 13) -> pd.DataFrame:
    basis = ema(df["close"], length)
    bull = df["high"] - basis
    bear = df["low"] - basis
    return pd.DataFrame({"Bull_Power": bull, "Bear_Power": bear})


def balance_of_power(df: pd.DataFrame) -> pd.Series:
    return (
        (df["close"] - df["open"]) / (df["high"] - df["low"]).replace(0, np.nan)
    ).rename("BOP")


def fisher_transform(
    df: pd.DataFrame,
    length: int = 9,
) -> pd.DataFrame:
    hl2 = (df["high"] + df["low"]) / 2
    low_n = hl2.rolling(length).min()
    high_n = hl2.rolling(length).max()

    value = pd.Series(0.0, index=df.index)
    fish = pd.Series(np.nan, index=df.index)

    for i in range(len(df)):
        if i == 0 or pd.isna(low_n.iloc[i]) or pd.isna(high_n.iloc[i]):
            continue
        denom = high_n.iloc[i] - low_n.iloc[i]
        raw = 0.0 if denom == 0 else 2 * ((hl2.iloc[i] - low_n.iloc[i]) / denom - 0.5)
        value.iloc[i] = 0.33 * raw + 0.67 * value.iloc[i - 1]
        value.iloc[i] = float(np.clip(value.iloc[i], -0.999, 0.999))
        fish.iloc[i] = 0.5 * np.log((1 + value.iloc[i]) / (1 - value.iloc[i]))
    return pd.DataFrame({"Fisher": fish, "Fisher_signal": fish.shift(1)})


def coppock_curve(
    series: pd.Series,
    roc1: int = 14,
    roc2: int = 11,
    wma_length: int = 10,
) -> pd.Series:
    return wma(roc(series, roc1) + roc(series, roc2), wma_length).rename("Coppock")


def klinger_oscillator(
    df: pd.DataFrame,
    fast: int = 34,
    slow: int = 55,
    signal: int = 13,
) -> pd.DataFrame:
    tp = _hlc3(df)
    trend = np.where(tp.diff() >= 0, 1, -1)
    dm = (df["high"] - df["low"]).abs()
    cm = pd.Series(index=df.index, dtype=float)

    c = 0.0
    for i in range(len(df)):
        if i == 0:
            c = dm.iloc[i]
        elif trend[i] == trend[i - 1]:
            c += dm.iloc[i]
        else:
            c = dm.iloc[i]
        cm.iloc[i] = c

    vf = pd.Series(trend, index=df.index) * df["volume"] * (2 * (dm / cm.replace(0, np.nan) - 1))
    ko = ema(vf, fast) - ema(vf, slow)
    sig = ema(ko, signal)
    return pd.DataFrame({"Klinger": ko, "Klinger_signal": sig})


# ---------------------------------------------------------------------
# Convenience: calculate a broad indicator set
# ---------------------------------------------------------------------

def add_common_indicators(
    df: pd.DataFrame,
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Adds a broad baseline set of indicators to an OHLCV DataFrame.

    Defaults are common market defaults. For production research, pass
    explicit parameters to individual functions so strategy assumptions
    are transparent.
    """
    out = df if inplace else df.copy()

    out["SMA_20"] = sma(out["close"], 20)
    out["SMA_50"] = sma(out["close"], 50)
    out["SMA_200"] = sma(out["close"], 200)

    out["EMA_9"] = ema(out["close"], 9)
    out["EMA_20"] = ema(out["close"], 20)
    out["EMA_50"] = ema(out["close"], 50)
    out["EMA_200"] = ema(out["close"], 200)

    out["WMA_20"] = wma(out["close"], 20)
    out["HMA_20"] = hma(out["close"], 20)
    out["VWMA_20"] = vwma(out, 20)

    out["RSI_14"] = rsi(out["close"], 14)
    out["ATR_14"] = atr(out, 14)
    out["CCI_20"] = cci(out, 20)
    out["WilliamsR_14"] = williams_r(out, 14)
    out["ROC_12"] = roc(out["close"], 12)
    out["Momentum_10"] = momentum(out["close"], 10)
    out["AO"] = awesome_oscillator(out)

    bb = bollinger_bands(out, 20, 2)
    out = pd.concat([out, bb], axis=1)

    mac = macd(out["close"], 12, 26, 9)
    out = pd.concat([out, mac], axis=1)

    st = stochastic(out, 14, 3, 3)
    out = pd.concat([out, st], axis=1)

    srsi = stoch_rsi(out["close"], 14, 14, 3, 3)
    out = pd.concat([out, srsi], axis=1)

    ax = adx(out, 14)
    out = pd.concat([out, ax], axis=1)

    sup = supertrend(out, 10, 3.0)
    out = pd.concat([out, sup], axis=1)

    out["OBV"] = obv(out)
    out["VWAP"] = vwap(out)
    out["MFI_14"] = mfi(out, 14)
    out["CMF_20"] = chaikin_money_flow(out, 20)

    return out


__all__ = [
    "sma", "ema", "wma", "vwma", "hma", "dema", "tema", "smma", "alma",
    "macd", "adx", "aroon", "supertrend", "parabolic_sar",
    "true_range", "atr", "bollinger_bands", "keltner_channel",
    "donchian_channel", "choppiness_index", "chandelier_exit",
    "rsi", "stochastic", "stoch_rsi", "williams_r", "cci", "roc",
    "momentum", "awesome_oscillator", "ultimate_oscillator", "cmo",
    "obv", "vwap", "mfi", "accumulation_distribution",
    "chaikin_money_flow", "chaikin_oscillator",
    "pivot_points", "ichimoku", "bull_bear_power", "balance_of_power",
    "fisher_transform", "coppock_curve", "klinger_oscillator",
    "add_common_indicators",
]


if __name__ == "__main__":
    # Minimal example:
    #
    # df = pd.read_csv("nifty.csv")
    # df.columns = [c.lower() for c in df.columns]
    # result = add_common_indicators(df)
    # print(result.tail())
    #
    # Individual indicators:
    # df["EMA20"] = ema(df["close"], 20)
    # df["RSI14"] = rsi(df["close"], 14)
    # bb = bollinger_bands(df["close"], 20, 2)
    # st = supertrend(df, 10, 3)
    #
    print("Import this module and call the indicator functions.")
