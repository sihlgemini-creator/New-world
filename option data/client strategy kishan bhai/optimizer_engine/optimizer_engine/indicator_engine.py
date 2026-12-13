"""Indicator engine: Wilder RSI and RSI-MA (EMA or SMA of RSI).

Wilder RSI == EMA(alpha=1/length) of gains/losses (TradingView-compatible).
Missing values are never zero-filled.
"""
import numpy as np
import pandas as pd


def wilder_rsi(close, length):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.mask(avg_loss == 0, 100.0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), np.nan)
    rsi = rsi.mask(rsi < 0, np.nan).mask(rsi > 100, np.nan)
    return rsi


def rsi_ma(rsi, length, method):
    if method == "EMA":
        return rsi.ewm(span=length, adjust=False, min_periods=length).mean()
    if method == "SMA":
        return rsi.rolling(length, min_periods=length).mean()
    raise ValueError(f"unknown RSI-MA method {method!r}")


def compute_rsi_pair(close, rsi_len, rsi_ma_len, rsi_ma_method):
    rsi = wilder_rsi(close, rsi_len)
    return rsi, rsi_ma(rsi, rsi_ma_len, rsi_ma_method)


class IndicatorCache:
    """Caches (RSI, RSI_MA) per (timeframe, rsi_len, ma_len, method) both
    in-process and as parquet in cache_dir (many random samples share them)."""

    def __init__(self, frames, cache_dir=None):
        self.frames = frames          # {tf: DataFrame with 'Close'}
        self.cache_dir = cache_dir
        self.mem = {}
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, tf, rsi_len, ma_len, method):
        key = (int(tf), int(rsi_len), int(ma_len), str(method))
        if key in self.mem:
            return self.mem[key]
        path = None
        if self.cache_dir:
            path = self.cache_dir / f"ind_{key[0]}_{key[1]}_{key[2]}_{key[3]}.parquet"
            if path.exists():
                df = pd.read_parquet(path)
                self.mem[key] = df
                return df
        close = self.frames[key[0]]["Close"]
        rsi, ma = compute_rsi_pair(close, key[1], key[2], key[3])
        df = pd.DataFrame({"RSI": rsi, "RSI_MA": ma})
        if path is not None:
            try:
                df.to_parquet(path)
            except Exception:
                pass
        self.mem[key] = df
        return df
