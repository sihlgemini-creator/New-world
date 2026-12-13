"""Data validation for spot and option data. Writes a data-quality report."""

import pandas as pd


def validate_spot(spot):
    issues = []
    df = spot.sort_values("Datetime").reset_index(drop=True)
    dup = df["Datetime"].duplicated().sum()
    if dup:
        issues.append(f"DUPLICATE_TIMESTAMPS: {dup}")
    ts = df["Datetime"]
    same_day = ts.dt.date.values[1:] == ts.dt.date.values[:-1]
    gaps = ts.diff().dropna()
    bad_gap = (gaps[same_day] != pd.Timedelta(minutes=5)).sum()
    if bad_gap:
        issues.append(f"IRREGULAR_5M_INTERVALS_INTRADAY: {bad_gap}")

    ohlc_bad = ((df["High"] < df["Low"]) | (df["High"] < df["Close"]) |
                (df["High"] < df["Open"]) | (df["Low"] > df["Close"]) |
                (df["Low"] > df["Open"])).sum()
    if ohlc_bad:
        issues.append(f"INVALID_OHLC_ROWS: {ohlc_bad}")

    vwap_missing = int(df["VWAP"].isna().sum())
    if vwap_missing:
        issues.append(f"VWAP_MISSING_ROWS: {vwap_missing} (rows before VWAP warmup)")
    ema_missing = int(df["EMA_9"].isna().sum())
    if ema_missing:
        issues.append(f"EMA9_MISSING_ROWS: {ema_missing}")

    # VWAP session reset check: on each day's first candle VWAP should be near
    # that candle's price range (it restarts from the session anchor).
    first = df.groupby(df["Datetime"].dt.date).first()
    no_reset = int((first["VWAP"] - first["Close"]).abs().gt(0.01 * first["Close"]).sum())
    if no_reset:
        issues.append(f"VWAP_FIRST_CANDLE_FAR_FROM_CLOSE (possible no-reset): {no_reset} days")
    return issues


def validate_day_options(day_opt, date):
    issues = []
    if day_opt.empty:
        return [f"{date}: EMPTY_NIFTY_OPTIONS"]
    bad = int(((day_opt["High"] < day_opt["Low"]) | (day_opt["Open"] <= 0)).sum())
    if bad:
        issues.append(f"{date}: INVALID_OPTION_OHLC_ROWS: {bad}")
    zero_px = int(((day_opt["Open"] == 0) | (day_opt["Close"] == 0)).sum())
    if zero_px:
        issues.append(f"{date}: ZERO_PRICE_TICKS: {zero_px}")
    return issues
