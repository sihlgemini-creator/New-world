"""Signal generation on spot 5-minute candles.

Bullish (Buy ATM CE): previous candle close <= prev EMA9 AND <= prev VWAP;
current completed candle close > EMA9 AND > VWAP.
Bearish (Buy ATM PE): exact reverse.
No repeated signals while close stays on the crossed side: a new signal
requires a fresh crossover from the opposite side (previous candle on/below
both for bullish, on/above both for bearish), which the crossover definition
already enforces.
"""

import pandas as pd


def generate_signals(spot):
    df = spot.reset_index(drop=True).copy()
    c = df["Close"]
    e = df["EMA_9"]
    v = df["VWAP"]
    pc, pe, pv = c.shift(1), e.shift(1), v.shift(1)

    valid = e.notna() & v.notna() & pe.notna() & pv.notna()
    bullish = valid & (pc <= pe) & (pc <= pv) & (c > e) & (c > v)
    bearish = valid & (pc >= pe) & (pc >= pv) & (c < e) & (c < v)

    rows = []
    for i in df.index[bullish.fillna(False)]:
        rows.append(_row(df, i, "BULLISH"))
    for i in df.index[bearish.fillna(False)]:
        rows.append(_row(df, i, "BEARISH"))
    sig = pd.DataFrame(rows)
    if len(sig):
        sig = sig.sort_values("signal_time").reset_index(drop=True)
    return sig


def _row(df, i, direction):
    r = df.loc[i]
    p = df.loc[i - 1]
    same_day = str(r["Datetime"])[:10] == str(p["Datetime"])[:10]
    return {
        "signal_time": r["Datetime"],
        "date": str(r["Datetime"])[:10],
        "direction": direction,
        "open": r["Open"], "high": r["High"], "low": r["Low"], "close": r["Close"],
        "ema9": r["EMA_9"], "vwap": r["VWAP"],
        "prev_close": p["Close"] if same_day else None,
        "prev_ema9": p["EMA_9"] if same_day else None,
        "prev_vwap": p["VWAP"] if same_day else None,
        "signal_row": i,
        "conflict": False,
    }
