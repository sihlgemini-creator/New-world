"""Historical option data access: daily CSV load, ATM contract selection,
and tick-price lookup for execution.

Ticker format: NIFTY06FEB2522450PE.NFO  ->  NIFTY + expiry(06FEB25) + strike + CE/PE.
Only NIFTY (index) options are used; BANKNIFTY/FINNIFTY are excluded.
"""

import re
import datetime as dt
import pandas as pd

_TICKER = re.compile(r"^NIFTY(\d{2})([A-Z]{3})(\d{2})(\d+)(CE|PE)\.NFO$")
_MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
           "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}


def parse_ticker(t):
    m = _TICKER.match(t)
    if not m:
        return None
    dd, mon, yy, strike, cp = m.groups()
    mon_n = _MONTHS.get(mon)
    if mon_n is None:
        return None
    try:
        expiry = dt.date(2000 + int(yy), mon_n, int(dd))
    except ValueError:
        return None
    return expiry, int(strike), cp


def load_day(path, trade_date):
    """Load one day's option CSV, keeping NIFTY index options only.
    Returns DataFrame indexed by (ticker) with a 'ts' datetime column."""
    df = pd.read_csv(
        path,
        usecols=["Ticker", "Time", "Open", "High", "Low", "Close"],
        dtype={"Ticker": str, "Time": str, "Open": float, "High": float,
               "Low": float, "Close": float},
    )
    df = df[df["Ticker"].str.match(r"^NIFTY\d{2}[A-Z]{3}\d{2}\d+(CE|PE)\.NFO$", na=False)]
    if df.empty:
        return df
    parsed = df["Ticker"].map(parse_ticker)
    df["expiry"] = parsed.map(lambda x: x[0] if x else None)
    df["strike"] = parsed.map(lambda x: x[1] if x else None)
    df["cp"] = parsed.map(lambda x: x[2] if x else None)
    df = df.dropna(subset=["expiry"])
    hh = df["Time"].str.slice(0, 2).astype(int)
    mm = df["Time"].str.slice(3, 5).astype(int)
    ss = df["Time"].str.slice(6, 8).astype(int)
    d = dt.date.fromisoformat(trade_date)
    df["ts"] = [dt.datetime(d.year, d.month, d.day, h, m, s)
                for h, m, s in zip(hh, mm, ss)]
    return df


def select_atm(day_df, side, spot_price, trade_date, expiry_rule="NEAREST_EXPIRY_GTE_TRADE_DATE"):
    """Return (ticker, strike, expiry) for the ATM contract, or None.
    side: 'CE' or 'PE'. Uses only information available at trade time."""
    if day_df is None or day_df.empty:
        return None, "NO_OPTION_DATA"
    sub = day_df[day_df["cp"] == side]
    if sub.empty:
        return None, "NO_SIDE_DATA"
    td = dt.date.fromisoformat(trade_date)
    expiries = sorted({e for e in sub["expiry"] if e >= td})
    if not expiries:
        return None, "NO_VALID_EXPIRY"
    expiry = expiries[0]  # nearest expiry >= trade date
    esub = sub[sub["expiry"] == expiry]
    strikes = sorted(esub["strike"].unique())
    if not strikes:
        return None, "NO_STRIKES_FOR_EXPIRY"
    atm = min(strikes, key=lambda k: abs(k - spot_price))
    return (f"NIFTY{expiry.strftime('%d%b%y').upper()}{atm}{side}.NFO",
            atm, expiry.isoformat()), None


def tick_price(day_df, ticker, after_ts, prefer="open"):
    """First tick of `ticker` with ts >= after_ts. Returns (ts, open_price) or None."""
    sub = day_df[day_df["Ticker"] == ticker]
    if sub.empty:
        return None
    sub = sub[sub["ts"] >= after_ts]
    if sub.empty:
        return None
    sub = sub.sort_values("ts")
    r = sub.iloc[0]
    return r["ts"], float(r["Open" if prefer == "open" else "Close"])


def ticks_between(day_df, ticker, start_ts, end_ts):
    sub = day_df[(day_df["Ticker"] == ticker) & (day_df["ts"] >= start_ts) & (day_df["ts"] < end_ts)]
    return sub.sort_values("ts")
