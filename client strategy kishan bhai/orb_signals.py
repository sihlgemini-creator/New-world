"""
NIFTY ORB (Opening Range Breakout) signal generator + backtest, 2024-2026.

Setup:
  - ORB = first 5-min window of the day [09:15, 09:20), built from 1-min candles.
  - BUY CE when a 1-min candle CLOSES above ORB High; BUY PE on close below ORB Low.
  - Entry price = signal candle's Close. One position at a time.
  - No new entries at or after ENTRY_CUTOFF.

Exit model (fixed TP/SL in spot points):
  - TP = TP_POINTS, SL = SL_POINTS from entry price.
  - Intrabar: if both TP and SL are inside one candle, SL assumed first (conservative).
  - Force EOD square-off at the EOD_EXIT candle's Close.

Daily trade limits:
  - Max 3 trades/day.
  - After the first two trades: W,W or L,L -> 3rd trade blocked; mixed -> allowed.

P&L modes (USE_OPTION_PREMIUMS):
  - False (default): P&L in spot points.
  - True: P&L in INR using an options quote CSV (ATM strike = round(spot/50)*50);
    falls back to spot points per trade when a quote is missing (premium_missing=True).

Usage:
  python orb_signals.py              # run backtest on DATA_1M
  python orb_signals.py --selftest   # run synthetic 5-day sanity test
"""

import sys
import pandas as pd

DATA_1M = "NIFTY_SPOT_RESAMPLED_2024_2026_1_TO_15M/NIFTY_SPOT_1M_2024_2026.csv"

TP_POINTS = 40.0
SL_POINTS = 20.0
TP_PCT = None            # if set (e.g. 0.005), overrides TP_POINTS: tp = entry * (1 +/- TP_PCT)
SL_PCT = None            # if set, overrides SL_POINTS the same way
ENTRY_CUTOFF = "14:30"   # no new entries at or after this time
ORB_START = "09:15"
ORB_END = "09:20"        # entries allowed from candles at/after this time
EOD_EXIT = "15:25"       # force exit at this candle's close
MAX_TRADES_PER_DAY = 3

# --- option premium mode (Fix 5) ---
USE_OPTION_PREMIUMS = False
OPTIONS_CSV = "options_quotes.csv"  # cols (any case): Datetime, Strike, OptionType(CE/PE), LTP
LOT_SIZE = 75
CHARGES_PER_TRADE = 60.0
STRIKE_STEP = 50

TRADES_OUT = "orb_trades.csv"
DAILY_OUT = "orb_daily_summary.csv"

REQUIRED_SPOT_COLS = ["Datetime", "Open", "High", "Low", "Close"]


# ---------- Fix 2: robust column-name handling ----------

def normalize_columns(df, required, context):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    rename = {}
    for c in df.columns:
        cl = c.lower()
        if cl == "datetime":
            rename[c] = "Datetime"
        elif cl in ("open", "high", "low", "close"):
            rename[c] = cl.capitalize()
        elif cl == "strike":
            rename[c] = "Strike"
        elif cl in ("optiontype", "option_type", "type"):
            rename[c] = "OptionType"
        elif cl == "ltp":
            rename[c] = "LTP"
    df = df.rename(columns=rename)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{context}: missing required columns {missing}. "
            f"Found columns: {list(df.columns)}"
        )
    return df


def load_spot(path):
    df = pd.read_csv(path)
    df = normalize_columns(df, REQUIRED_SPOT_COLS, f"spot file '{path}'")
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["date"] = df["Datetime"].dt.date
    df["time"] = df["Datetime"].dt.strftime("%H:%M")
    return df.sort_values("Datetime").reset_index(drop=True)


def load_options(path):
    df = pd.read_csv(path)
    df = normalize_columns(df, ["Datetime", "Strike", "OptionType", "LTP"],
                           f"options file '{path}'")
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["OptionType"] = df["OptionType"].astype(str).str.upper().str.strip()
    return df


class OptionBook:
    """Fast (Datetime, Strike, OptionType) -> LTP lookup."""

    def __init__(self, options_df):
        self.ltp = {}
        for r in options_df.itertuples(index=False):
            self.ltp[(r.Datetime, float(r.Strike), r.OptionType)] = float(r.LTP)

    def quote(self, dt, strike, opt_type):
        return self.ltp.get((dt, float(strike), opt_type))


# ---------- core simulation ----------

def simulate_day(day_df, option_book=None):
    """
    Simulate one day. Returns (trades, blocked, orb_high, orb_low).
    blocked is True ONLY when an actual breakout signal was suppressed
    by the W,W / L,L 3rd-trade rule (Fix 1).
    Returns ([], False, None, None) for days without a valid ORB window.
    """
    # Fix 4: ORB window is strictly [09:15, 09:20); ignore pre-market rows.
    orb = day_df[(day_df["time"] >= ORB_START) & (day_df["time"] < ORB_END)]
    start_min = int(ORB_START[:2]) * 60 + int(ORB_START[3:])
    end_min = int(ORB_END[:2]) * 60 + int(ORB_END[3:])
    if len(orb) < end_min - start_min:
        return [], False, None, None
    orb_high = orb["High"].max()
    orb_low = orb["Low"].min()

    session = day_df[day_df["time"] >= ORB_END].reset_index(drop=True)
    trades = []
    in_pos = False
    side = None
    entry_price = entry_time = entry_dt = entry_strike = entry_premium = None
    blocked = False

    pnl_mode = "INR" if USE_OPTION_PREMIUMS else "points"

    def close_position(row, exit_price, reason):
        nonlocal in_pos
        if side == "CE":
            spot_pnl = exit_price - entry_price
        else:
            spot_pnl = entry_price - exit_price

        pnl = spot_pnl
        exit_premium = None
        premium_missing = False
        if USE_OPTION_PREMIUMS:
            premium_missing = entry_premium is None
            if entry_premium is not None:
                exit_premium = option_book.quote(row["Datetime"], entry_strike, side)
                if exit_premium is not None:
                    pnl = (exit_premium - entry_premium) * LOT_SIZE - 2 * CHARGES_PER_TRADE
                else:
                    premium_missing = True

        trades.append({
            "date": row["date"], "side": side,
            "entry_time": entry_time, "entry_price": round(entry_price, 2),
            "exit_time": row["time"], "exit_price": round(exit_price, 2),
            "exit_reason": reason,
            "pnl": round(pnl, 2),
            "pnl_mode": pnl_mode,
            "result": "W" if pnl > 0 else "L",
            "strike": entry_strike,
            "entry_premium": entry_premium,
            "exit_premium": exit_premium,
            "premium_missing": premium_missing,
        })
        in_pos = False

    for i in range(len(session)):
        row = session.iloc[i]

        if in_pos:
            tp_dist = entry_price * TP_PCT if TP_PCT else TP_POINTS
            sl_dist = entry_price * SL_PCT if SL_PCT else SL_POINTS
            if side == "CE":
                sl, tp = entry_price - sl_dist, entry_price + tp_dist
                hit_sl = row["Low"] <= sl
                hit_tp = row["High"] >= tp
            else:  # PE = short spot equivalent
                sl, tp = entry_price + sl_dist, entry_price - tp_dist
                hit_sl = row["High"] >= sl
                hit_tp = row["Low"] <= tp

            if hit_sl:  # conservative: SL first if both hit in one candle
                close_position(row, sl, "SL")
            elif hit_tp:
                close_position(row, tp, "TP")
            elif row["time"] >= EOD_EXIT:
                close_position(row, row["Close"], "EOD")
            continue

        # flat: entry logic
        if row["time"] >= ENTRY_CUTOFF or row["time"] >= EOD_EXIT:
            continue
        if len(trades) >= MAX_TRADES_PER_DAY:
            continue

        signal = None
        if row["Close"] > orb_high:
            signal = "CE"
        elif row["Close"] < orb_low:
            signal = "PE"
        if signal is None:
            continue

        if len(trades) == 2 and trades[0]["result"] == trades[1]["result"]:
            # Fix 1: a real signal occurred but the 3rd trade is disallowed.
            blocked = True
            continue

        in_pos = True
        side = signal
        entry_price = row["Close"]
        entry_time = row["time"]
        entry_dt = row["Datetime"]
        entry_strike = entry_premium = None
        if USE_OPTION_PREMIUMS:
            entry_strike = round(entry_price / STRIKE_STEP) * STRIKE_STEP
            entry_premium = option_book.quote(entry_dt, entry_strike, side)
            if entry_premium is None:
                # missing entry quote -> whole trade falls back to spot points
                in_pos = True  # still take the trade on spot
                entry_strike = None

    return trades, blocked, orb_high, orb_low


def run_backtest(df, option_book=None):
    """Run the backtest over a spot DataFrame. Returns (trades_df, daily_df, skipped_days)."""
    all_trades, daily_rows, skipped_days = [], [], []

    for date, day_df in df.groupby("date"):
        day_df = day_df.sort_values("Datetime")
        trades, blocked, orb_high, orb_low = simulate_day(day_df, option_book)
        if orb_high is None:
            skipped_days.append(date)  # Fix 4: log days without a full ORB window
            continue
        all_trades.extend(trades)
        wins = sum(1 for t in trades if t["result"] == "W")
        pnl_mode = "INR" if USE_OPTION_PREMIUMS else "points"
        first_two_same = (
            len(trades) >= 2 and trades[0]["result"] == trades[1]["result"]
        )
        daily_rows.append({
            "date": date,
            "orb_high": round(orb_high, 2), "orb_low": round(orb_low, 2),
            "trades": len(trades), "wins": wins, "losses": len(trades) - wins,
            "day_pnl": round(sum(t["pnl"] for t in trades), 2),
            "pnl_mode": pnl_mode,
            "third_trade": "BLOCKED" if blocked else ("TAKEN" if len(trades) == 3 else "n/a"),
            "first_two_same_result": first_two_same,
        })

    trades_df = pd.DataFrame(all_trades)
    daily_df = pd.DataFrame(daily_rows)
    return trades_df, daily_df, skipped_days


def validate(trades_df, daily_df):
    """Validation asserts — do not weaken."""
    if trades_df.empty:
        return
    per_day = trades_df.groupby("date").size()
    assert per_day.max() <= MAX_TRADES_PER_DAY, "more than 3 trades on a day!"
    for date, grp in trades_df.groupby("date"):
        if len(grp) == 3:
            r = list(grp["result"])[:2]
            assert r[0] != r[1], f"3rd trade on W,W / L,L day: {date}"
    # blocked days must be a subset of days where 3-trade-limit logic applied
    blocked_days = set(daily_df.loc[daily_df["third_trade"] == "BLOCKED", "date"])
    limit_days = set(daily_df.loc[daily_df["first_two_same_result"], "date"])
    assert blocked_days <= limit_days, (
        f"blocked days without same-result first two trades: {blocked_days - limit_days}"
    )


def print_stats(trades_df, daily_df, skipped_days):
    unit = "INR" if USE_OPTION_PREMIUMS else "points"
    total = len(trades_df)
    wins = (trades_df["pnl"] > 0).sum()
    equity = trades_df["pnl"].cumsum()
    max_dd = (equity.cummax() - equity).max()
    print(f"P&L mode:             {unit}")
    print(f"Days traded:          {len(daily_df)}")
    if skipped_days:
        print(f"Days skipped (bad ORB window): {len(skipped_days)} "
              f"(e.g. {skipped_days[:5]})")
    print(f"Total trades:         {total}")
    print(f"Win rate:             {wins / total * 100:.1f}%")
    print(f"Net P&L ({unit}):     {trades_df['pnl'].sum():.2f}")
    print(f"Avg P&L per trade:    {trades_df['pnl'].mean():.2f} {unit}")
    print(f"Max drawdown ({unit}): {max_dd:.2f}")
    print(f"3rd trades blocked:   {(daily_df['third_trade'] == 'BLOCKED').sum()} days")
    print(f"3rd trades taken:     {(daily_df['third_trade'] == 'TAKEN').sum()} days")
    if USE_OPTION_PREMIUMS and "premium_missing" in trades_df:
        print(f"Trades with missing premium (spot fallback): "
              f"{int(trades_df['premium_missing'].sum())}")


def main():
    df = load_spot(DATA_1M)
    option_book = None
    if USE_OPTION_PREMIUMS:
        option_book = OptionBook(load_options(OPTIONS_CSV))

    trades_df, daily_df, skipped_days = run_backtest(df, option_book)

    # Fix 3: guard against empty results — write empty CSVs with headers and exit.
    if trades_df.empty:
        print("No trades generated — check data path, date range, and column names.")
        pd.DataFrame(columns=[
            "date", "side", "entry_time", "entry_price", "exit_time", "exit_price",
            "exit_reason", "pnl", "pnl_mode", "result", "strike",
            "entry_premium", "exit_premium", "premium_missing",
        ]).to_csv(TRADES_OUT, index=False)
        pd.DataFrame(columns=[
            "date", "orb_high", "orb_low", "trades", "wins", "losses",
            "day_pnl", "pnl_mode", "third_trade", "first_two_same_result",
        ]).to_csv(DAILY_OUT, index=False)
        return

    trades_df.to_csv(TRADES_OUT, index=False)
    daily_df.to_csv(DAILY_OUT, index=False)
    validate(trades_df, daily_df)
    print_stats(trades_df, daily_df, skipped_days)
    print(f"\nWrote {TRADES_OUT} and {DAILY_OUT}")


# ---------- synthetic 5-day sanity test ----------

def _candle(day, time, o, h, l, c):
    return {"Datetime": pd.Timestamp(f"{day} {time}"),
            "Open": o, "High": h, "Low": l, "Close": c, "Volume": 0}


def _day(day, bars):
    rows = [_candle(day, t, o, h, l, c) for t, o, h, l, c in bars]
    df = pd.DataFrame(rows)
    df["date"] = df["Datetime"].dt.date
    df["time"] = df["Datetime"].dt.strftime("%H:%M")
    return df


def build_synthetic():
    """ORB window 09:15-09:19 with High=101, Low=99, Close=100 for every day.

    Pattern letters after the ORB window:
      X = breakout close (102) -> CE signal
      W = next candle hits TP  (High >= entry+40)
      S = next candle hits SL  (Low  <= entry-20)
      F = flush back to 100 (no signal)
      E = 15:25 EOD candle
    """
    orb = [("09:15", 100, 101, 99, 100), ("09:16", 100, 101, 99, 100),
           ("09:17", 100, 101, 99, 100), ("09:18", 100, 101, 99, 100),
           ("09:19", 100, 101, 99, 100)]
    eod = [("15:25", 100, 100.5, 99.5, 100)]
    X = ("09:20", 100, 102.5, 99.5, 102)
    X2 = ("09:23", 100, 102.5, 99.5, 102)
    X3 = ("09:26", 100, 102.5, 99.5, 102)
    W = ("09:21", 102, 143, 101, 142)   # TP hit for CE entered at 102
    W2 = ("09:24", 102, 143, 101, 142)
    W3 = ("09:27", 102, 143, 101, 142)
    S = ("09:21", 102, 103, 80, 85)     # SL hit for CE entered at 102
    S2 = ("09:24", 102, 103, 80, 85)
    F = ("09:22", 85, 100.5, 84, 100)
    F2 = ("09:25", 85, 100.5, 84, 100)

    days = {
        # Day A: W, W then signal -> 3rd BLOCKED
        "2024-01-01": orb + [X, W, F, X2, W2, F2, X3] + eod,
        # Day B: W, L then signal -> 3rd TAKEN (EOD exit -> L)
        "2024-01-02": orb + [X, W, F, X2, S2, F2, X3] + eod,
        # Day C: L, L then signal -> 3rd BLOCKED
        "2024-01-03": orb + [X, S, F, X2, S2, F2, X3] + eod,
        # Day D: no breakout at all -> 0 trades, not blocked
        "2024-01-04": orb + [("09:20", 100, 100.5, 99.5, 100),
                             ("09:21", 100, 100.5, 99.5, 100)] + eod,
        # Day E: W, L mixed -> 3rd TAKEN, hits TP
        "2024-01-05": orb + [X, W, F, X2, S2, F2, X3, W3] + eod,
    }
    return pd.concat([_day(d, bars) for d, bars in days.items()],
                     ignore_index=True)


def selftest():
    global USE_OPTION_PREMIUMS
    USE_OPTION_PREMIUMS = False
    df = build_synthetic()
    trades_df, daily_df, skipped_days = run_backtest(df)
    assert not trades_df.empty, "synthetic test produced no trades"
    validate(trades_df, daily_df)

    d = daily_df.set_index(daily_df["date"].astype(str))
    t = trades_df.copy()
    t["date"] = t["date"].astype(str)

    assert d.loc["2024-01-01", "trades"] == 2 and \
        d.loc["2024-01-01", "third_trade"] == "BLOCKED", "Day A failed (WW blocked)"
    assert list(t[t["date"] == "2024-01-01"]["result"]) == ["W", "W"]

    assert d.loc["2024-01-02", "trades"] == 3 and \
        d.loc["2024-01-02", "third_trade"] == "TAKEN", "Day B failed (WL -> 3rd taken)"
    assert list(t[t["date"] == "2024-01-02"]["result"]) == ["W", "L", "L"]

    assert d.loc["2024-01-03", "trades"] == 2 and \
        d.loc["2024-01-03", "third_trade"] == "BLOCKED", "Day C failed (LL blocked)"
    assert list(t[t["date"] == "2024-01-03"]["result"]) == ["L", "L"]

    assert d.loc["2024-01-04", "trades"] == 0 and \
        d.loc["2024-01-04", "third_trade"] == "n/a", "Day D failed (no breakout)"

    assert d.loc["2024-01-05", "trades"] == 3 and \
        d.loc["2024-01-05", "third_trade"] == "TAKEN", "Day E failed (mixed -> 3rd taken)"
    assert list(t[t["date"] == "2024-01-05"]["result"]) == ["W", "L", "W"]

    assert not skipped_days, f"unexpected skipped days: {skipped_days}"

    print(trades_df.to_string(index=False))
    print()
    print(daily_df.to_string(index=False))
    print("\nAll synthetic sanity asserts PASSED (Days A-E behave as specified).")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
