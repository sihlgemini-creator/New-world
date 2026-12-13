"""
NIFTY ORB Signal Generator (spot-first).

Stage 1: generate raw entry signals on NIFTY spot.
- Reference candle: 5-min candle 09:15-09:20 (ORB High/Low).
- Entry: a 1-min candle CLOSE above ORB High -> LONG_CE signal;
        a 1-min candle CLOSE below ORB Low  -> LONG_PE signal.
- Wick-only breaks are ignored (close must be beyond the level).
- One position at a time: no new signal while a position is open.
- Time filter: no new entries after ENTRY_CUTOFF (default 15:00).
- Exit model for signal sequencing: EOD square-off at EXIT_TIME (default 15:25).

Output: orb_signals_2024_2026.csv with one row per signal.
"""

import pandas as pd

CONFIG = {
    "spot_1m_csv": "NIFTY_SPOT_RESAMPLED_2024_2026_1_TO_15M/NIFTY_SPOT_1M_2024_2026.csv",
    "spot_5m_csv": "NIFTY_SPOT_RESAMPLED_2024_2026_1_TO_15M/NIFTY_SPOT_5M_2024_2026.csv",
    "orb_candle_time": "09:15",        # start of the 5-min reference candle
    "entry_cutoff": "15:00",           # no new entries after this time
    "exit_time": "15:25",              # EOD square-off candle
    "out_csv": "orb_signals_2024_2026.csv",
}


def load_spot(path):
    df = pd.read_csv(path, parse_dates=["Datetime"])
    df = df.sort_values("Datetime").drop_duplicates("Datetime").reset_index(drop=True)
    return df


def daily_orb_levels(spot_5m, orb_time):
    """ORB High/Low from the 5-min candle starting at orb_time (09:15)."""
    ref = spot_5m[spot_5m["Datetime"].dt.strftime("%H:%M") == orb_time]
    ref = ref.copy()
    ref["date"] = ref["Datetime"].dt.date
    return ref.set_index("date")[["Open", "High", "Low", "Close"]].rename(
        columns={"Open": "orb_open", "High": "orb_high", "Low": "orb_low", "Close": "orb_close"}
    )


def generate_signals(cfg=CONFIG):
    spot_1m = load_spot(cfg["spot_1m_csv"])
    spot_5m = load_spot(cfg["spot_5m_csv"])
    orb = daily_orb_levels(spot_5m, cfg["orb_candle_time"])

    spot_1m["date"] = spot_1m["Datetime"].dt.date
    spot_1m["time"] = spot_1m["Datetime"].dt.strftime("%H:%M")

    signals = []
    for date, day in spot_1m.groupby("date"):
        if date not in orb.index:
            continue  # no 09:15 candle (e.g. holiday) -> skip
        orb_high = orb.loc[date, "orb_high"]
        orb_low = orb.loc[date, "orb_low"]

        in_position = False
        pending_signal = None  # dict once a breakout candle closed

        for _, bar in day.iterrows():
            t = bar["time"]

            # square-off time: close open position, allow re-entry after this? No -
            # EOD means day is over; nothing left after exit_time.
            if in_position and t >= cfg["exit_time"]:
                signals.append({**pending_signal, "exit_time": bar["Datetime"],
                                "exit_price": bar["Close"], "exit_reason": "EOD_SQUAREOFF"})
                in_position = False
                pending_signal = None
                break  # day finished

            if in_position or t >= cfg["entry_cutoff"] or t < cfg["orb_candle_time"]:
                continue  # one position at a time; entry window only

            close = bar["Close"]
            if close > orb_high:
                side = "CE"
                entry = close
            elif close < orb_low:
                side = "PE"
                entry = close
            else:
                continue  # inside the range, or wick-only break -> no signal

            in_position = True
            pending_signal = {
                "date": date, "side": side,
                "orb_high": orb_high, "orb_low": orb_low,
                "signal_time": bar["Datetime"], "entry_price": entry,
            }

    sig = pd.DataFrame(signals)
    sig.to_csv(cfg["out_csv"], index=False)
    return sig


if __name__ == "__main__":
    sig = generate_signals()
    print(f"Total signals: {len(sig)}")
    print(sig["side"].value_counts())
    print(sig.head(10).to_string())
    print("Date range:", sig["date"].min(), "->", sig["date"].max())
