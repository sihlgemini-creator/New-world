"""
Stock Trading Strategy Backtest + Monthly Portfolio Selection Layer
===================================================================
Two independent layers, combined on a single daily timeline:

PORTFOLIO LAYER (runs on the 5th trading day of every month, at close):
    For every stock in the predefined STOCK_LIST:
        eligible = Close > SMA50 and SMA_Deviation_Pct <= 15
    Rank eligible stocks by SMA deviation DESCENDING, select top
    MAX_PORTFOLIO_STOCKS, allocate ALLOCATION_PER_STOCK to each.
    Only these stocks may take NEW trades until the next rebalance.
    Rebalancing never force-exits an active trade.
    The ranking uses only the rebalance-day close/SMA50 (no look-ahead).

STRATEGY LAYER (runs daily at close):
    signal = (
        close_today > sma50_today
        and volume_today >= avg_volume_15_today * 1.50
        and open_today > close_previous_day
        and ((close_today - sma50_today) / sma50_today) * 100 <= 20
    )

    D     : Signal Day (conditions checked at close)
    D+1   : Entry Day  -> BUY at 10:00 AM (next trading day)
    HOLD  : position stays open until the exit condition triggers
    EXIT  : the ONLY exit condition is Close < SMA50. The first day this
            happens at close, the exit is scheduled and executed at the
            NEXT trading day's open (09:30).

    There is no time-based exit and no separate exit-confirmation step.

EXECUTION PRICE POLICY:
    The strategy requires intraday prices at exactly 10:00 AM (entry) and
    09:30 AM (exit). If an intraday file exists at ./intraday/<SYMBOL>.csv
    (columns: Date, Time, Open, High, Low, Close, Volume), the execution
    price is the CLOSE of the candle stamped 10:00 (entry) or 09:30 (exit).
    Otherwise the trade executes at the daily OPEN of the entry/exit day and
    is flagged execution_mode="OPEN_FALLBACK" so approximations are never
    silent.

POSITION SIZING:
    quantity = floor(ALLOCATION_PER_STOCK / entry_price)
    P&L is per-share price difference multiplied by quantity.

NOTES:
    - "D+1" means the stock's next available trading day from the data
      (weekends/holidays are simply absent rows).
    - A stock is eligible for a new signal only on trading days AFTER its
      previous exit day (no same-day re-entry).
    - The new portfolio selected at the close of the 5th trading day takes
      effect for signals generated at that same close -- both decisions use
      only information available at that close.
    - The first ~50 trading days of the dataset have no SMA50, so the first
      non-empty portfolio appears only once enough history exists.
    - If a position is still open when the dataset ends, it is logged with
      Status=OPEN_AT_DATA_END and its unrealized P&L% at the last close.
"""

import os
import math
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_FILE = "ALL_STOCKS_DAILY_1D_2021_NOW.xlsx"
INTRADAY_DIR = "intraday"          # optional: ./intraday/<SYMBOL>.csv
ENTRY_TIME = "10:00"
EXIT_TIME = "09:30"

# Predefined universe -- edit this list only. Do NOT scan other symbols.
STOCK_LIST = [
    "INFY",
    "ADANIPOWER",
    "JSWSTEEL",
    "ASIANPAINT",
    "HINDALCO",
    "EICHERMOT",
    "SOLARINDS",
    "PIDILITIND",
    "SIEMENS_ENERGY",
    "APOLLOHOSP",
    "BILLIONBRAINS",
    "OFSS",
]

# Strategy parameters (unchanged)
SMA_PERIOD = 50
VOLUME_AVG_PERIOD = 15
VOLUME_MULTIPLIER = 1.50
MAX_SMA_DEVIATION_PCT = 20.0

# Portfolio layer parameters
TOTAL_CAPITAL = 100000
MAX_PORTFOLIO_STOCKS = 5
ALLOCATION_PER_STOCK = 20000
PORTFOLIO_MAX_DEVIATION_PCT = 15.0
REBALANCE_TRADING_DAY = 5        # 5th trading day of every month


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_daily(symbol: str) -> pd.DataFrame:
    df = pd.read_excel(DATA_FILE, sheet_name=symbol)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["Open", "High", "Low", "Close"]).reset_index(drop=True)


def load_intraday(symbol: str) -> pd.DataFrame | None:
    """Return intraday bars for a symbol, or None if unavailable."""
    path = os.path.join(INTRADAY_DIR, f"{symbol}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    df["Time"] = df["Time"].astype(str).str.strip().str[:5]
    return df


def intraday_price(intra: pd.DataFrame | None, date, hhmm: str):
    """Close of the intraday candle stamped hhmm on `date`, or None."""
    if intra is None:
        return None
    day = intra[intra["Date"] == pd.Timestamp(date).normalize()]
    bar = day[day["Time"] == hhmm]
    if bar.empty:
        return None
    return float(bar["Close"].iloc[0])


# ---------------------------------------------------------------------------
# Indicators & signal (strategy layer, unchanged)
# ---------------------------------------------------------------------------

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["SMA50"] = df["Close"].rolling(SMA_PERIOD).mean()
    df["AvgVol15"] = df["Volume"].rolling(VOLUME_AVG_PERIOD).mean()
    df["PrevOpen"] = df["Open"].shift(1)
    df["PrevClose"] = df["Close"].shift(1)
    df["SMA_DevPct"] = (df["Close"] - df["SMA50"]) / df["SMA50"] * 100
    df["VolRatio"] = df["Volume"] / df["AvgVol15"]
    return df


def is_signal(row: pd.Series) -> bool:
    """Core signal -- exactly as specified. Uses only data available at close of D."""
    if pd.isna(row["SMA50"]) or pd.isna(row["AvgVol15"]):
        return False
    if pd.isna(row["PrevClose"]):
        return False
    return (
        row["Close"] > row["SMA50"]
        and row["Volume"] >= row["AvgVol15"] * VOLUME_MULTIPLIER
        and row["Open"] > row["PrevClose"]             # today's open > yesterday's close
        and ((row["Close"] - row["SMA50"]) / row["SMA50"]) * 100 <= MAX_SMA_DEVIATION_PCT
    )


# ---------------------------------------------------------------------------
# Calendar helpers
# ---------------------------------------------------------------------------

def build_master_calendar(data: dict[str, pd.DataFrame]) -> list[pd.Timestamp]:
    """Union of all trading dates across the universe (the exchange calendar
    as observed in the data)."""
    dates = set()
    for df in data.values():
        dates.update(df["Date"])
    return sorted(dates)


def rebalance_dates(calendar: list[pd.Timestamp]) -> set[pd.Timestamp]:
    """The 5th available trading day of every month (not calendar day 5)."""
    result = set()
    i = 0
    while i < len(calendar):
        month_dates = [d for d in calendar if (d.year, d.month) == (calendar[i].year, calendar[i].month)]
        if len(month_dates) >= REBALANCE_TRADING_DAY:
            result.add(month_dates[REBALANCE_TRADING_DAY - 1])
        i += len(month_dates)
    return result


# ---------------------------------------------------------------------------
# Portfolio layer
# ---------------------------------------------------------------------------

def do_rebalance(date: pd.Timestamp, data, loc, portfolio: set[str],
                 rebalance_log: list[dict]) -> set[str]:
    """Rank the universe on the rebalance-day close and select the new
    portfolio. Returns the new portfolio set and appends log records."""
    rows = []
    for sym in STOCK_LIST:
        if date not in loc[sym]:
            continue
        r = data[sym].iloc[loc[sym][date]]
        close, sma50, dev = r["Close"], r["SMA50"], r["SMA_DevPct"]
        if pd.isna(sma50):
            eligible = False
        else:
            eligible = close > sma50 and dev <= PORTFOLIO_MAX_DEVIATION_PCT
        rows.append({"Stock": sym, "Close": close, "SMA50": sma50,
                     "DevPct": dev, "Eligible": eligible})

    ranked = sorted((r for r in rows if r["Eligible"]),
                    key=lambda r: r["DevPct"], reverse=True)
    for rank, r in enumerate(ranked, start=1):
        r["Rank"] = rank
    rank_of = {r["Stock"]: r["Rank"] for r in ranked}
    new_portfolio = {r["Stock"] for r in ranked[:MAX_PORTFOLIO_STOCKS]}

    for r in rows:
        in_new = r["Stock"] in new_portfolio
        in_old = r["Stock"] in portfolio
        if in_new and in_old:
            action = "KEEP"
        elif in_new:
            action = "ADD"
        elif in_old:
            action = "REMOVE"
        elif r["Eligible"]:
            action = "NO_CHANGE"       # eligible but beyond top-N
        else:
            action = "NOT_ELIGIBLE"
        rebalance_log.append({
            "Rebalance_Date": date.date(),
            "Stock": r["Stock"],
            "Close": round(float(r["Close"]), 2) if pd.notna(r["Close"]) else None,
            "SMA50": round(float(r["SMA50"]), 2) if pd.notna(r["SMA50"]) else None,
            "SMA_DevPct": round(float(r["DevPct"]), 2) if pd.notna(r["DevPct"]) else None,
            "Eligible": "YES" if r["Eligible"] else "NO",
            "Previous_Portfolio": "YES" if in_old else "NO",
            "New_Portfolio": "YES" if in_new else "NO",
            "Rank": rank_of.get(r["Stock"], "-"),
            "Action": action,
            "Allocation": ALLOCATION_PER_STOCK if in_new else 0,
        })

    # --- status print ---
    print("=" * 50)
    print("PORTFOLIO REBALANCE")
    print(f"Date: {date.date()}")
    print("=" * 50)
    print(f"Total Capital: Rs.{TOTAL_CAPITAL:,}")
    print(f"Maximum Stocks: {MAX_PORTFOLIO_STOCKS}")
    print(f"Allocation/Stock: Rs.{ALLOCATION_PER_STOCK:,}")
    print()
    print("Eligible Ranking:")
    for r in ranked:
        print(f"{r['Rank']}. {r['Stock']:<15} {r['DevPct']:6.2f}%")
    if not ranked:
        print("  (none eligible)")
    print()
    print("New Portfolio:")
    for r in ranked[:MAX_PORTFOLIO_STOCKS]:
        print(f"  {r['Stock']}")
    removed = sorted(portfolio - new_portfolio)
    added = sorted(new_portfolio - portfolio)
    print()
    print("Removed:", ", ".join(removed) if removed else "(none)")
    print("Added:", ", ".join(added) if added else "(none)")
    print()
    return new_portfolio


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

def backtest():
    data = {sym: add_indicators(load_daily(sym)) for sym in STOCK_LIST}
    loc = {sym: {d: i for i, d in enumerate(df["Date"])} for sym, df in data.items()}
    stock_dates = {sym: df["Date"].tolist() for sym, df in data.items()}
    intra = {sym: load_intraday(sym) for sym in STOCK_LIST}

    calendar = build_master_calendar(data)
    rebal_dates = rebalance_dates(calendar)

    portfolio: set[str] = set()
    active: dict[str, dict] = {}
    blocked_until: dict[str, pd.Timestamp | None] = {sym: None for sym in STOCK_LIST}
    trades: list[dict] = []
    rebalance_log: list[dict] = []
    skipped_not_in_portfolio = 0

    def next_trading_day(sym: str, after: pd.Timestamp):
        import bisect
        ds = stock_dates[sym]
        i = bisect.bisect_right(ds, after)
        return ds[i] if i < len(ds) else None

    for d in calendar:
        # --- 1. Scheduled exits at today's open (09:30) ---
        for sym in list(active):
            t = active[sym]
            if t["exit_date"] != d:
                continue
            row = data[sym].iloc[loc[sym][d]]
            px = intraday_price(intra[sym], d, EXIT_TIME)
            mode = "INTRADAY"
            if px is None:
                px = float(row["Open"])
                mode = "OPEN_FALLBACK"
            t["Exit_Price"] = round(px, 2)
            if mode == "OPEN_FALLBACK":
                t["Exit_Time"] = f"{EXIT_TIME} (open fallback)"
                t["execution_mode"] = "OPEN_FALLBACK"
            t["Exit_Reason"] = "CLOSE_BELOW_SMA50"
            t["Days_Held"] = (d - pd.Timestamp(t["Entry_Date"])).days
            t["P&L"] = round((px - t["Entry_Price"]) * t["Quantity"], 2)
            t["P&L_%"] = round((px - t["Entry_Price"]) / t["Entry_Price"] * 100, 2)
            trades.append(t)
            blocked_until[sym] = d
            del active[sym]

        # --- 2. Monthly rebalance at close of the 5th trading day ---
        if d in rebal_dates:
            portfolio = do_rebalance(d, data, loc, portfolio, rebalance_log)

        # --- 3. Signal checks at close (strategy layer) ---
        for sym in STOCK_LIST:
            if sym in active:
                continue
            if blocked_until[sym] is not None and d <= blocked_until[sym]:
                continue
            if d not in loc[sym]:
                continue
            row = data[sym].iloc[loc[sym][d]]
            if not is_signal(row):
                continue
            if sym not in portfolio:
                skipped_not_in_portfolio += 1
                continue

            entry_date = next_trading_day(sym, d)
            trade = {
                "Stock": sym,
                "Signal_Date": d.date(),
                "Signal_Close": round(float(row["Close"]), 2),
                "SMA50": round(float(row["SMA50"]), 2),
                "AvgVol15": round(float(row["AvgVol15"]), 0),
                "Signal_Volume": int(row["Volume"]),
                "Volume_Ratio": round(float(row["VolRatio"]), 2),
                "SMA_DevPct": round(float(row["SMA_DevPct"]), 2),
                "Prev_Open": round(float(row["PrevOpen"]), 2),
                "Prev_Close": round(float(row["PrevClose"]), 2),
                "Entry_Date": entry_date.date() if entry_date is not None else "INSUFFICIENT_DATA",
                "Entry_Time": ENTRY_TIME,
                "Entry_Price": None,
                "Quantity": None,
                "Invested": None,
                "Exit_Date": None,
                "Exit_Time": EXIT_TIME,
                "Exit_Price": None,
                "Exit_Reason": None,
                "Days_Held": None,
                "P&L": None,
                "P&L_%": None,
                "Status": "EXECUTED",
                "execution_mode": "INTRADAY",
                "exit_date": None,
            }

            if entry_date is None:
                trade["Status"] = "NOT_EXECUTED_NO_ENTRY_DAY"
                trade.pop("exit_date", None)
                trades.append(trade)
                continue

            # Entry at 10:00 on D+1
            entry_row = data[sym].iloc[loc[sym][entry_date]]
            px = intraday_price(intra[sym], entry_date, ENTRY_TIME)
            if px is None:
                px = float(entry_row["Open"])
                trade["Entry_Time"] = f"{ENTRY_TIME} (open fallback)"
                trade["execution_mode"] = "OPEN_FALLBACK"
            qty = math.floor(ALLOCATION_PER_STOCK / px)
            if qty <= 0:
                trade["Status"] = "NOT_EXECUTED_ZERO_QUANTITY"
                trade.pop("exit_date", None)
                trades.append(trade)
                continue
            trade["Entry_Price"] = round(px, 2)
            trade["Quantity"] = qty
            trade["Invested"] = round(px * qty, 2)
            active[sym] = trade

        # --- 4. Exit check at close: ONLY exit condition is Close < SMA50 ---
        for sym in list(active):
            t = active[sym]
            if t["exit_date"] is not None:
                continue
            if d <= pd.Timestamp(t["Signal_Date"]):
                continue  # position not entered yet (entry is at D+1 10:00)
            row = data[sym].iloc[loc[sym][d]]
            if pd.isna(row["SMA50"]):
                continue
            if row["Close"] >= row["SMA50"]:
                continue
            # Close crossed below SMA50 -> exit at next trading day's open
            xd = next_trading_day(sym, d)
            if xd is None:
                t["Status"] = "OPEN_AT_DATA_END"
                t["Last_Close"] = round(float(row["Close"]), 2)
                t["Days_Held"] = (d - pd.Timestamp(t["Entry_Date"])).days
                t["P&L_%"] = round((row["Close"] - t["Entry_Price"]) / t["Entry_Price"] * 100, 2)
                trades.append(t)
                blocked_until[sym] = d
                del active[sym]
            else:
                t["exit_date"] = xd
                t["Exit_Date"] = xd.date()

    # Any position still open at the end of the dataset: log it, don't drop it
    for sym, t in active.items():
        last = data[sym].iloc[-1]
        t["Status"] = "OPEN_AT_DATA_END"
        t["Last_Close"] = round(float(last["Close"]), 2)
        t["Days_Held"] = (data[sym]["Date"].iloc[-1] - pd.Timestamp(t["Entry_Date"])).days
        t["P&L_%"] = round((last["Close"] - t["Entry_Price"]) / t["Entry_Price"] * 100, 2)

    trades.extend(active.values())
    for t in trades:
        t.pop("exit_date", None)
    return trades, rebalance_log, skipped_not_in_portfolio


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

SUMMARY_COLS = [
    "Stock", "Signal_Date", "Signal_Close", "SMA50", "AvgVol15",
    "Signal_Volume", "Volume_Ratio", "SMA_DevPct",
    "Prev_Open", "Prev_Close",
    "Entry_Date", "Entry_Time", "Entry_Price", "Quantity", "Invested",
    "Exit_Date", "Exit_Time", "Exit_Price", "Exit_Reason", "Days_Held",
    "P&L", "P&L_%", "Status",
]


def max_drawdown(pnls: list[float]) -> float:
    """Max peak-to-trough decline of the cumulative P&L curve (in Rs.)."""
    equity = np.cumsum(pnls)
    peaks = np.maximum.accumulate(equity)
    return float(np.max(peaks - equity)) if len(equity) else 0.0


def summarize(trades_df: pd.DataFrame, skipped: int, summary_file: str) -> None:
    executed = trades_df[trades_df["Status"] == "EXECUTED"].copy()
    print("=" * 70)
    print("BACKTEST SUMMARY (portfolio layer active: top-5 of universe,")
    print(f"Rs.{ALLOCATION_PER_STOCK:,} per stock, monthly rebalance)")
    print("=" * 70)
    if executed.empty:
        print("No executed trades.")
        return

    wins = executed[executed["P&L"] > 0]
    losses = executed[executed["P&L"] <= 0]
    gross_profit = wins["P&L"].sum()
    gross_loss = abs(losses["P&L"].sum())
    ordered = executed.sort_values(["Exit_Date", "Stock"])
    print(f"Total Trades        : {len(executed)}")
    print(f"Winning Trades      : {len(wins)}")
    print(f"Losing Trades       : {len(losses)}")
    print(f"Win Rate            : {len(wins) / len(executed) * 100:.2f}%")
    print(f"Total P&L           : Rs.{executed['P&L'].sum():,.2f}"
          f"  ({executed['P&L'].sum() / TOTAL_CAPITAL * 100:.2f}% of Rs.{TOTAL_CAPITAL:,} capital)")
    print(f"Average Trade P&L   : Rs.{executed['P&L'].mean():,.2f}")
    print(f"Average Winner      : Rs.{wins['P&L'].mean() if len(wins) else 0:,.2f}")
    print(f"Average Loser       : Rs.{losses['P&L'].mean() if len(losses) else 0:,.2f}")
    print(f"Profit Factor       : {gross_profit / gross_loss if gross_loss > 0 else float('inf'):.2f}")
    print(f"Maximum Drawdown    : Rs.{max_drawdown(ordered['P&L'].tolist()):,.2f}")
    print(f"Capital Deployed    : max Rs.{executed['Invested'].max():,.0f} per trade")
    print()
    print(f"Signals skipped (stock not in active portfolio): {skipped}")
    print()

    print("STOCK-WISE PERFORMANCE")
    print("-" * 70)
    rows = []
    for stock, grp in executed.groupby("Stock"):
        w = grp[grp["P&L"] > 0]
        l = grp[grp["P&L"] <= 0]
        rows.append({
            "Stock": stock,
            "Trades": len(grp),
            "Wins": len(w),
            "Losses": len(l),
            "WinRate%": round(len(w) / len(grp) * 100, 2),
            "TotalP&L": round(grp["P&L"].sum(), 2),
        })
    stock_summary = pd.DataFrame(rows).sort_values("Stock")
    print(stock_summary.to_string(index=False))
    stock_summary.to_csv(summary_file, index=False)

    not_exec = trades_df[trades_df["Status"] != "EXECUTED"]
    if not not_exec.empty:
        print()
        print(f"Note: {len(not_exec)} signal(s) could not be executed:")
        print(not_exec[["Stock", "Signal_Date", "Status"]].to_string(index=False))


def main() -> None:
    from datetime import datetime
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trades_file = f"trades_log_{stamp}.csv"
    rebal_file = f"rebalance_log_{stamp}.csv"
    summary_file = f"stock_summary_{stamp}.csv"

    trades, rebalance_log, skipped = backtest()

    rebal_df = pd.DataFrame(rebalance_log)
    rebal_df.to_csv(rebal_file, index=False)

    if not trades:
        print("No signals generated.")
        return
    trades_df = pd.DataFrame(trades)
    trades_df = trades_df[SUMMARY_COLS + [c for c in trades_df.columns if c not in SUMMARY_COLS]]
    trades_df.to_csv(trades_file, index=False)
    print(f"Trade log written to {trades_file} ({len(trades_df)} signal(s))")
    print(f"Rebalance log written to {rebal_file} ({rebal_df['Rebalance_Date'].nunique()} rebalances)\n")
    summarize(trades_df, skipped, summary_file)


if __name__ == "__main__":
    main()
