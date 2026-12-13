"""Backtest engine for RSI Strategy 2 (15m trend filter + 3m entry/exit).

Run:  python -m rsi_strategy2.backtest [--config rsi_strategy2/config.yaml]

Alignment rule (no look-ahead): a 3m signal generated at the close of the 3m
candle labelled T (close time T + 3min) may use only 15m candles whose close
time (label + 15min) is <= T + 3min. Unfinished candles are never used.
Default execution: next 3m candle's open.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import yaml

from .rsi import wilder_rsi
from .strategy import Position, RSI2Strategy, Signal, StrategyConfig


@dataclass
class BacktestConfig:
    data_3m: str
    data_15m: str
    datetime_col: str = "Datetime"
    candle_minutes_3m: int = 3
    candle_minutes_15m: int = 15
    slippage_points: float = 0.5
    brokerage_per_trade: float = 40.0
    execution: str = "next_open"
    output_dir: str = "rsi_strategy2/output"
    strategy: StrategyConfig = None


def load_config(path: str) -> BacktestConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    strat = StrategyConfig(
        trend_rsi_length=raw["trend_rsi_length"],
        entry_rsi_length=raw["entry_rsi_length"],
        trend_long_threshold=float(raw["trend_long_threshold"]),
        trend_short_threshold=float(raw["trend_short_threshold"]),
        long_entry_threshold=float(raw["long_entry_threshold"]),
        short_entry_threshold=float(raw["short_entry_threshold"]),
        long_exit_threshold=float(raw["long_exit_threshold"]),
        short_exit_threshold=float(raw["short_exit_threshold"]),
        allow_reversal=bool(raw.get("allow_reversal", False)),
        alternate_directions=bool(raw.get("alternate_directions", False)),
    )
    return BacktestConfig(
        data_3m=raw["data_3m"],
        data_15m=raw["data_15m"],
        datetime_col=raw.get("datetime_col", "Datetime"),
        candle_minutes_3m=int(raw.get("candle_minutes_3m", 3)),
        candle_minutes_15m=int(raw.get("candle_minutes_15m", 15)),
        slippage_points=float(raw.get("slippage_points", 0.5)),
        brokerage_per_trade=float(raw.get("brokerage_per_trade", 40.0)),
        execution=raw.get("execution", "next_open"),
        output_dir=raw.get("output_dir", "rsi_strategy2/output"),
        strategy=strat,
    )


def load_ohlc(path: str, datetime_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[datetime_col] = pd.to_datetime(df[datetime_col])
    df = df.rename(columns={datetime_col: "Datetime"})
    df = df.sort_values("Datetime").drop_duplicates("Datetime").reset_index(drop=True)
    return df[["Datetime", "Open", "High", "Low", "Close", "Volume"]]


def prepare_data(cfg: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (df3m, df15m) with RSI and close-time columns added."""
    df3 = load_ohlc(cfg.data_3m, cfg.datetime_col)
    df15 = load_ohlc(cfg.data_15m, cfg.datetime_col)
    df3["rsi_3m"] = wilder_rsi(df3["Close"], cfg.strategy.entry_rsi_length)
    df15["rsi_15m"] = wilder_rsi(df15["Close"], cfg.strategy.trend_rsi_length)
    df3["close_time"] = df3["Datetime"] + pd.Timedelta(minutes=cfg.candle_minutes_3m)
    df15["close_time"] = df15["Datetime"] + pd.Timedelta(minutes=cfg.candle_minutes_15m)
    return df3, df15


def align_trend_rsi(df3: pd.DataFrame, df15: pd.DataFrame) -> pd.DataFrame:
    """Attach to each 3m candle the latest 15m RSI whose candle is fully
    closed at the 3m candle's close time (15m close_time <= 3m close_time)."""
    close15 = df15["close_time"].values
    out = df3.copy()
    idx = pd.Series(close15).searchsorted(out["close_time"], side="right") - 1
    trend_ts = df15["Datetime"].values
    rsi15 = df15["rsi_15m"].values
    trend_label = []
    trend_val = []
    for i in idx:
        if i < 0:
            trend_label.append(pd.NaT)
            trend_val.append(float("nan"))
        else:
            trend_label.append(trend_ts[i])
            trend_val.append(rsi15[i])
    out["trend_15m_label"] = trend_label
    out["rsi_15m_confirmed"] = trend_val
    return out


def run_backtest(cfg: BacktestConfig):
    df3, df15 = prepare_data(cfg)
    df = align_trend_rsi(df3, df15)

    strat = RSI2Strategy(cfg.strategy)
    trades = []
    debug_rows = []
    open_trade: Optional[dict] = None
    pending_fill: Optional[dict] = None  # signal at prev close -> fill this open

    n = len(df)
    for i in range(n):
        row = df.iloc[i]

        # 1) Fill any pending order at this candle's open (next_open model)
        if pending_fill is not None:
            price = row["Open"]
            slip = cfg.slippage_points
            if pending_fill["kind"] == "entry":
                side = pending_fill["direction"]
                fill = price + slip if side == "LONG" else price - slip
                open_trade = {
                    "direction": side,
                    "signal_ts": pending_fill["signal_ts"],
                    "entry_ts": row["Datetime"],
                    "entry_price": fill,
                    "rsi15_entry": pending_fill["rsi15"],
                    "rsi3_entry": pending_fill["rsi3"],
                }
            else:  # exit
                side = open_trade["direction"]
                fill = price - slip if side == "LONG" else price + slip
                _close_trade(open_trade, fill, row["Datetime"],
                             pending_fill["signal_ts"], pending_fill["rsi3"],
                             pending_fill["exit_reason"], cfg, trades)
                open_trade = None
            pending_fill = None

        # 2) Evaluate this candle only once it has CLOSED. Signals become
        #    pending fills for the next candle's open.
        rsi3 = row["rsi_3m"]
        rsi15 = row["rsi_15m_confirmed"]
        rsi3_arg = None if pd.isna(rsi3) else float(rsi3)
        rsi15_arg = None if pd.isna(rsi15) else float(rsi15)
        dec = strat.on_3m_close(rsi3_arg, rsi15_arg)

        if dec.signal in (Signal.LONG_ENTRY, Signal.SHORT_ENTRY):
            pending_fill = {
                "kind": "entry",
                "direction": "LONG" if dec.signal is Signal.LONG_ENTRY else "SHORT",
                "signal_ts": row["close_time"],
                "rsi15": rsi15_arg,
                "rsi3": rsi3_arg,
            }
        elif dec.signal in (Signal.LONG_EXIT, Signal.SHORT_EXIT) and open_trade is not None:
            exit_reason = (
                "RSI_EXIT_BELOW_50" if dec.signal is Signal.LONG_EXIT
                else "RSI_EXIT_ABOVE_50"
            )
            pending_fill = {
                "kind": "exit",
                "signal_ts": row["close_time"],
                "rsi3": rsi3_arg,
                "exit_reason": exit_reason,
            }
            # Strategy state is already FLAT; trade closes on the fill above.

        debug_rows.append({
            "timestamp": row["Datetime"],
            "close_time": row["close_time"],
            "close": row["Close"],
            "confirmed_15m_candle": row["trend_15m_label"],
            "rsi_15m_9": rsi15_arg,
            "rsi_3m_14": rsi3_arg,
            "position": dec.position_before.value,
            "long_trend_ok": dec.long_trend_ok,
            "short_trend_ok": dec.short_trend_ok,
            "long_entry_ok": dec.long_entry_ok,
            "short_entry_ok": dec.short_entry_ok,
            "long_exit_ok": dec.long_exit_ok,
            "short_exit_ok": dec.short_exit_ok,
            "signal": dec.signal.value,
            "reason": dec.reason,
        })

    # Force-close any still-open trade at the final close (marked separately)
    if open_trade is not None:
        last = df.iloc[-1]
        side = open_trade["direction"]
        fill = last["Close"] - cfg.slippage_points if side == "LONG" else last["Close"] + cfg.slippage_points
        _close_trade(open_trade, fill, last["Datetime"], last["close_time"],
                     None if pd.isna(last["rsi_3m"]) else float(last["rsi_3m"]),
                     "END_OF_DATA", cfg, trades)

    ledger = pd.DataFrame(trades)
    debug = pd.DataFrame(debug_rows)
    return ledger, debug


def _close_trade(open_trade, exit_price, exit_ts, exit_signal_ts, rsi3_exit,
                 exit_reason, cfg, trades):
    side = open_trade["direction"]
    if side == "LONG":
        gross = exit_price - open_trade["entry_price"]
    else:
        gross = open_trade["entry_price"] - exit_price
    costs = cfg.brokerage_per_trade  # slippage already in fill prices
    net = gross - costs
    trades.append({
        "trade_id": len(trades) + 1,
        "direction": side,
        "signal_ts": open_trade["signal_ts"],
        "entry_ts": open_trade["entry_ts"],
        "entry_price": round(open_trade["entry_price"], 2),
        "exit_signal_ts": exit_signal_ts,
        "exit_ts": exit_ts,
        "exit_price": round(exit_price, 2),
        "rsi_15m_at_entry": open_trade["rsi15_entry"],
        "rsi_3m_at_entry": open_trade["rsi3_entry"],
        "rsi_3m_at_exit": rsi3_exit,
        "gross_pnl": round(gross, 2),
        "trading_costs": round(costs, 2),
        "net_pnl": round(net, 2),
        "holding_duration": exit_ts - open_trade["entry_ts"],
        "exit_reason": exit_reason,
    })


def performance_summary(ledger: pd.DataFrame) -> str:
    if ledger.empty:
        return "No trades generated."
    total = len(ledger)
    longs = ledger[ledger["direction"] == "LONG"]
    shorts = ledger[ledger["direction"] == "SHORT"]
    wins = ledger[ledger["net_pnl"] > 0]
    losses = ledger[ledger["net_pnl"] <= 0]
    gross_profit = wins["net_pnl"].sum()
    gross_loss = losses["net_pnl"].sum()
    net = ledger["net_pnl"].sum()
    cum = ledger["net_pnl"].cumsum()
    peak = cum.cummax()
    max_dd = (peak - cum).max() if total else 0.0
    avg_win = wins["net_pnl"].mean() if len(wins) else 0.0
    avg_loss = losses["net_pnl"].mean() if len(losses) else 0.0
    rr = abs(avg_win / avg_loss) if avg_loss else float("inf")
    pf = gross_profit / abs(gross_loss) if gross_loss else float("inf")
    avg_hold = ledger["holding_duration"].mean()

    def side_stats(df):
        if df.empty:
            return "    (no trades)"
        w = df[df["net_pnl"] > 0]
        return (
            f"    trades={len(df)}, win_rate={len(w)/len(df)*100:.1f}%, "
            f"net_pnl={df['net_pnl'].sum():.2f}"
        )

    lines = [
        "RSI Strategy 2 — Performance Summary",
        "=" * 45,
        f"Total trades:            {total}",
        f"Long trades:             {len(longs)}",
        f"Short trades:            {len(shorts)}",
        f"Winning trades:          {len(wins)}",
        f"Losing trades:           {len(losses)}",
        f"Win rate:                {len(wins)/total*100:.2f}%",
        f"Gross profit:            {gross_profit:.2f}",
        f"Gross loss:              {gross_loss:.2f}",
        f"Net profit:              {net:.2f}",
        f"Avg profit per trade:    {net/total:.2f}",
        f"Avg winning trade:       {avg_win:.2f}",
        f"Avg losing trade:        {avg_loss:.2f}",
        f"Risk-reward ratio:       {rr:.2f}",
        f"Profit factor:           {pf:.2f}",
        f"Max drawdown:            {max_dd:.2f}",
        f"Avg holding duration:    {avg_hold}",
        "Long-side performance:",
        side_stats(longs),
        "Short-side performance:",
        side_stats(shorts),
        "",
        "Exit reasons:",
    ]
    lines += [f"  {k}: {v}" for k, v in ledger["exit_reason"].value_counts().items()]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="RSI Strategy 2 backtest")
    ap.add_argument("--config", default="rsi_strategy2/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    ledger, debug = run_backtest(cfg)
    os.makedirs(cfg.output_dir, exist_ok=True)
    ledger_csv = os.path.join(cfg.output_dir, "trade_ledger.csv")
    ledger_xlsx = os.path.join(cfg.output_dir, "trade_ledger.xlsx")
    debug_csv = os.path.join(cfg.output_dir, "debug_log.csv")
    summary_txt = os.path.join(cfg.output_dir, "performance_summary.txt")

    ledger.to_csv(ledger_csv, index=False)
    debug.to_csv(debug_csv, index=False)
    summary = performance_summary(ledger)
    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    try:
        ledger.to_excel(ledger_xlsx, index=False)
    except ImportError:
        pass  # openpyxl optional
    print(summary)
    print(f"\nOutputs written to {cfg.output_dir}/")


if __name__ == "__main__":
    main()
