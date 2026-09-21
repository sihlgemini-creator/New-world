"""Run the complete Momentify ETF strategy reproduction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from momentify_etf_strategy.analytics.comparison import build_comparison_table
from momentify_etf_strategy.analytics.metrics import (
    calculate_cagr,
    calculate_calmar,
    calculate_drawdown_series,
    calculate_max_drawdown,
    calculate_nifty_cagr,
    calculate_sharpe,
    calculate_sortino,
    calculate_total_return,
    calculate_win_rate,
)
from momentify_etf_strategy.analytics.performance import (
    build_equity_curve,
    calculate_daily_returns,
    calculate_monthly_returns,
    calculate_annual_returns,
)
from momentify_etf_strategy.config import StrategyConfig, get_config
from momentify_etf_strategy.data.dhan_provider import load_ohlcv_long
from momentify_etf_strategy.data.nse_provider import fetch_nifty_ohlcv, get_nifty_close
from momentify_etf_strategy.data.universe import build_universe
from momentify_etf_strategy.engine.backtest import BacktestEngine
from momentify_etf_strategy.reports.equity_report import save_portfolio_daily
from momentify_etf_strategy.reports.trade_report import save_trades
from momentify_etf_strategy.reports.validation_report import (
    save_momentify_comparison,
    save_performance_summary,
)
from momentify_etf_strategy.storage.duckdb import DuckDBStore


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_output(config: StrategyConfig) -> Path:
    """Convert relative config OUTPUT_DIR to absolute project-root path."""
    out = Path(config.OUTPUT_DIR)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    return out


def _build_panels(ohlcv: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build wide open/high/close panels from long OHLCV data."""
    close_panel = ohlcv.pivot(index="date", columns="symbol", values="close").sort_index()
    open_panel = ohlcv.pivot(index="date", columns="symbol", values="open").sort_index()
    high_panel = ohlcv.pivot(index="date", columns="symbol", values="high").sort_index()
    return open_panel, high_panel, close_panel


def _fetch_nifty(config: StrategyConfig, output_dir: Path) -> pd.DataFrame:
    """Fetch NIFTY OHLCV, falling back to NIFTYBEES close proxy if needed."""
    cache_path = output_dir / "nifty_ohlcv.parquet"
    try:
        return fetch_nifty_ohlcv(
            start=config.WARMUP_START,
            end=config.END_DATE,
            cache_path=cache_path,
        )
    except Exception as exc:  # pragma: no cover - fallback path
        print(f"NIFTY yfinance download failed ({exc}); falling back to NIFTYBEES proxy.")
        ohlcv = load_ohlcv_long(config.DATA_DIR)
        niftybees = ohlcv[ohlcv["symbol"] == "NIFTYBEES"].copy()
        if niftybees.empty:
            raise RuntimeError("NIFTYBEES proxy also unavailable for market filter.")
        # Rename symbol column to mimic NIFTY index data.
        niftybees["symbol"] = "NIFTY"
        return niftybees[["date", "open", "high", "low", "close", "volume"]]


def _save_config_json(config: StrategyConfig, output_dir: Path) -> None:
    """Persist strategy config as JSON."""
    path = output_dir / "strategy_config.json"
    record: dict[str, Any] = {}
    for key, value in config.__dict__.items():
        if isinstance(value, (str, int, float, bool, list, dict, type(None))):
            record[key] = value
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")


def _plot_equity_curve(equity: pd.Series, output_dir: Path) -> None:
    """Save equity curve PNG."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(equity.index, equity.values)
    ax.set_title("Equity Curve")
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity")
    fig.tight_layout()
    fig.savefig(output_dir / "equity_curve.png", dpi=150)
    plt.close(fig)


def _plot_drawdown_curve(drawdown: pd.Series, output_dir: Path) -> None:
    """Save drawdown curve PNG."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.fill_between(drawdown.index, drawdown.values * 100, 0, color="red", alpha=0.4)
    ax.set_title("Drawdown Curve")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown %")
    fig.tight_layout()
    fig.savefig(output_dir / "drawdown_curve.png", dpi=150)
    plt.close(fig)


def run(config: StrategyConfig | None = None) -> dict[str, Any]:
    """Load data, run backtest, save outputs, and return metrics."""
    if config is None:
        config = get_config()

    output_dir = _resolve_output(config)
    data_dir = Path(config.DATA_DIR)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    # 1. Build universe.
    security_map_path = data_dir / "dhan_etf_security_map.json"
    universe = build_universe(data_dir, security_map_path)
    universe.save(output_dir / "ETF_UNIVERSE.csv")

    # 2. Load ETF data and build panels.
    ohlcv_long = load_ohlcv_long(data_dir)
    ohlcv_long["date"] = pd.to_datetime(ohlcv_long["date"]).dt.normalize()
    ohlcv_long.to_parquet(output_dir / "ETF_DAILY.parquet", index=False)
    open_panel, high_panel, close_panel = _build_panels(ohlcv_long)

    # 3. Load NIFTY data.
    nifty_ohlcv = _fetch_nifty(config, output_dir)
    nifty_ohlcv["date"] = pd.to_datetime(nifty_ohlcv["date"]).dt.tz_localize(None).dt.normalize()
    nifty_ohlcv.to_csv(output_dir / "NIFTY_DAILY.csv", index=False)
    nifty_close = get_nifty_close(nifty_ohlcv)

    # 4. Save config.
    _save_config_json(config, output_dir)

    # 5. Run backtest.
    engine = BacktestEngine(
        config=config,
        ohlcv_long=ohlcv_long,
        close_panel=close_panel,
        open_panel=open_panel,
        high_panel=high_panel,
        nifty_close=nifty_close,
        universe=universe,
    )
    account = engine.run()

    # 6. Build reports.
    trades_df = save_trades(account, output_dir / "trades.csv")
    ledger_df = save_portfolio_daily(account, output_dir / "portfolio_daily.csv")

    # 6b. Persist core tables to DuckDB.
    with DuckDBStore(output_dir / "momentify.duckdb") as store:
        store.register("ETF_DAILY", ohlcv_long)
        store.register("NIFTY_DAILY", nifty_ohlcv)
        store.register("ETF_UNIVERSE", universe.df)
        store.register("TRADES", trades_df)
        store.register("PORTFOLIO_DAILY", ledger_df)

    # 7. Analytics.
    equity = build_equity_curve(ledger_df)
    equity = equity[equity.index >= pd.to_datetime(config.OFFICIAL_BACKTEST_START)]
    daily_returns = calculate_daily_returns(equity)

    cagr = calculate_cagr(equity)
    total_return = calculate_total_return(equity)
    max_dd = calculate_max_drawdown(equity)
    sharpe = calculate_sharpe(daily_returns)
    sortino = calculate_sortino(daily_returns)
    calmar = calculate_calmar(cagr, max_dd)
    mar = calmar
    win_rate = calculate_win_rate(trades_df)

    # Nifty CAGR over same period.
    nifty_slice = nifty_close[
        (nifty_close.index >= equity.index.min()) & (nifty_close.index <= equity.index.max())
    ]
    nifty_cagr = calculate_nifty_cagr(nifty_slice)

    metrics = {
        "CAGR": cagr * 100 if not np.isnan(cagr) else None,
        "MAX_DRAWDOWN": max_dd * 100 if not np.isnan(max_dd) else None,
        "WIN_RATE": win_rate * 100 if not np.isnan(win_rate) else None,
        "SHARPE": sharpe if not np.isnan(sharpe) else None,
        "SORTINO": sortino if not np.isnan(sortino) else None,
        "CALMAR": mar if not np.isnan(mar) else None,
        "MAR": mar if not np.isnan(mar) else None,
        "NIFTY_CAGR": nifty_cagr * 100 if not np.isnan(nifty_cagr) else None,
        "TOTAL_RETURN": total_return * 100 if not np.isnan(total_return) else None,
        "TRADES": len(account.trades),
    }

    save_performance_summary(metrics, output_dir / "performance_summary.csv")
    comparison = build_comparison_table(metrics, config)
    save_momentify_comparison(comparison, output_dir / "momentify_vs_python.csv")

    # 8. Periodic returns.
    monthly = calculate_monthly_returns(daily_returns)
    annual = calculate_annual_returns(daily_returns)
    monthly.to_csv(output_dir / "monthly_returns.csv", header=["return"])
    annual.to_csv(output_dir / "annual_returns.csv", header=["return"])

    # 9. Histories.
    if engine.ranking_history:
        pd.DataFrame(engine.ranking_history).to_csv(output_dir / "ranking_history.csv", index=False)
    if engine.eligibility_history:
        pd.DataFrame(engine.eligibility_history).to_csv(
            output_dir / "eligibility_history.csv", index=False
        )
    if engine.rebalance_history:
        reb_hist = pd.DataFrame(engine.rebalance_history)
        reb_hist["selected"] = reb_hist["selected"].apply(lambda x: ",".join(x))
        reb_hist.to_csv(output_dir / "rebalance_history.csv", index=False)

    # 10. Charts.
    drawdown = calculate_drawdown_series(equity)
    _plot_equity_curve(equity, output_dir)
    _plot_drawdown_curve(drawdown, output_dir)

    return {
        "metrics": metrics,
        "comparison": comparison,
        "output_dir": str(output_dir),
        "equity": equity,
    }


def _format_table(comparison: pd.DataFrame) -> str:
    """Pretty-print the comparison DataFrame."""
    return comparison.to_string(index=False)


def main() -> None:
    """CLI entry point."""
    result = run()
    metrics = result["metrics"]
    comparison = result["comparison"]
    output_dir = result["output_dir"]

    print("\n=== Momentify ETF Strategy Reproduction ===\n")
    print(f"Output directory: {output_dir}")
    print("\n--- Python Metrics ---")
    for key in [
        "CAGR",
        "MAX_DRAWDOWN",
        "WIN_RATE",
        "SHARPE",
        "SORTINO",
        "NIFTY_CAGR",
        "TOTAL_RETURN",
        "TRADES",
    ]:
        val = metrics.get(key)
        if isinstance(val, float):
            print(f"{key}: {val:.2f}")
        else:
            print(f"{key}: {val}")

    print("\n--- Momentify Benchmark ---")
    bench = get_config().MOMENTIFY_BENCHMARK
    for key in [
        "CAGR",
        "MAX_DRAWDOWN",
        "WIN_RATE",
        "SHARPE",
        "SORTINO",
        "NIFTY_CAGR",
        "TOTAL_RETURN",
        "TRADES",
    ]:
        val = bench.get(key)
        print(f"{key}: {val}")

    print("\n--- Python vs Momentify ---")
    print(_format_table(comparison))


if __name__ == "__main__":
    main()
