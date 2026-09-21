"""Event-driven backtest engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from momentify_etf_strategy.config import StrategyConfig
from momentify_etf_strategy.data.universe import ETFUniverse
from momentify_etf_strategy.engine.accounting import PortfolioAccount, Trade
from momentify_etf_strategy.engine.execution import get_execution_price
from momentify_etf_strategy.indicators.breakout import (
    calculate_52_week_high,
    calculate_52_week_low,
)
from momentify_etf_strategy.indicators.ema import calculate_ema
from momentify_etf_strategy.strategy.exits import (
    apply_exit_rank,
    determine_rebalance_exits,
    should_exit_all,
)
from momentify_etf_strategy.strategy.filters import (
    apply_52_week_low_filter,
    apply_market_trend_filter,
    apply_price_filter,
    apply_retracement_filter,
)
from momentify_etf_strategy.strategy.portfolio import equal_weight_allocations
from momentify_etf_strategy.strategy.ranking import calculate_ranking_score, rank_etfs
from momentify_etf_strategy.strategy.rebalance import get_rebalance_dates
from momentify_etf_strategy.strategy.target import evaluate_daily_high_target


def _price_at(
    panel: pd.DataFrame,
    date: pd.Timestamp,
    symbol: str,
) -> float | None:
    """Safely extract a price from a wide panel."""
    if symbol not in panel.columns:
        return None
    val = panel.loc[date, symbol]
    if pd.isna(val):
        return None
    return float(val)


class BacktestEngine:
    """Run the ETF rotation strategy day by day."""

    def __init__(
        self,
        config: StrategyConfig,
        ohlcv_long: pd.DataFrame,
        close_panel: pd.DataFrame,
        open_panel: pd.DataFrame,
        high_panel: pd.DataFrame,
        nifty_close: pd.Series,
        universe: ETFUniverse | None = None,
    ):
        self.config = config
        self.ohlcv_long = ohlcv_long
        self.close_panel = close_panel
        self.open_panel = open_panel
        self.high_panel = high_panel
        self.nifty_close = nifty_close
        self.universe = universe

        # Pre-compute indicators.
        self.score_panel = calculate_ranking_score(close_panel, config)
        self.week_52_high = calculate_52_week_high(close_panel)
        self.week_52_low = calculate_52_week_low(close_panel)
        self.market_bullish = apply_market_trend_filter(nifty_close, config)

        # Common date index.
        self.dates = close_panel.index.intersection(nifty_close.index).sort_values()
        self.rebalance_dates = set(get_rebalance_dates(self.dates, config))

        # Outputs.
        self.account = PortfolioAccount(config.INITIAL_CAPITAL)
        self.ranking_history: list[dict[str, Any]] = []
        self.eligibility_history: list[dict[str, Any]] = []
        self.rebalance_history: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Daily helpers
    # ------------------------------------------------------------------
    def _execution_price(self, symbol: str, exec_date: pd.Timestamp) -> float | None:
        return get_execution_price(
            symbol=symbol,
            decision_date=exec_date,  # not used for price lookup
            execution_date=exec_date,
            ohlcv=self.ohlcv_long,
            mode=self.config.EXECUTION_MODE,
        )

    def _is_active(self, symbol: str, date: pd.Timestamp) -> bool:
        if self.universe is None:
            return True
        return self.universe.is_active(symbol, date)

    def _build_eligible_universe(self, today: pd.Timestamp) -> pd.DataFrame:
        """Return eligibility snapshot for ``today``."""
        close_s = self.close_panel.loc[today]
        score_s = self.score_panel.loc[today]
        high_s = self.week_52_high.loc[today]
        low_s = self.week_52_low.loc[today]

        rows = []
        for symbol in self.close_panel.columns:
            if not self._is_active(symbol, today):
                continue
            c = close_s.get(symbol)
            sc = score_s.get(symbol)
            h52 = high_s.get(symbol)
            l52 = low_s.get(symbol)
            if pd.isna(c) or pd.isna(sc) or pd.isna(h52) or pd.isna(l52):
                continue

            pf = bool(apply_price_filter(pd.Series([c]), self.config).iloc[0])
            rf = bool(apply_retracement_filter(pd.Series([c]), pd.Series([h52]), self.config).iloc[0])
            breakout_series = h52 if self.config.BREAKOUT_TYPE == "52_WEEK_HIGH" else l52
            bf = bool(apply_52_week_low_filter(pd.Series([c]), pd.Series([breakout_series]), self.config).iloc[0])
            rows.append(
                {
                    "date": today,
                    "symbol": symbol,
                    "close": c,
                    "score": sc,
                    "52w_high": h52,
                    "52w_low": l52,
                    "price_filter": pf,
                    "retracement_filter": rf,
                    "breakout_filter": bf,
                    "eligible": pf and rf and bf,
                }
            )

        if not rows:
            return pd.DataFrame(
                columns=[
                    "date",
                    "symbol",
                    "close",
                    "score",
                    "52w_high",
                    "52w_low",
                    "price_filter",
                    "retracement_filter",
                    "breakout_filter",
                    "eligible",
                ]
            )
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> PortfolioAccount:
        """Execute the backtest and return the populated account."""
        config = self.config
        pending: list[dict[str, Any]] = []

        for today in self.dates:
            today_close = self.close_panel.loc[today]
            today_open = self.open_panel.loc[today]
            today_high = self.high_panel.loc[today]

            # 1. Execute pending orders at today's open.
            for order in pending:
                symbol = order["symbol"]
                price = _price_at(self.open_panel, today, symbol)
                if price is None or price <= 0:
                    continue
                if order["side"] == "SELL":
                    self.account.sell_all(symbol, price, today, order["reason"])
                elif order["side"] == "BUY":
                    amount = order["amount"]
                    if amount <= 0:
                        continue
                    qty = amount / price
                    self.account.buy(symbol, qty, price, today, order["reason"])
            pending = []

            # 2. Check daily-high target for open positions.
            for symbol in list(self.account.positions.keys()):
                high = _price_at(self.high_panel, today, symbol)
                if high is None:
                    continue
                entry = self.account.entry_prices.get(symbol)
                if entry is None:
                    continue
                triggered, exit_price = evaluate_daily_high_target(
                    symbol, entry, high, config
                )
                if triggered and exit_price is not None:
                    self.account.sell_all(symbol, exit_price, today, "TARGET")

            # 3. Record daily ledger at close.
            self.account.record_ledger(today, today_close)

            # 4. Check market filter and rebalance signal at close.
            market_bullish = bool(self.market_bullish.get(today, False))

            if not market_bullish and self.account.positions:
                # Schedule EXIT_ALL for next open.
                for symbol in list(self.account.positions.keys()):
                    pending.append(
                        {
                            "symbol": symbol,
                            "side": "SELL",
                            "reason": "MARKET_FILTER_EXIT",
                        }
                    )
                continue

            if today not in self.rebalance_dates:
                continue

            # 5. Rebalance logic.
            eligible_df = self._build_eligible_universe(today)
            self.eligibility_history.extend(eligible_df.to_dict("records"))

            if eligible_df.empty or "eligible" not in eligible_df.columns:
                eligible_symbols = []
            else:
                eligible_symbols = eligible_df[eligible_df["eligible"]]["symbol"].tolist()

            selected: list[str] = []
            ranked = pd.DataFrame(columns=["symbol", "score", "rank"])
            ranked_all = pd.DataFrame(columns=["symbol", "score", "rank"])
            if eligible_symbols:
                scores = self.score_panel.loc[today, eligible_symbols]
                ranked_all = rank_etfs(scores)
                ranked = apply_exit_rank(ranked_all, config)
                # Low-turnover rebalance: keep current positions that are still
                # within EXIT_RANK.  Only fill remaining slots from the top-ranked
                # eligible ETFs.
                current_positions = set(self.account.positions.keys())
                keep = [s for s in current_positions if s in ranked["symbol"].values]
                needed = config.PORTFOLIO_SIZE - len(keep)
                if needed > 0:
                    new_choices = ranked[~ranked["symbol"].isin(keep)]["symbol"].head(needed).tolist()
                    selected = keep + new_choices
                else:
                    selected = keep

            self.ranking_history.extend(
                [
                    {
                        "date": today,
                        "symbol": r["symbol"],
                        "score": r["score"],
                        "rank": r["rank"],
                        "selected": r["symbol"] in selected,
                    }
                    for _, r in ranked_all.iterrows()
                ]
            )

            self.rebalance_history.append(
                {
                    "date": today,
                    "market_bullish": market_bullish,
                    "eligible_count": len(eligible_symbols),
                    "selected": selected,
                }
            )

            if not market_bullish:
                # Already scheduled EXIT_ALL above; no entries.
                continue

            # Schedule exits for positions not in new selection.
            current_positions = set(self.account.positions.keys())
            exits = determine_rebalance_exits(current_positions, selected)
            for symbol in exits:
                pending.append(
                    {
                        "symbol": symbol,
                        "side": "SELL",
                        "reason": "REBALANCE_EXIT",
                    }
                )

            # Schedule entries for selected positions not currently held.
            entries = [s for s in selected if s not in current_positions]
            if entries:
                total_equity = self.account.total_equity(today_close)
                allocations = equal_weight_allocations(entries, total_equity, config)
                for symbol in entries:
                    pending.append(
                        {
                            "symbol": symbol,
                            "side": "BUY",
                            "amount": allocations[symbol],
                            "reason": "REBALANCE_ENTRY",
                        }
                    )

        return self.account
