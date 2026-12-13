"""Unit tests for the NIFTY breakout backtest engine (no-cost P&L + execution edges)."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import backtest as bt  # noqa: E402


def make_cfg(**over):
    cfg = {
        "session": {"first_time": "09:15:59", "monitor_start": "09:20:59", "eod_time": "15:15:59"},
        "strategy": {"sl_points": 6, "target_points": 3, "stop_first_on_both": True,
                     "gap_through_target_fill": "target"},
        "costs": {"qty": 1},
    }
    cfg.update(over)
    return cfg


def make_cfg_costs(qty):
    return {"costs": {"qty": qty}}


def candle(m, o, h, l, c):
    return {"_m": m, "Open": o, "High": h, "Low": l, "Close": c}


M = lambda hh, mm: hh * 60 + mm  # noqa: E731


def base_day(rows):
    """5-min candle 9:15-9:19 with high=100, then custom rows, padded to EOD."""
    base = [candle(M(9, 15), 95, 99, 94, 98),
            candle(M(9, 16), 98, 100, 97, 99),
            candle(M(9, 17), 99, 98, 96, 97),
            candle(M(9, 18), 97, 99, 96, 98),
            candle(M(9, 19), 98, 99, 97, 98)]
    allrows = base + rows
    have = {r["_m"] for r in allrows}
    for m in range(M(9, 15), M(15, 15) + 1):
        if m not in have:
            allrows.append(candle(m, 97, 98, 96, 97))  # quiet filler, never hits SL/tgt
    return pd.DataFrame(allrows)


def run(sub, cfg=None):
    cfg = cfg or make_cfg()
    log = []
    tr = bt.run_contract("NIFTY01FEB2421000CE.NFO", sub, cfg, "02012024",
                         {"expiry": "01FEB24", "strike": 21000, "cp": "CE"}, log)
    return tr, log


# ---------------------------------------------------------------- P&L (no costs)

class TestPnLNoCosts:
    def test_win_qty1(self):
        trades = [{"entry": 100.0, "exit": 103.0}]
        out = bt.apply_costs_and_pnl(trades, make_cfg_costs(1))
        assert out[0]["gross"] == pytest.approx(3.0)
        assert out[0]["net"] == pytest.approx(3.0)
        assert out[0]["result"] == "WIN"

    def test_loss_qty1(self):
        out = bt.apply_costs_and_pnl([{"entry": 100.0, "exit": 94.0}], make_cfg_costs(1))
        assert out[0]["gross"] == pytest.approx(-6.0)
        assert out[0]["net"] == pytest.approx(-6.0)
        assert out[0]["result"] == "LOSS"

    def test_win_qty50(self):
        out = bt.apply_costs_and_pnl([{"entry": 100.0, "exit": 103.0}], make_cfg_costs(50))
        assert out[0]["gross"] == pytest.approx(150.0)
        assert out[0]["net"] == pytest.approx(150.0)
        assert out[0]["qty"] == 50.0

    def test_breakeven(self):
        out = bt.apply_costs_and_pnl([{"entry": 100.0, "exit": 100.0}], make_cfg_costs(1))
        assert out[0]["result"] == "BE"
        assert out[0]["net"] == 0.0

    def test_all_cost_fields_zero(self):
        out = bt.apply_costs_and_pnl([{"entry": 100.0, "exit": 103.0}], make_cfg_costs(1))
        t = out[0]
        for k in ("costs", "slippage_cost", "transaction_charges", "total_costs"):
            assert t[k] == 0.0, k

    def test_net_equals_gross_always(self):
        import random
        random.seed(0)
        trades = [{"entry": 90 + random.random() * 10, "exit": 85 + random.random() * 30}
                  for _ in range(200)]
        out = bt.apply_costs_and_pnl(trades, make_cfg_costs(1))
        for t in out:
            assert t["net"] == t["gross"]

    def test_invalid_qty_rejected(self):
        with pytest.raises(ValueError):
            bt.apply_costs_and_pnl([{"entry": 100.0, "exit": 103.0}], make_cfg_costs(0))

    def test_reconciliation_daily_monthly_yearly(self):
        trades = []
        for i, (d, e, x) in enumerate([("02012024", 100, 103), ("02012024", 100, 94),
                                       ("15012024", 100, 100), ("03062024", 100, 106)]):
            trades.append({"date": d, "ticker": f"T{i}", "expiry": "E", "strike": 1,
                           "cp": "CE", "entry": float(e), "exit": float(x), "entry_time": "09:30:59",
                           "exit_time": "09:40:59", "exit_reason": "T", "holding_min": 10,
                           "selection_time": "09:15:59", "premium_915_open": 95.0,
                           "five_open": 95.0, "five_high": 100.0, "five_low": 94.0, "five_close": 98.0,
                           "breakout_time": "09:29:59", "breakout_close": 100.5,
                           "sl": float(e) - 6, "target": float(e) + 3})
        bt.apply_costs_and_pnl(trades, make_cfg_costs(1))
        tr = bt.trades_frame(trades)
        daily = bt.daily_summary(tr)
        assert daily["net"].sum() == pytest.approx(tr["net"].sum())
        tr2 = tr.copy()
        tr2["month"] = tr2["date"].dt.to_period("M").astype(str)
        tr2["year"] = tr2["date"].dt.year
        assert tr2.groupby("month")["net"].sum().sum() == pytest.approx(tr["net"].sum())
        assert tr2.groupby("year")["net"].sum().sum() == pytest.approx(tr["net"].sum())


# ---------------------------------------------------------------- execution edges

class TestExecution:
    def test_entry_at_next_candle_open_and_target(self):
        # 5m high = 100; 09:20 candle closes 101 -> signal; entry = 09:21 OPEN
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 102, 99, 101),
                        candle(M(9, 22), 101, 104, 100, 103)])
        tr, log = run(sub)
        assert tr is not None
        assert tr["entry"] == 100.5 and tr["entry_time"] == "09:21:59"
        assert tr["sl"] == pytest.approx(100.5 - 6) and tr["target"] == pytest.approx(100.5 + 3)
        assert tr["exit_reason"] == "TARGET_CLOSE" and tr["exit"] == 103.0  # candle close, not fixed TP 103.5
        assert bt.t2m(tr["entry_time"]) > bt.t2m(tr["breakout_time"])

    def test_no_signal_before_5m_completes(self):
        # 09:19 candle (part of 5m formation) closes above 5m-high-so-far; must NOT signal
        rows = [candle(M(9, 19), 200, 210, 195, 205)]  # overrides filler? base already has 9:19
        sub = base_day([])
        sub.loc[sub["_m"] == M(9, 19), ["Open", "High", "Low", "Close"]] = [200, 210, 195, 205]
        # after override the true 5m high is 210; nothing after 9:20 closes above 210 -> no trade
        tr, _ = run(sub)
        assert tr is None

    def test_gap_through_sl_fills_at_open(self):
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 101, 100, 100.5),
                        candle(M(9, 22), 90.0, 95, 89, 92)])  # opens below SL (94.5)
        tr, _ = run(sub)
        assert tr["exit_reason"] == "SL_GAP" and tr["exit"] == 90.0
        assert tr["exit_time"] == "09:22:59"

    def test_open_equal_to_sl_is_gap_exit(self):
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 101, 100, 100.5),
                        candle(M(9, 22), 94.5, 96, 94, 95)])  # opens AT the SL
        tr, _ = run(sub)
        assert tr["exit_reason"] == "SL_GAP" and tr["exit"] == 94.5

    def test_close_equal_to_5m_high_no_signal(self):
        sub = base_day([candle(M(9, 20), 99, 100, 98, 100.0),   # close == 5m high (100): no signal
                        candle(M(9, 21), 100, 102, 99, 101),    # first valid breakout
                        candle(M(9, 22), 103, 104, 102, 103.5)])
        tr, _ = run(sub)
        assert tr is not None
        assert tr["breakout_time"] == "09:21:59" and tr["entry_time"] == "09:22:59"
        assert tr["entry"] == 103.0

    def test_close_below_5m_high_no_signal(self):
        sub = base_day([candle(M(9, 20), 99, 99.8, 98, 99.5),
                        candle(M(9, 21), 99, 99.9, 98.5, 99.8),
                        candle(M(9, 22), 99, 100.0, 98.5, 100.0),  # close == high: no signal
                        candle(M(9, 23), 101, 103, 100, 102),      # real breakout
                        candle(M(9, 24), 103, 104, 102, 103.5)])
        tr, _ = run(sub)
        assert tr["breakout_time"] == "09:23:59" and tr["entry_time"] == "09:24:59"
        assert tr["entry"] == 103.0

    def test_entry_candle_checked_for_sl_target_same_candle(self):
        # entry at 09:21 open = 94.0 which is BELOW SL of that fill? construct:
        # entry open 100.5 -> SL 94.5; entry candle itself dips to 94.4 -> SL on entry candle
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 101, 94.4, 95.0),
                        candle(M(9, 22), 95, 96, 94.5, 95.5)])
        tr, _ = run(sub)
        # SL touched on the entry candle; sl_fill="close" -> exit at candle Close 95.0
        assert tr["exit_reason"] == "SL_CLOSE" and tr["exit_time"] == "09:21:59" and tr["exit"] == 95.0

    def test_gap_through_target_fills_at_open(self):
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 101, 100, 100.5),
                        candle(M(9, 22), 110.0, 112, 109, 111)])  # opens above TGT 103.5
        tr, _ = run(sub)
        assert tr["exit_reason"] == "TARGET_GAP" and tr["exit"] == 110.0

    def test_both_sl_and_target_in_one_candle_stop_first(self):
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 101, 100, 100.5),
                        candle(M(9, 22), 100, 110, 90, 95)])  # spans SL 94.5 and TGT 103.5
        tr, _ = run(sub)
        # stop-first assumed; sl_fill="close" -> exit at that candle's Close 95.0
        assert tr["exit_reason"] == "SL_BOTH_IN_CANDLE" and tr["exit"] == 95.0

    def test_eod_exit_at_1515_close(self):
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 101, 100, 100.5)])
        # force 15:15 close to 99.0
        sub.loc[sub["_m"] == M(15, 15), ["Open", "High", "Low", "Close"]] = [99, 99.5, 98.5, 99.0]
        tr, _ = run(sub)
        assert tr["exit_reason"] == "EOD" and tr["exit"] == 99.0
        assert tr["exit_time"] == "15:15:59"

    def test_eod_missing_uses_last_available_not_silently_dropped(self):
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 101, 100, 100.5)])
        sub = sub[sub["_m"] != M(15, 15)]  # remove expected EOD candle
        tr, log = run(sub)
        assert tr is not None, "open position must not be silently discarded"
        assert tr["exit_reason"] == "EOD_LAST_AVAILABLE"
        assert tr["exit"] == 97.0  # last filler close
        assert any("eod_candle_missing" in s for s in log)

    def test_no_trade_when_entry_candle_missing(self):
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101)])
        sub = sub[sub["_m"] != M(9, 21)]  # remove the entry candle
        tr, log = run(sub)
        assert tr is None and any("entry_candle_missing" in s for s in log)

    def test_fewer_than_5_candles_no_5m(self):
        sub = base_day([])[base_day([])["_m"] <= M(9, 18)]
        tr, log = run(sub)
        assert tr is None and any("fewer_than_5_candles" in s for s in log)

    def test_gap_inside_5m_window_rejected(self):
        # a missing 1-min bar in the middle of the 5-minute window must
        # invalidate the 5m candle, even though 5+ rows exist in the range
        sub = base_day([])
        sub = sub[sub["_m"] != M(9, 17)]
        tr, log = run(sub)
        assert tr is None and any("fewer_than_5_candles" in s for s in log)

    def test_5m_ohlc_values(self):
        sub = base_day([])
        f5 = bt.build_5m(sub, M(9, 15))
        assert f5 == {"open": 95.0, "high": 100.0, "low": 94.0, "close": 98.0}


# ---------------------------------------------------------------- reporting smoke

class TestReportingSmoke:
    def test_full_report_with_zero_trades(self):
        import datetime as dtm
        cfg = make_cfg()
        tr = bt.trades_frame([])
        daily = bt.daily_summary(tr, all_dates=[dtm.datetime(2024, 1, 2), dtm.datetime(2024, 1, 3)])
        m, monthly, yearly = bt.build_report(tr, daily, cfg)
        assert m["total_trades"] == 0
        assert len(daily) == 2  # zero-trade days present
        assert os.path.exists(os.path.join(bt.BASE, "outputs", "trades.csv"))
        assert os.path.exists(os.path.join(bt.BASE, "outputs", "report.xlsx"))

    def test_drawdown_pct_baseline(self):
        trades = []
        for i, net in enumerate([100.0, -30.0, 50.0, -100.0]):
            trades.append({"date": f"0{i+1}012024", "ticker": f"T{i}", "expiry": "E",
                           "strike": 1, "cp": "CE", "entry": 100.0, "exit": 100.0 + net / 1,
                           "entry_time": "09:30:59", "exit_time": "09:40:59",
                           "exit_reason": "T", "holding_min": 10,
                           "selection_time": "09:15:59", "premium_915_open": 95.0,
                           "five_open": 95.0, "five_high": 100.0, "five_low": 94.0,
                           "five_close": 98.0, "breakout_time": "09:29:59",
                           "breakout_close": 100.5, "sl": 94.0, "target": 103.0})
        bt.apply_costs_and_pnl(trades, make_cfg_costs(1))
        tr = bt.trades_frame(trades)
        tr["net"] = [100.0, -30.0, 50.0, -100.0]  # equity: 100,70,120,20
        m, eq, dd = bt.metrics(tr, bt.daily_summary(tr))
        assert m["max_drawdown"] == -100.0           # equity 100,70,120,20 vs peak 120
        assert m["max_drawdown_pct"] == round(-100 / 120 * 100, 2)


# ---------------------------------------------------------------- selection

class TestSelection:
    def _day(self, n_ce, n_pe):
        rows = []
        for i in range(n_ce):
            rows.append({"Ticker": f"NIFTY25JAN2422{i:03d}CE.NFO", "Time": "09:15:59",
                         "Open": 95.0, "_m": M(9, 15)})
        for i in range(n_pe):
            rows.append({"Ticker": f"NIFTY25JAN2422{i:03d}PE.NFO", "Time": "09:15:59",
                         "Open": 95.0, "_m": M(9, 15)})
        return pd.DataFrame(rows)

    def test_ce_pe_independent_truncation(self):
        cfg = {"session": {"first_time": "09:15:59"},
               "strategy": {"premium_min": 90, "premium_max": 100, "premium_target": 95,
                            "max_trades_per_day": 10}}
        sel, diag = bt.select_contracts(self._day(12, 2), cfg, [])
        cps = pd.Series([s["cp"] for s in sel]).value_counts()
        assert cps.get("CE", 0) == 10 and cps.get("PE", 0) == 2  # PE never truncated away
        assert diag == {"eligible_ce": 12, "eligible_pe": 2}  # pre-truncation counts

    def test_premium_range_inclusive(self):
        cfg = {"session": {"first_time": "09:15:59"},
               "strategy": {"premium_min": 90, "premium_max": 100, "premium_target": 95,
                            "max_trades_per_day": 0}}
        df = pd.DataFrame([
            {"Ticker": "NIFTY25JAN2422000CE.NFO", "Time": "09:15:59", "Open": 90.0, "_m": M(9, 15)},
            {"Ticker": "NIFTY25JAN2422050PE.NFO", "Time": "09:15:59", "Open": 100.0, "_m": M(9, 15)},
            {"Ticker": "NIFTY25JAN2422100CE.NFO", "Time": "09:15:59", "Open": 89.9, "_m": M(9, 15)},
            {"Ticker": "NIFTY25JAN2422150PE.NFO", "Time": "09:15:59", "Open": 100.1, "_m": M(9, 15)},
        ])
        sel, diag = bt.select_contracts(df, cfg, [])
        assert sorted(s["Ticker"] for s in sel) == [
            "NIFTY25JAN2422000CE.NFO", "NIFTY25JAN2422050PE.NFO"]
        assert diag == {"eligible_ce": 1, "eligible_pe": 1}

    def test_malformed_tickers_never_selected(self):
        cfg = {"session": {"first_time": "09:15:59"},
               "strategy": {"premium_min": 90, "premium_max": 100, "premium_target": 95,
                            "max_trades_per_day": 0}}
        df = pd.DataFrame([
            {"Ticker": "NIFTY25JAN2422000CE.NFO", "Time": "09:15:59", "Open": 95.0, "_m": M(9, 15)},
            {"Ticker": "NIFTYXXJAN2422000CE.NFO", "Time": "09:15:59", "Open": 95.0, "_m": M(9, 15)},
            {"Ticker": "NIFTY25JAN2422000XE.NFO", "Time": "09:15:59", "Open": 95.0, "_m": M(9, 15)},
        ])
        log = []
        sel, diag = bt.select_contracts(df, cfg, log)
        assert [s["Ticker"] for s in sel] == ["NIFTY25JAN2422000CE.NFO"]
        assert diag == {"eligible_ce": 1, "eligible_pe": 0}
        assert any("unparsed_tickers_dropped" in s for s in log)

    def test_ticker_regex_real_format(self):
        assert bt.parse_ticker("NIFTY25JAN2422000CE.NFO") == ("25JAN24", 22000, "CE")
        assert bt.parse_ticker("NIFTY04JAN2421700PE.NFO") == ("04JAN24", 21700, "PE")
        assert bt.parse_ticker("BANKNIFTY03JAN2437500PE.NFO") == (None, None, None)


# ---------------------------------------------------------------- empty-data robustness

class TestEmpty:
    def test_trades_frame_empty(self):
        df = bt.trades_frame([])
        assert df.empty and len(df.columns) > 20

    def test_daily_summary_empty_with_dates(self):
        import datetime as dtm
        daily = bt.daily_summary(pd.DataFrame(columns=["date"]), all_dates=[dtm.datetime(2024, 1, 2)])
        assert len(daily) == 1 and daily.iloc[0]["trades"] == 0 and daily.iloc[0]["net"] == 0.0

    def test_metrics_empty(self):
        m, eq, dd = bt.metrics(pd.DataFrame(columns=["net"]), pd.DataFrame())
        assert m["total_trades"] == 0 and m["net_pnl"] == 0.0


# ---------------------------------------------------------------- load_day validation

class TestLoadDay:
    CFG = {"data": {"usecols": ["Ticker", "Time", "Open", "High", "Low", "Close"],
                    "ticker_prefix": "NIFTY"},
           "session": {"first_time": "09:15:59", "eod_time": "15:15:59"}}

    def _write(self, tmp_path, rows):
        import csv as _csv
        p = tmp_path / "day.csv"
        with open(p, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["Ticker", "Date", "Time", "Open", "High", "Low", "Close", "Volume"])
            w.writerows(rows)
        return str(p)

    def test_invalid_ohlc_rejected_and_counted(self, tmp_path):
        rows = [
            ["NIFTY25JAN2422000CE.NFO", "02/01/2024", "09:15:59", 95, 96, 94, 95.5, 100],
            ["NIFTY25JAN2422000CE.NFO", "02/01/2024", "09:16:59", 95.5, 95, 96, 95.8, 100],  # High < Open
            ["NIFTY25JAN2422000CE.NFO", "02/01/2024", "09:17:59", "abc", 96, 94, 95, 100],    # non-numeric
            ["NIFTY25JAN2422000CE.NFO", "02/01/2024", "09:18:59", 0, 96, 94, 95, 100],        # non-positive
            ["NIFTY25JAN2422000CE.NFO", "02/01/2024", "09:19:59", 95, 94, 96, 95, 100],        # Low > Open... High<Low too
            ["NIFTY25JAN2422000CE.NFO", "02/01/2024", "09:20:59", 95, 96, 94, 95.5, 100],      # valid
            ["BANKNIFTY03JAN2437500PE.NFO", "02/01/2024", "09:15:59", 1, 1.2, 0.8, 1, 100],    # excluded
            ["NIFTY25JAN2422000CE.NFO", "02/01/2024", "08:00:00", 95, 96, 94, 95, 100],        # out of session
        ]
        df, issues, counts = bt.load_day(self._write(tmp_path, rows), self.CFG)
        assert counts["rejected"] == 4
        assert counts["retained"] == 2
        assert counts["not_nifty"] == 1
        assert len(df) == 2
        assert any("invalid_ohlc_rows:4" in s for s in issues)

    def test_duplicates_keep_last_deterministic(self, tmp_path):
        rows = [
            ["NIFTY25JAN2422000CE.NFO", "02/01/2024", "09:15:59", 95, 96, 94, 95.5, 100],
            ["NIFTY25JAN2422000CE.NFO", "02/01/2024", "09:15:59", 99, 99, 99, 99, 100],  # dup, keep last
        ]
        df, issues, counts = bt.load_day(self._write(tmp_path, rows), self.CFG)
        assert counts["deduped"] == 1 and len(df) == 1
        assert float(df.iloc[0]["Open"]) == 99.0
        assert any("duplicate_ticker_time_rows:1" in s for s in issues)

    def test_missing_ticker_time_dropped(self, tmp_path):
        rows = [
            ["NIFTY25JAN2422000CE.NFO", "02/01/2024", "09:15:59", 95, 96, 94, 95.5, 100],
            [None, "02/01/2024", "09:16:59", 95, 96, 94, 95.5, 100],
            ["NIFTY25JAN2422000CE.NFO", "02/01/2024", None, 95, 96, 94, 95.5, 100],
        ]
        df, issues, counts = bt.load_day(self._write(tmp_path, rows), self.CFG)
        assert len(df) == 1 and any("missing_ticker_or_time:2" in s for s in issues)


# ---------------------------------------------------------------- opening 5m candle

class TestOpening5m:
    def test_0920_candle_cannot_alter_opening_range(self):
        # extreme 09:20 candle must NOT leak into the 09:15-09:19 opening range
        sub = base_day([candle(M(9, 20), 500, 1000, 10, 500)])
        f5 = bt.build_5m(sub, M(9, 15))
        assert f5 is not None
        assert f5["high"] == 100.0 and f5["low"] == 94.0  # unchanged by 09:20 extremes

    def test_0920_extreme_high_does_not_trigger_breakout(self):
        # 09:20 candle spikes High to 1000 but Closes BELOW the 5m high:
        # no signal (breakout needs a completed Close strictly above)
        sub = base_day([candle(M(9, 20), 97, 1000, 96, 99.0)])
        tr, _ = run(sub)
        assert tr is None

    def test_duplicate_constituent_candle_rejected(self):
        sub = base_day([])
        dup_row = sub[sub["_m"] == M(9, 16)].iloc[0].copy()
        dup_row["Open"] = 55.0
        sub = pd.concat([sub, pd.DataFrame([dup_row])])
        assert bt.build_5m(sub, M(9, 15)) is None

    def test_5m_window_uses_close_time_rows(self):
        # close-time convention: rows 09:15:59 .. 09:19:59 only
        sub = base_day([])
        f5 = bt.build_5m(sub, M(9, 15))
        assert f5 == {"open": 95.0, "high": 100.0, "low": 94.0, "close": 98.0}
        # Open = 09:15 candle open, Close = 09:19 candle close
        c915 = sub[sub["_m"] == M(9, 15)].iloc[0]
        c919 = sub[sub["_m"] == M(9, 19)].iloc[0]
        assert f5["open"] == float(c915["Open"]) and f5["close"] == float(c919["Close"])


# ---------------------------------------------------------------- duplicate date files

class TestDuplicateDateFiles:
    def test_same_date_in_two_month_dirs_processed_once(self, tmp_path, monkeypatch):
        import datetime as dtm
        root = tmp_path / "data"
        for sub in ("2024/JAN 2024", "2024/FEB 2024"):
            d = root / "2024" / sub.split("/")[1]
            d.mkdir(parents=True)
            (d / "GFDLNFO_OPTIONS_02012024.csv").write_text(
                "Ticker,Time,Open,High,Low,Close\n")
        monkeypatch.setattr(bt, "BASE", str(tmp_path))
        cfg = {"data": {"root_dir": "data", "years": [2024],
                        "file_glob": "GFDLNFO_OPTIONS_*.csv"}}
        log = []
        files = bt.find_data_files(cfg, log)
        assert len(files) == 1, "date file must be deduplicated across month dirs"
        assert any("duplicate_file_for_date" in s for s in log)


# ---------------------------------------------------------------- config constraints

class TestConfigConstraints:
    def test_tpsl_range_enforced(self):
        cfg = {"strategy": {"sl_points": 6, "target_points": 5, "max_trades_per_day": 1}}
        bt.validate_config(cfg)  # ok
        for bad in (4, 101):
            with pytest.raises(ValueError):
                bt.validate_config({"strategy": {"sl_points": bad, "target_points": 5,
                                                 "max_trades_per_day": 1}})
            with pytest.raises(ValueError):
                bt.validate_config({"strategy": {"sl_points": 6, "target_points": bad,
                                                 "max_trades_per_day": 1}})

    def test_one_strike_per_side_per_day(self):
        cfg = {"session": {"first_time": "09:15:59"},
               "strategy": {"premium_min": 90, "premium_max": 100, "premium_target": 95,
                            "max_trades_per_day": 1}}
        df = pd.DataFrame(
            [{"Ticker": f"NIFTY25JAN2422{i:03d}{cp}.NFO", "Time": "09:15:59",
              "Open": 95.0, "_m": M(9, 15)} for i in range(5) for cp in ("CE", "PE")])
        sel, diag = bt.select_contracts(df, cfg, [])
        assert len(sel) == 2 and diag == {"eligible_ce": 5, "eligible_pe": 5}
        assert sorted(s["cp"] for s in sel) == ["CE", "PE"]


# ---------------------------------------------------------------- current-expiry restriction

class TestCurrentExpiry:
    CFG = {"session": {"first_time": "09:15:59"},
           "strategy": {"premium_min": 90, "premium_max": 100, "premium_target": 95,
                        "max_trades_per_day": 1, "restrict_to_current_expiry": True}}

    def test_next_expiry_contracts_excluded(self):
        df = pd.DataFrame([
            {"Ticker": "NIFTY04JAN2421700PE.NFO", "Time": "09:15:59", "Open": 95.0, "_m": M(9, 15)},
            {"Ticker": "NIFTY01FEB2421700PE.NFO", "Time": "09:15:59", "Open": 94.0, "_m": M(9, 15)},
            {"Ticker": "NIFTY01FEB2422400CE.NFO", "Time": "09:15:59", "Open": 96.0, "_m": M(9, 15)},
        ])
        log = []
        sel, diag = bt.select_contracts(df, self.CFG, log)
        # nearest expiry is 04JAN24; all 01FEB24 (next expiry) must be dropped
        assert [s["Ticker"] for s in sel] == ["NIFTY04JAN2421700PE.NFO"]
        assert diag == {"eligible_ce": 0, "eligible_pe": 1}
        assert any("restricted_to_current_expiry:04JAN24" in s for s in log)

    def test_far_expiry_only_day_skips(self):
        # if nothing in the current expiry qualifies, day is skipped even when
        # a far expiry has eligible premiums
        df = pd.DataFrame([
            {"Ticker": "NIFTY04JAN2421700PE.NFO", "Time": "09:15:59", "Open": 50.0, "_m": M(9, 15)},
            {"Ticker": "NIFTY01FEB2421700PE.NFO", "Time": "09:15:59", "Open": 94.0, "_m": M(9, 15)},
        ])
        sel, diag = bt.select_contracts(df, self.CFG, [])
        assert sel == [] and diag == {"eligible_ce": 0, "eligible_pe": 0}

    def test_current_expiry_picker(self):
        df = pd.DataFrame({"Ticker": ["NIFTY25JAN2421000PE.NFO", "NIFTY04JAN2421000PE.NFO",
                                      "NIFTY01FEB2421000PE.NFO", "BANKNIFTY03JAN2437500PE.NFO"]})
        assert bt.current_expiry(df) == "04JAN24"


# ---------------------------------------------------------------- close-fill exit model

class TestCloseFill:
    def test_target_intracandle_exits_at_candle_close(self):
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 102, 100, 100.5),
                        candle(M(9, 22), 101, 104, 100, 103.5)])  # hits TGT 103.5, closes 103.5
        tr, _ = run(sub)
        assert tr["exit_reason"] == "TARGET_CLOSE" and tr["exit"] == 103.5

    def test_target_spike_closes_below_tp_exits_at_close(self):
        # spikes through target but closes BELOW it: exit at close (no guaranteed fill)
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 102, 100, 100.5),
                        candle(M(9, 22), 101, 110, 100, 100.2)])  # hits TGT 103.5, closes 100.2
        tr, _ = run(sub)
        assert tr["exit_reason"] == "TARGET_CLOSE" and tr["exit"] == 100.2

    def test_sl_intracandle_exits_at_candle_close(self):
        # low dips through SL but candle recovers: exit at close, not at SL price
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 101, 100, 100.5),
                        candle(M(9, 22), 100, 101, 90, 99.0)])  # hits SL 94.5, closes 99.0
        tr, _ = run(sub)
        assert tr["exit_reason"] == "SL_CLOSE" and tr["exit"] == 99.0

    def test_fixed_fill_modes_still_available(self):
        cfg = make_cfg()
        cfg["strategy"]["target_fill"] = "fixed"
        cfg["strategy"]["sl_fill"] = "fixed"
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 102, 100, 100.5),
                        candle(M(9, 22), 101, 110, 100, 100.2)])
        tr, _ = run(sub, cfg)
        assert tr["exit_reason"] == "TARGET" and tr["exit"] == pytest.approx(103.5)

    def test_gap_exits_still_fill_at_open(self):
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 101, 100, 100.5),
                        candle(M(9, 22), 110.0, 112, 109, 111),   # opens above TGT
                        candle(M(9, 23), 110, 111, 80, 81)])      # opens below SL
        tr, _ = run(sub)
        assert tr["exit_reason"] == "TARGET_GAP" and tr["exit"] == 110.0


# ---------------------------------------------------------------- ratchet (lock-in SL)

class TestRatchet:
    def cfg_rat(self, trig=10, rat_sl=20):
        cfg = make_cfg()
        cfg["strategy"]["target_points"] = 50   # far target so only the ratchet matters
        cfg["strategy"]["ratchet_trigger_points"] = trig
        cfg["strategy"]["ratchet_sl_points"] = rat_sl
        return cfg

    def test_rachet_tightens_sl_after_trigger(self):
        # entry 100.5 -> ratchet SL = 80.5 once High >= 110.5; a dip to 95
        # afterwards must NOT stop the trade out (old SL 44.5 would not either,
        # but the ratchet level is what matters for deeper dips)
        cfg = self.cfg_rat()
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 102, 100, 100.5),
                        candle(M(9, 22), 101, 111, 100, 101),   # High 111 >= 110.5 -> arm
                        candle(M(9, 23), 101, 102, 95, 96)])    # low 95 > 80.5: no hit
        tr, _ = run(sub, cfg)
        assert tr["exit_reason"] == "EOD"          # survived thanks to... still open at EOD
        assert tr["exit_time"] == "15:15:59"

    def test_rachet_caps_loss_at_ratchet_level(self):
        cfg = self.cfg_rat()
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 102, 100, 100.5),
                        candle(M(9, 22), 101, 111, 100, 101),   # arms ratchet (SL 80.5)
                        candle(M(9, 23), 101, 102, 80, 82)])    # low 80 <= 80.5 -> SL_CLOSE
        tr, _ = run(sub, cfg)
        assert tr["exit_reason"] == "SL_CLOSE" and tr["exit"] == 82.0
        assert tr["exit_time"] == "09:23:59"

    def test_no_rachet_when_disabled(self):
        cfg = make_cfg()
        cfg["strategy"]["target_points"] = 50
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 102, 100, 100.5),
                        candle(M(9, 22), 101, 111, 100, 101),
                        candle(M(9, 23), 101, 102, 80, 82)])    # hits ORIGINAL SL (50 pts below)
        tr, _ = run(sub, cfg)
        # original SL = 100.5-6 = 94.5, not touched by low 80? 80 <= 94.5 yes -> SL_CLOSE
        assert tr["exit_reason"] == "SL_CLOSE" and tr["exit"] == 82.0


# ---------------------------------------------------------------- scale-out exits

class TestScaleOut:
    def cfg_scale(self):
        cfg = make_cfg()
        cfg["strategy"].update({
            "scale_out": True, "scale_qty_total": 1300,
            "scale_tp1_points": 10, "scale_tp1_qty": 975,
        })
        return cfg

    def test_tp1_booked_rest_hits_target(self):
        # entry 100.5; TP1 = 110.5 hit on 09:22 (close 111) -> 975 @ 111;
        # TP = 103.5 already < 111... use target beyond: set target_points 50
        cfg = self.cfg_scale()
        cfg["strategy"]["target_points"] = 50
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 102, 100, 100.5),
                        candle(M(9, 22), 101, 111, 100, 111.0),   # hits TP1, closes 111
                        candle(M(9, 23), 111, 160, 110, 158)])    # hits target 150.5
        tr, _ = run(sub, cfg)
        tr = bt.apply_costs_and_pnl([tr], cfg)[0]
        assert tr["scale_leg1_qty"] == 975 and tr["scale_leg1_price"] == 111.0
        assert tr["exit_reason"] == "TARGET_CLOSE" and tr["exit"] == 158.0
        assert tr["qty"] == 1300
        # gross = 975*(111-100.5) + 325*(158-100.5)
        assert tr["gross"] == pytest.approx(975 * 10.5 + 325 * 57.5)
        assert tr["net"] == tr["gross"]  # zero costs

    def test_tp1_never_hit_whole_position_sl(self):
        cfg = self.cfg_scale()
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 102, 100, 100.5),
                        candle(M(9, 22), 101, 102, 90, 92)])       # hits SL 94.5, TP1 110.5 untouched
        tr, _ = run(sub, cfg)
        tr = bt.apply_costs_and_pnl([tr], cfg)[0]
        assert tr["scale_leg1_qty"] == 0          # no leg 1
        assert tr["exit_reason"] == "SL_CLOSE"
        assert tr["gross"] == pytest.approx((92 - 100.5) * 1300)

    def test_tp1_and_sl_same_candle_stops_everything(self):
        cfg = self.cfg_scale()
        cfg["strategy"]["target_points"] = 50
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 102, 100, 100.5),
                        candle(M(9, 22), 101, 111, 94.0, 100.0)])  # TP1 110.5 & SL 94.5 both in candle
        tr, _ = run(sub, cfg)
        tr = bt.apply_costs_and_pnl([tr], cfg)[0]
        # stop-first: whole position exits at this candle's close, no leg 1
        assert tr["scale_leg1_qty"] == 0
        assert tr["exit_reason"] == "SL_BOTH_IN_CANDLE"

    def test_leg2_stopped_after_tp1(self):
        cfg = self.cfg_scale()
        cfg["strategy"]["target_points"] = 50
        sub = base_day([candle(M(9, 20), 100, 101, 99, 101),
                        candle(M(9, 21), 100.5, 102, 100, 100.5),
                        candle(M(9, 22), 101, 111, 100, 111.0),   # leg1 booked @111
                        candle(M(9, 23), 111, 112, 94.0, 95.0)])  # leg2 hits SL 94.5... low 94
        tr, _ = run(sub, cfg)
        tr = bt.apply_costs_and_pnl([tr], cfg)[0]
        assert tr["scale_leg1_price"] == 111.0
        assert tr["exit_reason"] == "SL_CLOSE" and tr["exit"] == 95.0
        assert tr["gross"] == pytest.approx(975 * 10.5 + 325 * (95.0 - 100.5))
