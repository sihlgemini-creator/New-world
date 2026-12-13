"""Guard tests: importing app.py must not run streamlit, and its layout
helper functions must exist so CI catches dashboard breakage."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app  # noqa: E402  (must be side-effect free)


def test_import_has_no_main_side_effects():
    assert hasattr(app, "main")


def test_layout_helpers_exist():
    for name in ("page_config", "inject_css", "render_css", "stocks_to_frame",
                 "frame_to_stocks", "ladder_to_frame",
                 "ladder_preview_frame", "get_store", "write_audit",
                 "seed_demo_stocks"):
        assert callable(getattr(app, name)), f"missing helper: {name}"


def test_persistence_paths_under_data_dir():
    assert app.CONFIG_PATH == os.path.join("data", "config.json")
    assert app.AUDIT_LOG_PATH == os.path.join("data", "audit.log")


def test_stocks_to_frame_roundtrip(tmp_path, monkeypatch):
    from core.models import StockConfig
    monkeypatch.chdir(tmp_path)
    stocks = [StockConfig(enabled=True, symbol="ABC", reference_price=100.0,
                          sell_gap=1.0, buyback_drop=0.5, sell_qty=10,
                          buyback_qty=10, max_shares_to_sell=100,
                          starting_inventory=100)]
    df = app.stocks_to_frame(stocks, {}, {})
    out = app.frame_to_stocks(df)
    assert len(out) == 1
    assert out[0].symbol == "ABC"
    assert out[0].sell_qty == 10
    assert out[0].buyback_drop == 0.5
    # No market feed: LTP/Bid/Ask must never be fabricated.
    assert df.iloc[0]["ltp"] == "—"
    assert df.iloc[0]["bid"] == "—"


def test_seed_demo_stocks():
    out = app.seed_demo_stocks([])
    assert [s.symbol for s in out] == ["RELIANCE", "HDFCBANK", "TCS", "INFY",
                                       "ICICIBANK"]
    rel = out[0]
    assert rel.reference_price == 2486.00 and rel.sell_gap == 3.00
    assert rel.buyback_drop == 1.50 and rel.sell_qty == 1000
    assert rel.max_shares_to_sell == 5000 and rel.starting_inventory == 20000
    tcs = out[2]
    assert tcs.reference_price == 3418.00 and tcs.sell_qty == 500
    # Idempotent: does not duplicate existing symbols.
    again = app.seed_demo_stocks(out)
    assert len(again) == 5


def test_ladder_preview_frame():
    from core.models import StockConfig
    cfg = StockConfig(symbol="ABC", reference_price=100.0, sell_gap=1.0,
                      buyback_drop=0.5, sell_qty=10, buyback_qty=10,
                      max_shares_to_sell=30, starting_inventory=100)
    df = app.ladder_preview_frame(cfg)
    assert list(df["sell_trigger"]) == [101.0, 102.0, 103.0]
    assert list(df["req_sell_qty"]) == [10, 10, 10]


def test_write_audit_appends_json_lines(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app.write_audit("TEST_EVENT", {"a": 1})
    app.write_audit("TEST_EVENT_2")
    with open(app.AUDIT_LOG_PATH, encoding="utf-8") as fh:
        lines = fh.read().strip().splitlines()
    assert len(lines) == 2
    import json
    rec = json.loads(lines[0])
    assert rec["event"] == "TEST_EVENT"
    assert rec["details"] == {"a": 1}
    assert "ts" in rec
