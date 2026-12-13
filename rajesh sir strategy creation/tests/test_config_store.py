import pytest

from core.config_store import ConfigStore, validate_config
from core.models import GlobalSettings, StockConfig


def reliance_config(**kw):
    base = dict(enabled=True, symbol="RELIANCE", exchange="NSE",
                reference_price=2486.00, sell_gap=3.00, buyback_drop=1.50,
                sell_qty=1000, buyback_qty=1000, max_shares_to_sell=5000,
                starting_inventory=5000)
    base.update(kw)
    return StockConfig(**base)


def errors_for(**kw):
    return validate_config(GlobalSettings(), [reliance_config(**kw)])


def test_negative_and_zero_gaps_rejected():
    assert any("sell_gap" in e for e in errors_for(sell_gap=0.0))
    assert any("sell_gap" in e for e in errors_for(sell_gap=-1.0))
    assert any("buyback_drop" in e for e in errors_for(buyback_drop=0.0))
    assert any("buyback_drop" in e for e in errors_for(buyback_drop=-0.5))


def test_nonpositive_quantities_rejected():
    assert any("sell_qty" in e for e in errors_for(sell_qty=0))
    assert any("sell_qty" in e for e in errors_for(sell_qty=-10))
    assert any("buyback_qty" in e for e in errors_for(buyback_qty=0))
    assert any("max_shares_to_sell" in e
               for e in errors_for(max_shares_to_sell=0))
    assert any("max_shares_to_sell" in e
               for e in errors_for(max_shares_to_sell=-100))


def test_nonpositive_reference_rejected():
    assert any("reference_price" in e for e in errors_for(reference_price=0.0))
    assert any("reference_price" in e for e in errors_for(reference_price=-10.0))


def test_max_shares_must_be_divisible_by_sell_qty():
    assert any("divisible" in e
               for e in errors_for(sell_qty=1000, max_shares_to_sell=4500))
    assert errors_for(sell_qty=1000, max_shares_to_sell=5000) == []


def test_starting_inventory_must_cover_sell_qty():
    assert any("starting_inventory" in e
               for e in errors_for(starting_inventory=500))


def test_tick_size_misalignment():
    errors = validate_config(
        GlobalSettings(tick_size=0.05),
        [reliance_config(reference_price=2486.03)])
    assert any("reference_price" in e and "tick_size" in e for e in errors)
    errors = validate_config(
        GlobalSettings(tick_size=0.05),
        [reliance_config(sell_gap=3.01)])
    assert any("sell_gap" in e and "tick_size" in e for e in errors)
    errors = validate_config(
        GlobalSettings(tick_size=0.05),
        [reliance_config(buyback_drop=1.53)])
    assert any("buyback_drop" in e and "tick_size" in e for e in errors)


def test_disabled_stock_skips_strict_checks_but_not_tick_alignment():
    cfg = reliance_config(enabled=False, sell_qty=0, max_shares_to_sell=0)
    assert validate_config(GlobalSettings(), [cfg]) == []
    cfg = reliance_config(enabled=False, reference_price=2486.03)
    assert any("tick_size" in e for e in
               validate_config(GlobalSettings(), [cfg]))


def test_save_load_roundtrip_stock_configs_independent(tmp_path):
    path = str(tmp_path / "config.json")
    store = ConfigStore(path)
    reliance = reliance_config()
    infy = reliance_config(symbol="INFY", reference_price=1520.00,
                           sell_qty=500, max_shares_to_sell=2000,
                           starting_inventory=2000)
    store.save(GlobalSettings(), [reliance, infy])

    store2 = ConfigStore(path)
    gs, stocks = store2.load()
    assert [s.symbol for s in stocks] == ["RELIANCE", "INFY"]
    loaded_reliance = stocks[0]
    assert loaded_reliance.reference_price == 2486.00
    assert loaded_reliance.sell_qty == 1000
    assert loaded_reliance.max_shares_to_sell == 5000

    # Mutating one stock's config leaves the other untouched.
    loaded_reliance.sell_gap = 4.00
    assert stocks[1].sell_gap == 3.00
    store2.save(stocks=stocks)

    store3 = ConfigStore(path)
    _, stocks3 = store3.load()
    by_symbol = {s.symbol: s for s in stocks3}
    assert by_symbol["RELIANCE"].sell_gap == 4.00
    assert by_symbol["INFY"].sell_gap == 3.00
    assert by_symbol["INFY"].sell_qty == 500


def test_export_import_roundtrip(tmp_path):
    src = ConfigStore(str(tmp_path / "src.json"))
    reliance = reliance_config()
    src.save(GlobalSettings(tick_size=0.05), [reliance])

    export_path = str(tmp_path / "export.json")
    src.export(export_path)

    dst = ConfigStore(str(tmp_path / "dst.json"))
    errors = dst.import_(export_path)
    assert errors == []
    assert dst.global_settings.tick_size == 0.05
    assert len(dst.stocks) == 1
    assert dst.stocks[0].symbol == "RELIANCE"
    assert dst.stocks[0].max_shares_to_sell == 5000


def test_import_reports_validation_errors(tmp_path):
    store = ConfigStore(str(tmp_path / "bad.json"))
    store.save(GlobalSettings(), [reliance_config(sell_qty=0)])
    other = ConfigStore(str(tmp_path / "other.json"))
    errors = other.import_(str(tmp_path / "bad.json"))
    assert any("sell_qty" in e for e in errors)
