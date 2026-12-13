"""JSON persistence for GlobalSettings and per-stock StockConfigs."""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import List, Tuple

from .models import GlobalSettings, StockConfig


def _aligns_with_tick(value: float, tick: float) -> bool:
    if tick <= 0:
        return True
    ratio = round(value / tick)
    return abs(value - ratio * tick) < 1e-6


def validate_config(global_settings: GlobalSettings,
                    stocks: List[StockConfig]) -> List[str]:
    """Return a list of human-readable validation error strings (empty = valid)."""
    errors: List[str] = []
    tick = global_settings.tick_size

    for s in stocks:
        tag = f"stock '{s.symbol or '?'}'"
        if s.enabled:
            if s.reference_price <= 0:
                errors.append(f"{tag}: reference_price must be > 0")
            if s.sell_gap <= 0:
                errors.append(f"{tag}: sell_gap must be > 0")
            if s.buyback_drop <= 0:
                errors.append(f"{tag}: buyback_drop must be > 0")
            if s.sell_qty <= 0:
                errors.append(f"{tag}: sell_qty must be > 0")
            if s.buyback_qty <= 0:
                errors.append(f"{tag}: buyback_qty must be > 0")
            if s.max_shares_to_sell <= 0:
                errors.append(f"{tag}: max_shares_to_sell must be > 0")
            if s.sell_qty > 0 and s.max_shares_to_sell > 0 and \
                    s.max_shares_to_sell % s.sell_qty != 0:
                errors.append(
                    f"{tag}: max_shares_to_sell ({s.max_shares_to_sell}) must be "
                    f"divisible by sell_qty ({s.sell_qty})")
            if s.sell_qty > 0 and s.starting_inventory < s.sell_qty:
                errors.append(
                    f"{tag}: starting_inventory ({s.starting_inventory}) must be "
                    f">= sell_qty ({s.sell_qty})")
        if s.reference_price > 0 and not _aligns_with_tick(s.reference_price, tick):
            errors.append(f"{tag}: reference_price {s.reference_price} not aligned "
                          f"to tick_size {tick}")
        if s.sell_gap > 0 and not _aligns_with_tick(s.sell_gap, tick):
            errors.append(f"{tag}: sell_gap {s.sell_gap} not aligned to tick_size {tick}")
        if s.buyback_drop > 0 and not _aligns_with_tick(s.buyback_drop, tick):
            errors.append(f"{tag}: buyback_drop {s.buyback_drop} not aligned "
                          f"to tick_size {tick}")
    return errors


class ConfigStore:
    """Loads/saves/exports/imports a JSON config file."""

    def __init__(self, path: str = "config.json"):
        self.path = path
        self.global_settings = GlobalSettings()
        self.stocks: List[StockConfig] = []

    def load(self) -> Tuple[GlobalSettings, List[StockConfig]]:
        if not os.path.exists(self.path):
            return self.global_settings, self.stocks
        with open(self.path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        self.global_settings = GlobalSettings.from_dict(data.get("global_settings", {}))
        self.stocks = [StockConfig(**{k: v for k, v in s.items()
                                      if k in StockConfig.__dataclass_fields__})
                       for s in data.get("stocks", [])]
        return self.global_settings, self.stocks

    def save(self, global_settings: GlobalSettings = None,
             stocks: List[StockConfig] = None) -> None:
        gs = global_settings or self.global_settings
        st = stocks if stocks is not None else self.stocks
        data = {"global_settings": gs.to_dict(),
                "stocks": [asdict(s) for s in st]}
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        self.global_settings, self.stocks = gs, st

    def export(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"global_settings": self.global_settings.to_dict(),
                       "stocks": [asdict(s) for s in self.stocks]}, fh, indent=2)

    def import_(self, path: str) -> List[str]:
        """Import a config file into memory; returns validation errors."""
        other = ConfigStore(path)
        gs, stocks = other.load()
        errors = validate_config(gs, stocks)
        self.global_settings, self.stocks = gs, stocks
        return errors
