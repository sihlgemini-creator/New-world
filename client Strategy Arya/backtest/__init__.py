"""EMA 9 + VWAP crossover NIFTY ATM options backtest package."""

import json
import os


def load_config(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "backtest", "config.json")
    with open(path) as f:
        return json.load(f)


def lot_size_for(config, date):
    d = str(date)[:10]
    for rule in config["lot_sizes"]:
        if rule["from"] <= d <= rule["to"]:
            return rule["lot"]
    return config["lot_sizes"][-1]["lot"]
