"""
TA-Lib complete function inventory builder.

Enumerates every function in the installed official TA-Lib, records:
  name, group, inputs, outputs, parameters (+defaults), output flags,
  empirical warm-up/lookback (first valid output index on synthetic data),
  and applicability to OHLC / OHLCV (volume) input data.

Output: research/talib_inventory.json + research/talib_inventory.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import talib
from talib import abstract

OUT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------- synthetic data
N = 3000
rng = np.random.default_rng(42)
rets = rng.normal(0, 0.001, N)
close = 22000 * np.exp(np.cumsum(rets))
high = close * (1 + np.abs(rng.normal(0, 0.0008, N)))
low = close * (1 - np.abs(rng.normal(0, 0.0008, N)))
open_ = np.roll(close, 1)
open_[0] = close[0]
volume = rng.integers(1000, 100000, N).astype(float)
SYNTH = {
    "open": open_.astype(float),
    "high": high.astype(float),
    "low": low.astype(float),
    "close": close.astype(float),
    "volume": volume,
}

INPUT_ALIASES = {
    "price": ["close"],
    "prices": ["high", "low", "close"],  # passed positionally in order given
}


def build_inputs(input_names: dict) -> list:
    """Return positional arrays in TA-Lib's documented input order."""
    arrays = []
    for key, names in input_names.items():
        if isinstance(names, str):
            names = [names]
        for n in names:
            key = n.lower()
            if key == "periods":  # MAVP: variable-period array input
                arrays.append(np.full(N, 14.0))
            else:
                arrays.append(SYNTH[key])
    return arrays


def empirical_lookback(fname: str, params: dict, inputs: list):
    """First index at which ALL outputs are non-NaN, using default params."""
    try:
        fn = abstract.Function(fname)
        if params:
            fn.parameters = params
        result = fn(*inputs)
        outputs = result if isinstance(result, tuple) else (result,)
        first_valid = 0
        any_valid = False
        for out in outputs:
            arr = np.asarray(out, dtype=float)
            valid = np.where(~np.isnan(arr))[0]
            if len(valid) == 0:
                continue
            any_valid = True
            first_valid = max(first_valid, int(valid[0]))
        return first_valid if any_valid else None
    except Exception as e:
        return f"ERROR: {e}"


def main():
    groups = talib.get_function_groups()
    inventory = []
    for fname in sorted(talib.get_functions()):
        fn = abstract.Function(fname)
        info = fn.info
        params = info.get("parameters", {})
        inputs = build_inputs(info.get("input_names", {}))
        needs_volume = any(
            "volume" in (n if isinstance(n, str) else " ".join(n)).lower()
            for n in info.get("input_names", {}).values()
        )
        lookback = empirical_lookback(fname, {}, inputs)
        inventory.append({
            "name": fname,
            "display_name": info.get("display_name", ""),
            "group": info.get("group", ""),
            "input_names": info.get("input_names", {}),
            "parameters": params,
            "output_names": info.get("output_names", []),
            "output_flags": {k: v for k, v in info.get("output_flags", {}).items()},
            "function_flags": info.get("function_flags") or [],
            "needs_volume": needs_volume,
            "empirical_lookback_default": lookback,
        })

    with open(OUT_DIR / "talib_inventory.json", "w") as f:
        json.dump({
            "talib_version": talib.__version__,
            "total_functions": len(inventory),
            "groups": {g: len(v) for g, v in groups.items()},
            "functions": inventory,
        }, f, indent=2, default=str)

    df = pd.DataFrame([{
        "name": r["name"],
        "group": r["group"],
        "params": json.dumps(r["parameters"]),
        "outputs": ",".join(r["output_names"]),
        "needs_volume": r["needs_volume"],
        "lookback_default": r["empirical_lookback_default"],
    } for r in inventory])
    df.to_csv(OUT_DIR / "talib_inventory.csv", index=False)

    print(f"talib {talib.__version__}: {len(inventory)} functions inventoried")
    errs = df[df["lookback_default"].astype(str).str.startswith("ERROR")]
    print(f"errors: {len(errs)}")
    if len(errs):
        print(errs.to_string())


if __name__ == "__main__":
    sys.exit(main())
