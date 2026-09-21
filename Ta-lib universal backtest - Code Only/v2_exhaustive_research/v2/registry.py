"""V2 registry: reads V1 registry (READ-ONLY) and builds full parameter specs.

Rules (docs/11 §4/§5/§6/§27):
- every numeric param expanded to a full documented range (min/max/step/reason)
- full cross product per indicator, systematic-stride cap at 400 (logged)
- fast < slow constraint enforced where both exist
- MAVP: minperiod <= maxperiod enforced (V1 inverted configs banned);
  periods driver = adaptive causal ATR-rank (see compute.py)
- no candlestick patterns (already excluded in V1 registry)
"""
import itertools
import json
from pathlib import Path

import pandas as pd

from . import config

V1_REG = Path(__file__).resolve().parents[2] / "indicator_registry" / "master_registry.json"


def _expand(grid_vals):
    """V1 axis values -> V2 full range. <=40 ints: full range; else stride <=45."""
    lo, hi = int(min(grid_vals)), int(max(grid_vals))
    lo = max(lo, 1)
    if hi - lo + 1 <= 40:
        vals = list(range(lo, hi + 1))
        step = 1
    else:
        step = max(1, round((hi - lo) / 44))
        vals = list(range(lo, hi + 1, step))
        if hi not in vals:
            vals.append(hi)
    return vals, step


def build(force_rebuild=False, mode="explicit"):
    out_json = config.REG / "v2_registry.json"
    if out_json.exists() and not force_rebuild:
        return json.load(open(out_json))
    v1 = json.load(open(V1_REG))
    specs, registry = [], {}
    for f in v1["functions"]:
        if f["status"] != "active":
            continue
        name, lib = f["name"], f["library"]
        grid = f.get("param_grid") or {}
        param_lists, spec_rows = {}, []
        for p, vals in grid.items():
            if p == "matype":
                param_lists[p] = sorted(set(int(v) for v in vals)) or [0]
                spec_rows.append((name, p, min(param_lists[p]), max(param_lists[p]),
                                  1, "enum", "TA-Lib MA type enum (categorical)"))
                continue
            try:
                vals = [v for v in vals if isinstance(v, (int, float))]
                if not vals:
                    continue
                if mode == "explicit":
                    vals2 = sorted(set(vals))
                    step = vals2[1] - vals2[0] if len(vals2) > 1 else 0
                else:
                    vals2, step = _expand(vals)
                if not vals2:
                    continue
            except Exception:
                continue
            param_lists[p] = vals2
            spec_rows.append((name, p, min(vals2), max(vals2), step,
                              "numeric",
                              "explicit registry finite-grid values"))
        # cross product with constraints
        keys = list(param_lists)
        combos = list(itertools.product(*(param_lists[k] for k in keys))) if keys else [()]
        cleaned = []
        for c in combos:
            d = dict(zip(keys, c))
            fp = d.get("fastperiod"); sp = d.get("slowperiod")
            if fp is not None and sp is not None and fp >= sp:
                continue
            tp1 = d.get("timeperiod1"); tp2 = d.get("timeperiod2"); tp3 = d.get("timeperiod3")
            if tp1 is not None and tp2 is not None and tp1 >= tp2:
                continue
            if tp2 is not None and tp3 is not None and tp2 >= tp3:
                continue
            if name == "MAVP":
                mn, mx = d.get("minperiod"), d.get("maxperiod")
                if mn is not None and mx is not None and mn > mx:
                    continue            # V2 fix: inverted MAVP banned (§27)
            if d.get("acceleration") is not None and d.get("maximum") is not None \
                    and d["acceleration"] > d["maximum"]:
                continue
            cleaned.append(d)
        # MAMA: TA-Lib requires 0 < slowlimit < fastlimit < 1
        if name == "MAMA":
            cleaned = [c for c in cleaned
                       if 0 < c.get("slowlimit", 0.05) < c.get("fastlimit", 0.5) < 1]
            if not cleaned:
                cleaned = [{"fastlimit": 0.5, "slowlimit": 0.05},
                           {"fastlimit": 0.7, "slowlimit": 0.1},
                           {"fastlimit": 0.9, "slowlimit": 0.1},
                           {"fastlimit": 0.3, "slowlimit": 0.03}]
                specs.append({"indicator": "MAMA", "parameter": "fastlimit/slowlimit",
                              "min": 0.03, "max": 0.9, "step": "grid", "kind": "float",
                              "reason": "V2 fix: TA-Lib requires 0<slowlimit<fastlimit<1; V1 grid invalid"})
        
        # Zero capping for exhaustive research
        registry[name] = {"library": lib, "level": f["level"],
                          "needs_volume": bool(f.get("needs_volume")),
                          "n_outputs": f.get("n_outputs", 1),
                          "configs": cleaned, "capped": False,
                          "n_possible": len(combos)}
        for r in spec_rows:
            specs.append({"indicator": r[0], "parameter": r[1], "min": r[2],
                          "max": r[3], "step": r[4], "kind": r[5],
                          "reason": r[6]})
        if not spec_rows:
            specs.append({"indicator": name, "parameter": "(none)", "min": "",
                          "max": "", "step": "", "kind": "no params",
                          "reason": "parameterless indicator"})

    # Dedicated Volume & Orderflow Indicator Universe
    vol_indicators = {
        "VWAP": {
            "library": "pandas_ta", "level": 2, "needs_volume": True, "n_outputs": 3,
            "configs": [
                {"anchor": "session", "stdev": 1.0},
                {"anchor": "session", "stdev": 2.0},
                {"anchor": "session", "stdev": 3.0},
                {"anchor": "rolling", "period": 5, "stdev": 2.0},
                {"anchor": "rolling", "period": 10, "stdev": 2.0},
                {"anchor": "rolling", "period": 20, "stdev": 2.0},
            ],
            "capped": False, "n_possible": 6
        },
        "CMF": {
            "library": "ta-lib", "level": 1, "needs_volume": True, "n_outputs": 1,
            "configs": [{"timeperiod": p} for p in [14, 20, 21, 28, 35]],
            "capped": False, "n_possible": 5
        },
        "ADOSC": {
            "library": "ta-lib", "level": 1, "needs_volume": True, "n_outputs": 1,
            "configs": [{"fastperiod": f, "slowperiod": s} for f, s in [(3, 10), (5, 15), (7, 21)]],
            "capped": False, "n_possible": 3
        },
        "OBV": {
            "library": "ta-lib", "level": 1, "needs_volume": True, "n_outputs": 2,
            "configs": [{"ema_period": p} for p in [9, 21, 50]],
            "capped": False, "n_possible": 3
        },
        "MFI": {
            "library": "ta-lib", "level": 1, "needs_volume": True, "n_outputs": 1,
            "configs": [{"timeperiod": p} for p in [9, 14, 21, 28]],
            "capped": False, "n_possible": 4
        },
        "VW_MACD": {
            "library": "pandas_ta", "level": 2, "needs_volume": True, "n_outputs": 3,
            "configs": [
                {"fastperiod": 8, "slowperiod": 21, "signalperiod": 5},
                {"fastperiod": 12, "slowperiod": 26, "signalperiod": 9}
            ],
            "capped": False, "n_possible": 2
        },
        "VWMA": {
            "library": "pandas_ta", "level": 2, "needs_volume": True, "n_outputs": 2,
            "configs": [{"timeperiod": p} for p in [9, 14, 20, 50, 100, 200]],
            "capped": False, "n_possible": 6
        },
        "VROC": {
            "library": "pandas_ta", "level": 2, "needs_volume": True, "n_outputs": 2,
            "configs": [{"timeperiod": p, "slowperiod": s} for p, s in [(10, 30), (14, 40), (20, 50)]],
            "capped": False, "n_possible": 3
        },
        "EOM_FI": {
            "library": "pandas_ta", "level": 2, "needs_volume": True, "n_outputs": 2,
            "configs": [{"eom_period": 14, "fi_period": 13}, {"eom_period": 20, "fi_period": 21}],
            "capped": False, "n_possible": 2
        },
        "PVT_KVO": {
            "library": "pandas_ta", "level": 2, "needs_volume": True, "n_outputs": 2,
            "configs": [{"fastperiod": 34, "slowperiod": 55, "signalperiod": 13}],
            "capped": False, "n_possible": 1
        }
    }
    for k, v in vol_indicators.items():
        registry[k] = v

    config.REG.mkdir(exist_ok=True)
    json.dump(registry, open(out_json, "w"), indent=2)
    pd.DataFrame(specs).to_csv(config.REG / "param_specs.csv", index=False)
    return registry



if __name__ == "__main__":
    reg = build()
    n_cfg = sum(len(v["configs"]) for v in reg.values())
    print("indicators:", len(reg), "total configs:", n_cfg,
          "capped:", sum(1 for v in reg.values() if v["capped"]))
