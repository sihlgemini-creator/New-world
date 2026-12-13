"""Strategy ranking (spec section 11): hard eligibility filters (thresholds
configurable — >=200 trades may be impossible on this dataset), normalized
multi-objective score, Pareto frontier."""
import numpy as np
import pandas as pd


def apply_eligibility(df, rank_cfg):
    """Return df of configs passing ALL hard filters, with reason columns."""
    out = df.copy()
    out["eligible"] = True
    checks = {
        "min_trades": out["n_trades"] >= rank_cfg.get("min_trades", 100),
        "min_profit_factor": out["profit_factor"] >= rank_cfg.get("min_profit_factor", 1.05),
        "max_drawdown_pct": out["max_drawdown_pct"] <= rank_cfg.get("max_drawdown_pct", 30.0),
        "min_win_rate_pct": out["win_rate_pct"] >= rank_cfg.get("min_win_rate_pct", 0.0),
    }
    for name, mask in checks.items():
        out[f"pass_{name}"] = mask.fillna(False) if hasattr(mask, "fillna") else mask
        out["eligible"] &= out[f"pass_{name}"]
    return out[out["eligible"]].reset_index(drop=True)


def _minmax(s, higher_better=True):
    s = pd.to_numeric(s, errors="coerce")
    lo, hi = s.min(skipna=True), s.max(skipna=True)
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        return pd.Series(np.where(s.notna(), 0.5, np.nan), index=s.index)
    z = (s - lo) / (hi - lo)
    return z if higher_better else 1.0 - z


def score_dataframe(df, weights):
    """Normalized [0,1] min-max score per objective, weighted sum. Adds a
    `score` column and returns df sorted by score descending."""
    out = df.copy()
    comp = {
        "expectancy_pct": True,
        "profit_factor": True,
        "sharpe": True,
        "max_drawdown_pct": False,
        "trades_per_month": True,
    }
    total = 0.0
    wsum = 0.0
    for obj, w in weights.items():
        w = float(w)
        if w == 0 or obj not in out.columns:
            continue
        z = _minmax(out[obj], comp.get(obj, True))
        total = total + w * z.fillna(0.0)
        wsum += w
    out["score"] = total / wsum if wsum else np.nan
    return out.sort_values("score", ascending=False).reset_index(drop=True)


def pareto_frontier(df, objectives=None):
    """Non-dominated set: maximize expectancy/pf/sharpe, minimize DD."""
    objectives = objectives or {"expectancy_pct": True, "profit_factor": True,
                                "sharpe": True, "max_drawdown_pct": False}
    d = df.dropna(subset=list(objectives)).reset_index(drop=True)
    if not len(d):
        return d
    vals = np.column_stack([
        d[k].to_numpy(float) if hb else -d[k].to_numpy(float)
        for k, hb in objectives.items()])
    n = len(d)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        # j dominates i if vals[j] >= vals[i] all and > some
        dom = np.all(vals >= vals[i], axis=1) & np.any(vals > vals[i], axis=1)
        if dom.any():
            keep[i] = False
    return d[keep].reset_index(drop=True)
