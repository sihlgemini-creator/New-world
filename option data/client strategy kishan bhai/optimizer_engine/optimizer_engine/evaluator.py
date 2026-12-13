"""Config evaluation: signals (cached per indicator/HTF cfg) + trade sim +
metrics. Shared by the baseline, the random optimizer and walk-forward."""
import hashlib

import numpy as np
import pandas as pd

from .signal_engine import generate_signals
from .trade_simulator import simulate_trades
from .metrics import trade_metrics


class Evaluator:
    def __init__(self, frames, ind_cache, bars1m, entry_rule="direction",
                 allow_equal=False, cost_model=None):
        self.frames = frames            # {tf: ohlcv DataFrame}
        self.ind = ind_cache            # IndicatorCache
        self.bars1m = bars1m
        self.entry_rule = entry_rule
        self.allow_equal = allow_equal
        self._htf_cache = {}            # (htf_tf, rlen, mlen, method) -> htf_df
        self._sig_cache = {}            # key -> signals DataFrame (full history)
        self.cost = cost_model

    def htf_frame(self, htf_tf, rlen, mlen, method):
        key = (int(htf_tf), int(rlen), int(mlen), method)
        if key not in self._htf_cache:
            df = self.frames[key[0]].copy()
            ind = self.ind.get(*key)
            df["RSI"], df["RSI_MA"] = ind["RSI"].values, ind["RSI_MA"].values
            from .signal_engine import htf_filter_states
            bull, bear = htf_filter_states(df["RSI"], df["RSI_MA"],
                                           df["ohlc_valid"].values,
                                           df["Datetime"], key[0])
            df["htf_bull"], df["htf_bear"] = bull, bear
            self._htf_cache[key] = df
        return self._htf_cache[key]

    def signals_for(self, cfg):
        key = (int(cfg["htf_tf"]), cfg["htf_rsi_length"], cfg["htf_rsi_ma_length"],
               cfg["htf_rsi_ma_method"], int(cfg["entry_tf"]),
               cfg["entry_rsi_length"], cfg["entry_rsi_ma_length"],
               cfg["entry_rsi_ma_method"], self.entry_rule, self.allow_equal)
        if key not in self._sig_cache:
            etf = self.frames[key[4]]
            ind = self.ind.get(*key[4:8])
            htf = self.htf_frame(*key[0:4])
            sig = generate_signals(
                etf, htf, ind["RSI"], ind["RSI_MA"],
                entry_rule=self.entry_rule, allow_equal=self.allow_equal)
            self._sig_cache[key] = sig
        return self._sig_cache[key]

    def evaluate(self, cfg, start=None, end=None):
        """Full evaluation of one config. Returns (metrics dict, trades df,
        signals df). Trades filtered to [start, end) by ENTRY time; signal
        generation always uses FULL history (no warm-up reset)."""
        sig = self.signals_for(cfg)
        if start is not None or end is not None:
            m = pd.Series(True, index=sig.index)
            if start is not None:
                m &= sig["signal_ts"] >= pd.Timestamp(start)
            if end is not None:
                m &= sig["signal_ts"] < pd.Timestamp(end)
            sig = sig[m].reset_index(drop=True)
        trades = simulate_trades(
            sig, self.bars1m, cfg["sl_pct"], cfg["tp_pct"],
            cfg["max_holding_min"], cfg.get("exit_eod", True))
        met = trade_metrics(trades, cfg["sl_pct"], cfg["tp_pct"])
        if self.cost is not None and len(trades):
            drag = self.cost.round_turn_cost_pct() / 100.0
            met["net_pnl_pct"] = met["gross_pnl_pct"] - drag * 100 * len(trades)
        else:
            met["net_pnl_pct"] = met.get("gross_pnl_pct", np.nan)
        met["config_id"] = config_id(cfg)
        return met, trades, sig


def config_id(cfg):
    s = "|".join(str(cfg.get(k, "")) for k in sorted(cfg))
    return hashlib.md5(s.encode()).hexdigest()[:12]


def sample_random_configs(opt_cfg, n, seed, existing_ids=None):
    """Uniform random sampling across the full space (no staging)."""
    rng = np.random.default_rng(seed)
    keys = ["htf_tf", "entry_tf", "htf_rsi_length", "htf_rsi_ma_length",
            "htf_rsi_ma_method", "entry_rsi_length", "entry_rsi_ma_length",
            "entry_rsi_ma_method", "sl_pct", "tp_pct", "max_holding_min"]
    plural = {"sl_pct": "sl_pcts", "tp_pct": "tp_pcts",
              "max_holding_min": "max_holding_mins",
              "htf_rsi_ma_method": "ma_methods",
              "entry_rsi_ma_method": "ma_methods"}
    spaces = {k: opt_cfg[plural.get(k, k + "s")] for k in keys}
    seen = set(existing_ids or [])
    out = []
    total_space = int(np.prod([len(v) for v in spaces.values()]))
    target = min(n, total_space)
    attempts = 0
    max_attempts = 100 * max(n, 1000)
    while len(out) < target and attempts < max_attempts:
        attempts += 1
        cfg = {k: spaces[k][int(rng.integers(len(spaces[k])))] for k in keys}
        cfg["entry_rule"] = opt_cfg.get("entry_rule", "direction")
        cfg["exit_eod"] = True
        cid = config_id(cfg)
        if cid in seen:
            continue
        seen.add(cid)
        cfg["config_id"] = cid
        out.append(cfg)
    return out
