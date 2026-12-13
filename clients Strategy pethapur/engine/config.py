"""Configuration for the NIFTY dual-SuperTrend options backtest.

All assumptions that cannot be derived from the data are declared here.
"""
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class Paths:
    st_a: str = "NSE_NIFTY, 30 st 7.3.csv"
    st_b: str = "NSE_NIFTY, 30, tf st 7,2.csv"
    option_raw_root: str = "E:/option data"
    cache_dir: str = "data_cache"
    results_dir: str = "results"


@dataclass
class Strategy:
    # candle timestamps are candle OPEN times; candle = [t, t+30min)
    candle_minutes: int = 30
    session_start: str = "09:15"
    session_end: str = "15:30"
    # premium selection targets and tolerances
    short_target: float = 50.0
    short_lots: int = 2
    hedge_target: float = 10.0
    hedge_lots: int = 1
    next_expiry_target: float = 100.0
    next_expiry_lots: int = 1
    max_deviation: float = 15.0        # max |premium - target| to accept a contract
    allow_overlap: bool = False
    # expiry-day policy: force-close all legs at the 30-min bar closest to
    # configured time on expiry day of any leg
    expiry_exit_time: str = "15:15"
    # Close-based per-leg TP/SL (fraction of that leg's entry premium E; None disables).
    # SELL leg: TP when candle CLOSE <= E*(1-leg_tp_pct), SL when CLOSE >= E*(1+leg_sl_pct)
    #           (100% SL = leg_sl_pct 1.0, premium doubles).
    # BUY leg:  TP when candle CLOSE >= E*(1+leg_tp_pct), SL when CLOSE <= E*(1-leg_sl_pct).
    # Checked every bar on tp_sl_leg; on hit the WHOLE structure exits at that candle's
    # close. When neither hits, the dual-SuperTrend signal exit applies as before.
    tp_sl_leg: str = "short"     # which leg carries the TP/SL: short / hedge / next_expiry / None
    leg_tp_pct: float = None
    leg_sl_pct: float = None
    # Optional VIX entry filter: skip opening a structure when India VIX at the
    # execution candle is within [vix_block_min, vix_block_max] (inclusive).
    # None disables. vix_csv: minute/any-frequency CSV with 'date' + 'close'.
    vix_csv: str = None
    vix_block_min: float = None
    vix_block_max: float = None
    # TP/SL monitoring frequency in minutes. Must be <= candle_minutes.
    # If smaller than candle_minutes, the short leg's TP/SL is checked on every
    # option-data candle close of this size (data granularity permitting)
    # instead of only at candle_minutes closes. Exit fills at the breaching bar's close.
    monitor_minutes: int = 30
    # After an exit with reason SIGNAL, skip this many subsequent signal entries
    # (the immediate reverse/fresh entry is delayed by N signals). 0 disables.
    signal_reentry_delay: int = 0


@dataclass
class Costs:
    # Explicit cost modes: "zero_cost", "realistic_cost", "custom_cost"
    cost_mode: str = "zero_cost"
    brokerage_per_order: float = 0.0          # flat per executed order
    stt_sell_pct: float = 0.0                 # % of premium on sell side
    exchange_txn_pct: float = 0.0             # % of premium, NSE options
    gst_pct: float = 0.0                      # on brokerage + txn charges
    sebi_per_crore: float = 0.0               # Rs per crore of premium
    stamp_duty_buy_pct: float = 0.0           # % of premium on buy side
    slippage_pct: float = 0.0                 # % of premium applied against the trade
    # Lot-size scenario. "fixed65" = requested scenario: a fixed 65 units per lot
    # applied to every leg (NOT historically accurate contract sizing).
    # "historical" = NSE-circular schedule below.
    lot_size_mode: str = "fixed65"
    fixed_lot_size: int = 65

    def apply_cost_mode(self, mode: str):
        self.cost_mode = mode
        if mode == "zero_cost":
            self.brokerage_per_order = 0.0
            self.stt_sell_pct = 0.0
            self.exchange_txn_pct = 0.0
            self.gst_pct = 0.0
            self.sebi_per_crore = 0.0
            self.stamp_duty_buy_pct = 0.0
            self.slippage_pct = 0.0
        elif mode == "realistic_cost":
            self.brokerage_per_order = 20.0
            self.stt_sell_pct = 0.0625
            self.exchange_txn_pct = 0.053
            self.gst_pct = 18.0
            self.sebi_per_crore = 10.0
            self.stamp_duty_buy_pct = 0.0001
            self.slippage_pct = 0.5
        elif mode == "custom_cost":
            pass
        else:
            raise ValueError(f"Unknown cost_mode: '{mode}'. Must be 'zero_cost', 'realistic_cost', or 'custom_cost'")

    def is_zero_cost(self) -> bool:
        return (self.cost_mode == "zero_cost" and
                self.brokerage_per_order == 0.0 and
                self.stt_sell_pct == 0.0 and
                self.exchange_txn_pct == 0.0 and
                self.gst_pct == 0.0 and
                self.sebi_per_crore == 0.0 and
                self.stamp_duty_buy_pct == 0.0 and
                self.slippage_pct == 0.0)

    def __post_init__(self):
        if self.cost_mode in ("zero_cost", "realistic_cost"):
            self.apply_cost_mode(self.cost_mode)
    # NIFTY lot size history, validated against NSE circulars:
    #  - NSE circular 02-Apr-2024: 50 -> 25, contracts introduced from 26-Apr-2024
    #    (https://zerodha.com/marketintel/bulletin/375282/)
    #  - NSE circular 18-Oct-2024 (128/2024, FAOP64625): 25 -> 75, contracts
    #    introduced from 20-Nov-2024
    #    (https://nsearchives.nseindia.com/content/circulars/FAOP64625.pdf)
    #  - NSE circular 03-Oct-2025 (FAOP70616): 75 -> 65, contracts introduced
    #    after the 30-Dec-2025 expiry
    #    (https://nsearchives.nseindia.com/content/circulars/FAOP70616.pdf)
    # Trade date is used as proxy for contract-introduction date (documented
    # approximation; weekly current-expiry contracts are introduced shortly
    # before expiry, so the proxy is near-exact away from transition windows).
    lot_sizes: dict = field(default_factory=lambda: {
        "2022-01-01": 50,
        "2024-04-26": 25,
        "2024-11-20": 75,
        "2025-12-31": 65,
    })


@dataclass
class Report:
    capital: float = 1_000_000.0     # notional capital for Sharpe/CAGR (documented assumption)


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    strategy: Strategy = field(default_factory=Strategy)
    costs: Costs = field(default_factory=Costs)
    report: Report = field(default_factory=Report)

    @staticmethod
    def load(path="config.json"):
        cfg = Config()
        p = Path(path)
        if p.exists():
            raw = json.loads(p.read_text())
            for section in ("paths", "strategy", "costs", "report"):
                if section in raw:
                    cur = asdict(getattr(cfg, section))
                    cur.update(raw[section])
                    setattr(cfg, section, type(getattr(cfg, section))(**cur))
        return cfg

    def save(self, path="config.json"):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

