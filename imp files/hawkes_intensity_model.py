"""Hawkes intensity model — SECOND independent validation layer.

Source of truth: the provided Hawkes implementation (LiveHawkesBacktester).
The event definitions, weights, rolling lookbacks, decay and intensity
calculations are preserved exactly:

    large_return      weight 1   |log_ret| > k * rolling_vol
    volatility_spike  weight 1   rolling_vol > vol_mean * vol_multiplier
    breakout          weight 2   close > rolling max of prior 20 closes
    breakdown         weight 2   close < rolling min of prior 20 closes
    momentum_burst    weight 1   3 consecutive same-sign log returns

    intensity_score      = weighted event score          <- the trade filter
    hawkes_intensity[t]  = decay * hawkes_intensity[t-1] + intensity_score[t]
    normalized_intensity = rolling min-max over norm_window

Trading rule (nothing else is a Hawkes filter):
    
    intensity_score in {0,1,2,3,4,5} -> ALLOW

The model processes COMPLETED 15m candles only, one at a time, in order.
Every completed candle's state is persisted so historical replay and live
processing are deterministic and a 3m signal always retrieves the Hawkes
state of the latest completed 15m candle at the signal timestamp — never a
future state, never the latest database row blindly.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from storage.sqlite import connect, read_state, write_state

try:
    from config import PASSIVE_BULLBEAR_CATEGORY, PASSIVE_CATEGORY
except Exception:  # pragma: no cover - defensive fallback if config.py differs
    PASSIVE_CATEGORY = "PASSIVE"
    PASSIVE_BULLBEAR_CATEGORY = "PASSIVE_BULLBEAR"

log = logging.getLogger("NiftyPipeline.Hawkes")

EVENT_WEIGHTS = {
    "large_return": 1.0,
    "volatility_spike": 1.0,
    "breakout": 2.0,
    "breakdown": 2.0,
    "momentum_burst": 1.0,
}

# ---------------------------------------------------------------------------
# Strategy filter thresholds — read by every strategy function below.
# ---------------------------------------------------------------------------
STANDARD_MAX_INTENSITY_SCORE = 5
STANDARD_MIN_HAWKES = 3.9
STANDARD_MIN_NORMALIZED = 0.28

BULLBEAR_MIN_HAWKES = 8.0
BULLBEAR_MAX_HAWKES = 10.0

SCHEMA = """
CREATE TABLE IF NOT EXISTS hawkes_candle_state(
    timestamp TEXT PRIMARY KEY,
    close REAL NOT NULL,
    rolling_vol REAL,
    large_return INTEGER NOT NULL,
    volatility_spike INTEGER NOT NULL,
    breakout INTEGER NOT NULL,
    breakdown INTEGER NOT NULL,
    momentum_burst INTEGER NOT NULL,
    intensity_score REAL NOT NULL,
    hawkes_intensity REAL NOT NULL,
    normalized_intensity REAL NOT NULL,
    standard_filter_pass INTEGER NOT NULL DEFAULT 0,
    bullbear_filter_pass INTEGER NOT NULL DEFAULT 0
)
"""


# ---------------------------------------------------------------------------
# Strategy filter layer
# ---------------------------------------------------------------------------
def standard_trade_allowed(state: dict) -> bool:
    """Standard trade filter: uses intensity score, Hawkes intensity, and
    normalized intensity.
    """
    return (
        float(state.get("intensity_score", float("inf"))) <= STANDARD_MAX_INTENSITY_SCORE
        and float(state.get("hawkes_intensity", float("-inf"))) > STANDARD_MIN_HAWKES
        and float(state.get("normalized_intensity", float("-inf"))) > STANDARD_MIN_NORMALIZED
    )


def bull_bear_trade_allowed(state: dict) -> bool:
    """Bull / Bear trade filter: Hawkes intensity must sit in a fixed band.
    """
    hi = float(state.get("hawkes_intensity", float("-inf")))
    return BULLBEAR_MIN_HAWKES <= hi <= BULLBEAR_MAX_HAWKES


def hawkes_trade_allowed(state: dict, trade_type: str = "STANDARD") -> bool:
    """Dispatcher for the Hawkes strategy filters.

    trade_type may be 'STANDARD', 'BULL', or 'BEAR'. Anything other than
    BULL/BEAR routes to the standard filter.
    """
    tt = str(trade_type or "STANDARD").upper()
    if tt in ("BULL", "BEAR"):
        return bull_bear_trade_allowed(state)
    return standard_trade_allowed(state)


def get_trade_decision(state: dict, trade_type: str = "STANDARD") -> dict:
    """Return the minimal decision surface consumed by downstream modules.

    This function does NOT expose intensity, score, probabilities, or any
    internal Hawkes calculations. It returns only:

        trade_allowed  : bool
        trade_category : "PASSIVE" | "PASSIVE_BULLBEAR"

    Rules
    -----
    - A missing/empty state means the trade is not allowed and is treated as
      ``PASSIVE``.
    - For BULL/BEAR signal types, the trade category is always
      ``PASSIVE_BULLBEAR`` when allowed, otherwise ``PASSIVE``.
    - For STANDARD signal types, the category is ``PASSIVE_BULLBEAR`` only when
      the BullBear filter also passes, otherwise ``PASSIVE``.
    """
    if not state:
        return {"trade_allowed": False, "trade_category": PASSIVE_CATEGORY}

    tt = str(trade_type or "STANDARD").upper()
    if tt in ("BULL", "BEAR"):
        allowed = bull_bear_trade_allowed(state)
        category = PASSIVE_BULLBEAR_CATEGORY if allowed else PASSIVE_CATEGORY
        return {"trade_allowed": allowed, "trade_category": category}

    allowed = standard_trade_allowed(state)
    bullbear_pass = bool(state.get("bullbear_filter_pass", 0))
    category = PASSIVE_BULLBEAR_CATEGORY if (allowed and bullbear_pass) else PASSIVE_CATEGORY
    return {"trade_allowed": allowed, "trade_category": category}


def _add_strategy_flags(row: dict) -> None:
    """Mutate a Hawkes state row dict in place to include the two Boolean
    strategy flags (stored as 1/0 for SQLite).
    """
    row["standard_filter_pass"] = int(standard_trade_allowed(row))
    row["bullbear_filter_pass"] = int(bull_bear_trade_allowed(row))


class HawkesIntensityModel:
    """Deterministic, timestamp-pinned Hawkes layer over completed 15m candles."""

    def __init__(self, db_path: Path, k: float = 1.5, vol_multiplier: float = 1.5,
                 rolling_window: int = 20, decay: float = 0.8,
                 norm_window: int = 200, vol_mean_window: int = 300,
                 warmup_candles: int = 1000):
        self.db_path = db_path
        self.k = float(k)
        self.vol_multiplier = float(vol_multiplier)
        self.rolling_window = int(rolling_window)
        self.decay = float(decay)
        self.norm_window = int(norm_window)
        self.vol_mean_window = int(vol_mean_window)
        self.warmup_candles = int(warmup_candles)
        self._lock = threading.RLock()
        with connect(self.db_path) as conn:
            conn.execute(SCHEMA)
            # Ensure the two strategy-flag columns exist for tables created
            # before this schema revision.
            for col, ddl in (
                ("standard_filter_pass", "INTEGER NOT NULL DEFAULT 0"),
                ("bullbear_filter_pass", "INTEGER NOT NULL DEFAULT 0"),
            ):
                try:
                    conn.execute(f"ALTER TABLE hawkes_candle_state ADD COLUMN {col} {ddl}")
                except sqlite3.OperationalError:
                    pass

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------
    def _last_stored_ts(self) -> Optional[str]:
        with connect(self.db_path) as conn:
            row = conn.execute("SELECT MAX(timestamp) AS ts FROM hawkes_candle_state").fetchone()
        return row["ts"] if row and row["ts"] else None

    def _stored_rows(self, limit: int) -> list[dict]:
        with connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM hawkes_candle_state ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def _insert_rows(self, rows: list[dict]) -> None:
        with connect(self.db_path) as conn:
            conn.executemany(
                """INSERT OR IGNORE INTO hawkes_candle_state
                   (timestamp, close, rolling_vol, large_return, volatility_spike,
                    breakout, breakdown, momentum_burst, intensity_score,
                    hawkes_intensity, normalized_intensity,
                    standard_filter_pass, bullbear_filter_pass)
                   VALUES(:timestamp,:close,:rolling_vol,:large_return,:volatility_spike,
                    :breakout,:breakdown,:momentum_burst,:intensity_score,
                    :hawkes_intensity,:normalized_intensity,
                    :standard_filter_pass,:bullbear_filter_pass)""",
                rows,
            )

    # ------------------------------------------------------------------
    # Provided math — batch path (mirrors run_backtest warmup formulas)
    # ------------------------------------------------------------------
    def _batch_compute(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["log_return"] = np.log(out["close"] / out["close"].shift(1))
        out["rolling_vol"] = out["log_return"].rolling(window=self.rolling_window).std()
        rolling_max = out["close"].rolling(window=self.rolling_window).max()
        rolling_min = out["close"].rolling(window=self.rolling_window).min()
        vol_mean = out["rolling_vol"].rolling(window=self.vol_mean_window).mean().bfill()

        out["large_return"] = (out["log_return"].abs() > self.k * out["rolling_vol"]).astype(int)
        out["volatility_spike"] = (out["rolling_vol"] > vol_mean * self.vol_multiplier).astype(int)
        out["breakout"] = (out["close"] > rolling_max.shift(1)).astype(int)
        out["breakdown"] = (out["close"] < rolling_min.shift(1)).astype(int)
        pos_burst = (out["log_return"] > 0) & (out["log_return"].shift(1) > 0) & (out["log_return"].shift(2) > 0)
        neg_burst = (out["log_return"] < 0) & (out["log_return"].shift(1) < 0) & (out["log_return"].shift(2) < 0)
        out["momentum_burst"] = (pos_burst | neg_burst).astype(int)
        for col in EVENT_WEIGHTS:
            out[col] = out[col].fillna(0).astype(int)
        out["intensity_score"] = sum(self_weight * out[name] for name, self_weight in
                                     ((n, w) for n, w in EVENT_WEIGHTS.items()))
        hawkes = np.zeros(len(out))
        scores = out["intensity_score"].values
        for t in range(1, len(out)):
            hawkes[t] = self.decay * hawkes[t - 1] + scores[t]
        out["hawkes_intensity"] = hawkes
        roll_min = out["hawkes_intensity"].rolling(window=self.norm_window).min()
        roll_max = out["hawkes_intensity"].rolling(window=self.norm_window).max()
        out["normalized_intensity"] = ((out["hawkes_intensity"] - roll_min) / (roll_max - roll_min)).fillna(0)

        # ------------------------------------------------------------------
        # Strategy flags derived from the unchanged Hawkes math.
        # ------------------------------------------------------------------
        out["standard_filter_pass"] = (
            (out["intensity_score"] <= STANDARD_MAX_INTENSITY_SCORE) &
            (out["hawkes_intensity"] > STANDARD_MIN_HAWKES) &
            (out["normalized_intensity"] > STANDARD_MIN_NORMALIZED)
        ).astype(int)
        out["bullbear_filter_pass"] = (
            (out["hawkes_intensity"] >= BULLBEAR_MIN_HAWKES) &
            (out["hawkes_intensity"] <= BULLBEAR_MAX_HAWKES)
        ).astype(int)
        return out

    # ------------------------------------------------------------------
    # Provided math — incremental path (mirrors process_new_candle)
    # ------------------------------------------------------------------
    def _process_new_candle(self, close: float, history: list[dict]) -> dict:
        """history: stored rows strictly before this candle (chronological)."""
        prev_close = float(history[-1]["close"])
        log_ret = float(np.log(close / prev_close))

        closes = [float(h["close"]) for h in history[-(self.rolling_window + 1):]] + [close]
        window_closes = pd.Series(closes)
        rolling_vols = float(np.log(window_closes / window_closes.shift(1)).dropna().std())

        prior_closes = [float(h["close"]) for h in history[-self.rolling_window:]]
        rolling_max = max(prior_closes)
        rolling_min = min(prior_closes)

        recent_vols = [float(h["rolling_vol"]) for h in history[-(self.vol_mean_window - 1):]
                       if h["rolling_vol"] is not None and np.isfinite(h["rolling_vol"])]
        vol_mean = float(np.mean(recent_vols + [rolling_vols]))

        events = {
            "large_return": 1 if abs(log_ret) > self.k * rolling_vols else 0,
            "volatility_spike": 1 if rolling_vols > vol_mean * self.vol_multiplier else 0,
            "breakout": 1 if close > rolling_max else 0,
            "breakdown": 1 if close < rolling_min else 0,
        }
        ret_m1 = float(np.log(prev_close / float(history[-2]["close"])))
        ret_m2 = float(np.log(float(history[-2]["close"]) / float(history[-3]["close"])))
        events["momentum_burst"] = 1 if (
            (log_ret > 0 and ret_m1 > 0 and ret_m2 > 0) or
            (log_ret < 0 and ret_m1 < 0 and ret_m2 < 0)
        ) else 0

        score = float(sum(EVENT_WEIGHTS[name] * value for name, value in events.items()))
        new_intensity = self.decay * float(history[-1]["hawkes_intensity"]) + score

        past = [float(h["hawkes_intensity"]) for h in history[-self.norm_window:]]
        if past:
            min_i, max_i = min(past), max(past)
            norm = (new_intensity - min_i) / (max_i - min_i) if max_i > min_i else 0.0
        else:
            norm = 0.0
        return {"rolling_vol": rolling_vols, **events, "intensity_score": score,
                "hawkes_intensity": new_intensity, "normalized_intensity": float(norm)}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def update(self, candles: pd.DataFrame, candle_timestamp) -> dict:
        """Process every completed candle up to and including candle_timestamp
        exactly once, in chronological order. Idempotent per candle."""
        with self._lock:
            target = pd.Timestamp(candle_timestamp)
            if target.tzinfo is not None:
                target = target.tz_localize(None)
            target_str = target.strftime("%Y-%m-%d %H:%M:%S")

            df = candles.copy()
            df["datetime"] = pd.to_datetime(df["datetime"])
            df = (df.sort_values("datetime").drop_duplicates("datetime", keep="last")
                    .set_index("datetime"))
            df["close"] = pd.to_numeric(df["close"], errors="coerce")
            df = df.dropna(subset=["close"])
            df = df[df.index <= target]
            if target not in df.index:
                raise ValueError(f"completed 15m candle {target_str} not present in supplied history")

            existing = self._last_stored_ts()
            if existing is not None and existing >= target_str:
                row = self._row_at(target_str)
                if row is None:
                    log.warning("Hawkes state for %s missing despite later state existing. Deleting subsequent states to force recalculation.", target_str)
                    with connect(self.db_path) as conn:
                        conn.execute("DELETE FROM hawkes_candle_state WHERE timestamp >= ?", (target_str,))
                    existing = self._last_stored_ts()
                else:
                    return row

            keep = max(self.vol_mean_window, self.norm_window, self.rolling_window) + 5
            new_rows: list[dict] = []
            if existing is None:
                need = self.warmup_candles + max(self.rolling_window, self.vol_mean_window, self.norm_window) + 10
                if len(df) < need:
                    raise ValueError(f"insufficient 15m history for Hawkes warmup: {len(df)}/{need}")
                computed = self._batch_compute(df)
                for ts, r in computed.iterrows():
                    new_rows.append({
                        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "close": float(r["close"]),
                        "rolling_vol": float(r["rolling_vol"]) if np.isfinite(r["rolling_vol"]) else None,
                        "large_return": int(r["large_return"]), "volatility_spike": int(r["volatility_spike"]),
                        "breakout": int(r["breakout"]), "breakdown": int(r["breakdown"]),
                        "momentum_burst": int(r["momentum_burst"]),
                        "intensity_score": float(r["intensity_score"]),
                        "hawkes_intensity": float(r["hawkes_intensity"]),
                        "normalized_intensity": float(r["normalized_intensity"]),
                        "standard_filter_pass": int(r["standard_filter_pass"]),
                        "bullbear_filter_pass": int(r["bullbear_filter_pass"]),
                    })
                self._insert_rows(new_rows)
                log.info("HAWKES_INIT | processed=%d last=%s score=%.0f intensity=%.4f",
                         len(new_rows), new_rows[-1]["timestamp"],
                         new_rows[-1]["intensity_score"], new_rows[-1]["hawkes_intensity"])
            else:
                pending = df[df.index > pd.Timestamp(existing)]
                history = self._stored_rows(keep)
                for ts, r in pending.iterrows():
                    result = self._process_new_candle(float(r["close"]), history)
                    row = {"timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "close": float(r["close"]), **result}
                    _add_strategy_flags(row)
                    history.append(row)
                    new_rows.append(row)
                if new_rows:
                    self._insert_rows(new_rows)
                    last = new_rows[-1]
                    log.info("HAWKES_UPDATED | candle=%s score=%.0f intensity=%.4f events=%s",
                             last["timestamp"], last["intensity_score"], last["hawkes_intensity"],
                             {k: last[k] for k in EVENT_WEIGHTS})

            row = self._row_at(target_str)
            if row is None:
                raise ValueError(f"Hawkes state for {target_str} was not produced")
            return row

    def _row_at(self, timestamp_str: str) -> Optional[dict]:
        with connect(self.db_path) as conn:
            row = conn.execute("SELECT * FROM hawkes_candle_state WHERE timestamp = ?", (timestamp_str,)).fetchone()
        return dict(row) if row else None

    def snapshot_for_signal(self, signal_time) -> Optional[dict]:
        """Hawkes state of the latest COMPLETED 15m candle at the signal time.

        Never returns a state computed from a future/incomplete candle and
        never falls back to the latest row blindly: the row must belong to the
        latest completed 15m bucket (or an older one within 30 minutes, for
        buckets that legitimately produced no candle).
        """
        from models.hmm_regime import RollingHMMRegimeModel  # shared bucket math
        signal_ts = pd.Timestamp(signal_time)
        if signal_ts.tzinfo is not None:
            signal_ts = signal_ts.tz_localize(None)
        bucket = RollingHMMRegimeModel.latest_closed_15m_bucket(signal_ts)
        if pd.isna(bucket):
            return None
        with self._lock, connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM hawkes_candle_state WHERE timestamp <= ? ORDER BY timestamp DESC LIMIT 1",
                (bucket.strftime("%Y-%m-%d %H:%M:%S"),),
            ).fetchone()
        if not row:
            return None
        out = dict(row)
        age_min = (signal_ts - (pd.Timestamp(out["timestamp"]) + pd.Timedelta(minutes=15))).total_seconds() / 60.0
        if age_min < 0 or age_min > 30:
            return None  # stale or inconsistent — caller treats as missing
        return out

    def get_output(self) -> dict:
        with self._lock:
            ts = self._last_stored_ts()
            return self._row_at(ts) if ts else {}


class LiveHawkesIntensityEngine:
    """Live runner: processes each newly COMPLETED 15m candle exactly once.

    Mirrors the HMM engine's notification drain with its own durable cursor so
    the two models recover independently after restarts.
    """

    CURSOR_KEY = "last_hawkes_notification_id"

    def __init__(self, db_15m: Optional[Path] = None, notification_db: Optional[Path] = None,
                 state_db: Optional[Path] = None, hawkes_db: Optional[Path] = None, **_ignored):
        from config.runtime import DB_DIR
        self.db_15m = db_15m or DB_DIR / "15m.db"
        self.notification_db = notification_db or DB_DIR / "candle_notifications.db"
        self.state_db = state_db or DB_DIR / "state.db"
        self.model = HawkesIntensityModel(hawkes_db or DB_DIR / "hawkes_state.db")
        self._initialized = False
        self._process_lock = threading.RLock()

    def _load_candles(self) -> pd.DataFrame:
        if not self.db_15m.exists():
            return pd.DataFrame()
        with sqlite3.connect(str(self.db_15m), timeout=10) as conn:
            df = pd.read_sql(
                "SELECT datetime, open, high, low, close, volume FROM candles "
                "WHERE symbol='NIFTY' ORDER BY datetime", conn)
        if df.empty:
            return df
        df["datetime"] = pd.to_datetime(df["datetime"])
        return df.drop_duplicates("datetime", keep="last").reset_index(drop=True)

    def initialize_from_db(self) -> bool:
        with self._process_lock:
            candles = self._load_candles()
            if candles.empty:
                log.error("Hawkes initialization blocked: 15m database is empty")
                return False
            latest = candles["datetime"].iloc[-1]
            try:
                self.model.update(candles, latest)
            except Exception as exc:
                log.error("Hawkes initialization blocked: %s", exc)
                return False
            self._initialized = True
            return True

    def check_new_candles(self) -> None:
        if not self._initialized or not self.notification_db.exists():
            return
        last_id = int(read_state(self.state_db, self.CURSOR_KEY, 0) or 0)
        with sqlite3.connect(str(self.notification_db), timeout=10) as conn:
            rows = conn.execute(
                "SELECT id, datetime FROM notifications WHERE id > ? AND symbol='NIFTY' "
                "AND timeframe='15m' ORDER BY id", (last_id,)).fetchall()
        for nid, dt_str in rows:
            try:
                candles = self._load_candles()
                self.model.update(candles, pd.Timestamp(dt_str))
                write_state(self.state_db, self.CURSOR_KEY, nid)
            except Exception as exc:
                log.error("Hawkes notification %s failed and remains retryable: %s", nid, exc, exc_info=True)
                break

    def evaluate_for_timestamp(self, ts) -> dict:
        """Read a previously computed state; never computes for a signal."""
        with self._process_lock:
            return self.model.snapshot_for_signal(ts) or {}

    def get_output(self) -> dict:
        return self.model.get_output()

    def start(self) -> None:
        """Standalone thread entry: init, drain backlog, then poll for new 15m candles."""
        import time
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer

        if not self.initialize_from_db():
            return
        self.check_new_candles()

        engine = self

        class _Handler(FileSystemEventHandler):
            def __init__(self):
                self.lock = threading.Lock()

            def _run(self, event):
                if not event.is_directory and Path(event.src_path).name == self_db_name:
                    if self.lock.acquire(blocking=False):
                        try:
                            engine.check_new_candles()
                        finally:
                            self.lock.release()

            def on_modified(self, event):
                self._run(event)

            def on_created(self, event):
                self._run(event)

        self_db_name = self.notification_db.name
        observer = Observer()
        observer.schedule(_Handler(), path=str(self.notification_db.parent), recursive=False)
        observer.start()
        log.info("Hawkes engine live; processing only new completed 15m candles")
        last_poll = time.time()
        try:
            while True:
                time.sleep(1.0)
                # 2-second polling fallback: Windows + SQLite WAL writes do not
                # reliably trigger watchdog events. Cursor-based drain is
                # idempotent and lock-protected, so polling is always safe.
                if time.time() - last_poll >= 2.0:
                    try:
                        self.check_new_candles()
                    except Exception as exc:
                        log.error("Hawkes polling drain failed (retryable): %s", exc, exc_info=True)
                    last_poll = time.time()
        finally:
            observer.stop()
            observer.join(timeout=5)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    LiveHawkesIntensityEngine().start()
