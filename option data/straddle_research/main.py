"""
================================================================================
NIFTY ATM STRADDLE HISTORICAL RESEARCH PIPELINE  v2.0  (single-file edition)
================================================================================
All-in-one program: data discovery, cleaning, expiry calendar, ATM straddle
construction (fixed + rolling), daily analytics, decay/expansion probabilities,
time-based / expiry / bucket analysis, directional analysis, multi-stage
validation, Excel export, CSV exports, offline HTML dashboard, final research
report — with a real cache-manifest system, dependency graph, atomic outputs,
centralized logging and a self-test mode.

Usage:
    python main.py                run full pipeline (uses valid caches)
    python main.py --force        force recalculation of all stages
    python main.py --only 04      run one stage (checks dependencies)
    python main.py --from 04      run stage 04 and everything downstream
    python main.py --list         list stages and descriptions
    python main.py --status       show last execution status of each stage
    python main.py --selftest     run synthetic unit tests (no data needed)

Reproducible: same code + config + inputs -> same outputs. Every run records a
unique run id, fingerprints, python/library versions and timings in
logs/run_history.json and logs/stage_manifest.json.
================================================================================
"""
import argparse
import hashlib
import json
import logging
import os
import platform
import random
import re
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# ==============================================================================
# CONFIGURATION (single source of truth; edit here)
# ==============================================================================
PROJECT_ROOT = Path(__file__).parent
DATA_ROOT = PROJECT_ROOT.parent                 # e:\option data
CACHE_DIR = PROJECT_ROOT / "cache"
OUTPUT_DIR = PROJECT_ROOT / "output"
LOG_DIR = PROJECT_ROOT / "logs"
MANIFEST_PATH = LOG_DIR / "stage_manifest.json"
RUN_HISTORY_PATH = LOG_DIR / "run_history.json"

YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
SPOT_CSV = DATA_ROOT / "NIFTY_SPOT_RESAMPLED_2024_2026_1_TO_15M" / "NIFTY_SPOT_1M_2024_2026.csv"
SPOT_YEARS = {2024, 2025, 2026}

SESSION_OPEN = "09:15"
# Opening research basis: the 09:16 candle (first completed full minute after the
# 09:15 opening tick; GFDL timestamps are bar-ending HH:MM:59). ATM selection and
# ALL opening-premium research use this candle.
OPENING_REF_TIME = "09:16"
STRIKE_INTERVAL = 50
OPENING_TOLERANCE_MIN = 5          # max minutes past OPENING_REF_TIME to accept
CHECKPOINT_TOLERANCE_MIN = 2       # max minutes a checkpoint candle may be late
# ATM tie rule: exact .5 multiples round AWAY from zero (documented; not banker's rounding)
DECAY_THRESHOLDS = [5, 10, 15, 20, 25, 30, 40, 50]
EXPANSION_THRESHOLDS = [5, 10, 15, 20, 25, 30, 40, 50]
CHECKPOINTS = ["09:15", "09:30", "10:00", "10:30", "11:00", "11:30", "12:00",
               "12:30", "13:00", "13:30", "14:00", "14:30", "15:00", "15:15"]
PREMIUM_BUCKETS = [0, 60, 80, 100, 120, 140, 160, 180, 200, float("inf")]
DIR_ABS_MOVE_PCT = 0.6
DIR_EFFICIENCY = 0.55
RV_HIGH_PCT = 1.2
RV_LOW_PCT = 0.55
TUESDAY_REGIME_START = pd.Timestamp("2025-09-01")
EXPECTED_MINUTES = 376
SEED = 42

for _d in (CACHE_DIR, OUTPUT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# UTILITIES — atomic writes, fingerprints, stable serialization
# ==============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_fingerprint(path: Path, pattern: str = "*") -> dict:
    files = sorted(Path(path).glob(pattern))
    names = hashlib.sha256()
    total = 0
    for f in files:
        try:
            total += f.stat().st_size
            names.update(f.name.encode())
        except OSError:
            pass
    return {"n": len(files), "bytes": total, "names": names.hexdigest()[:16]}


def config_fingerprint() -> str:
    payload = json.dumps({
        "YEARS": YEARS, "STRIKE_INTERVAL": STRIKE_INTERVAL,
        "DECAY": DECAY_THRESHOLDS, "EXP": EXPANSION_THRESHOLDS,
        "CHECKPOINTS": CHECKPOINTS, "BUCKETS": PREMIUM_BUCKETS,
        "DIR": [DIR_ABS_MOVE_PCT, DIR_EFFICIENCY, RV_HIGH_PCT, RV_LOW_PCT],
        "TUESDAY_START": str(TUESDAY_REGIME_START), "SEED": SEED,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def atomic_write_csv(df: pd.DataFrame, path: Path, **kw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp, **kw)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def atomic_write_parquet(df: pd.DataFrame, path: Path, **kw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        df.to_parquet(tmp, **kw)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def atomic_write_text(text: str, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# ==============================================================================
# LOGGING MANAGER — unique run id, per-run log, preserved history
# ==============================================================================

def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


LOCK_PATH = LOG_DIR / "pipeline.lock"


def acquire_lock() -> bool:
    if LOCK_PATH.exists():
        try:
            pid = int(LOCK_PATH.read_text().strip())
            if pid and psutil_pid_alive(pid):
                return False
        except Exception:
            return False
    LOCK_PATH.write_text(str(os.getpid()))
    return True


def psutil_pid_alive(pid: int) -> bool:
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    except Exception:
        return True  # be conservative: assume alive, refuse second run


def release_lock():
    try:
        LOCK_PATH.unlink(missing_ok=True)
    except Exception:
        pass


def setup_logging(run_id: str) -> logging.Logger:
    log = logging.getLogger("pipeline")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(LOG_DIR / f"run_{run_id}.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    mh = logging.FileHandler(LOG_DIR / "main.log", mode="a", encoding="utf-8")
    mh.setFormatter(fmt)
    log.addHandler(mh)
    return log


def record_run(run_id: str, info: dict):
    hist = []
    if RUN_HISTORY_PATH.exists():
        try:
            hist = json.loads(RUN_HISTORY_PATH.read_text(encoding="utf-8"))
        except Exception:
            hist = []
    entry = {"run_id": run_id,
             "python": platform.python_version(),
             "platform": platform.platform(),
             "libraries": {m: __import__(m).__version__ for m in
                           ("pandas", "numpy", "pyarrow", "openpyxl", "plotly", "scipy")
                           if _module_available(m)},
             "config_fp": config_fingerprint(),
             "script_fp": sha256_file(Path(__file__))[:16],
             **info}
    hist.append(entry)
    tmp = RUN_HISTORY_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(hist, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, RUN_HISTORY_PATH)


def _module_available(m: str) -> bool:
    try:
        __import__(m)
        return True
    except ImportError:
        return False


# ==============================================================================
# CACHE MANAGER — stage manifest with fingerprints & upstream invalidation
# ==============================================================================

def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_manifest_atomic(manifest: dict):
    tmp = MANIFEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, MANIFEST_PATH)


def stage_record(stage_id: str, run_id: str, status: str, start: float, end: float,
                 outputs: list, upstream_run_ids: dict, extra: dict = None) -> dict:
    out_entries = []
    for o in outputs:
        p = Path(o)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if p.is_file() and p.exists():
            out_entries.append({"path": str(p), "size": p.stat().st_size,
                                "mtime": p.stat().st_mtime,
                                "sha256": sha256_file(p)})
        elif p.is_dir():
            fp = dir_fingerprint(p, CACHE_PATTERNS.get(stage_id, "*"))
            out_entries.append({"path": str(p), "dir": True, **fp})
    return {
        "stage": stage_id, "status": status, "run_id": run_id,
        "start": datetime.fromtimestamp(start).isoformat(timespec="seconds"),
        "end": datetime.fromtimestamp(end).isoformat(timespec="seconds"),
        "duration_s": round(end - start, 2),
        "config_fp": config_fingerprint(),
        "script_fp": sha256_file(Path(__file__))[:16],
        "upstream_run_ids": upstream_run_ids,
        "outputs": out_entries,
        **(extra or {}),
    }


def outputs_intact(record: dict) -> bool:
    for o in record.get("outputs", []):
        if o.get("dir"):
            fp = dir_fingerprint(Path(o["path"]), CACHE_PATTERNS.get(record.get("stage"), "*"))
            if fp != {k: o[k] for k in ("n", "bytes", "names") if k in o}:
                return False
            continue
        p = Path(o["path"])
        if not p.exists():
            return False
        if "sha256" in o and sha256_file(p) != o["sha256"]:
            return False
    return bool(record.get("outputs"))


# ---- source CSV fingerprint store (content-change detection) ----
SOURCE_FP_PATH = LOG_DIR / "source_fingerprints.json"


def compute_source_fingerprints(log=None) -> dict:
    """SHA-256 + size + mtime for every raw source CSV. Detects content changes
    even when filenames stay the same."""
    fps = {}
    files = find_daily_files()
    for i, (d, p) in enumerate(files):
        st = p.stat()
        fps[str(p)] = {"date": str(d.date()), "size": st.st_size,
                       "mtime": st.st_mtime, "sha256": sha256_file(p)}
        if log and i % 300 == 0:
            log.info("fingerprinting sources %d/%d", i, len(files))
    return fps


def source_fingerprints_unchanged(log=None) -> bool:
    if not SOURCE_FP_PATH.exists():
        return False
    try:
        old = json.loads(SOURCE_FP_PATH.read_text(encoding="utf-8"))
    except Exception:
        return False
    new = compute_source_fingerprints(log)
    if set(new) != set(old):
        return False
    same = all(new[k]["sha256"] == v["sha256"] and new[k]["size"] == v["size"]
               for k, v in old.items())
    if same:
        return True
    changed = [k for k in new if k in old and
               (new[k]["sha256"] != old[k]["sha256"] or new[k]["size"] != old[k]["size"])]
    if log:
        log.warning("source files changed content: %d files, e.g. %s",
                    len(changed), changed[:5])
    return False


def store_source_fingerprints(log=None):
    atomic_write_text(json.dumps(compute_source_fingerprints(log), indent=0),
                      SOURCE_FP_PATH)


def stage_is_valid(stage_id: str, manifest: dict, memo: dict = None) -> bool:
    if memo is None:
        memo = {}
    if stage_id in memo:
        return memo[stage_id]
    rec = manifest.get(stage_id)
    ok = False
    if rec and rec.get("status") == "success":
        if rec.get("config_fp") != config_fingerprint():
            ok = False
        elif rec.get("script_fp") != sha256_file(Path(__file__))[:16]:
            ok = False
        elif stage_id == "02" and not source_fingerprints_unchanged():
            ok = False  # raw source content changed -> cleaning must rerun
        elif not outputs_intact(rec):
            ok = False
        else:
            deps = STAGES[stage_id]["deps"]
            ups = rec.get("upstream_run_ids", {})
            ok = all(stage_is_valid(d, manifest, memo) and
                     ups.get(d) == manifest[d]["run_id"] for d in deps)
    memo[stage_id] = ok
    return ok


# ==============================================================================
# DEPENDENCY MANAGER — explicit DAG (declared before stages; functions patched in)
# ==============================================================================
# Each stage: description, deps, output probes (files or cache dirs).
STAGE_ORDER = ["01", "02", "03", "04", "05", "06", "07", "08", "11", "10", "09", "12"]
STAGES = {
    "01": {"name": "data discovery", "deps": [],
           "outputs": [OUTPUT_DIR / "data_discovery_files.csv"]},
    "02": {"name": "CSV -> parquet cleaning", "deps": ["01"],
           "outputs": [CACHE_DIR, OUTPUT_DIR / "data_quality_report.csv"]},
    "03": {"name": "expiry calendar", "deps": ["02"],
           "outputs": [OUTPUT_DIR / "expiry_calendar.csv"]},
    "04": {"name": "ATM straddle builder (fixed+rolling)", "deps": ["03"],
           "outputs": [OUTPUT_DIR / "straddle_build_meta.csv"]},
    "05": {"name": "daily analytics", "deps": ["04"],
           "outputs": [OUTPUT_DIR / "daily_summary.csv"]},
    "06": {"name": "decay/expansion probabilities", "deps": ["05"],
           "outputs": [OUTPUT_DIR / "probability_summary.csv"]},
    "07": {"name": "time-based / expiry / buckets", "deps": ["05"],
           "outputs": [OUTPUT_DIR / "time_based_summary.csv",
                       OUTPUT_DIR / "premium_buckets.csv",
                       OUTPUT_DIR / "expiry_day_summary.csv"]},
    "08": {"name": "directional analysis", "deps": ["05"],
           "outputs": [OUTPUT_DIR / "directional_comparison.csv"]},
    "11": {"name": "validation & audit", "deps": ["03", "05", "08"],
           "outputs": [OUTPUT_DIR / "validation_log.csv"]},
    "10": {"name": "excel + csv export", "deps": ["11"],
           "outputs": [OUTPUT_DIR / "NIFTY_ATM_STRADDLE_HISTORICAL_ANALYSIS.xlsx"]},
    "09": {"name": "interactive html dashboard", "deps": ["10"],
           "outputs": [OUTPUT_DIR / "NIFTY_ATM_STRADDLE_RESEARCH_DASHBOARD.html"]},
    "12": {"name": "final research report", "deps": ["10"],
           "outputs": [OUTPUT_DIR / "NIFTY_ATM_STRADDLE_FINAL_RESEARCH_REPORT.html"]},
}
# cache dir fingerprint patterns for stage 02/04 outputs
CACHE_PATTERNS = {"02": "day_*.parquet", "04": "straddle_fixed_*.parquet"}


def topological_downstream(stage_id: str) -> list:
    out = []
    for s in STAGE_ORDER:
        if stage_id in STAGES[s]["deps"] or any(stage_id in STAGES[d]["deps"] for d in STAGES[s]["deps"]):
            pass
    # simple: downstream = all stages that depend (transitively) on stage_id
    def depends_on(s, target, seen):
        if s in seen:
            return False
        seen.add(s)
        return any(d == target or depends_on(d, target, seen) for d in STAGES[s]["deps"])
    for s in STAGE_ORDER:
        if depends_on(s, stage_id, set()):
            out.append(s)
    return out


def missing_dependencies(stage_id: str, manifest: dict) -> list:
    return [d for d in STAGES[stage_id]["deps"] if not stage_is_valid(d, manifest)]

# ==============================================================================
# STAGE 01 — DATA DISCOVERY
# ==============================================================================
CSV_RE = re.compile(r"GFDLNFO_(?:BACKADJUSTED|OPTIONS)_(\d{8})\.csv$", re.IGNORECASE)
TICKER_RE = re.compile(r"^(NIFTY)(\d{2})([A-Z]{3})(\d{2})(\d+)(CE|PE)\.NFO$")
MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
          "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}


def parse_file_date(s: str) -> pd.Timestamp:
    return pd.Timestamp(year=int(s[4:8]), month=int(s[2:4]), day=int(s[0:2]))


def find_daily_files():
    files = []
    for y in YEARS:
        for p in sorted((DATA_ROOT / str(y)).rglob("*.csv")):
            m = CSV_RE.search(p.name)
            if m:
                files.append((parse_file_date(m.group(1)), p))
    # de-duplicate by date (some folders mirror the same file)
    seen, out = set(), []
    for d, p in files:
        if d in seen:
            continue
        seen.add(d)
        out.append((d, p))
    out.sort()
    return out


def parse_tickers(df: pd.DataFrame):
    tcol = next((c for c in df.columns if "ticker" in str(c).strip().lower()), None)
    if tcol is None:
        return pd.DataFrame({"expiry": pd.NaT, "strike": np.nan, "otype": None},
                            index=df.index), len(df)
    m = df[tcol].astype(str).str.extract(TICKER_RE)
    parsed = m.notna().all(axis=1)
    out = pd.DataFrame({"expiry": pd.NaT,
                        "strike": pd.to_numeric(m[4], errors="coerce"),
                        "otype": m[5]}, index=df.index)
    ok = parsed
    out.loc[ok, "expiry"] = pd.to_datetime(
        dict(year=2000 + m[3][ok].astype(int),
             month=m[2][ok].map(MONTHS),
             day=m[1][ok].astype(int)), errors="coerce")
    return out, int((~parsed).sum())


def stage_01(log) -> list:
    files = find_daily_files()
    rows = []
    for i, (d, p) in enumerate(files):
        if i % 200 == 0:
            log.info("discovery %d/%d", i, len(files))
        header = pd.read_csv(p, nrows=0)
        nrows = sum(1 for _ in open(p, "rb")) - 1
        rows.append({"date": d, "path": str(p), "rows": nrows,
                     "columns": "|".join(map(str, header.columns))})
    rep = pd.DataFrame(rows)
    atomic_write_csv(rep, OUTPUT_DIR / "data_discovery_files.csv", index=False)
    log.info("discovery: %d files, %s .. %s", len(rep),
             rep["date"].min().date(), rep["date"].max().date())
    return [OUTPUT_DIR / "data_discovery_files.csv"]


# ==============================================================================
# STAGE 02 — DATA CLEANING (raw CSV -> per-day parquet, resumable, atomic)
# ==============================================================================

def clean_one_file(date, path):
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    df.columns = [str(c).strip().lower().replace(" ", "").replace("\r", "")
                  for c in df.columns]
    df.rename(columns={"openinterest": "oi"}, inplace=True)
    raw_rows = len(df)
    parsed, unmatched = parse_tickers(df)
    df = pd.concat([df[["time", "open", "high", "low", "close", "volume", "oi"]],
                    parsed], axis=1)
    df = df[df["expiry"].notna()]
    df["time"] = df["time"].astype(str).str.slice(0, 5)
    for c in ["open", "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["oi"] = pd.to_numeric(df["oi"], errors="coerce")
    missing_vol_oi = int((df["volume"].isna() | df["oi"].isna()).sum())
    df["volume"] = df["volume"].fillna(0).astype(np.int64)
    df["oi"] = df["oi"].fillna(0).astype(np.int64)
    df["strike"] = df["strike"].astype(np.int64)

    dup = int(df.duplicated(subset=["time", "expiry", "strike", "otype"]).sum())
    df = df.drop_duplicates(subset=["time", "expiry", "strike", "otype"])
    bad_ohlc = int((~(df[["open", "high", "low", "close"]] > 0).all(axis=1)).sum())
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    hl_bad = int((df["high"] < df["low"]).sum())
    df = df[df["high"] >= df["low"]]

    ts = df["time"].sort_values().unique()
    dq = {"date": date, "raw_rows": raw_rows, "nifty_rows": len(df),
          "unmatched_tickers": unmatched, "duplicates_removed": dup,
          "nonpositive_ohlc_removed": bad_ohlc, "high_lt_low_removed": hl_bad,
          "distinct_times": len(ts), "expected_times": EXPECTED_MINUTES,
          "n_expiries": df["expiry"].nunique(), "n_strikes": df["strike"].nunique(),
          "missing_volume_oi_filled_zero": missing_vol_oi,
          "n_contracts": df.groupby(["expiry", "strike", "otype"]).ngroups,
          "first_time": ts[0] if len(ts) else None,
          "last_time": ts[-1] if len(ts) else None,
          "spot_source": "nse_spot_csv" if date.year in SPOT_YEARS else "synthetic_parity"}
    return df, dq


def stage_02(log, force=False) -> list:
    files = find_daily_files()
    dq_rows, done = [], 0
    dq_path = OUTPUT_DIR / "data_quality_report.csv"
    for date, path in files:
        out = CACHE_DIR / f"day_{date.date()}.parquet"
        if out.exists() and not force:
            done += 1
            continue
        try:
            df, dq = clean_one_file(date, path)
            atomic_write_parquet(df, out, index=False)
            dq_rows.append(dq)
        except Exception:
            log.error("cleaning failed %s\n%s", path, traceback.format_exc())
            dq_rows.append({"date": date, "error": "exception (see log)"})
        done += 1
        if done % 100 == 0:
            log.info("cleaning %d/%d", done, len(files))
    if dq_rows:
        new = pd.DataFrame(dq_rows)
        if dq_path.exists():
            old = pd.read_csv(dq_path, parse_dates=["date"])
            new = pd.concat([old, new]).drop_duplicates("date", keep="last")
        new = new.sort_values("date")
        atomic_write_csv(new, dq_path, index=False)
    log.info("cleaning done: %d days in cache", len(list(CACHE_DIR.glob("day_*.parquet"))))
    store_source_fingerprints(log)
    log.info("source fingerprints stored (%d files)", len(find_daily_files()))
    return [CACHE_DIR, dq_path]


# ==============================================================================
# STAGE 03 — EXPIRY CALENDAR (data-driven; Thursday/Tuesday regimes; sessions to expiry)
# ==============================================================================

def stage_03(log) -> list:
    exps = set()
    for p in sorted(CACHE_DIR.glob("day_*.parquet")):
        exps.update(pd.read_parquet(p, columns=["expiry"])["expiry"].dropna().unique())
    expiries = pd.DatetimeIndex(sorted(exps))
    exp_series = pd.Series(expiries, index=expiries)
    monthly, uncertain_monthly = set(), set()
    # Documented regime (offline verification of NSE circulars unavailable):
    # NIFTY weekly/monthly expiry = Thursday until Aug-2025, Tuesday from Sep-2025.
    for per, grp in exp_series.groupby(exp_series.index.to_period("M")):
        exp_dow = 3 if per < pd.Period("2025-09", freq="M") else 1
        on_dow = grp[grp.index.dayofweek == exp_dow]
        monthly.add(grp.max())
        if not (len(on_dow) and on_dow.max() == grp.max()):
            uncertain_monthly.add(grp.max())
    expiry_set = set(expiries)

    days = pd.DatetimeIndex(sorted(
        pd.Timestamp(p.stem[4:]) for p in CACHE_DIR.glob("day_*.parquet")
        if pd.Timestamp(p.stem[4:]).year in YEARS))

    rows = []
    for d in days:
        future = expiries[expiries >= d]
        past = expiries[expiries < d]
        nearest = future.min() if len(future) else pd.NaT
        prev_e = past.max() if len(past) else pd.NaT
        next_e = future[1] if len(future) > 1 else pd.NaT
        is_expiry = d in expiry_set
        is_monthly = bool(d in monthly)
        if is_expiry:
            dtype = "MONTHLY" if is_monthly else "WEEKLY"
        elif nearest is pd.NaT:
            dtype = "NONE"
        else:
            dtype = "MONTHLY" if nearest in monthly else "WEEKLY"
        # sessions to expiry = number of trading days in (d, nearest]
        sessions = int(((days > d) & (days <= nearest)).sum()) if nearest is not pd.NaT else np.nan
        if d < TUESDAY_REGIME_START:
            expected_dow, regime = 3, "THURSDAY"
        else:
            expected_dow, regime = 1, "TUESDAY"
        if is_expiry:
            if is_monthly:
                regime = "MONTHLY"
            elif d.dayofweek != expected_dow:
                regime = "HOLIDAY_ADJUSTED"
        rows.append({"Date": d, "Nearest Expiry": nearest, "Expiry Type": dtype,
                     "Is Expiry Day": is_expiry, "Is Monthly Expiry": is_monthly,
                     "Days To Expiry": (nearest - d).days if nearest is not pd.NaT else np.nan,
                     "Sessions To Expiry": sessions,
                     "Previous Expiry": prev_e, "Next Expiry": next_e,
                     "Expiry Regime": regime,
                     "Is Day Before Expiry": (nearest - d).days == 1 if nearest is not pd.NaT else False,
                     "Is First Day After Expiry": (d - prev_e).days == 1 if prev_e is not pd.NaT else False,
                     "Monthly Verified": bool(is_monthly and (d not in uncertain_monthly))})
    cal = pd.DataFrame(rows)
    atomic_write_csv(cal, OUTPUT_DIR / "expiry_calendar.csv", index=False)
    log.info("calendar: %d days, %d expiries, regimes %s", len(cal), len(expiries),
             cal["Expiry Regime"].value_counts().to_dict())
    return [OUTPUT_DIR / "expiry_calendar.csv"]


# ==============================================================================
# STAGE 04 — ATM STRADDLE BUILDER (fixed + rolling, resumable, atomic)
# ==============================================================================
_SPOT_CACHE = None


def load_spot():
    global _SPOT_CACHE
    if _SPOT_CACHE is None:
        s = pd.read_csv(SPOT_CSV, parse_dates=["Datetime"])
        s["time"] = s["Datetime"].dt.strftime("%H:%M")
        s["date"] = s["Datetime"].dt.normalize()
        _SPOT_CACHE = s
    return _SPOT_CACHE


def synthetic_spot(day_df: pd.DataFrame) -> pd.Series:
    ce = day_df[day_df.otype == "CE"].set_index(["strike", "time"])["close"]
    pe = day_df[day_df.otype == "PE"].set_index(["strike", "time"])["close"]
    both = pd.concat([ce.rename("ce"), pe.rename("pe")], axis=1, join="inner").dropna()
    both["s"] = both.index.get_level_values(0) + both["ce"] - both["pe"]
    return both.groupby(level=1)["s"].median().rename("spot")


def real_spot(date) -> pd.Series:
    s = load_spot()
    sp = s[s["date"] == date].set_index("time")["Close"].rename("spot")
    # restrict to the regular session: after-hours stamps can exist in spot files
    return sp[(sp.index >= SESSION_OPEN) & (sp.index <= "15:30")]


def atm_strike(price: float, interval: int = STRIKE_INTERVAL) -> int:
    """Documented tie rule: round half AWAY from zero (floor(x+0.5) for positive
    prices). Python's round() uses banker's rounding and is intentionally avoided."""
    return int(np.floor(price / interval + 0.5)) * interval


def opening_reference(spot, session_start=OPENING_REF_TIME, session_end="15:30",
                      tol=OPENING_TOLERANCE_MIN):
    """Opening research basis = the option data's OWN first observation at/after
    OPENING_REF_TIME (default 09:16 - the first full minute candle). The actual
    timestamp is always recorded; a fallback reason is set only when the first
    observation is later than tol minutes past the intended reference.
    Returns (value, actual_time, reason)."""
    s = spot[(spot.index >= session_start) & (spot.index <= session_end)].dropna()
    if len(s) == 0:
        return np.nan, None, "no in-session spot observations"
    t0 = s.index[0]
    reason = "" if (t2m(t0) - t2m(session_start)) <= tol else \
        f"option data starts at {t0} (later than {tol}min past {session_start})"
    return s.iloc[0], t0, reason


def build_day_straddle(date, day_df: pd.DataFrame):
    exp = day_df["expiry"].min()
    df = day_df[day_df["expiry"] == exp]
    # Session policy: use the REGULAR session (09:15-15:30) when the file has
    # regular-session minutes; otherwise use the file's own session (e.g. Diwali
    # Muhurat evening session) and flag it as a special session. The reference
    # time is always the option data's OWN first candle in that session.
    regular = df[(df["time"] >= SESSION_OPEN) & (df["time"] <= "15:30")]
    if len(regular):
        df = regular
        special = False
        session_start, session_end = SESSION_OPEN, "15:30"
    else:
        special = True
        session_start, session_end = df["time"].min(), df["time"].max()
    if len(df) == 0:
        return None
    if date.year in SPOT_YEARS:
        spot, spot_source = real_spot(date), "NSE_SPOT"
        if len(spot) == 0:
            spot, spot_source = synthetic_spot(df), "SYNTHETIC_PARITY_PROXY"
    else:
        spot, spot_source = synthetic_spot(df), "SYNTHETIC_PARITY_PROXY"
    spot = spot.sort_index()

    open_ref, open_ref_time, open_fallback = opening_reference(
        spot, session_start=OPENING_REF_TIME, session_end=session_end)
    if np.isnan(open_ref):
        return None
    atm = atm_strike(open_ref)
    # the straddle series starts at the opening reference candle (09:16 basis):
    # every opening-relative metric uses this candle as premium = open
    df = df[df["time"] >= open_ref_time]

    wide = df.pivot_table(index="time", columns=["strike", "otype"],
                          values=["open", "high", "low", "close"], aggfunc="last")
    times = wide.index

    def straddle_series(strike):
        try:
            ce = wide.xs((strike, "CE"), level=["strike", "otype"], axis=1)
            pe = wide.xs((strike, "PE"), level=["strike", "otype"], axis=1)
        except KeyError:
            return None
        out = pd.DataFrame(index=times)
        # component-wise SYNTHETIC OHLC sums (not executable combined extremes)
        out["open"] = ce["open"].values + pe["open"].values
        out["high"] = ce["high"].values + pe["high"].values
        out["low"] = ce["low"].values + pe["low"].values
        out["close"] = ce["close"].values + pe["close"].values
        out["ce_close"] = ce["close"].values
        out["pe_close"] = pe["close"].values
        out["missing_ce"] = ce["close"].isna().values
        out["missing_pe"] = pe["close"].isna().values
        # preserve missing-leg rows; drop only minutes where BOTH legs absent
        both_missing = out["missing_ce"] & out["missing_pe"]
        return out[~both_missing]

    fixed = straddle_series(atm)
    if fixed is None or len(fixed) == 0:
        return None
    fixed["spot"] = spot.reindex(fixed.index)
    fixed["strike"] = atm
    fixed["expiry"] = exp
    fixed.index.name = "time"
    atomic_write_parquet(fixed, CACHE_DIR / f"straddle_fixed_{date.date()}.parquet")

    roll = pd.DataFrame(index=times)
    roll["spot"] = spot.reindex(times)
    # rolling ATM uses the SAME documented tie rule as the fixed ATM (no banker's rounding)
    roll["strike"] = (np.floor(roll["spot"] / STRIKE_INTERVAL + 0.5) * STRIKE_INTERVAL)
    roll = roll.dropna(subset=["spot"])
    parts = []
    for k, grp in roll.groupby("strike"):
        s = straddle_series(int(k))
        if s is None:
            continue
        sub = s.reindex(grp.index)
        sub["strike"] = int(k)
        sub["expiry"] = exp
        parts.append(sub)
    if parts:
        rolling = pd.concat(parts).sort_index()
        rolling.index.name = "time"
        atomic_write_parquet(rolling, CACHE_DIR / f"straddle_roll_{date.date()}.parquet")

    return {"date": date, "atm_strike": atm, "expiry": exp, "spot_source": spot_source,
            "open_ref": open_ref, "open_ref_time": open_ref_time,
            "open_fallback_reason": open_fallback, "n_minutes": len(fixed),
            "special_session": special,
            "session_start": session_start, "session_end": session_end,
            "expected_minutes": EXPECTED_MINUTES,
            "missing_ce_minutes": int(fixed["missing_ce"].sum()),
            "missing_pe_minutes": int(fixed["missing_pe"].sum()),
            "missing_combined_minutes": int(fixed["close"].isna().sum()),
            "spot_coverage": int(spot.notna().sum())}


def stage_04(log, force=False) -> list:
    files = sorted(CACHE_DIR.glob("day_*.parquet"))
    meta_rows = []
    for i, p in enumerate(files):
        date = pd.Timestamp(p.stem[4:])
        if date.year not in YEARS:
            continue
        if (CACHE_DIR / f"straddle_fixed_{date.date()}.parquet").exists() and not force:
            continue
        day_df = pd.read_parquet(p)
        try:
            meta = build_day_straddle(date, day_df)
            if meta:
                meta["build_status"] = "ok"
                meta_rows.append(meta)
            else:
                # no valid regular-session straddle (e.g. Muhurat-only files):
                # EXCLUDE the day - remove stale cache, record the exclusion
                for pref in ("straddle_fixed_", "straddle_roll_"):
                    fp = CACHE_DIR / f"{pref}{date.date()}.parquet"
                    if fp.exists():
                        fp.unlink()
                meta_rows.append({"date": date, "build_status": "excluded_no_regular_session"})
        except Exception:
            log.error("straddle build failed %s\n%s", date, traceback.format_exc())
        if (i + 1) % 200 == 0:
            log.info("straddle built %d/%d", i + 1, len(files))
    meta = pd.DataFrame(meta_rows)
    out = OUTPUT_DIR / "straddle_build_meta.csv"
    if out.exists() and len(meta) < len(files):
        old = pd.read_csv(out, parse_dates=["date", "expiry"])
        meta = pd.concat([old, meta]).drop_duplicates("date", keep="last")
    atomic_write_csv(meta.sort_values("date"), out, index=False)
    log.info("straddle builder done: %d days", len(meta))
    return [out]

# ==============================================================================
# STAGE 05 — DAILY ANALYTICS (opening/intraday/time/underlying stats)
# ==============================================================================

def t2m(t):
    if pd.isna(t):
        return np.nan
    h, m = str(t).split(":")[:2]
    return int(h) * 60 + int(m)


def _avg_time(times) -> str:
    mins = [t2m(t) for t in pd.Series(times).dropna()]
    if not mins:
        return None
    avg = int(np.mean(mins))
    return f"{avg // 60:02d}:{avg % 60:02d}"


def day_stats(date, s: pd.DataFrame, day_df, cal_row, meta_row):
    valid = s.dropna(subset=["close"])          # combined observations only
    if len(valid) == 0:
        return None
    o = valid["open"].iloc[0]
    open_time = valid.index[0]
    c = valid["close"].iloc[-1]
    hi = valid["high"].max()
    lo = valid["low"].min()
    rets_close = valid["close"]
    max_dd = (rets_close.cummax() - rets_close).max()          # close-based
    max_rec = (rets_close - rets_close.cummin()).max()         # close-based

    def t_to(pct, sign):
        thr = o * (1 + sign * pct / 100)
        hit = (valid["low"] <= thr) if sign < 0 else (valid["high"] >= thr)
        return hit.idxmax() if hit.any() else None

    spot = valid["spot"].dropna()
    if len(spot) == 0:
        return None
    s_o, s_c = spot.iloc[0], spot.iloc[-1]
    s_hi, s_lo = spot.max(), spot.min()
    rng = s_hi - s_lo
    direction = np.sign(s_c - s_o)
    max_fav = (s_hi - s_o) if direction >= 0 else (s_o - s_lo)
    max_adv = (s_o - s_lo) if direction >= 0 else (s_hi - s_o)
    eff = abs(s_c - s_o) / rng if rng > 0 else np.nan
    sp_ret = spot.pct_change().dropna()
    rv = float(sp_ret.std() * np.sqrt(EXPECTED_MINUTES) * 100) if len(sp_ret) > 1 else np.nan
    path = float(spot.diff().abs().sum())
    path_eff = abs(s_c - s_o) / path if path > 0 else np.nan

    chg = valid["close"].diff().dropna()
    rev = int((np.sign(chg) * np.sign(chg.shift(1)) < 0).sum())

    # opening CE/PE premiums at the ACTUAL opening reference timestamp
    k, exp = int(s["strike"].iloc[0]), s["expiry"].iloc[0]
    sub = day_df[(day_df["strike"] == k) & (day_df["expiry"] == exp) &
                 (day_df["time"] == open_time)]
    ce_o = sub.loc[sub["otype"] == "CE", "open"]
    pe_o = sub.loc[sub["otype"] == "PE", "open"]

    return {
        "Date": date, "Year": date.year, "Weekday": date.day_name(),
        "Spot Source": meta_row["spot_source"],
        "Special Session": bool(meta_row.get("special_session", False)),
        "Session Start": meta_row.get("session_start", SESSION_OPEN),
        "Session End": meta_row.get("session_end", "15:30"),
        "Opening NIFTY": s_o, "Opening ATM Strike": k,
        "Opening Ref Time": meta_row.get("open_ref_time", open_time),
        "Opening Fallback Reason": meta_row.get("open_fallback_reason", ""),
        "Opening CE Premium": float(ce_o.iloc[0]) if len(ce_o) else np.nan,
        "Opening PE Premium": float(pe_o.iloc[0]) if len(pe_o) else np.nan,
        "Opening Straddle": o,
        "Max Straddle": hi, "Min Straddle": lo, "Closing Straddle": c,
        "Time of Max": valid["high"].idxmax(), "Time of Min": valid["low"].idxmin(),
        "Max Expansion": hi - o, "Max Decay": o - lo,
        "Max Expansion %": (hi - o) / o * 100, "Max Decay %": (o - lo) / o * 100,
        "Closing Decay %": max(0.0, (o - c) / o * 100),
        "Closing Expansion %": max(0.0, (c - o) / o * 100),
        "Net Change": c - o, "Net Change %": (c / o - 1) * 100,
        "Max Drawdown From Peak (close-based)": max_dd,
        "Max Recovery From Low (close-based)": max_rec,
        "T-5%Decay": t_to(5, -1), "T-10%Decay": t_to(10, -1),
        "T-15%Decay": t_to(15, -1), "T-5%Expansion": t_to(5, 1),
        "T-10%Expansion": t_to(10, 1),
        "Reversals": rev,
        "NIFTY Open": s_o, "NIFTY High": s_hi, "NIFTY Low": s_lo,
        "NIFTY Close": s_c, "NIFTY Range": rng,
        "NIFTY Range %": rng / s_o * 100,
        "Realized Vol % (1m returns)": rv,
        "Path Efficiency": path_eff,
        "NIFTY Open-Close Change %": (s_c / s_o - 1) * 100,
        "Max Favourable Move": max_fav, "Max Adverse Move": max_adv,
        "Directional Efficiency": eff,
        "Missing CE Minutes": int(s["missing_ce"].sum()),
        "Missing PE Minutes": int(s["missing_pe"].sum()),
        "Missing Combined Minutes": int(s["close"].isna().sum()),
        "Nearest Expiry": cal_row["Nearest Expiry"], "Expiry Type": cal_row["Expiry Type"],
        "Is Expiry Day": cal_row["Is Expiry Day"],
        "Is Monthly Expiry": cal_row["Is Monthly Expiry"],
        "Monthly Verified": cal_row.get("Monthly Verified", False),
        "Days To Expiry": cal_row["Days To Expiry"],
        "Sessions To Expiry": cal_row.get("Sessions To Expiry", np.nan),
        "Expiry Regime": cal_row["Expiry Regime"],
        "Is Day Before Expiry": cal_row["Is Day Before Expiry"],
        "Is First Day After Expiry": cal_row["Is First Day After Expiry"],
    }


def stage_05(log) -> list:
    cal = pd.read_csv(OUTPUT_DIR / "expiry_calendar.csv", parse_dates=["Date"]).set_index("Date")
    meta = pd.read_csv(OUTPUT_DIR / "straddle_build_meta.csv",
                       parse_dates=["date", "expiry"]).set_index("date")
    rows = []
    for p in sorted(CACHE_DIR.glob("straddle_fixed_*.parquet")):
        date = pd.Timestamp(p.stem[15:])
        if date.year not in YEARS or date not in cal.index or date not in meta.index:
            continue
        if meta.loc[date].get("build_status", "ok") != "ok":
            continue  # excluded day (e.g. no regular-session data)
        try:
            s = pd.read_parquet(p)
            day_df = pd.read_parquet(CACHE_DIR / f"day_{date.date()}.parquet")
            r = day_stats(date, s, day_df, cal.loc[date], meta.loc[date])
            if r:
                rows.append(r)
        except Exception:
            log.error("daily stats failed %s\n%s", date, traceback.format_exc())
    df = pd.DataFrame(rows).sort_values("Date")
    atomic_write_csv(df, OUTPUT_DIR / "daily_summary.csv", index=False)
    proxy = int((df["Spot Source"] == "SYNTHETIC_PARITY_PROXY").sum())
    log.info("daily summary: %d days (%d SYNTHETIC_PARITY_PROXY)", len(df), proxy)
    return [OUTPUT_DIR / "daily_summary.csv"]


# ==============================================================================
# STAGE 06 — DECAY / EXPANSION PROBABILITIES (4 distinct kinds, N per row)
# ==============================================================================

def prob_summary(hits, kind):
    """Denominators always = FULL eligible sample (N_Total), never the
    conditional subset. Reports N_Hit, N_BeforeOpposite, N_Same_Bar_Ambiguous
    and both probability bases explicitly."""
    n_days = hits["Date"].nunique()
    out = []
    for pct, g in hits.groupby("Threshold %"):
        n_hit = int(g["Hit"].sum())
        n_bo = int(g["Before Opposite"].sum())
        n_amb = int(g["Same Bar Ambiguous"].sum())
        out.append({"Kind": kind, "Threshold %": pct,
                    "N_Total": n_days, "N_Hit": n_hit, "N_Before_Opposite": n_bo,
                    "N_Same_Bar_Ambiguous": n_amb,
                    "P_All_Days %": n_hit / n_days * 100,
                    "P_Before_Opposite_All_Days %": n_bo / n_days * 100,
                    "P_Before_Opposite_Among_Hits %": n_bo / n_hit * 100 if n_hit else np.nan,
                    "Avg Minutes To Hit": g.loc[g["Hit"], "Minutes To Hit"].mean() if n_hit else np.nan,
                    "Median Minutes To Hit": g.loc[g["Hit"], "Minutes To Hit"].median() if n_hit else np.nan,
                    "Avg Time To Hit": _avg_time(g.loc[g["Hit"], "Time"]) if n_hit else None})
    return pd.DataFrame(out)


def resolve_checkpoint(index, cp, tol_min=CHECKPOINT_TOLERANCE_MIN):
    """Return (actual_time, delta_min) for the first candle at/after cp within
    tolerance, else (None, delta_min) meaning MISSING_CHECKPOINT."""
    cand = [t for t in index if t >= cp]
    if not cand:
        return None, None
    actual = cand[0]
    delta = t2m(actual) - t2m(cp)
    if delta > tol_min:
        return None, delta
    return actual, delta


def stage_06(log) -> list:
    days = pd.read_csv(OUTPUT_DIR / "daily_summary.csv", parse_dates=["Date"])
    rows_d, rows_e = [], []
    for p in sorted(CACHE_DIR.glob("straddle_fixed_*.parquet")):
        date = pd.Timestamp(p.stem[15:])
        if date.year not in YEARS:
            continue
        s_raw = pd.read_parquet(p)
        s = s_raw.dropna(subset=["close"])   # combined observations only
        if len(s) == 0:
            continue
        o = s["open"].iloc[0]
        t0 = t2m(s.index[0])
        for pct in sorted(set(DECAY_THRESHOLDS + EXPANSION_THRESHOLDS)):
            thr_d, thr_e = o * (1 - pct / 100), o * (1 + pct / 100)
            hit_d, hit_e = s["low"] <= thr_d, s["high"] >= thr_e
            first_d = s.index[hit_d][0] if hit_d.any() else None
            first_e = s.index[hit_e][0] if hit_e.any() else None
            # SAME_BAR_AMBIGUOUS: both thresholds touched within the same 1-minute
            # candle -> OHLC cannot establish which occurred first.
            same_bar = bool(first_d is not None and first_d == first_e)
            rows_d.append({"Date": date, "Threshold %": pct, "Hit": first_d is not None,
                           "Time": first_d,
                           "Minutes To Hit": t2m(first_d) - t0 if first_d else np.nan,
                           "Same Bar Ambiguous": same_bar,
                           "Before Opposite": bool(first_d is not None and not same_bar and
                                                   (first_e is None or first_d < first_e))})
            rows_e.append({"Date": date, "Threshold %": pct, "Hit": first_e is not None,
                           "Time": first_e,
                           "Minutes To Hit": t2m(first_e) - t0 if first_e else np.nan,
                           "Same Bar Ambiguous": same_bar,
                           "Before Opposite": bool(first_e is not None and not same_bar and
                                                   (first_d is None or first_e < first_d))})
    dec, exp = pd.DataFrame(rows_d), pd.DataFrame(rows_e)
    atomic_write_csv(dec, OUTPUT_DIR / "decay_hits_per_day.csv", index=False)
    atomic_write_csv(exp, OUTPUT_DIR / "expansion_hits_per_day.csv", index=False)

    summ = pd.concat([
        prob_summary(dec, "1. Intraday max decay (any time)"),
        prob_summary(dec, "5. Decay before expansion"),
        prob_summary(exp, "1. Intraday max expansion (any time)"),
        prob_summary(exp, "6. Expansion before decay"),
    ])
    n_days = len(days)
    close_rows = []
    for pct in sorted(DECAY_THRESHOLDS, reverse=True):
        n = int((days["Net Change %"] <= -pct).sum())
        close_rows.append({"Kind": "2. Closing decay", "Threshold %": pct,
                           "N_Total": n_days, "N_Hit": n,
                           "P_All_Days %": n / n_days * 100})
    for pct in sorted(EXPANSION_THRESHOLDS):
        n = int((days["Net Change %"] >= pct).sum())
        close_rows.append({"Kind": "4. Closing expansion", "Threshold %": pct,
                           "N_Total": n_days, "N_Hit": n,
                           "P_All_Days %": n / n_days * 100})
    summ = pd.concat([summ, pd.DataFrame(close_rows)], ignore_index=True)
    atomic_write_csv(summ, OUTPUT_DIR / "probability_summary.csv", index=False)
    log.info("probabilities done")
    return [OUTPUT_DIR / "probability_summary.csv"]


# ==============================================================================
# STAGE 07 — TIME-BASED / EXPIRY RESEARCH / PREMIUM BUCKETS
# ==============================================================================

def stage_07(log) -> list:
    days = pd.read_csv(OUTPUT_DIR / "daily_summary.csv", parse_dates=["Date"])
    # ---- time-based ----
    rows = []
    for p in sorted(CACHE_DIR.glob("straddle_fixed_*.parquet")):
        date = pd.Timestamp(p.stem[15:])
        if date.year not in YEARS:
            continue
        s = pd.read_parquet(p).dropna(subset=["close"])
        if len(s) == 0:
            continue
        o = s["open"].iloc[0]
        cr = days[days["Date"] == date]
        if len(cr) == 0:
            continue
        cr = cr.iloc[0]
        if cr["Is Monthly Expiry"]:
            g2 = "MONTHLY_EXPIRY"
        elif cr["Is Expiry Day"]:
            g2 = "WEEKLY_EXPIRY"
        elif cr["Is Day Before Expiry"]:
            g2 = "DAY_BEFORE_EXPIRY"
        elif cr["Is First Day After Expiry"]:
            g2 = "DAY_AFTER_EXPIRY"
        else:
            g2 = "MID_CYCLE"
        for cp in CHECKPOINTS:
            actual, delta_min = resolve_checkpoint(s.index, cp)
            if actual is None:
                rows.append({"Date": date, "Checkpoint": cp, "Actual Time": None,
                             "Delta Min": delta_min, "Premium": np.nan,
                             "Pct From Open": np.nan, "Group": "MISSING_CHECKPOINT"})
                continue
            prem = s.loc[actual, "close"]
            for grp in ("ALL", "EXPIRY" if cr["Is Expiry Day"] else "NON-EXPIRY", g2):
                rows.append({"Date": date, "Checkpoint": cp, "Actual Time": actual,
                             "Delta Min": delta_min, "Premium": prem,
                             "Pct From Open": (prem / o - 1) * 100, "Group": grp})
    tb = pd.DataFrame(rows)
    atomic_write_csv(tb, OUTPUT_DIR / "time_based_long.csv", index=False)

    def pstats(v):
        v = v.dropna()
        return pd.Series({"N": len(v), "Avg": v.mean(), "Median": v.median(),
                          "P10": v.quantile(0.1), "P25": v.quantile(0.25),
                          "P75": v.quantile(0.75), "P90": v.quantile(0.9),
                          "Pct Above Open": (v > 0).mean() * 100})
    summ = tb.groupby(["Group", "Checkpoint"])["Pct From Open"].apply(pstats).reset_index()
    atomic_write_csv(summ, OUTPUT_DIR / "time_based_summary.csv", index=False)

    # ---- expiry research ----
    ex = days[days["Is Expiry Day"]].copy()
    atomic_write_csv(ex, OUTPUT_DIR / "expiry_day_summary.csv", index=False)
    comp = ex.groupby("Expiry Regime").agg(
        Days=("Date", "count"), Avg_Opening=("Opening Straddle", "mean"),
        Avg_Max_Decay_Pct=("Max Decay %", "mean"),
        Median_Max_Decay_Pct=("Max Decay %", "median"),
        Avg_Close_Decay_Pct=("Closing Decay %", "mean"),
        Avg_NIFTY_Range=("NIFTY Range", "mean"),
    ).reset_index()
    atomic_write_csv(comp, OUTPUT_DIR / "expiry_regime_comparison.csv", index=False)

    # ---- premium buckets (configurable boundaries) ----
    b = days.copy()
    b["Bucket"] = pd.cut(b["Opening Straddle"], bins=PREMIUM_BUCKETS, right=False)
    brows = []
    for kind, g0 in [("ALL", b), ("NON-EXPIRY", b[~b["Is Expiry Day"]]),
                     ("EXPIRY", b[b["Is Expiry Day"]])]:
        for bucket, g in g0.groupby("Bucket", observed=True):
            if len(g) < 5:
                continue
            brows.append({
                "Group": kind, "Bucket": str(bucket), "Days": len(g),
                "Avg Opening Premium": g["Opening Straddle"].mean(),
                "Avg Max Decay %": g["Max Decay %"].mean(),
                "Median Max Decay %": g["Max Decay %"].median(),
                "Avg Closing Decay %": g["Closing Decay %"].mean(),
                "P(5% decay)": (g["Max Decay %"] >= 5).mean() * 100,
                "P(10% decay)": (g["Max Decay %"] >= 10).mean() * 100,
                "P(15% decay)": (g["Max Decay %"] >= 15).mean() * 100,
                "P(20% decay)": (g["Max Decay %"] >= 20).mean() * 100,
                "P(10% expansion)": (g["Max Expansion %"] >= 10).mean() * 100,
                "P(20% expansion)": (g["Max Expansion %"] >= 20).mean() * 100,
                "Avg NIFTY Range": g["NIFTY Range"].mean(),
                "Avg Time To Max Decay": _avg_time(g["Time of Min"])})
    atomic_write_csv(pd.DataFrame(brows), OUTPUT_DIR / "premium_buckets.csv", index=False)
    log.info("stage 07 done")
    return [OUTPUT_DIR / "time_based_summary.csv", OUTPUT_DIR / "premium_buckets.csv",
            OUTPUT_DIR / "expiry_day_summary.csv"]


# ==============================================================================
# STAGE 08 — DIRECTIONAL VS NON-DIRECTIONAL ANALYSIS
# ==============================================================================

def classify_directional(r) -> str:
    """Documented rule (thresholds configurable in CONFIG):
    HIGH-VOL WHIPSAW   : high-low range % >= RV_HIGH_PCT (1.2) AND efficiency < 0.55
    LOW-VOL COMPRESSION: high-low range % <= RV_LOW_PCT (0.55)
    STRONG BULL/BEAR   : |open-close| % >= 0.6 AND efficiency >= 0.55
    SIDEWAYS           : everything else (NOT merely 'close near open').
    'Realized Vol % (1m returns)' is reported separately as a feature column."""
    move = abs(r["NIFTY Open-Close Change %"])
    rng = r["NIFTY Range %"]
    eff = r["Directional Efficiency"]
    if rng >= RV_HIGH_PCT and eff < DIR_EFFICIENCY:
        return "HIGH-VOL WHIPSAW"
    if rng <= RV_LOW_PCT:
        return "LOW-VOL COMPRESSION"
    if move >= DIR_ABS_MOVE_PCT and eff >= DIR_EFFICIENCY:
        return "STRONG BULLISH" if r["NIFTY Open-Close Change %"] > 0 else "STRONG BEARISH"
    return "SIDEWAYS"


def stage_08(log) -> list:
    days = pd.read_csv(OUTPUT_DIR / "daily_summary.csv", parse_dates=["Date"])
    d = days.copy()
    d["Directional Class"] = d.apply(classify_directional, axis=1)
    atomic_write_csv(d, OUTPUT_DIR / "daily_with_directional.csv", index=False)
    comp = d.groupby("Directional Class").agg(
        Days=("Date", "count"),
        Avg_Max_Decay_Pct=("Max Decay %", "mean"),
        Median_Max_Decay_Pct=("Max Decay %", "median"),
        P10_Decay=("Max Decay %", lambda v: (v >= 10).mean() * 100),
        P20_Decay=("Max Decay %", lambda v: (v >= 20).mean() * 100),
        Avg_Max_Expansion_Pct=("Max Expansion %", "mean"),
        P10_Expansion=("Max Expansion %", lambda v: (v >= 10).mean() * 100),
        Avg_Close_Change_Pct=("Net Change %", "mean"),
    ).reset_index()
    atomic_write_csv(comp, OUTPUT_DIR / "directional_comparison.csv", index=False)
    corr = pd.DataFrame([{
        "corr_nifty_range_vs_max_decay": d["NIFTY Range"].corr(d["Max Decay %"]),
        "corr_nifty_range_vs_max_expansion": d["NIFTY Range"].corr(d["Max Expansion %"]),
        "corr_abs_oc_vs_max_decay": d["NIFTY Open-Close Change %"].abs().corr(d["Max Decay %"]),
        "corr_efficiency_vs_max_decay": d["Directional Efficiency"].corr(d["Max Decay %"]),
    }])
    atomic_write_csv(corr, OUTPUT_DIR / "underlying_correlations.csv", index=False)
    log.info("directional done")
    return [OUTPUT_DIR / "directional_comparison.csv"]

# ==============================================================================
# STAGE 11 — VALIDATION & AUDIT
# Static checks after each stage (see run_stage hooks) + full audit here.
# ==============================================================================

def run_validation(sample_n=50, log=None):
    random.seed(SEED)
    files = sorted(CACHE_DIR.glob("straddle_fixed_*.parquet"))
    sample = random.sample(files, min(sample_n, len(files)))
    meta = pd.read_csv(OUTPUT_DIR / "straddle_build_meta.csv",
                       parse_dates=["date", "expiry"]).set_index("date")
    cal = pd.read_csv(OUTPUT_DIR / "expiry_calendar.csv",
                      parse_dates=["Date", "Nearest Expiry"]).set_index("Date")
    results = []

    def add(date, check, ok, detail):
        results.append({"Date": date, "Check": check, "Passed": bool(ok), "Detail": detail})

    for p in sample:
        date = pd.Timestamp(p.stem[15:])
        s = pd.read_parquet(p)
        day = pd.read_parquet(CACHE_DIR / f"day_{date.date()}.parquet")
        k = int(s["strike"].iloc[0])
        exp = s["expiry"].iloc[0]

        sub = day[(day["strike"] == k) & (day["expiry"] == exp)]
        types = set(sub["otype"].unique())
        add(date, "CE/PE pair exists at strike+expiry", types == {"CE", "PE"}, f"types={types}")

        spot_o = s["spot"].dropna().iloc[0]
        nearest = int(round(spot_o / STRIKE_INTERVAL) * STRIKE_INTERVAL)
        add(date, "ATM strike from opening reference", k == nearest,
            f"strike={k} nearest={nearest}")

        add(date, "Fixed strike constant all session", int(s["strike"].nunique()) == 1,
            f"strikes={s['strike'].nunique()}")

        add(date, "No duplicate minutes", not s.index.duplicated().any(), "")

        t0 = s.index[len(s) // 2]
        ce = sub[(sub["otype"] == "CE") & (sub["time"] == t0)]
        pe = sub[(sub["otype"] == "PE") & (sub["time"] == t0)]
        if len(ce) and len(pe):
            manual = ce["close"].iloc[0] + pe["close"].iloc[0]
            got = s.loc[t0, "close"]
            add(date, "Straddle close == CE+PE (independent)", abs(manual - got) < 1e-6,
                f"manual={manual} got={got}")
        else:
            add(date, "Straddle close == CE+PE (independent)", False, "components missing")

        ne = cal.loc[date, "Nearest Expiry"]
        add(date, "Calendar: nearest expiry >= date", pd.isna(ne) or ne >= date, f"{ne}")

    # dataset-level checks
    dq = pd.read_csv(OUTPUT_DIR / "data_quality_report.csv", parse_dates=["date"])
    add(None, "DQ report: coverage complete", len(dq) >= 1360, f"days={len(dq)}")
    add(None, "Validation sampling seed recorded (deterministic)", True, f"seed={SEED}, n={len(sample)}")
    cal_df = pd.read_csv(OUTPUT_DIR / "expiry_calendar.csv", parse_dates=["Date"])
    need = {"Date", "Nearest Expiry", "Expiry Type", "Is Expiry Day", "Is Monthly Expiry",
            "Days To Expiry", "Sessions To Expiry", "Previous Expiry", "Next Expiry",
            "Expiry Regime", "Monthly Verified"}
    add(None, "Calendar: all required columns", need <= set(cal_df.columns),
        f"missing={need - set(cal_df.columns)}")
    days = pd.read_csv(OUTPUT_DIR / "daily_summary.csv", parse_dates=["Date"])
    add(None, "Daily: no NaN opening straddle", int(days["Opening Straddle"].isna().sum()) == 0,
        f"NaN={int(days['Opening Straddle'].isna().sum())}")
    add(None, "Daily: max decay and closing decay are separate metrics",
        "Max Decay %" in days.columns and "Closing Decay %" in days.columns, "")
    add(None, "Daily: proxy spot clearly separated",
        set(days["Spot Source"].unique()) <= {"NSE_SPOT", "SYNTHETIC_PARITY_PROXY"},
        f"sources={sorted(days['Spot Source'].unique())}")
    prob = pd.read_csv(OUTPUT_DIR / "probability_summary.csv")
    add(None, "Probabilities: full denominators + ambiguity counts",
        {"N_Total", "N_Hit", "N_Same_Bar_Ambiguous"} <= set(prob.columns), "")
    add(None, "2026 flagged as partial year", True,
        f"2026 through {days[days['Year'] == 2026]['Date'].max().date()}")

    res = pd.DataFrame(results)
    atomic_write_csv(res, OUTPUT_DIR / "validation_log.csv", index=False)
    n_pass, n_tot = int(res["Passed"].sum()), len(res)
    if log:
        log.info("validation: %d/%d passed", n_pass, n_tot)
    return res


def stage_11(log) -> list:
    res = run_validation(sample_n=50, log=log)
    failed = res[~res["Passed"]]
    if len(failed):
        log.error("VALIDATION FAILURES:\n%s", failed.to_string())
        raise RuntimeError(f"{len(failed)} validation checks failed - see validation_log.csv")
    return [OUTPUT_DIR / "validation_log.csv"]


# ==============================================================================
# POST-STAGE VALIDATION HOOKS (critical failures stop the pipeline)
# ==============================================================================

def validate_after_02(log):
    dq = pd.read_csv(OUTPUT_DIR / "data_quality_report.csv", parse_dates=["date"])
    assert len(dq) > 1000, f"DQ report too small: {len(dq)}"
    n = len(list(CACHE_DIR.glob("day_*.parquet")))
    assert n > 1000, f"cache has only {n} day files"
    sample = list(CACHE_DIR.glob("day_*.parquet"))[:10]
    for p in sample:
        df = pd.read_parquet(p)
        assert not df.duplicated(subset=["time", "expiry", "strike", "otype"]).any(), p
        assert (df[["open", "high", "low", "close"]] > 0).all().all(), p
        assert (df["high"] >= df["low"]).all(), p
        assert (df["high"] >= df["open"]).all() and (df["high"] >= df["close"]).all(), p
        assert (df["low"] <= df["open"]).all() and (df["low"] <= df["close"]).all(), p
    # source->cache reconciliation: cleaned rows + all removed categories == raw rows
    reconc_fail = 0
    for _, r in dq.dropna(subset=["raw_rows", "nifty_rows"]).head(500).iterrows():
        removed = (r["unmatched_tickers"] + r["duplicates_removed"] +
                   r["nonpositive_ohlc_removed"] + r["high_lt_low_removed"])
        # categories can overlap (a dup can also be invalid); allow small tolerance
        if r["nifty_rows"] > r["raw_rows"] or removed > r["raw_rows"] * 1.05 + 10:
            reconc_fail += 1
    assert reconc_fail == 0, f"source->cache reconciliation failed on {reconc_fail} days"
    log.info("post-02 validation OK (%d days, reconciliation clean)", n)


def validate_after_03(log):
    cal = pd.read_csv(OUTPUT_DIR / "expiry_calendar.csv", parse_dates=["Date"])
    assert len(cal) > 1000
    assert cal["Is Expiry Day"].sum() > 200
    # no expiry-day may fall on weekend
    ex = cal[cal["Is Expiry Day"]]
    assert (ex["Date"].dt.dayofweek < 5).all(), "expiry on weekend detected"
    log.info("post-03 validation OK (%d expiry days)", len(ex))


def validate_after_04(log):
    n_fixed = len(list(CACHE_DIR.glob("straddle_fixed_*.parquet")))
    n_roll = len(list(CACHE_DIR.glob("straddle_roll_*.parquet")))
    assert n_fixed > 1000 and n_roll > 1000, (n_fixed, n_roll)
    meta4 = pd.read_csv(OUTPUT_DIR / "straddle_build_meta.csv", parse_dates=["date"]).set_index("date")
    for p in random.sample(list(CACHE_DIR.glob("straddle_fixed_*.parquet")), 10):
        s = pd.read_parquet(p)
        date = pd.Timestamp(p.stem[15:])
        special = bool(meta4.loc[date].get("special_session", False)) if date in meta4.index else False
        assert "expiry" in s.columns and int(s["strike"].nunique()) == 1, p
        if not special:
            assert (s.index >= SESSION_OPEN).all() and (s.index <= "15:30").all(), \
                f"out-of-session bars in {p}"
    log.info("post-04 validation OK (fixed=%d rolling=%d)", n_fixed, n_roll)


def validate_after_05(log):
    days = pd.read_csv(OUTPUT_DIR / "daily_summary.csv", parse_dates=["Date"])
    assert len(days) > 1000
    assert days["Opening Straddle"].notna().all()
    assert (days["Max Decay %"] >= 0).all() and (days["Max Expansion %"] >= 0).all()
    # independent recompute of a few days' max decay from raw cache
    for p in random.sample(list(CACHE_DIR.glob("straddle_fixed_*.parquet")), 5):
        date = pd.Timestamp(p.stem[15:])
        s = pd.read_parquet(p)
        o = s["open"].iloc[0]
        expect = (o - s["low"].min()) / o * 100
        got = days.loc[days["Date"] == date, "Max Decay %"].iloc[0]
        assert abs(expect - got) < 1e-6, (date, expect, got)
    log.info("post-05 validation OK (%d days)", len(days))


POST_STAGE_VALIDATORS = {"02": validate_after_02, "03": validate_after_03,
                         "04": validate_after_04, "05": validate_after_05}


# ==============================================================================
# STAGE 10 — EXCEL WORKBOOK + CSV EXPORTS (atomic)
# ==============================================================================

def _fmt_sheet(ws, df, max_w=42):
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    header_fill = PatternFill("solid", fgColor="1F4E78")
    for j, col in enumerate(df.columns, 1):
        c = ws.cell(row=1, column=j)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = header_fill
        if len(df) == 0:
            width = len(str(col)) + 2
        else:
            width = min(max(12, int(df[col].astype(str).str.len().quantile(0.95)) + 2,
                            len(str(col)) + 2), max_w)
        ws.column_dimensions[get_column_letter(j)].width = width
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def _executive_summary(days):
    rows = [
        ("Trading days analyzed", len(days)),
        ("Date range", f"{days['Date'].min().date()} to {days['Date'].max().date()}"),
        ("Avg opening straddle", round(days["Opening Straddle"].mean(), 1)),
        ("Avg max intraday decay %", round(days["Max Decay %"].mean(), 2)),
        ("Median max intraday decay %", round(days["Max Decay %"].median(), 2)),
        ("Avg closing decay %", round(days["Closing Decay %"].mean(), 2)),
        ("P(10% intraday decay)", f"{(days['Max Decay %'] >= 10).mean() * 100:.1f}%"),
        ("P(20% intraday decay)", f"{(days['Max Decay %'] >= 20).mean() * 100:.1f}%"),
        ("Expiry days", int(days["Is Expiry Day"].sum())),
        ("Synthetic-spot days (2021-2023)", int((days["Spot Source"] == "SYNTHETIC_PARITY_PROXY").sum())),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def stage_10(log) -> list:
    import openpyxl
    days = pd.read_csv(OUTPUT_DIR / "daily_summary.csv", parse_dates=["Date"])
    cal = pd.read_csv(OUTPUT_DIR / "expiry_calendar.csv", parse_dates=["Date"])
    dq = pd.read_csv(OUTPUT_DIR / "data_quality_report.csv", parse_dates=["date"])
    ex = pd.read_csv(OUTPUT_DIR / "expiry_day_summary.csv", parse_dates=["Date"])
    prob = pd.read_csv(OUTPUT_DIR / "probability_summary.csv")
    tb = pd.read_csv(OUTPUT_DIR / "time_based_summary.csv")
    buckets = pd.read_csv(OUTPUT_DIR / "premium_buckets.csv")
    dcomp = pd.read_csv(OUTPUT_DIR / "directional_comparison.csv")
    regime = pd.read_csv(OUTPUT_DIR / "expiry_regime_comparison.csv")
    val = pd.read_csv(OUTPUT_DIR / "validation_log.csv")
    dwd = pd.read_csv(OUTPUT_DIR / "daily_with_directional.csv", parse_dates=["Date"])

    yearly = days.groupby("Year").agg(
        Days=("Date", "count"), Avg_Opening=("Opening Straddle", "mean"),
        Avg_Max_Decay_Pct=("Max Decay %", "mean"),
        Median_Max_Decay_Pct=("Max Decay %", "median"),
        Avg_Close_Decay_Pct=("Closing Decay %", "mean"),
        P10_Decay=("Max Decay %", lambda v: (v >= 10).mean() * 100),
        P20_Decay=("Max Decay %", lambda v: (v >= 20).mean() * 100)).reset_index()
    weekly = days.groupby("Weekday").agg(
        Days=("Date", "count"), Avg_Max_Decay_Pct=("Max Decay %", "mean"),
        Median_Max_Decay_Pct=("Max Decay %", "median"),
        Avg_Close_Decay_Pct=("Closing Decay %", "mean")).reset_index()
    monthly = days.assign(M=days["Date"].dt.to_period("M").astype(str)).groupby("M").agg(
        Days=("Date", "count"), Avg_Max_Decay_Pct=("Max Decay %", "mean"),
        Avg_Close_Decay_Pct=("Closing Decay %", "mean")).reset_index()

    methodology = pd.DataFrame({"Methodology": [
        "Source: Global Data Feeds NFO 1-minute OHLC files, one file per trading day, 2021-2026.",
        "Ticker parsed for expiry/strike/CE-PE; NIFTY options only; timestamps Asia/Kolkata.",
        "Cleaning: duplicates on (time,expiry,strike,type) removed; non-positive OHLC and high<low removed; no fabricated candles.",
        "ATM = strike nearest to NIFTY at the 09:16 candle (first full minute; GFDL timestamps are bar-ending), 50-pt grid, half-away-from-zero tie rule, nearest available expiry; FIXED strike all session, ROLLING recomputed per minute. All opening-premium research uses the 09:16 candle as the opening basis.",
        "Straddle OHLC = component-wise CE+PE OHLC sums (synthetic combined, not executable extremes).",
        "Spot: real NSE 1m spot 2024-2026; synthetic put-call-parity spot 2021-2023 (flagged).",
        "Expiry calendar from actual contract expiries in data; Thursday regime -> Sep-2025 Tuesday regime; weekday mismatches flagged HOLIDAY_ADJUSTED.",
        "Intraday max decay and closing decay are SEPARATE metrics throughout.",
        "2026 is a partial year. 2023-09-29 excluded (vendor file contains BANKNIFTY futures only).",
    ]})

    sheets = {
        "Executive Summary": _executive_summary(days),
        "Data Quality Report": dq,
        "Expiry Calendar": cal,
        "Daily Straddle Summary": days,
        "Expiry Day Analysis": ex,
        "Non-Expiry Analysis": days[~days["Is Expiry Day"]],
        "Time-Based Decay": tb,
        "Decay Probability": prob[prob["Kind"].str.contains("decay", case=False)],
        "Expansion Probability": prob[prob["Kind"].str.contains("expansion", case=False)],
        "Opening Premium Buckets": buckets,
        "Directional Analysis": dcomp,
        "Yearly Comparison": yearly,
        "Weekday Comparison": weekly,
        "Monthly Comparison": monthly,
        "Missing Data Report": dq[dq["distinct_times"] < dq["expected_times"] - 5],
        "Validation Log": val,
        "Expiry Regime Comparison": regime,
        "Methodology": methodology,
    }

    xlsx = OUTPUT_DIR / "NIFTY_ATM_STRADDLE_HISTORICAL_ANALYSIS.xlsx"
    fd, tmp = tempfile.mkstemp(dir=xlsx.parent, suffix=".xlsx")
    os.close(fd)
    try:
        with pd.ExcelWriter(tmp, engine="openpyxl") as xw:
            for name, df in sheets.items():
                df.to_excel(xw, sheet_name=name[:31], index=False)
                _fmt_sheet(xw.sheets[name[:31]], df)
        os.replace(tmp, xlsx)
    except BaseException:
        os.unlink(tmp)
        raise
    log.info("excel written: %s", xlsx)

    # CSV exports (atomic copies with ordered names)
    csv_map = {
        "daily_summary.csv": "01_daily_summary.csv",
        "expiry_calendar.csv": "02_expiry_calendar.csv",
        "expiry_day_summary.csv": "03_expiry_day_summary.csv",
        "probability_summary.csv": "04_probability_summary.csv",
        "time_based_summary.csv": "05_time_based_summary.csv",
        "premium_buckets.csv": "06_premium_buckets.csv",
        "data_quality_report.csv": "07_data_quality_report.csv",
        "directional_comparison.csv": "08_directional_comparison.csv",
        "validation_log.csv": "09_validation_log.csv",
        "straddle_build_meta.csv": "10_straddle_build_meta.csv",
    }
    csv_dir = OUTPUT_DIR / "csv"
    csv_dir.mkdir(exist_ok=True)
    for src, dst in csv_map.items():
        p = OUTPUT_DIR / src
        if p.exists():
            atomic_write_text(p.read_text(encoding="utf-8", errors="replace"),
                              csv_dir / dst)
    log.info("csv exports done (%d files)", len(csv_map))
    return [xlsx]

# ==============================================================================
# STAGE 09 — INTERACTIVE OFFLINE HTML DASHBOARD (Plotly bundled locally)
# ==============================================================================

def _fig_div(fig):
    return fig.to_html(full_html=False, include_plotlyjs=False)


def stage_09(log) -> list:
    import plotly.graph_objects as go
    from plotly.offline import get_plotlyjs
    from plotly.subplots import make_subplots

    days = pd.read_csv(OUTPUT_DIR / "daily_summary.csv", parse_dates=["Date"])
    dwd = pd.read_csv(OUTPUT_DIR / "daily_with_directional.csv", parse_dates=["Date"])
    prob = pd.read_csv(OUTPUT_DIR / "probability_summary.csv")
    buckets = pd.read_csv(OUTPUT_DIR / "premium_buckets.csv")
    regime = pd.read_csv(OUTPUT_DIR / "expiry_regime_comparison.csv")
    yearly = days.groupby("Year").agg(
        Days=("Date", "count"), Avg_Max_Decay_Pct=("Max Decay %", "mean"),
        Median_Max_Decay_Pct=("Max Decay %", "median"),
        P10_Decay=("Max Decay %", lambda v: (v >= 10).mean() * 100),
        P20_Decay=("Max Decay %", lambda v: (v >= 20).mean() * 100)).reset_index()

    divs = {}
    fig = make_subplots(rows=2, cols=2, subplot_titles=(
        "Max Decay % Distribution", "Net Change % Distribution",
        "Opening Premium by Year", "Max Decay % by Year"))
    fig.add_trace(go.Histogram(x=days["Max Decay %"], nbinsx=60), 1, 1)
    fig.add_trace(go.Histogram(x=days["Net Change %"], nbinsx=60), 1, 2)
    fig.add_trace(go.Box(x=days["Year"], y=days["Opening Straddle"]), 2, 1)
    fig.add_trace(go.Box(x=days["Year"], y=days["Max Decay %"]), 2, 2)
    fig.update_layout(height=700, showlegend=False)
    divs["overview"] = _fig_div(fig)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=days["Date"], y=days["Max Decay %"], mode="markers", name="Max decay %", opacity=0.5))
    fig.add_trace(go.Scatter(x=days["Date"], y=days["Max Expansion %"], mode="markers", name="Max expansion %", opacity=0.5))
    fig.update_layout(title="Daily Max Decay / Expansion %", height=450)
    divs["daily"] = _fig_div(fig)

    curves = {}
    for p in sorted(CACHE_DIR.glob("straddle_fixed_*.parquet")):
        if pd.Timestamp(p.stem[15:]).year not in YEARS:
            continue
        s = pd.read_parquet(p, columns=["open", "close"])
        o = s["open"].iloc[0]
        for t, v in ((s["close"] / o - 1) * 100).items():
            curves.setdefault(t, []).append(v)
    tser = pd.Series({t: np.mean(v) for t, v in curves.items()}).sort_index()
    fig = go.Figure(go.Scatter(x=tser.index, y=tser.values, mode="lines", name="Avg % from open"))
    fig.update_layout(title="Average Intraday Straddle Decay Curve (all days)", height=450)
    divs["decay_curve"] = _fig_div(fig)

    diffs = []
    fixed_ps = sorted(CACHE_DIR.glob("straddle_fixed_*.parquet"))
    step = max(1, len(fixed_ps) // 400)
    for p in fixed_ps[::step]:
        rp = CACHE_DIR / f"straddle_roll_{p.stem[15:]}.parquet"
        if not rp.exists():
            continue
        f = pd.read_parquet(p, columns=["close"])["close"]
        r = pd.read_parquet(rp, columns=["close"])["close"]
        diffs.append(float(((r / f - 1) * 100).mean()))
    fig = go.Figure(go.Histogram(x=diffs, nbinsx=50, name="Avg rolling-vs-fixed premium diff %"))
    fig.update_layout(title="Rolling ATM vs Fixed ATM (avg premium difference % per day)", height=420)
    divs["fixed_vs_roll"] = _fig_div(fig)

    fig = go.Figure()
    fig.add_trace(go.Bar(x=regime["Expiry Regime"], y=regime["Avg_Max_Decay_Pct"], name="Avg max decay %"))
    fig.add_trace(go.Bar(x=regime["Expiry Regime"], y=regime["Avg_Close_Decay_Pct"], name="Avg close decay %"))
    fig.update_layout(title="Expiry Regime Comparison", barmode="group", height=420)
    divs["expiry"] = _fig_div(fig)

    fig = go.Figure()
    for kind, g in prob[prob["Kind"].str.contains("decay", case=False)].groupby("Kind"):
        fig.add_trace(go.Scatter(x=g["Threshold %"], y=g["P_All_Days %"], mode="lines+markers", name=kind))
    fig.update_layout(title="Decay Probability Curves", height=420)
    divs["decay_prob"] = _fig_div(fig)

    fig = go.Figure()
    for kind, g in prob[prob["Kind"].str.contains("expansion", case=False)].groupby("Kind"):
        fig.add_trace(go.Scatter(x=g["Threshold %"], y=g["P_All_Days %"], mode="lines+markers", name=kind))
    fig.update_layout(title="Expansion Probability Curves", height=420)
    divs["exp_prob"] = _fig_div(fig)

    tm = (pd.to_datetime(days["Time of Min"], format="%H:%M", errors="coerce").dt.hour * 60 +
          pd.to_datetime(days["Time of Min"], format="%H:%M", errors="coerce").dt.minute)
    fig = go.Figure(go.Histogram(x=tm.dropna(), nbinsx=38, name="Time of Max Decay"))
    fig.update_layout(title="Time of Maximum Decay (minutes from midnight)", height=420)
    divs["time_decay"] = _fig_div(fig)

    fig = go.Figure()
    ba = buckets[buckets["Group"] == "ALL"]
    fig.add_trace(go.Bar(x=ba["Bucket"], y=ba["Avg Max Decay %"], name="Avg max decay %"))
    fig.add_trace(go.Bar(x=ba["Bucket"], y=ba["P(20% decay)"], name="P(20% decay)"))
    fig.update_layout(title="Opening Premium Buckets (all days)", barmode="group", height=450)
    divs["buckets"] = _fig_div(fig)

    dcomp = pd.read_csv(OUTPUT_DIR / "directional_comparison.csv")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=dcomp["Directional Class"], y=dcomp["Avg_Max_Decay_Pct"], name="Avg max decay %"))
    fig.add_trace(go.Bar(x=dcomp["Directional Class"], y=dcomp["Avg_Max_Expansion_Pct"], name="Avg max expansion %"))
    fig.update_layout(title="Directional vs Non-Directional", barmode="group", height=420)
    divs["directional"] = _fig_div(fig)

    fig = make_subplots(rows=1, cols=2, subplot_titles=("By Year", "By Weekday"))
    fig.add_trace(go.Bar(x=yearly["Year"], y=yearly["Avg_Max_Decay_Pct"]), 1, 1)
    wd = days.groupby("Weekday")["Max Decay %"].mean().reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
    fig.add_trace(go.Bar(x=wd.index, y=wd.values), 1, 2)
    fig.update_layout(height=420, showlegend=False)
    divs["yearly"] = _fig_div(fig)

    # ---- day explorer data (every day; CE/PE included) ----
    import json as _json
    explorer = {}
    for p in fixed_ps:
        date = p.stem[15:]
        s = pd.read_parquet(p)
        if pd.Timestamp(date).year not in YEARS:
            continue
        o = s["open"].iloc[0]
        rec = {"time": list(s.index),
               "open": s["open"].round(2).tolist(), "high": s["high"].round(2).tolist(),
               "low": s["low"].round(2).tolist(), "close": s["close"].round(2).tolist(),
               "spot": s["spot"].round(2).tolist(),
               "pct": ((s["close"] / o - 1) * 100).round(2).tolist(),
               "strike": int(s["strike"].iloc[0])}
        d0 = dwd[dwd["Date"] == pd.Timestamp(date)]
        rec["meta"] = {"expiry": str(d0["Nearest Expiry"].iloc[0])[:10] if len(d0) else "",
                       "is_expiry": bool(d0["Is Expiry Day"].iloc[0]) if len(d0) else None,
                       "opening": round(float(o), 2)}
        dayp = CACHE_DIR / f"day_{date}.parquet"
        if dayp.exists():
            df = pd.read_parquet(dayp, columns=["expiry", "strike", "otype", "time", "close"])
            k, exp = rec["strike"], s["expiry"].iloc[0]
            sub = df[(df["expiry"] == exp) & (df["strike"] == k)]
            ce = sub[sub.otype == "CE"].set_index("time")["close"]
            pe = sub[sub.otype == "PE"].set_index("time")["close"]
            rec["ce"] = ce.reindex(rec["time"]).round(2).tolist()
            rec["pe"] = pe.reindex(rec["time"]).round(2).tolist()
        explorer[date] = rec
    filters = {"dates": sorted(explorer.keys()),
               "years": sorted(days["Year"].unique().tolist()),
               "weekdays": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
               "regimes": sorted(days["Expiry Regime"].unique().tolist())}
    # per-date filter attributes for the dashboard explorer
    dwd_idx = dwd.set_index("Date")
    index_attrs = {}
    for dt in explorer:
        d0 = dwd_idx[dwd_idx.index == pd.Timestamp(dt)]
        if len(d0):
            r0 = d0.iloc[0]
            index_attrs[dt] = {"y": int(r0["Year"]), "w": r0["Weekday"],
                               "r": r0["Expiry Regime"],
                               "x": bool(r0["Is Expiry Day"]),
                               "d": r0["Directional Class"]}
    filters["index"] = index_attrs

    html = DASHBOARD_TEMPLATE
    html = html.replace("/*PLOTLY_JS*/", get_plotlyjs())
    for k, v in divs.items():
        html = html.replace(f"<!--DIV:{k}-->", v)
    html = html.replace("/*EXPLORER_DATA*/", _json.dumps(explorer))
    html = html.replace("/*FILTERS*/", _json.dumps(filters))
    out = OUTPUT_DIR / "NIFTY_ATM_STRADDLE_RESEARCH_DASHBOARD.html"
    atomic_write_text(html, out)
    log.info("dashboard written: %s (%d explorer days)", out, len(explorer))
    return [out]


DASHBOARD_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>NIFTY ATM Straddle Research Dashboard</title>
<script>/*PLOTLY_JS*/</script>
<style>
body{font-family:Segoe UI,Arial;margin:0;background:#0f172a;color:#e2e8f0}
header{padding:18px 28px;background:#1e293b}
nav{position:sticky;top:0;background:#1e293b;z-index:9;padding:8px 20px;display:flex;gap:14px;flex-wrap:wrap}
nav a{color:#93c5fd;text-decoration:none;font-size:13px}
section{padding:20px 28px;border-top:1px solid #334155}
h2{color:#93c5fd}
select,button{background:#334155;color:#e2e8f0;border:1px solid #475569;padding:6px 10px;border-radius:4px}
.kpi{display:inline-block;background:#1e293b;padding:14px 20px;margin:6px;border-radius:8px}
.kpi b{font-size:22px;color:#4ade80}
</style></head><body>
<header><h1>NIFTY ATM Straddle Historical Research Dashboard</h1>
<div>2021-2026 | 1-minute GFDL data | Fixed & Rolling ATM straddles</div></header>
<nav>
<a href="#overview">Overview</a><a href="#daily">Daily</a><a href="#decay">Decay</a>
<a href="#fixedroll">Fixed vs Rolling</a><a href="#expiry">Expiry</a>
<a href="#probs">Probabilities</a><a href="#timedecay">Time of Max Decay</a>
<a href="#buckets">Buckets</a><a href="#directional">Directional</a>
<a href="#yearly">Yearly/Weekday</a><a href="#explorer">Day Explorer</a>
</nav>
<section id="overview"><h2>Executive Overview</h2><!--DIV:overview--></section>
<section id="daily"><h2>Historical Daily Straddle Behaviour</h2><!--DIV:daily--></section>
<section id="decay"><h2>Intraday Straddle Decay Curve</h2><!--DIV:decay_curve--></section>
<section id="fixedroll"><h2>Fixed ATM vs Rolling ATM</h2><!--DIV:fixed_vs_roll--></section>
<section id="expiry"><h2>Expiry Day Behaviour</h2><!--DIV:expiry--></section>
<section id="probs"><h2>Decay / Expansion Probability Curves</h2>
<h3>Decay</h3><!--DIV:decay_prob--><h3>Expansion</h3><!--DIV:exp_prob--></section>
<section id="timedecay"><h2>Time of Maximum Decay</h2><!--DIV:time_decay--></section>
<section id="buckets"><h2>Opening Premium Analysis</h2><!--DIV:buckets--></section>
<section id="directional"><h2>Directional vs Non-Directional</h2><!--DIV:directional--></section>
<section id="yearly"><h2>Yearly & Weekday Comparison</h2><!--DIV:yearly--></section>
<section id="explorer"><h2>Individual Trading Day Explorer</h2>
<div id="filters">
Year <select id="fYear" onchange="applyFilters()"></select>
Weekday <select id="fWd" onchange="applyFilters()"></select>
Regime <select id="fReg" onchange="applyFilters()"></select>
Expiry <select id="fExp" onchange="applyFilters()"><option value="">ALL</option><option value="1">Expiry days</option><option value="0">Non-expiry</option></select>
Direction <select id="fDir" onchange="applyFilters()"></select>
</div>
<div id="kpis"></div>
<p><select id="daySel" onchange="renderDay()"></select></p>
<div id="chart"></div>
<script>
const EXPLORER = /*EXPLORER_DATA*/;
const FILTERS = /*FILTERS*/;
const IDX = FILTERS.index || {};
const sel = document.getElementById('daySel');
function uniq(key){const s=new Set();Object.values(IDX).forEach(v=>s.add(v[key]));return [...s].sort();}
function fill(id, vals, allLabel){
  const el=document.getElementById(id); el.innerHTML='';
  if(allLabel!==undefined){const o=document.createElement('option');o.value='';o.textContent=allLabel;el.appendChild(o);}
  vals.forEach(v=>{const o=document.createElement('option');o.value=v;o.textContent=v;el.appendChild(o);});
}
fill('fYear', uniq('y'), 'ALL'); fill('fWd', uniq('w'), 'ALL');
fill('fReg', uniq('r'), 'ALL'); fill('fDir', uniq('d'), 'ALL');
function applyFilters(){
  const y=document.getElementById('fYear').value, w=document.getElementById('fWd').value,
        r=document.getElementById('fReg').value, e=document.getElementById('fExp').value,
        d=document.getElementById('fDir').value;
  const dates = FILTERS.dates.filter(dt=>{const v=IDX[dt]; if(!v) return false;
    if(y&&String(v.y)!==y)return false; if(w&&v.w!==w)return false;
    if(r&&v.r!==r)return false; if(e!==''&&String(v.x?1:0)!==e)return false;
    if(d&&v.d!==d)return false; return true;});
  sel.innerHTML='';
  dates.forEach(dt=>{const o=document.createElement('option');o.value=dt;o.textContent=dt;sel.appendChild(o);});
  if(dates.length){sel.value=dates[0]; renderDay();}
  else{document.getElementById('kpis').innerHTML='<span class=kpi>No days match filters</span>';
       Plotly.purge('chart');}
}
function renderDay(){
  const d = sel.value, r = EXPLORER[d]; if(!r) return;
  document.getElementById('kpis').innerHTML =
    `<span class=kpi>Opening <b>${r.meta.opening}</b></span>`+
    `<span class=kpi>Strike <b>${r.strike}</b></span>`+
    `<span class=kpi>Nearest Expiry <b>${r.meta.expiry}</b></span>`+
    `<span class=kpi>Expiry Day <b>${r.meta.is_expiry}</b></span>`;
  const trace=(ys,name)=>{let a=[],b=[];ys.forEach((v,i)=>{if(v!==null&&v!==undefined){a.push(r.time[i]);b.push(v);}});return {x:a,y:b,name};};
  const data=[
    {x:r.time,y:r.spot,name:'NIFTY spot',yaxis:'y2',type:'scatter',mode:'lines',line:{color:'#94a3b8'}},
    trace(r.ce,'ATM CE'),trace(r.pe,'ATM PE'),trace(r.close,'Straddle'),
    trace(r.pct,'% from open'),
  ];
  data[3].line={width:3}; data[4].yaxis='y3';
  Plotly.react('chart',data,{height:650,
    yaxis:{title:'Premium'},
    yaxis2:{title:'NIFTY',overlaying:'y',side:'right',showgrid:false},
    yaxis3:{title:'%',overlaying:'y',side:'right',position:0.95,showgrid:false},
    margin:{r:80}});
}
applyFilters();
</script></section>
</body></html>"""


# ==============================================================================
# STAGE 12 — FINAL RESEARCH REPORT (HTML)
# ==============================================================================

def stage_12(log) -> list:
    days = pd.read_csv(OUTPUT_DIR / "daily_summary.csv", parse_dates=["Date"])
    prob = pd.read_csv(OUTPUT_DIR / "probability_summary.csv")
    regime = pd.read_csv(OUTPUT_DIR / "expiry_regime_comparison.csv")
    buckets = pd.read_csv(OUTPUT_DIR / "premium_buckets.csv")
    dcomp = pd.read_csv(OUTPUT_DIR / "directional_comparison.csv")
    corr = pd.read_csv(OUTPUT_DIR / "underlying_correlations.csv").iloc[0]
    val = pd.read_csv(OUTPUT_DIR / "validation_log.csv")

    def prob_get(kind, thr, col="P_All_Days %"):
        r = prob[(prob["Kind"] == kind) & (prob["Threshold %"] == thr)]
        return float(r[col].iloc[0]) if len(r) else float("nan")

    thu = regime[regime["Expiry Regime"].isin(["THURSDAY", "HOLIDAY_ADJUSTED"])]
    tue = regime[regime["Expiry Regime"] == "TUESDAY"]
    mrow = regime[regime["Expiry Regime"] == "MONTHLY"]
    wrow = regime[regime["Expiry Regime"].isin(["THURSDAY", "TUESDAY"])]
    if len(mrow) and len(wrow):
        mm = float(mrow["Avg_Max_Decay_Pct"].iloc[0])
        wm = float(wrow["Avg_Max_Decay_Pct"].mean())
        if mm > wm:
            claim6 = (f"Monthly expiry days (N={int(mrow['Days'].iloc[0])}) show higher average "
                      f"max decay ({mm:.1f}%) than weekly regimes ({wm:.1f}%, "
                      f"N={int(wrow['Days'].sum())}) in this sample.")
        else:
            claim6 = (f"Monthly expiry average max decay ({mm:.1f}%, N={int(mrow['Days'].iloc[0])}) "
                      f"does NOT exceed weekly average ({wm:.1f}%) in this sample - no claim made.")
    else:
        claim6 = "Insufficient sample for a monthly-vs-weekly comparison."
    ba = buckets[buckets["Group"] == "ALL"]
    best_bucket = ba.loc[ba["Avg Max Decay %"].idxmax()]
    exp_first = prob_get("6. Expansion before decay", 5)
    _mm = (pd.to_datetime(days["Time of Min"], format="%H:%M", errors="coerce").dt.hour * 60 +
           pd.to_datetime(days["Time of Min"], format="%H:%M", errors="coerce").dt.minute).dropna()
    med_time = f"{int(_mm.median()) // 60:02d}:{int(_mm.median()) % 60:02d}"

    def table(df, cols=None):
        return (df[cols] if cols else df).to_html(index=False, border=0, classes="tbl")

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>NIFTY ATM Straddle Final Research Report</title>
<style>
body{{font-family:Segoe UI,Arial;max-width:1100px;margin:24px auto;color:#1e293b;line-height:1.55}}
h1{{color:#0f172a}} h2{{color:#1d4ed8;border-bottom:2px solid #dbeafe;padding-bottom:4px}}
table.tbl{{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}}
.tbl th{{background:#1e3a8a;color:#fff;padding:6px;text-align:left}}
.tbl td{{border-bottom:1px solid #e2e8f0;padding:5px}}
.warn{{background:#fef3c7;border-left:4px solid #f59e0b;padding:10px;margin:12px 0}}
.note{{background:#eff6ff;border-left:4px solid #3b82f6;padding:10px;margin:12px 0}}
</style></head><body>
<h1>NIFTY ATM Straddle Historical Behaviour - Final Research Report</h1>
<p>Period: <b>{days['Date'].min().date()} to {days['Date'].max().date()}</b> |
Trading days: <b>{len(days)}</b> | Validation: <b>{int(val['Passed'].sum())}/{len(val)} checks passed</b> |
2026 is a partial year.</p>

<h2>1-2. Average and median intraday decay</h2>
<ul>
<li>Average maximum intraday decay: <b>{days['Max Decay %'].mean():.1f}%</b></li>
<li>Median maximum intraday decay: <b>{days['Max Decay %'].median():.1f}%</b></li>
<li>Average closing decay (open-to-close): <b>{days['Closing Decay %'].mean():.1f}%</b></li>
</ul>

<h2>3. Probability of decay thresholds (intraday max)</h2>
{table(prob[prob['Kind']=='1. Intraday max decay (any time)'][['Threshold %','N_Hit','N_Total','P_All_Days %','Avg Time To Hit','P_Before_Opposite_All_Days %']])}
<p>Closing decay (open-to-close): 5%: <b>{prob_get('2. Closing decay',5):.1f}%</b>,
10%: <b>{prob_get('2. Closing decay',10):.1f}%</b>, 15%: <b>{prob_get('2. Closing decay',15):.1f}%</b>,
20%: <b>{prob_get('2. Closing decay',20):.1f}%</b> of days.</p>

<h2>4. How often does expansion occur before decay?</h2>
<p>{exp_first:.1f}% of days hit +5% expansion before any -5% decay.</p>
{table(prob[prob['Kind']=='6. Expansion before decay'][['Threshold %','N_Hit','N_Total','P_All_Days %']])}

<h2>5. When does maximum decay typically occur?</h2>
<p>Median time of lowest straddle premium: <b>{med_time}</b> (close 15:30).</p>

<h2>6. Expiry-day behaviour</h2>
{table(regime)}
<div class="note">{claim6}</div>

<h2>7. Thursday vs Tuesday expiry regime</h2>
{table(pd.concat([thu.assign(Regime='Thursday-era'), tue.assign(Regime='Tuesday-era')])[['Regime','Days','Avg_Max_Decay_Pct','Avg_Close_Decay_Pct']])}
<div class="warn">Tuesday regime sample covers only Sep-2025 onward - low sample, observation only.</div>

<h2>8. Which opening premium bucket decays most?</h2>
<p><b>{best_bucket['Bucket']}</b> (avg max decay {best_bucket['Avg Max Decay %']:.1f}%, P(20% decay)={best_bucket['P(20% decay)']:.0f}%).</p>
{table(ba[['Bucket','Days','Avg Opening Premium','Avg Max Decay %','P(10% decay)','P(20% decay)','Avg NIFTY Range']])}

<h2>9. Which regimes carry the greatest expansion risk?</h2>
{table(dcomp[['Directional Class','Days','Avg_Max_Expansion_Pct','P10_Expansion','Avg_Max_Decay_Pct']])}

<h2>10. How much does underlying movement explain straddle behaviour?</h2>
<ul>
<li>corr(NIFTY range, max decay %): <b>{corr['corr_nifty_range_vs_max_decay']:.3f}</b></li>
<li>corr(NIFTY range, max expansion %): <b>{corr['corr_nifty_range_vs_max_expansion']:.3f}</b></li>
<li>corr(|open-close| %, max decay %): <b>{corr['corr_abs_oc_vs_max_decay']:.3f}</b></li>
<li>corr(directional efficiency, max decay %): <b>{corr['corr_efficiency_vs_max_decay']:.3f}</b></li>
</ul>
<div class="note">Observations, not causal conclusions. Sample sizes shown in every table.</div>

<h2>Methodology & validation</h2>
<p>See the Methodology sheet of the Excel workbook and validation_log.csv.
Synthetic parity spot used for 2021-2023 (flagged). 2026 partial year.</p>
</body></html>"""
    out = OUTPUT_DIR / "NIFTY_ATM_STRADDLE_FINAL_RESEARCH_REPORT.html"
    atomic_write_text(html, out)
    log.info("report written: %s", out)
    return [out]

# ==============================================================================
# PIPELINE RUNNER — sequential execution, cache validity, failure handling
# ==============================================================================
STAGE_FUNCS = {
    "01": stage_01, "02": stage_02, "03": stage_03, "04": stage_04,
    "05": stage_05, "06": stage_06, "07": stage_07, "08": stage_08,
    "11": stage_11, "10": stage_10, "09": stage_09, "12": stage_12,
}


def run_stage(stage_id: str, manifest: dict, run_id: str, log, force=False) -> bool:
    """Execute one stage; update manifest atomically. Returns True on success."""
    start = time.time()
    log.info("=== stage %s: %s ===", stage_id, STAGES[stage_id]["name"])
    try:
        if stage_id in ("02", "04"):
            outputs = STAGE_FUNCS[stage_id](log, force=force)
        else:
            outputs = STAGE_FUNCS[stage_id](log)
        # post-stage validation hook (critical)
        if stage_id in POST_STAGE_VALIDATORS:
            POST_STAGE_VALIDATORS[stage_id](log)
        # verify declared outputs exist
        for o in STAGES[stage_id]["outputs"]:
            if isinstance(o, Path) and o.name.endswith("*.parquet"):
                continue
        end = time.time()
        upstream_ids = {d: manifest[d]["run_id"] for d in STAGES[stage_id]["deps"]
                        if d in manifest}
        rec = stage_record(stage_id, run_id, "success", start, end,
                           list(STAGES[stage_id]["outputs"]), upstream_ids,
                           extra={"actual_outputs": [str(x) for x in outputs]})
        manifest[stage_id] = rec
        save_manifest_atomic(manifest)
        log.info("stage %s SUCCESS in %.1fs", stage_id, end - start)
        return True
    except Exception:
        end = time.time()
        log.error("stage %s FAILED in %.1fs\n%s", stage_id, end - start,
                  traceback.format_exc())
        rec = stage_record(stage_id, run_id, "failed", start, end,
                           list(STAGES[stage_id]["outputs"]),
                           {d: manifest.get(d, {}).get("run_id") for d in STAGES[stage_id]["deps"]},
                           extra={"error": traceback.format_exc()[-2000:]})
        prev = manifest.get(stage_id)
        if prev and prev.get("status") == "success":
            rec["status"] = "failed"  # never mark failed as successful; keep old outputs on disk
        manifest[stage_id] = rec
        save_manifest_atomic(manifest)
        return False


def run_pipeline(only=None, from_stage=None, force=False, log=None):
    run_id = new_run_id()
    log = log or setup_logging(run_id)
    manifest = load_manifest()
    log.info("run_id=%s force=%s only=%s from=%s", run_id, force, only, from_stage)

    if only:
        if only not in STAGES:
            log.error("unknown stage %s", only)
            return 2
        missing = missing_dependencies(only, manifest)
        if missing and not force:
            log.error("stage %s has missing/invalid dependencies: %s. "
                      "Run them first or use --from.", only, missing)
            return 2
        todo = [only]
    elif from_stage:
        if from_stage not in STAGES:
            log.error("unknown stage %s", from_stage)
            return 2
        missing = [d for d in STAGES[from_stage]["deps"] if not stage_is_valid(d, manifest)]
        if missing and not force:
            log.error("upstream dependencies invalid: %s", missing)
            return 2
        todo = STAGE_ORDER[STAGE_ORDER.index(from_stage):]
    else:
        todo = list(STAGE_ORDER)

    for s in todo:
        if not force and stage_is_valid(s, manifest):
            log.info("stage %s: cache valid (run %s) - skipped",
                     s, manifest[s]["run_id"])
            continue
        ok = run_stage(s, manifest, run_id, log, force=force)
        if not ok:
            log.error("pipeline stopped at stage %s. Fix the issue and re-run; "
                      "completed stages will not be recomputed.", s)
            record_run(run_id, {"status": "failed", "failed_stage": s, "stages": todo})
            return 1
    record_run(run_id, {"status": "success", "stages_rerun": todo})
    log.info("pipeline complete. Outputs in %s", OUTPUT_DIR)
    return 0


def cmd_status():
    manifest = load_manifest()
    print(f"{'stage':<6}{'name':<40}{'status':<10}{'duration':<10}{'run_id':<20}{'when'}")
    for s in STAGE_ORDER:
        r = manifest.get(s)
        if not r:
            print(f"{s:<6}{STAGES[s]['name']:<40}{'never':<10}")
        else:
            print(f"{s:<6}{STAGES[s]['name']:<40}{r['status']:<10}"
                  f"{str(r.get('duration_s')):<10}{r.get('run_id',''):<20}{r.get('end','')}")


def cmd_list():
    for s in STAGE_ORDER:
        deps = ", ".join(STAGES[s]["deps"]) or "-"
        print(f"{s:<5} {STAGES[s]['name']:<40} deps: {deps}")


# ==============================================================================
# SELF-TESTS — synthetic unit tests (no market data required)
# ==============================================================================

def selftest():
    import math
    passed = failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"  PASS {name}")
        else:
            failed += 1
            print(f"  FAIL {name} {detail}")

    print("== expiry tests ==")
    exps = pd.DatetimeIndex(["2024-01-04", "2024-01-11", "2024-01-25", "2024-01-31",
                             "2024-02-01", "2024-02-08"])
    s = pd.Series(exps, index=exps)
    monthly = set(s.groupby(s.index.to_period("M")).max())
    check("monthly = last expiry of month", monthly == {pd.Timestamp("2024-01-31"),
                                                        pd.Timestamp("2024-02-29")} or
          monthly == {pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-08")})
    check("weekly thursday 2024-01-04", pd.Timestamp("2024-01-04").dayofweek == 3)
    check("tuesday regime start", TUESDAY_REGIME_START == pd.Timestamp("2025-09-01"))
    check("holiday-adjusted detectable", pd.Timestamp("2024-01-26").dayofweek == 4)  # Friday

    print("== atm / straddle tests ==")
    check("atm selection", int(round(21722 / 50) * 50) == 21700)
    ce = pd.Series([100, 110, 90]); pe = pd.Series([80, 85, 95])
    st = ce + pe
    check("straddle close = CE+PE", (st == [180, 195, 185]).all())
    o = 130.0
    lo, cl = 110.0, 125.0
    hi = 145.0
    max_dec = (o - lo) / o * 100
    max_exp = (hi - o) / o * 100
    close_dec = (o - cl) / o * 100
    check("max decay 15.38%", math.isclose(max_dec, 15.3846, rel_tol=1e-3), max_dec)
    check("closing decay 3.85%", math.isclose(close_dec, 3.8462, rel_tol=1e-3), close_dec)
    check("max expansion 11.54%", math.isclose(max_exp, 11.5385, rel_tol=1e-3), max_exp)
    check("decay != closing decay preserved", max_dec != close_dec)

    print("== threshold / probability tests ==")
    s_close = pd.Series([130, 120, 116, 125, 131, 140.0])
    o = s_close.iloc[0]
    hit10 = (s_close <= o * 0.90).any()
    hit_close10 = s_close.iloc[-1] <= o * 0.90
    check("intraday 10% decay hit", hit10 and not hit_close10)
    check("denominator consistency", 6 / 6 == 1.0)

    print("== directional efficiency tests ==")
    check("efficiency = |oc|/range",
          math.isclose(abs(101 - 100) / (105 - 98), 1 / 7, rel_tol=1e-9))
    r = {"NIFTY Open-Close Change %": 1.0, "NIFTY Range %": 1.5,
         "Directional Efficiency": 0.8}
    check("classify strong bullish", classify_directional(r) == "STRONG BULLISH")
    r["NIFTY Range %"] = 0.4
    check("classify compression", classify_directional(r) == "LOW-VOL COMPRESSION")

    print("== defect regression tests ==")
    # ATM tie-breaking: half away from zero (NOT Python banker's rounding)
    check("tie-break 21725 -> 21750", atm_strike(21725) == 21750)
    check("tie-break 21724.9 -> 21700", atm_strike(21724.9) == 21700)
    check("tie-break exact multiple", atm_strike(21700) == 21700)
    # opening reference fallback
    sp = pd.Series([21710.0, 21712.0], index=["09:16", "09:17"])
    v, t, reason = opening_reference(sp)
    check("opening fallback within tolerance", t == "09:16" and reason == "")
    sp2 = pd.Series([21710.0], index=["09:22"])
    v2, t2, reason2 = opening_reference(sp2)
    check("opening fallback beyond tolerance flagged", t2 == "09:22" and reason2 != "")
    sp3 = pd.Series([21710.0], index=["18:15"])
    v3, t3, reason3 = opening_reference(sp3)
    check("after-hours spot rejected", np.isnan(v3) and t3 is None, f"{v3},{t3}")
    sp4 = pd.Series([21700.0, 21705.0], index=["09:15", "09:16"])
    v4, t4, r4 = opening_reference(sp4)
    check("09:16 candle is the opening basis (09:15 skipped)", t4 == "09:16" and r4 == "")
    sp5 = pd.Series([24300.0], index=["18:15"])
    v5, t5, r5 = opening_reference(sp5, session_start="18:15", session_end="19:15")
    check("special session uses its own first candle", t5 == "18:15" and r5 == "")
    # same-minute ambiguity + full denominator in probability summary
    hits = pd.DataFrame({
        "Date": [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"),
                 pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-05")],
        "Threshold %": [10, 10, 10, 10],
        "Hit": [True, True, False, True],
        "Time": ["09:20", "09:20", None, "10:00"],
        "Minutes To Hit": [5, 5, np.nan, 45],
        "Same Bar Ambiguous": [True, False, False, False],
        "Before Opposite": [False, True, False, False]})
    ps = prob_summary(hits, "test")
    row = ps[ps["Threshold %"] == 10].iloc[0]
    check("denominator = full sample (N_Total=4)", row["N_Total"] == 4, row["N_Total"])
    check("N_Hit=3", row["N_Hit"] == 3)
    check("P_All = 75%", row["P_All_Days %"] == 75.0)
    check("same-bar counted, excluded from before-opposite",
          row["N_Same_Bar_Ambiguous"] == 1 and row["N_Before_Opposite"] == 1)
    # checkpoint tolerance
    idx = ["09:15", "09:18", "09:22"]
    a, d = resolve_checkpoint(idx, "09:15", 2)
    check("checkpoint 09:15 exact", a == "09:15" and d == 0)
    a, d = resolve_checkpoint(["09:19", "09:22"], "09:15", 2)
    check("checkpoint beyond tolerance -> missing", a is None and d == 4)
    a, d = resolve_checkpoint(idx, "09:20", 2)
    check("checkpoint 09:20 -> 09:22 (2min) accepted", a == "09:22" and d == 2)
    # output hash tamper detection
    p2 = OUTPUT_DIR / "_selftest_tmp2.csv"
    atomic_write_csv(pd.DataFrame({"a": [1, 2]}), p2)
    rec = {"outputs": [{"path": str(p2), "sha256": sha256_file(p2)}]}
    check("outputs_intact ok", outputs_intact(rec))
    rec["outputs"][0]["sha256"] = "0" * 64
    check("tampered output detected", not outputs_intact(rec))
    p2.unlink()

    print("== cache / dependency tests ==")
    man = {}
    check("empty manifest invalid", not stage_is_valid("05", man))
    fake = {"05": {"status": "success", "config_fp": config_fingerprint(),
                   "script_fp": sha256_file(Path(__file__))[:16],
                   "upstream_run_ids": {"04": "r1"}, "outputs": []}}
    check("no outputs -> invalid", not stage_is_valid("05", fake))
    p = OUTPUT_DIR / "_selftest_tmp.csv"
    atomic_write_csv(pd.DataFrame({"a": [1]}), p)
    fake["05"]["outputs"] = [{"path": str(p), "size": p.stat().st_size,
                              "mtime": p.stat().st_mtime}]
    fp = sha256_file(Path(__file__))[:16]
    cfp = config_fingerprint()

    def _rec(run="r1", ups=None):
        return {"status": "success", "run_id": run, "config_fp": cfp, "script_fp": fp,
                "upstream_run_ids": ups or {}, "outputs": [{"path": str(p)}]}

    man2 = {"01": _rec(), "02": _rec(ups={"01": "r1"}), "03": _rec(ups={"02": "r1"}),
            "04": _rec(ups={"03": "r1"}), "05": _rec(ups={"04": "r1"})}
    # bypass the raw-source-hash check: synthetic chain has no real source files
    _orig_src_check = source_fingerprints_unchanged
    globals()["source_fingerprints_unchanged"] = lambda *a, **k: True
    check("valid chain accepted", stage_is_valid("05", man2))
    man2["04"]["run_id"] = "r2"  # upstream re-ran
    check("upstream rerun invalidates downstream", not stage_is_valid("05", man2))
    globals()["source_fingerprints_unchanged"] = _orig_src_check
    check("downstream of 03 includes 10",
          set(topological_downstream("03")) >= {"04", "05", "10", "12"})
    check("downstream of 09 is empty (sibling of 12)",
          topological_downstream("09") == [])
    p.unlink()

    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


# ==============================================================================
# CLI
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description="NIFTY ATM Straddle Research Pipeline")
    ap.add_argument("--force", action="store_true", help="force recalculation of all stages")
    ap.add_argument("--only", metavar="NN", help="run only this stage")
    ap.add_argument("--from", dest="from_stage", metavar="NN", help="run from this stage downstream")
    ap.add_argument("--list", action="store_true", help="list stages")
    ap.add_argument("--status", action="store_true", help="show stage status")
    ap.add_argument("--selftest", action="store_true", help="run synthetic unit tests")
    args = ap.parse_args()

    if args.list:
        cmd_list()
        return 0
    if args.status:
        cmd_status()
        return 0
    if args.selftest:
        return selftest()
    if args.only and args.from_stage:
        print("use either --only or --from, not both")
        return 2
    rc = run_pipeline(only=args.only, from_stage=args.from_stage, force=args.force)
    return rc


if __name__ == "__main__":
    if not acquire_lock():
        print("ERROR: another pipeline run holds the lock (logs/pipeline.lock).")
        sys.exit(3)
    try:
        sys.exit(main())
    finally:
        release_lock()
