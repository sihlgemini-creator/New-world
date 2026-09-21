"""
Phase 1 — Complete data audit of the NIFTY resampled dataset.

Audits all raw CSVs (1m..20m), builds cleaned canonical parquet stores:
  cleaned_data/nifty_1m.parquet      (canonical 1-minute master)
  cleaned_data/nifty_{N}m.parquet    (validated/rebuilt higher TFs)

Raw files are NEVER modified. Outputs:
  data_registry/data_audit.json
  data_registry/data_quality_report.md
  checkpoints/stage_data_audit.done
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw_data"
CLEAN = ROOT / "cleaned_data"
REG = ROOT / "data_registry"
CKPT = ROOT / "checkpoints"
for d in (CLEAN, REG, CKPT):
    d.mkdir(exist_ok=True)

SESSION_START = "09:15"
SESSION_END = "15:30"  # NSE cash session


def audit_file(path: Path) -> dict:
    tf = int(re.search(r"_(\d+)M_", path.name).group(1))
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["datetime"] = pd.to_datetime(df["datetime"], format="%Y-%m-%d %H:%M:%S")
    rep = {
        "file": path.name, "timeframe_min": tf, "rows": len(df),
        "columns": df.columns.tolist(),
        "start": str(df["datetime"].min()), "end": str(df["datetime"].max()),
    }
    # ordering / duplicates
    rep["is_sorted"] = bool(df["datetime"].is_monotonic_increasing)
    rep["duplicate_timestamps"] = int(df["datetime"].duplicated().sum())
    rep["duplicate_full_rows"] = int(df.duplicated().sum())
    # OHLC validity
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    rep["invalid_ohlc_rows"] = int(((h < l) | (h < o) | (h < c) | (l > o) | (l > c)).sum())
    rep["missing_ohlc"] = int(df[["open", "high", "low", "close"]].isna().any(axis=1).sum())
    rep["nonpositive_prices"] = int(((df[["open", "high", "low", "close"]] <= 0).any(axis=1)).sum())
    # volume
    rep["volume_all_zero"] = bool((df["volume"] == 0).all())
    rep["volume_zero_rows"] = int((df["volume"] == 0).sum())
    vz = df.loc[df["volume"] > 0, "datetime"]
    rep["volume_first_nonzero"] = str(vz.min()) if len(vz) else None
    # session coverage (times present)
    times = df["datetime"].dt.time
    rep["first_bar_time"] = str(times.min())
    rep["last_bar_time"] = str(times.max())
    # gaps: expected bars per day = tf-dependent; check missing minutes inside sessions
    dates = df["datetime"].dt.date
    rep["trading_days"] = int(dates.nunique())
    bars_per_day = df.groupby(dates).size()
    rep["bars_per_day_median"] = float(bars_per_day.median())
    rep["bars_per_day_min"] = int(bars_per_day.min())
    rep["bars_per_day_max"] = int(bars_per_day.max())
    if tf == 1:
        # missing minutes within 09:15..15:29 per day
        full_idx = pd.date_range("09:15", "15:29", freq="1min").time
        missing_total = 0
        days_with_gaps = 0
        for dte, grp in df.groupby(dates):
            have = set(grp["datetime"].dt.time)
            miss = [t for t in full_idx if t not in have]
            if miss:
                days_with_gaps += 1
                missing_total += len(miss)
        rep["missing_1m_bars_total"] = int(missing_total)
        rep["days_with_missing_bars"] = int(days_with_gaps)
        # abnormal jumps: |1m return| > 2%
        r = c.pct_change().abs()
        rep["abs_ret_gt_2pct"] = int((r > 0.02).sum())
        rep["max_abs_1m_ret_pct"] = float(r.max() * 100)
    return df, rep


def rebuild_tf(df1m: pd.DataFrame, tf: int) -> pd.DataFrame:
    """Aggregate 1m -> tf minutes, anchored at 09:15 session start per day."""
    df = df1m.copy()
    df["date"] = df["datetime"].dt.date
    mins = df["datetime"].dt.hour * 60 + df["datetime"].dt.minute
    df["slot"] = (mins - (9 * 60 + 15)) // tf
    g = df.groupby(["date", "slot"], sort=True)
    out = g.agg(
        datetime=("datetime", "first"),
        open=("open", "first"), high=("high", "max"),
        low=("low", "min"), close=("close", "last"),
        volume=("volume", "sum"), n_bars=("close", "size"),
    ).reset_index()
    return out


def main():
    reports = []
    frames = {}
    for path in sorted(RAW.glob("*.csv")):
        df, rep = audit_file(path)
        reports.append(rep)
        frames[rep["timeframe_min"]] = df
        print(f"audited {path.name}: {rep['rows']} rows")

    # canonical 1m master
    df1m = frames[1].drop_duplicates(subset="datetime").sort_values("datetime").reset_index(drop=True)
    df1m.to_parquet(CLEAN / "nifty_1m.parquet", index=False)

    # validate each higher TF against 1m rebuild
    tf_validation = {}
    for tf, df in sorted(frames.items()):
        if tf == 1:
            continue
        rebuilt = rebuild_tf(df1m, tf)
        merged = rebuilt.merge(
            df[["datetime", "open", "high", "low", "close"]],
            on="datetime", suffixes=("_rb", "_file"), how="outer", indicator=True)
        both = merged.dropna(subset=["open_rb", "open_file"])
        ohlc_match = (
            np.isclose(both["open_rb"], both["open_file"]) &
            np.isclose(both["high_rb"], both["high_file"]) &
            np.isclose(both["low_rb"], both["low_file"]) &
            np.isclose(both["close_rb"], both["close_file"]))
        tf_validation[str(tf)] = {
            "file_rows": len(df), "rebuilt_rows": len(rebuilt),
            "rows_only_in_file": int((merged["_merge"] == "right_only").sum()),
            "rows_only_in_rebuilt": int((merged["_merge"] == "left_only").sum()),
            "ohlc_mismatch_rows": int((~ohlc_match).sum()),
            "partial_candles_in_file": int((df.groupby(df["datetime"].dt.date).size() % 1).sum()),
        }
        # canonical higher TF = rebuild anchored at session start (no lookahead)
        rebuilt.drop(columns=["date", "slot"]).to_parquet(
            CLEAN / f"nifty_{tf}m.parquet", index=False)

    audit = {
        "dataset": "NIFTY_SPOT_RESAMPLED_1_20M",
        "source": "D:/groww/Data/NIFTY_RESAMPLED_1_20M (copied read-only into raw_data/)",
        "files": reports,
        "timeframe_validation_vs_1m_rebuild": tf_validation,
        "canonical_master": "cleaned_data/nifty_1m.parquet",
        "session_assumption": f"{SESSION_START}-{SESSION_END} IST, naive timestamps",
    }
    with open(REG / "data_audit.json", "w") as f:
        json.dump(audit, f, indent=2, default=str)

    # markdown summary
    lines = ["# NIFTY Data Quality Report\n"]
    for r in reports:
        lines.append(f"## {r['file']}")
        for k, v in r.items():
            if k != "file":
                lines.append(f"- {k}: {v}")
        lines.append("")
    lines.append("## Timeframe validation (file vs 1m rebuild)")
    for tf, v in tf_validation.items():
        lines.append(f"- {tf}m: {v}")
    (REG / "data_quality_report.md").write_text("\n".join(lines), encoding="utf-8")

    (CKPT / "stage_data_audit.done").write_text(json.dumps(
        {"status": "complete", "files": len(reports)}, indent=2))
    print("AUDIT COMPLETE -> data_registry/data_audit.json")


if __name__ == "__main__":
    main()
