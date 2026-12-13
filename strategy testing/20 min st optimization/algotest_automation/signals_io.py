"""Excel signal reading and result writing for the AlgoTest automation.

- Reads the signal file with dynamic header matching (no fixed column positions).
- Timestamp fallback: execution_time -> confirmation_time -> signal_time.
- Incremental result saving + resume support (skips already-processed Signal_IDs).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from selectors import INPUT_COLUMNS

REQUIRED = ("signal_direction",)   # direction is the only truly required field


def _norm(s: str) -> str:
    return str(s).strip().lower()


def read_signals(path: str, sheet=0) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet)
    if df.empty:
        raise ValueError(f"Signal file is empty: {path}")

    colmap = {}
    lower_cols = {_norm(c): c for c in df.columns}
    for field, aliases in INPUT_COLUMNS.items():
        for a in aliases:
            if _norm(a) in lower_cols:
                colmap[field] = lower_cols[_norm(a)]
                break

    missing = [f for f in REQUIRED if f not in colmap]
    if missing:
        raise ValueError(f"Required columns {missing} not found. File has: {list(df.columns)}")

    has_time = any(k in colmap for k in ("execution_time", "confirmation_time", "signal_time"))
    if not has_time:
        raise ValueError("No usable timestamp column found "
                         "(need one of execution_time/confirmation_time/signal_time).")

    out = pd.DataFrame()
    for field in INPUT_COLUMNS:
        out[field] = df[colmap[field]] if field in colmap else None

    for tf in ("execution_time", "confirmation_time", "signal_time"):
        out[tf] = pd.to_datetime(out[tf], errors="coerce")

    # timestamp fallback chain per spec section 2
    out["entry_time"] = out["execution_time"].fillna(out["confirmation_time"]).fillna(out["signal_time"])
    out = out.dropna(subset=["entry_time"]).reset_index(drop=True)
    out["signal_direction"] = out["signal_direction"].astype(str).str.upper().str.strip()
    out = out[out["signal_direction"].isin(("BUY", "SELL"))].reset_index(drop=True)
    out.insert(0, "Signal_ID", [f"SIG_{i + 1:05d}" for i in range(len(out))])
    return out


OUTPUT_COLUMNS = [
    # original signal information
    "Signal_ID", "Signal_Date", "Signal_Time", "Signal_Direction",
    "Confirmation_Time", "Execution_Time", "Execution_Type",
    "Signal_Open", "Signal_High", "Signal_Low", "Signal_Close",
    # option configuration
    "Underlying", "Option_Type", "Expiry_Date", "Historical_Spot",
    "Selected_Option_Chain_Time",
    # SELL leg
    "SELL_Strike", "SELL_Delta", "SELL_Target_Delta", "SELL_Delta_Deviation",
    "SELL_Premium", "SELL_Action",
    # BUY leg
    "BUY_Strike", "BUY_Delta", "BUY_Target_Delta", "BUY_Delta_Deviation",
    "BUY_Premium", "BUY_Action",
    # combined spread
    "Spread_Credit", "Strike_Difference", "Lot_Size", "Number_Of_Lots",
    "Total_Quantity", "Processing_Status", "Error_Message",
]


def load_done_ids(path: str) -> set:
    """Signal_IDs already present in the output file (for resume)."""
    p = Path(path)
    if not p.exists():
        return set()
    try:
        done = pd.read_excel(p)
        return set(done["Signal_ID"].astype(str))
    except Exception:
        return set()


def append_result(path: str, row: dict) -> None:
    """Append one result row to the output Excel (read-concat-write; the file
    stays valid after every signal so an interruption loses nothing)."""
    p = Path(path)
    if p.exists():
        try:
            old = pd.read_excel(p)
        except Exception:
            old = pd.DataFrame(columns=OUTPUT_COLUMNS)
    else:
        old = pd.DataFrame(columns=OUTPUT_COLUMNS)
    new = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    new = new.reindex(columns=OUTPUT_COLUMNS)
    tmp = p.with_suffix(".tmp.xlsx")
    new.to_excel(tmp, index=False)
    tmp.replace(p)


def write_summary(results_path: str, log_path: str, summary_path: str,
                  total: int, log_rows: list) -> str:
    p = Path(results_path)
    res = pd.read_excel(p) if p.exists() else pd.DataFrame(columns=OUTPUT_COLUMNS)
    ok = res[res["Processing_Status"] == "OK"] if len(res) else res
    failed = res[res["Processing_Status"] == "ERROR"] if len(res) else res
    unavailable = res[res["Processing_Status"] == "DATA_UNAVAILABLE"] if len(res) else res

    def avg(col):
        v = pd.to_numeric(ok[col], errors="coerce").dropna() if len(ok) else pd.Series(dtype=float)
        return round(float(v.mean()), 4) if len(v) else None

    n_buy = int((res["Signal_Direction"] == "BUY").sum()) if len(res) else 0
    n_sell = int((res["Signal_Direction"] == "SELL").sum()) if len(res) else 0
    n_pe = int((ok["Option_Type"] == "PE").sum()) if len(ok) else 0
    n_ce = int((ok["Option_Type"] == "CE").sum()) if len(ok) else 0

    lines = [
        "ALGOTEST DELTA SIGNAL PROCESSING - SUMMARY",
        "=" * 50,
        f"Total signals in file:        {total}",
        f"Total BUY signals:            {n_buy}",
        f"Total SELL signals:           {n_sell}",
        f"Successfully processed:       {len(ok)}",
        f"Failed signals:               {len(failed)}",
        f"Unavailable historical chains:{len(unavailable)}",
        f"Average SELL delta:           {avg('SELL_Delta')}",
        f"Average BUY delta:            {avg('BUY_Delta')}",
        f"Average spread credit:        {avg('Spread_Credit')}",
        f"Number of PE spreads (BUY):   {n_pe}",
        f"Number of CE spreads (SELL):  {n_ce}",
    ]
    Path(summary_path).write_text("\n".join(lines), encoding="utf-8")
    if log_rows:
        pd.DataFrame(log_rows).to_excel(log_path, index=False)
    return "\n".join(lines)
