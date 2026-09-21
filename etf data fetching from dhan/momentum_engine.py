"""
ETF Momentum Engine (5D / 10D / 15D / 20D)

Reads daily OHLCV data for Indian ETFs from ./dhan_etf_daily_data/,
computes pure momentum metrics, and enriches the BB scanner signal file
with momentum scores + next-day open price.
"""

import os
import glob
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dhan_etf_daily_data")
SIGNAL_FILE = os.path.join(BASE_DIR, "etf scan data for sector.xlsx")
OUTPUT_DIR = os.path.join(BASE_DIR, "momentum_output")

MOM_WINDOWS = {
    "MOM_5D": 5,
    "MOM_10D": 10,
    "MOM_15D": 15,
    "MOM_20D": 20,
}

WEIGHTS = {
    "MOM_5D": 0.40,
    "MOM_10D": 0.30,
    "MOM_15D": 0.20,
    "MOM_20D": 0.10,
}

# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def load_close_panel(data_dir: str) -> pd.DataFrame:
    """
    Load every *_daily.parquet file in data_dir and build a wide panel:
    index = Date, columns = Symbol, values = close price.
    """
    files = sorted(glob.glob(os.path.join(data_dir, "*_daily.parquet")))
    if not files:
        raise FileNotFoundError(f"No *_daily.parquet files found in {data_dir}")

    frames = []
    for f in files:
        sym = os.path.basename(f).replace("_daily.parquet", "")
        df = pd.read_parquet(f)
        df = df.rename(columns={c: c.lower().strip() for c in df.columns})
        if "date" not in df.columns or "close" not in df.columns:
            print(f"  Skipping {sym}: missing date/close columns")
            continue
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df.drop_duplicates(subset=["date"]).set_index("date")[["close"]].rename(
            columns={"close": sym}
        )
        frames.append(df)

    panel = pd.concat(frames, axis=1)
    panel = panel.sort_index()
    panel.index.name = "Date"
    return panel


def load_ohlcv_long(data_dir: str) -> pd.DataFrame:
    """
    Load all ETFs into a long-format DataFrame with columns
    [Date, Symbol, open, high, low, close, volume].
    """
    files = sorted(glob.glob(os.path.join(data_dir, "*_daily.parquet")))
    rows = []
    for f in files:
        sym = os.path.basename(f).replace("_daily.parquet", "")
        df = pd.read_parquet(f)
        df = df.rename(columns={c: c.lower().strip() for c in df.columns})
        required = {"date", "open", "high", "low", "close", "volume"}
        if not required.issubset(df.columns):
            continue
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["Symbol"] = sym
        df = df.rename(columns={"date": "Date"})
        rows.append(df[["Date", "Symbol", "open", "high", "low", "close", "volume"]])
    return pd.concat(rows, ignore_index=True)


def compute_momentum(close_panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Calculate MOM_5D/10D/15D/20D, composite score, rank and percentile.
    Returns a dict mapping metric name -> wide DataFrame (Date x Symbol).
    """
    log("Computing momentum metrics ...")

    momentum = {}
    for col_name, window in MOM_WINDOWS.items():
        momentum[col_name] = (close_panel / close_panel.shift(window) - 1) * 100

    momentum["COMPOSITE_MOMENTUM_SCORE"] = (
        momentum["MOM_5D"] * WEIGHTS["MOM_5D"]
        + momentum["MOM_10D"] * WEIGHTS["MOM_10D"]
        + momentum["MOM_15D"] * WEIGHTS["MOM_15D"]
        + momentum["MOM_20D"] * WEIGHTS["MOM_20D"]
    )

    # Rank: 1 = highest momentum. Use min for ties.
    momentum["MOM_RANK"] = momentum["COMPOSITE_MOMENTUM_SCORE"].rank(
        axis=1, ascending=False, method="min"
    )

    # Percentile rank on 0-100 scale (100 = best)
    momentum["MOM_PERCENTILE"] = (
        momentum["COMPOSITE_MOMENTUM_SCORE"].rank(axis=1, pct=True, method="average")
        * 100
    )

    return momentum


def stack_metric(df: pd.DataFrame, name: str) -> pd.Series:
    """Stack a wide (Date x Symbol) DataFrame into a long Series."""
    return df.stack(dropna=False).rename(name)


def classify_signal_quality(row: pd.Series) -> str:
    """Classify signal quality based purely on momentum."""
    score = row["COMPOSITE_MOMENTUM_SCORE"]
    pct = row["MOM_PERCENTILE"]
    if pd.isna(score) or pd.isna(pct):
        return "NO_DATA"
    if score > 5 and pct > 80:
        return "STRONG"
    if score > 2 and pct > 60:
        return "MODERATE"
    if score > 0:
        return "WEAK"
    return "AVOID"


def compute_forward_lookups(
    ohlcv_long: pd.DataFrame, windows: list[int] = (5, 10)
) -> pd.DataFrame:
    """
    For every (Date, Symbol) compute the maximum high over the next N trading
    days for each N in `windows`.
    """
    log(f"Computing forward price lookups for windows {windows} ...")
    rows = []
    for sym, g in ohlcv_long.groupby("Symbol"):
        g = g.sort_values("Date").reset_index(drop=True)
        for w in windows:
            # Max high from entry day through entry + (w-1) (w trading days)
            g[f"Forward_High_{w}D"] = (
                g["high"].rolling(window=w, min_periods=1).max().shift(-(w - 1))
            )
            # Close at entry + w (i.e., w full trading days after entry)
            g[f"Forward_Close_{w}D"] = g["close"].shift(-w)
        rows.append(
            g[["Date", "Symbol"] + [f"Forward_High_{w}D" for w in windows] + [f"Forward_Close_{w}D" for w in windows]]
        )
    return pd.concat(rows, ignore_index=True)


# -----------------------------------------------------------------------------
# MAIN PIPELINE
# -----------------------------------------------------------------------------
def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    log("Loading close-price panel ...")
    close_panel = load_close_panel(DATA_DIR)
    log(f"Panel shape: {close_panel.shape}  ({close_panel.shape[1]} ETFs)")

    log("Loading OHLCV long table for next-open lookup ...")
    ohlcv_long = load_ohlcv_long(DATA_DIR)

    log("Building forward 5-day price lookup ...")
    forward_lookups = compute_forward_lookups(ohlcv_long)

    momentum = compute_momentum(close_panel)

    # -------------------------------------------------------------------------
    # TASK 2.1: Momentum panel (long)
    # -------------------------------------------------------------------------
    log("Building long-format momentum panel ...")
    panel_long = pd.concat(
        [
            stack_metric(momentum["MOM_5D"], "MOM_5D"),
            stack_metric(momentum["MOM_10D"], "MOM_10D"),
            stack_metric(momentum["MOM_15D"], "MOM_15D"),
            stack_metric(momentum["MOM_20D"], "MOM_20D"),
            stack_metric(momentum["COMPOSITE_MOMENTUM_SCORE"], "COMPOSITE_MOMENTUM_SCORE"),
            stack_metric(momentum["MOM_RANK"], "MOM_RANK"),
            stack_metric(momentum["MOM_PERCENTILE"], "MOM_PERCENTILE"),
        ],
        axis=1,
    ).reset_index()
    panel_long = panel_long.rename(columns={"level_0": "Date", "level_1": "Symbol"})
    panel_long["Date"] = pd.to_datetime(panel_long["Date"]).dt.normalize()

    panel_cols = [
        "Date",
        "Symbol",
        "MOM_5D",
        "MOM_10D",
        "MOM_15D",
        "MOM_20D",
        "COMPOSITE_MOMENTUM_SCORE",
        "MOM_RANK",
        "MOM_PERCENTILE",
    ]
    panel_long = panel_long[panel_cols]

    panel_path = os.path.join(OUTPUT_DIR, "etf_momentum_panel.parquet")
    panel_long.to_parquet(panel_path, index=False)
    log(f"Saved momentum panel: {panel_path}")

    # -------------------------------------------------------------------------
    # TASK 2.2: Latest momentum snapshot
    # -------------------------------------------------------------------------
    latest_date = close_panel.index.max()
    snapshot = pd.DataFrame(
        {
            "Symbol": close_panel.columns,
            "MOM_5D": momentum["MOM_5D"].loc[latest_date].values,
            "MOM_10D": momentum["MOM_10D"].loc[latest_date].values,
            "MOM_15D": momentum["MOM_15D"].loc[latest_date].values,
            "MOM_20D": momentum["MOM_20D"].loc[latest_date].values,
            "COMPOSITE_MOMENTUM_SCORE": momentum["COMPOSITE_MOMENTUM_SCORE"]
            .loc[latest_date]
            .values,
            "MOM_RANK": momentum["MOM_RANK"].loc[latest_date].values,
            "MOM_PERCENTILE": momentum["MOM_PERCENTILE"].loc[latest_date].values,
        }
    )
    snapshot = snapshot.sort_values("COMPOSITE_MOMENTUM_SCORE", ascending=False)

    snapshot_cols = [
        "Symbol",
        "MOM_5D",
        "MOM_10D",
        "MOM_15D",
        "MOM_20D",
        "COMPOSITE_MOMENTUM_SCORE",
        "MOM_RANK",
        "MOM_PERCENTILE",
    ]
    snapshot = snapshot[snapshot_cols]
    snapshot_path = os.path.join(OUTPUT_DIR, "latest_momentum_snapshot.csv")
    snapshot.to_csv(snapshot_path, index=False)
    log(f"Saved latest snapshot ({latest_date.date()}): {snapshot_path}")

    # -------------------------------------------------------------------------
    # TASK 2.3: Momentum heatmap (Date x ETF matrix of composite scores)
    # -------------------------------------------------------------------------
    heatmap = momentum["COMPOSITE_MOMENTUM_SCORE"].reset_index()
    heatmap_path = os.path.join(OUTPUT_DIR, "momentum_heatmap.csv")
    heatmap.to_csv(heatmap_path, index=False)
    log(f"Saved momentum heatmap: {heatmap_path}")

    # -------------------------------------------------------------------------
    # TASK 3: Enrich BB scanner signal file
    # -------------------------------------------------------------------------
    log("Enriching signal file ...")
    signals = pd.read_excel(SIGNAL_FILE)
    signals.columns = [c.strip() for c in signals.columns]
    signals["Date"] = pd.to_datetime(signals["Date"]).dt.normalize()

    # Next-day open: for each symbol, map Date -> next available open/date
    ohlcv_sorted = ohlcv_long.sort_values(["Symbol", "Date"])
    next_open_map = {}
    for sym, g in ohlcv_sorted.groupby("Symbol"):
        g = g.reset_index(drop=True)
        nxt = g.shift(-1)
        for i in range(len(g) - 1):
            d = g.at[i, "Date"]
            next_open_map[(d, sym)] = (
                nxt.at[i, "Date"],
                nxt.at[i, "open"],
            )

    def get_next_open(row):
        key = (row["Date"], row["Symbol"])
        if key in next_open_map:
            return next_open_map[key]
        return (pd.NaT, np.nan)

    signals[["Next_Date", "Next_Open"]] = signals.apply(
        get_next_open, axis=1, result_type="expand"
    )
    signals["Next_Date"] = pd.to_datetime(signals["Next_Date"], errors="coerce")
    signals["Next_Open"] = pd.to_numeric(signals["Next_Open"], errors="coerce")

    # Merge momentum metrics
    signals = signals.merge(
        panel_long[
            [
                "Date",
                "Symbol",
                "MOM_5D",
                "MOM_10D",
                "MOM_15D",
                "MOM_20D",
                "COMPOSITE_MOMENTUM_SCORE",
                "MOM_RANK",
                "MOM_PERCENTILE",
            ]
        ],
        on=["Date", "Symbol"],
        how="left",
    )

    signals["SIGNAL_QUALITY"] = signals.apply(classify_signal_quality, axis=1)

    # Merge forward 5-day high/close on the entry date (Next_Date)
    forward_lookups["Date"] = pd.to_datetime(forward_lookups["Date"]).dt.normalize()
    signals = signals.merge(
        forward_lookups,
        left_on=["Next_Date", "Symbol"],
        right_on=["Date", "Symbol"],
        how="left",
        suffixes=("", "_fwd"),
    )
    signals = signals.drop(columns=["Date_fwd"], errors="ignore")

    # N-day prediction based on current MOM_ND
    for win, mom_col in [(5, "MOM_5D"), (10, "MOM_10D")]:
        signals[f"Predicted_{win}D_Return_Pct"] = signals[mom_col]
        signals[f"Target_Price_{win}D"] = signals["Next_Open"] * (
            1 + signals[f"Predicted_{win}D_Return_Pct"] / 100
        )
        signals[f"Hit_Target_{win}D"] = (
            signals[f"Forward_High_{win}D"] >= signals[f"Target_Price_{win}D"]
        )
        signals[f"Actual_{win}D_Return_Pct"] = (
            (signals[f"Forward_Close_{win}D"] / signals["Next_Open"] - 1) * 100
        )

    signal_out_cols = [
        "Date",
        "Symbol",
        "Main_Category",
        "Sub_Category",
        "Marketcapname",
        "Sector",
        "Next_Date",
        "Next_Open",
        "MOM_5D",
        "MOM_10D",
        "MOM_15D",
        "MOM_20D",
        "COMPOSITE_MOMENTUM_SCORE",
        "MOM_RANK",
        "MOM_PERCENTILE",
        "SIGNAL_QUALITY",
        "Predicted_5D_Return_Pct",
        "Target_Price_5D",
        "Forward_High_5D",
        "Hit_Target_5D",
        "Forward_Close_5D",
        "Actual_5D_Return_Pct",
        "Predicted_10D_Return_Pct",
        "Target_Price_10D",
        "Forward_High_10D",
        "Hit_Target_10D",
        "Forward_Close_10D",
        "Actual_10D_Return_Pct",
    ]
    signals = signals[[c for c in signal_out_cols if c in signals.columns]]

    signal_out_path = os.path.join(OUTPUT_DIR, "signals_with_momentum.csv")
    signals.to_csv(signal_out_path, index=False)
    log(f"Saved enriched signals: {signal_out_path}")

    # -------------------------------------------------------------------------
    # TASK 4: Summary report
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("ETF MOMENTUM ENGINE - SUMMARY REPORT")
    print("=" * 80)
    print(f"1. Latest date analyzed: {latest_date.date()}")

    print("\n2. Top 10 ETFs by COMPOSITE_MOMENTUM_SCORE today")
    top10 = snapshot.head(10)[
        ["Symbol", "COMPOSITE_MOMENTUM_SCORE", "MOM_15D", "MOM_20D", "MOM_PERCENTILE"]
    ]
    print(top10.to_string(index=False))

    print("\n3. Signal quality distribution")
    qual_counts = signals["SIGNAL_QUALITY"].value_counts()
    for q in ["STRONG", "MODERATE", "WEAK", "AVOID", "NO_DATA"]:
        print(f"   {q:12s}: {qual_counts.get(q, 0)}")

    print("\n4. Average COMPOSITE_MOMENTUM_SCORE by Sub_Category (top 5)")
    avg_by_sub = (
        signals.groupby("Sub_Category")["COMPOSITE_MOMENTUM_SCORE"]
        .mean()
        .sort_values(ascending=False)
        .head(5)
    )
    for sub, score in avg_by_sub.items():
        print(f"   {sub:30s}: {score:8.4f}")

    # -------------------------------------------------------------------------
    # N-DAY PREDICTION / TARGET-HIT BACKTEST
    # -------------------------------------------------------------------------
    backtest = signals[signals["SIGNAL_QUALITY"].isin(["STRONG", "MODERATE", "WEAK", "AVOID"])]

    def report_backtest(window: int) -> None:
        hit_col = f"Hit_Target_{window}D"
        pred_col = f"Predicted_{window}D_Return_Pct"
        act_col = f"Actual_{window}D_Return_Pct"
        valid = backtest.dropna(subset=[hit_col, act_col])
        total = len(valid)
        print(f"\n5. {window}-day target-hit backtest (target = Next_Open * (1 + MOM_{window}D/100))")
        if total == 0:
            print("   No valid back-test rows (insufficient forward price data).")
            return

        wins = int(valid[hit_col].sum())
        win_rate = wins / total * 100
        avg_pred_ret = valid[pred_col].mean()
        avg_act_ret = valid[act_col].mean()
        print(f"   Total back-tested signals          : {total}")
        print(f"   Times target price was hit         : {wins}")
        print(f"   Win rate (hit ratio)               : {win_rate:6.2f}%")
        print(f"   Average predicted {window}D return  : {avg_pred_ret:8.4f}%")
        print(f"   Average actual {window}D return     : {avg_act_ret:8.4f}%")

        print(f"\n   Win rate by SIGNAL_QUALITY ({window}D)")
        for q in ["STRONG", "MODERATE", "WEAK", "AVOID"]:
            sub = valid[valid["SIGNAL_QUALITY"] == q]
            if len(sub) > 0:
                wr = sub[hit_col].mean() * 100
                ar = sub[act_col].mean()
                print(f"     {q:12s}: {len(sub):4d} signals, {wr:6.2f}% hit, avg actual {ar:8.4f}%")
            else:
                print(f"     {q:12s}:    0 signals")

        print(f"\n   Win rate by Sub_Category ({window}D, top 10 by signal count)")
        top_subs = valid["Sub_Category"].value_counts().head(10).index
        for sub in top_subs:
            sub_df = valid[valid["Sub_Category"] == sub]
            wr = sub_df[hit_col].mean() * 100
            ar = sub_df[act_col].mean()
            print(f"     {sub:35s}: {len(sub_df):4d} signals, {wr:6.2f}% hit, avg actual {ar:8.4f}%")

    for win in (5, 10):
        report_backtest(win)

    missing_rows = signals["COMPOSITE_MOMENTUM_SCORE"].isna().sum()
    print(f"\nSignal rows with missing momentum data: {missing_rows}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
