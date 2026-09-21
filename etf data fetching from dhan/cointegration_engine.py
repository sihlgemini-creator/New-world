"""
ETF Cointegration Pairs Engine (Long-Only)

Tests pairs of ETFs within each sub-category for mean-reverting cointegration,
computes Z-scores of the spread, and generates LONG-ONLY signals.
"""

import os
import warnings
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PANEL_FILE = os.path.join(BASE_DIR, "dhan_etf_daily_data", "etf_daily_panel.parquet")
SIGNAL_FILE = os.path.join(BASE_DIR, "etf scan data for sector.xlsx")
OUTPUT_DIR = os.path.join(BASE_DIR, "cointegration_output")

LOOKBACK_DAYS = 90
MIN_OVERLAP = 30
ADF_SIGNIFICANCE = 0.05
Z_STRONG = 2.5
Z_LONG = 2.0
Z_FLAT = 0.5

# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def load_panel(panel_file: str) -> pd.DataFrame:
    """Load wide close-price panel and set Date as index."""
    df = pd.read_parquet(panel_file)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df.set_index("date")
    df.index.name = "Date"
    return df.sort_index()


def get_common_data(series_a: pd.Series, series_b: pd.Series) -> pd.DataFrame:
    """Return overlapping non-NaN close prices for two ETFs."""
    df = pd.concat([series_a, series_b], axis=1).dropna()
    return df


def classify_pair_signal(z: float) -> tuple[str, str | None, str | None]:
    """
    Internal classification. Returns simplified signal and actual Long/Skip ETFs.
    """
    if np.isnan(z):
        return "FLAT", None, None
    if z > Z_LONG:
        return "LONG", "Symbol_B", "Symbol_A"
    if z < -Z_LONG:
        return "LONG", "Symbol_A", "Symbol_B"
    if abs(z) < Z_FLAT:
        return "FLAT", None, None
    return "WATCH", None, None


def pair_quality(rec: str, z: float) -> str:
    """Map simplified recommendation + Z magnitude to scanner signal quality."""
    if rec == "LONG":
        return "STRONG" if abs(z) > Z_STRONG else "MODERATE"
    if rec == "WATCH":
        return "WEAK"
    if rec == "FLAT":
        return "SKIP"
    return "NO_PAIR"


def test_pair(series_a: pd.Series, series_b: pd.Series) -> dict | None:
    """
    Engle-Granger two-step test for cointegration.
    Regresses ETF_B on ETF_A using last LOOKBACK_DAYS of overlapping data.
    Returns None if insufficient data or not cointegrated.

    Z-score is computed consistently using a 90-day rolling window.
    """
    full_df = get_common_data(series_a, series_b)
    if len(full_df) < MIN_OVERLAP:
        return None

    df = full_df.tail(LOOKBACK_DAYS)
    x = df.iloc[:, 0].values.reshape(-1, 1)  # ETF_A
    y = df.iloc[:, 1].values  # ETF_B

    model = LinearRegression().fit(x, y)
    beta = model.coef_[0]
    alpha = model.intercept_

    spread = y - (alpha + beta * x.ravel())

    try:
        adf_res = adfuller(spread, autolag="AIC")
        adf_stat, adf_pvalue = adf_res[0], adf_res[1]
    except Exception:
        return None

    if adf_pvalue >= ADF_SIGNIFICANCE:
        return None

    # Rolling Z-score on the regression window (consistent with full history method)
    spread_series = pd.Series(spread, index=df.index)
    roll_mean = spread_series.rolling(window=LOOKBACK_DAYS, min_periods=MIN_OVERLAP).mean()
    roll_std = spread_series.rolling(window=LOOKBACK_DAYS, min_periods=MIN_OVERLAP).std(ddof=1)
    z_series = (spread_series - roll_mean) / roll_std
    latest_z = float(z_series.dropna().iloc[-1]) if not z_series.dropna().empty else np.nan

    if np.isnan(latest_z):
        return None

    # Internal classification
    pair_signal, long_col, skip_col = classify_pair_signal(latest_z)
    long_etf = series_b.name if long_col == "Symbol_B" else (series_a.name if long_col == "Symbol_A" else None)
    skip_etf = series_a.name if skip_col == "Symbol_A" else (series_b.name if skip_col == "Symbol_B" else None)

    return {
        "Symbol_A": series_a.name,
        "Symbol_B": series_b.name,
        "Beta": beta,
        "Alpha": alpha,
        "ADF_Stat": adf_stat,
        "ADF_PValue": adf_pvalue,
        "Spread_Mean": float(np.mean(spread)),
        "Spread_Std": float(np.std(spread, ddof=1)),
        "Latest_ZScore": latest_z,
        "Data_Points": len(df),
        "Pair_Signal": pair_signal,
        "Long_ETF": long_etf,
        "Skip_ETF": skip_etf,
    }


# -----------------------------------------------------------------------------
# MAIN PIPELINE
# -----------------------------------------------------------------------------
def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    log("Loading close-price panel ...")
    panel = load_panel(PANEL_FILE)
    log(f"Panel shape: {panel.shape}")

    log("Loading scanner signal file ...")
    signals = pd.read_excel(SIGNAL_FILE)
    signals.columns = [c.strip() for c in signals.columns]
    signals["Date"] = pd.to_datetime(signals["Date"]).dt.normalize()

    # Build sub-category groups from signal file
    sub_groups = signals.groupby("Sub_Category")["Symbol"].apply(
        lambda s: sorted(set(s))
    ).to_dict()
    valid_groups = {k: v for k, v in sub_groups.items() if len(v) >= 2}
    log(f"Found {len(valid_groups)} sub-categories with 2+ symbols")

    # -------------------------------------------------------------------------
    # TASK 2: Test cointegration for every pair
    # -------------------------------------------------------------------------
    cointegrated_pairs = []
    zscore_history_rows = []

    total_pairs = sum(len(syms) * (len(syms) - 1) // 2 for syms in valid_groups.values())
    log(f"Total pairs to test: {total_pairs}")

    processed = 0
    for sub_cat, symbols in valid_groups.items():
        available_symbols = [s for s in symbols if s in panel.columns]
        if len(available_symbols) < 2:
            continue

        for sym_a, sym_b in combinations(available_symbols, 2):
            processed += 1
            if processed % 100 == 0:
                log(f"  tested {processed}/{total_pairs} pairs ...")

            result = test_pair(panel[sym_a], panel[sym_b])
            if result is None:
                continue

            result["Sub_Category"] = sub_cat
            cointegrated_pairs.append(result)

            # Full Z-score history for this pair using the SAME rolling 90-day method
            full_df = get_common_data(panel[sym_a], panel[sym_b])
            if len(full_df) == 0:
                continue
            beta = result["Beta"]
            alpha = result["Alpha"]
            spread = full_df.iloc[:, 1] - (alpha + beta * full_df.iloc[:, 0])
            roll_mean = spread.rolling(window=LOOKBACK_DAYS, min_periods=MIN_OVERLAP).mean()
            roll_std = spread.rolling(window=LOOKBACK_DAYS, min_periods=MIN_OVERLAP).std(ddof=1)
            z_series = (spread - roll_mean) / roll_std
            z_series = z_series.dropna()
            for date, zval in z_series.items():
                zscore_history_rows.append({
                    "Date": date,
                    "Symbol_A": sym_a,
                    "Symbol_B": sym_b,
                    "Sub_Category": sub_cat,
                    "Z_Score": zval,
                })

    pairs_df = pd.DataFrame(cointegrated_pairs)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values("ADF_PValue").reset_index(drop=True)
    pairs_path = os.path.join(OUTPUT_DIR, "cointegrated_pairs.csv")
    pairs_df.to_csv(pairs_path, index=False)
    log(f"Saved {len(pairs_df)} cointegrated pairs: {pairs_path}")

    zscore_history = pd.DataFrame(zscore_history_rows)
    zscore_path = os.path.join(OUTPUT_DIR, "pair_zscore_history.csv")
    if not zscore_history.empty:
        zscore_history = zscore_history.sort_values(["Symbol_A", "Symbol_B", "Date"]).reset_index(drop=True)
    zscore_history.to_csv(zscore_path, index=False)
    log(f"Saved Z-score history: {zscore_path}")

    # Validate consistency: Latest_ZScore == final value in history for each pair
    if not pairs_df.empty and not zscore_history.empty:
        log("Validating Z-score consistency between summary and history ...")
        mismatches = 0
        for _, row in pairs_df.iterrows():
            last_hist = zscore_history[
                (zscore_history["Symbol_A"] == row["Symbol_A"]) &
                (zscore_history["Symbol_B"] == row["Symbol_B"])
            ]["Z_Score"]
            if not last_hist.empty:
                if not np.isclose(last_hist.iloc[-1], row["Latest_ZScore"], rtol=1e-5, atol=1e-8):
                    mismatches += 1
        log(f"Z-score consistency mismatches: {mismatches}")

    # -------------------------------------------------------------------------
    # TASK 5: Enhance scanner signals
    # -------------------------------------------------------------------------
    log("Enhancing scanner signals with cointegration ...")

    if not zscore_history.empty:
        # Pair metadata lookups
        pair_meta = {}
        for _, row in pairs_df.iterrows():
            key = (row["Symbol_A"], row["Symbol_B"])
            pair_meta[key] = {
                "ADF_PValue": row["ADF_PValue"],
                "Data_Points": row["Data_Points"],
                "Long_ETF": row["Long_ETF"],
                "Skip_ETF": row["Skip_ETF"],
                "Pair_Signal": row["Pair_Signal"],
            }

        # (Date, Symbol_A, Symbol_B) -> Z_Score
        zh_lookup = {}
        for _, row in zscore_history.iterrows():
            key = (row["Date"], row["Symbol_A"], row["Symbol_B"])
            zh_lookup[key] = row["Z_Score"]

        # Symbol -> list of pairs (ordered as stored in pair_meta)
        symbol_to_pairs = {}
        for key in pair_meta:
            sym_a, sym_b = key
            symbol_to_pairs.setdefault(sym_a, []).append(key)
            symbol_to_pairs.setdefault(sym_b, []).append(key)

        # For each (Date, Symbol), pick best pair:
        # Priority 1: lowest ADF p-value
        # Priority 2: highest |Z-score|
        # Priority 3: largest overlap
        best_pair_lookup = {}
        best_rec_lookup = {}
        best_quality_lookup = {}
        best_pair_symbol_lookup = {}

        signal_keys = set(zip(signals["Date"], signals["Symbol"]))
        for date, symbol in signal_keys:
            candidates = []
            for sym_a, sym_b in symbol_to_pairs.get(symbol, []):
                z_key = (date, sym_a, sym_b)
                rev_z_key = (date, sym_b, sym_a)
                if z_key in zh_lookup:
                    z = zh_lookup[z_key]
                    meta = pair_meta[(sym_a, sym_b)]
                    other = sym_b if symbol == sym_a else sym_a
                elif rev_z_key in zh_lookup:
                    z = -zh_lookup[rev_z_key]
                    meta = pair_meta[(sym_a, sym_b)]
                    other = sym_a if symbol == sym_b else sym_b
                else:
                    continue

                rec, _, _ = classify_pair_signal(z)
                if rec == "LONG":
                    # Ensure the scanner symbol is actually the Long_ETF
                    if symbol != meta["Long_ETF"]:
                        rec = "SKIP"
                candidates.append({
                    "pair": (sym_a, sym_b),
                    "pair_symbol": other,
                    "z": z,
                    "rec": rec,
                    "adf_p": meta["ADF_PValue"],
                    "overlap": meta["Data_Points"],
                    "long_etf": meta["Long_ETF"],
                    "skip_etf": meta["Skip_ETF"],
                    "pair_signal": meta["Pair_Signal"],
                })

            if not candidates:
                best_pair_lookup[(date, symbol)] = (None, np.nan)
                best_rec_lookup[(date, symbol)] = "NO_PAIR"
                best_quality_lookup[(date, symbol)] = "NO_PAIR"
                best_pair_symbol_lookup[(date, symbol)] = None
                continue

            # Sort by priority: lowest ADF, highest |Z|, highest overlap
            candidates.sort(key=lambda c: (c["adf_p"], -abs(c["z"]), -c["overlap"]))
            best = candidates[0]

            best_pair_lookup[(date, symbol)] = (best["pair_symbol"], best["z"])
            best_rec_lookup[(date, symbol)] = best["rec"]
            best_quality_lookup[(date, symbol)] = pair_quality(best["rec"], best["z"])
            best_pair_symbol_lookup[(date, symbol)] = best["pair_symbol"]

        signals["Coint_Pair"] = signals.apply(lambda r: best_pair_symbol_lookup.get((r["Date"], r["Symbol"]), None), axis=1)
        signals["Coint_ZScore"] = signals.apply(lambda r: best_pair_lookup.get((r["Date"], r["Symbol"]), (None, np.nan))[1], axis=1)
        signals["Coint_Long_Rec"] = signals.apply(lambda r: best_rec_lookup.get((r["Date"], r["Symbol"]), "NO_PAIR"), axis=1)
        signals["Coint_Quality"] = signals.apply(lambda r: best_quality_lookup.get((r["Date"], r["Symbol"]), "NO_PAIR"), axis=1)
    else:
        signals["Coint_Pair"] = None
        signals["Coint_ZScore"] = np.nan
        signals["Coint_Long_Rec"] = "NO_PAIR"
        signals["Coint_Quality"] = "NO_PAIR"

    signal_out_cols = [
        "Date", "Symbol", "Main_Category", "Sub_Category", "Marketcapname", "Sector",
        "Coint_Pair", "Coint_ZScore", "Coint_Long_Rec", "Coint_Quality",
    ]
    signals = signals[[c for c in signal_out_cols if c in signals.columns]]
    signal_out_path = os.path.join(OUTPUT_DIR, "signals_with_cointegration.csv")
    signals.to_csv(signal_out_path, index=False)
    log(f"Saved enhanced signals: {signal_out_path}")

    # -------------------------------------------------------------------------
    # TASK 6: Console summary report
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("ETF COINTEGRATION PAIRS ENGINE - SUMMARY REPORT")
    print("=" * 80)
    print(f"1. Total cointegrated pairs found: {len(pairs_df)}")

    print("\n2. Top 10 pairs by ADF p-value (most significant)")
    if not pairs_df.empty:
        top10 = pairs_df.head(10)[[
            "Sub_Category", "Symbol_A", "Symbol_B", "ADF_PValue",
            "Latest_ZScore", "Pair_Signal", "Long_ETF"
        ]]
        print(top10.to_string(index=False))
    else:
        print("   No cointegrated pairs found.")

    print("\n3. Pairs count by Sub_Category")
    if not pairs_df.empty:
        print(pairs_df["Sub_Category"].value_counts().head(10).to_string())
    else:
        print("   None")

    print("\n4. Current LONG signals")
    if not pairs_df.empty:
        long_signals = pairs_df[pairs_df["Pair_Signal"] == "LONG"][[
            "Sub_Category", "Long_ETF", "Skip_ETF", "Latest_ZScore", "ADF_PValue"
        ]].copy()
        long_signals["Recommendation"] = long_signals.apply(
            lambda r: f"LONG {r['Long_ETF']}", axis=1
        )
        long_signals = long_signals.sort_values("Latest_ZScore", ascending=False)
        print(long_signals.to_string(index=False))
    else:
        print("   None")

    print("\n5. Scanner signal enhancement summary")
    qual_counts = signals["Coint_Quality"].value_counts()
    for q in ["STRONG", "MODERATE", "WEAK", "SKIP", "NO_PAIR"]:
        print(f"   {q:12s}: {qual_counts.get(q, 0)}")

    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
