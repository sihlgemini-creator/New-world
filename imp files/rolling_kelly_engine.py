"""
Rolling Kelly Batch Advisory Engine (Trade Filter Only)
========================================================
Reads a completed-trade log, evaluates the previous N trades with the
classical Kelly Criterion, and appends an advisory TAKE / SKIP label.

Rules enforced:
- No look-ahead bias: each trade sees only the previous BATCH_SIZE trades.
- Kelly is based purely on prior PnL performance.
- No Hawkes intensity, volatility, momentum, or other indicators are used.
- Existing strategy columns are left untouched.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as XLImage

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
INPUT_FILE = "vwap + refine haw trades imp.xlsx"
SHEET_NAME = "Sheet1"
OUTPUT_FILE = "vwap + refine haw trades imp_KELLY_ADVISORY_NEW.xlsx"
CHART_FILE = "kelly_advisory_charts.png"

# Rolling window size (previous completed trades used for each advisory)
BATCH_SIZE = 10

# Advisory thresholds.  ALL conditions must pass for a trade to be labeled TAKE.
KELLY_THRESHOLD = 0.0
WIN_RATE_THRESHOLD = 0.60
PROFIT_FACTOR_THRESHOLD = 1.0
EXPECTANCY_THRESHOLD = 0.0

# Starting capital.  Set to a numeric value to enable CAGR; otherwise CAGR is N/A.
STARTING_CAPITAL = None

# Kelly score buckets (0-100)
KELLY_SCORE_BUCKETS = [
    (0, 20, "Very Weak"),
    (20, 40, "Weak"),
    (40, 60, "Neutral"),
    (60, 80, "Strong"),
    (80, 100, "Excellent"),
]

# Position-size recommendation breakpoints (based on raw Kelly value)
POSITION_SIZE_ADVICE = [
    (-np.inf, 0.0, "Skip"),
    (0.0, 0.10, "Very Small Risk"),
    (0.10, 0.20, "Small Risk"),
    (0.20, 0.35, "Normal Risk"),
    (0.35, np.inf, "High Confidence"),
]

# Caps to keep extreme edge cases numerically sane
KELLY_CAP = 1.0            # upper cap for the raw Kelly score / half / quarter
PROFIT_FACTOR_CAP = 20.0   # assigned when there are no losing trades


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def _safe_divide(a, b, default: float = np.nan):
    """Element-wise division with zero/NaN protection. Preserves pandas Series."""
    is_series = isinstance(a, pd.Series)
    idx = a.index if is_series else None
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.full_like(a, default, dtype=float)
    mask = np.isfinite(b) & (b != 0)
    out[mask] = a[mask] / b[mask]
    if is_series:
        return pd.Series(out, index=idx)
    return out


def _max_dd_in_window(values: np.ndarray) -> float:
    """Maximum absolute drawdown inside a 1-D array of PnLs."""
    if len(values) == 0:
        return 0.0
    equity = np.cumsum(values, dtype=float)
    peak = np.maximum.accumulate(equity)
    dd = peak - equity
    return float(np.max(dd)) if len(dd) else 0.0


def _kelly_score_label(score: float) -> str:
    """Map a 0-100 Kelly score to a textual risk level."""
    for lo, hi, label in KELLY_SCORE_BUCKETS:
        if lo <= score < hi or (hi == 100 and score == 100):
            return label
    return "Very Weak"


def _position_size_advice(kelly: float) -> str:
    """Recommend a risk bucket from the raw Kelly value."""
    if pd.isna(kelly):
        return "N/A"
    for lo, hi, label in POSITION_SIZE_ADVICE:
        if lo <= kelly < hi:
            return label
    return "High Confidence"


def _running_drawdown(equity: pd.Series) -> pd.Series:
    """Absolute running drawdown from an equity curve."""
    peak = equity.cummax()
    return peak - equity


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------
def load_trade_data(path: Path, sheet_name: str) -> pd.DataFrame:
    """Read the raw trade log and keep it exactly as provided."""
    df = pd.read_excel(path, sheet_name=sheet_name)

    if "PnL" not in df.columns:
        raise ValueError("Required column 'PnL' not found in the trade file.")

    # Parse trade timestamp; fall back gracefully through likely columns
    time_col = None
    for candidate in ("Date_Time", "entry_dt", "Entry_Time", "Signal_Time"):
        if candidate in df.columns:
            time_col = candidate
            break

    if time_col is None:
        raise ValueError("No recognisable timestamp column found.")

    df["Date_Time"] = pd.to_datetime(df[time_col], errors="coerce")

    # Keep the file's row order (chronological).  Do not re-sort.
    df = df.reset_index(drop=True)
    df["Trade_Index"] = df.index + 1

    # Ensure PnL is numeric; missing PnLs are treated as zero with a warning
    df["PnL"] = pd.to_numeric(df["PnL"], errors="coerce")
    missing_pnl = df["PnL"].isna().sum()
    if missing_pnl:
        warnings.warn(f"{missing_pnl} rows have missing PnL; they are treated as 0.")
        df["PnL"] = df["PnL"].fillna(0.0)

    return df


# ---------------------------------------------------------------------------
# ROLLING KELLY COMPUTATION
# ---------------------------------------------------------------------------
def compute_rolling_kelly(df: pd.DataFrame, batch_size: int = BATCH_SIZE) -> pd.DataFrame:
    """Append rolling Kelly statistics to the trade DataFrame."""
    df = df.copy()
    pnl = df["PnL"].astype(float)

    # --- raw rolling aggregates over the *current* window (incl. current row) ---
    winners = (pnl > 0).rolling(window=batch_size, min_periods=1).sum()
    losers = (pnl < 0).rolling(window=batch_size, min_periods=1).sum()
    total = winners + losers

    win_rate = _safe_divide(winners, total, default=np.nan)

    avg_win = pnl.where(pnl > 0).rolling(window=batch_size, min_periods=1).mean()
    avg_loss = pnl.where(pnl < 0).abs().rolling(window=batch_size, min_periods=1).mean()

    rr = _safe_divide(avg_win, avg_loss, default=np.nan)

    gross_profit = pnl.where(pnl > 0).rolling(window=batch_size, min_periods=1).sum()
    gross_loss = pnl.where(pnl < 0).abs().rolling(window=batch_size, min_periods=1).sum()
    profit_factor = _safe_divide(gross_profit, gross_loss, default=PROFIT_FACTOR_CAP)
    profit_factor = np.where(
        np.isfinite(profit_factor),
        np.clip(profit_factor, -PROFIT_FACTOR_CAP, PROFIT_FACTOR_CAP),
        PROFIT_FACTOR_CAP,
    )

    avg_return = pnl.rolling(window=batch_size, min_periods=1).mean()
    expectancy = win_rate * avg_win - (1 - win_rate) * avg_loss
    max_dd = pnl.rolling(window=batch_size, min_periods=1).apply(_max_dd_in_window, raw=True)

    # --- shift everything by 1 so row i sees only previous batch_size trades ---
    winners = winners.shift(1)
    losers = losers.shift(1)
    win_rate = win_rate.shift(1)
    avg_win = avg_win.shift(1)
    avg_loss = avg_loss.shift(1)
    rr = rr.shift(1)
    profit_factor = pd.Series(profit_factor, index=pnl.index).shift(1)
    avg_return = avg_return.shift(1)
    expectancy = expectancy.shift(1)
    max_dd = max_dd.shift(1)

    # --- Kelly Criterion with edge-case guards ---
    # Classical:  Kelly = (RR * WinRate - (1 - WinRate)) / RR
    kelly = np.full(len(df), np.nan, dtype=float)

    w_arr = winners.to_numpy()
    l_arr = losers.to_numpy()
    wr_arr = win_rate.to_numpy()
    al_arr = avg_loss.to_numpy()
    rr_arr = rr.to_numpy()

    has_both = np.isfinite(rr_arr) & np.isfinite(wr_arr) & (al_arr > 0)
    no_losses = (l_arr == 0) & (w_arr > 0)
    no_wins = (w_arr == 0) & (l_arr > 0)

    kelly[no_losses] = KELLY_CAP
    kelly[no_wins] = 0.0

    rr_finite = np.where(np.isfinite(rr_arr), rr_arr, 0.0)
    valid = has_both & (rr_finite > 0)
    kelly[valid] = (rr_finite[valid] * wr_arr[valid] - (1 - wr_arr[valid])) / rr_finite[valid]

    # Clamp upper side to keep the score bounded; allow negative values to signal weakness
    kelly = np.clip(kelly, -1.0, KELLY_CAP)

    half_kelly = kelly / 2.0
    quarter_kelly = kelly / 4.0

    # --- streaks up to (but not including) the current trade ---
    loss_mask = pnl < 0
    win_mask = pnl > 0
    losing_streak = loss_mask.groupby((~loss_mask).cumsum()).cumsum().shift(1).fillna(0).astype(int)
    winning_streak = win_mask.groupby((~win_mask).cumsum()).cumsum().shift(1).fillna(0).astype(int)

    # --- assemble columns ---
    df["Rolling_Winners"] = winners
    df["Rolling_Losers"] = losers
    df["Rolling_WinRate"] = win_rate
    df["Rolling_AvgWin"] = avg_win
    df["Rolling_AvgLoss"] = avg_loss
    df["Rolling_RR"] = rr
    df["Rolling_Kelly"] = kelly
    df["Half_Kelly"] = half_kelly
    df["Quarter_Kelly"] = quarter_kelly
    df["Rolling_Expectancy"] = expectancy
    df["Rolling_ProfitFactor"] = profit_factor
    df["Rolling_AvgReturn"] = avg_return
    df["Rolling_Drawdown"] = max_dd
    df["Rolling_WinningStreak"] = winning_streak
    df["Rolling_LosingStreak"] = losing_streak

    # Kelly score (0-100) and textual risk level
    kelly_score = np.clip(kelly, 0.0, KELLY_CAP) * 100.0
    df["Kelly_Score"] = kelly_score
    df["Kelly_Risk_Level"] = pd.Series(kelly_score).apply(_kelly_score_label)
    df["Position_Size_Advice"] = pd.Series(kelly).apply(_position_size_advice)

    # --- advisory decision ---
    valid_batch = df.index >= batch_size
    take = (
        valid_batch
        & (df["Rolling_Kelly"] > KELLY_THRESHOLD)
        & (df["Rolling_WinRate"] >= WIN_RATE_THRESHOLD)
        & (df["Rolling_ProfitFactor"] > PROFIT_FACTOR_THRESHOLD)
        & (df["Rolling_Expectancy"] > EXPECTANCY_THRESHOLD)
    )

    df["Advisory_Decision"] = np.where(
        ~valid_batch,
        "INSUFFICIENT_DATA",
        np.where(take, "TAKE", "SKIP"),
    )

    # Blank out rolling statistics for the warm-up rows to avoid misleading values
    stat_cols = [
        "Rolling_Winners", "Rolling_Losers", "Rolling_WinRate",
        "Rolling_AvgWin", "Rolling_AvgLoss", "Rolling_RR", "Rolling_Kelly",
        "Half_Kelly", "Quarter_Kelly", "Rolling_Expectancy",
        "Rolling_ProfitFactor", "Rolling_AvgReturn", "Rolling_Drawdown",
        "Kelly_Score", "Kelly_Risk_Level", "Position_Size_Advice",
    ]
    df.loc[~valid_batch, stat_cols] = np.nan

    return df


# ---------------------------------------------------------------------------
# PERFORMANCE METRICS
# ---------------------------------------------------------------------------
def _duration_years(dates: pd.Series) -> float:
    """Return years between first and last date in a Series."""
    clean = dates.dropna()
    if len(clean) < 2:
        return 0.0
    delta = clean.iloc[-1] - clean.iloc[0]
    return delta.days / 365.25


def _strategy_metrics(pnl: pd.Series, dates: pd.Series, starting_capital: float | None) -> Dict[str, float]:
    """Compute a dictionary of performance metrics for a PnL series."""
    pnl = pnl.astype(float)
    total = len(pnl)
    winners = (pnl > 0).sum()
    losers = (pnl < 0).sum()
    win_rate = winners / total if total else np.nan

    gross_profit = pnl[pnl > 0].sum()
    gross_loss = pnl[pnl < 0].abs().sum()
    profit_factor = gross_profit / gross_loss if gross_loss else np.nan

    net_profit = pnl.sum()
    avg_return = pnl.mean()

    if starting_capital is not None:
        equity = starting_capital + pnl.cumsum()
    else:
        equity = pnl.cumsum()

    dd = _running_drawdown(equity)
    max_dd = dd.max()
    avg_dd = dd[dd > 0].mean() if (dd > 0).any() else 0.0
    recovery_factor = net_profit / max_dd if max_dd else np.nan

    years = _duration_years(dates)
    if starting_capital is not None and years > 0 and starting_capital > 0:
        final_equity = starting_capital + net_profit
        cagr = (final_equity / starting_capital) ** (1 / years) - 1
    else:
        cagr = np.nan

    return {
        "Total_Trades": int(total),
        "Winners": int(winners),
        "Losers": int(losers),
        "Win_Rate": win_rate,
        "Net_Profit": net_profit,
        "Average_Return": avg_return,
        "Profit_Factor": profit_factor,
        "Max_Drawdown": max_dd,
        "Average_Drawdown": avg_dd,
        "CAGR": cagr,
        "Recovery_Factor": recovery_factor,
        "Final_Equity": equity.iloc[-1] if len(equity) else np.nan,
    }


def compute_performance_comparison(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Build original vs Kelly-filtered metrics and equity/drawdown series.
    Returns (metrics_df, extended_df, chart_data).
    """
    df = df.copy()

    # Equity curves
    df["Original_Equity"] = df["PnL"].cumsum()
    df["Original_Drawdown"] = _running_drawdown(df["Original_Equity"])

    filtered_pnl = df["PnL"].where(df["Advisory_Decision"] == "TAKE", 0.0)
    df["Filtered_Equity"] = filtered_pnl.cumsum()
    df["Filtered_Drawdown"] = _running_drawdown(df["Filtered_Equity"])

    # Metrics
    original_metrics = _strategy_metrics(df["PnL"], df["Date_Time"], STARTING_CAPITAL)
    taken = df[df["Advisory_Decision"] == "TAKE"]
    filtered_metrics = _strategy_metrics(taken["PnL"], taken["Date_Time"], STARTING_CAPITAL)

    skipped = df[df["Advisory_Decision"] == "SKIP"]
    filtered_metrics["Trades_Skipped"] = int(len(skipped))
    filtered_metrics["Trades_Insufficient_Data"] = int((df["Advisory_Decision"] == "INSUFFICIENT_DATA").sum())
    filtered_metrics["Pct_Filtered"] = (
        len(skipped) / len(df) * 100.0 if len(df) else 0.0
    )

    metrics_df = pd.DataFrame({"Original": original_metrics, "Kelly_Filtered": filtered_metrics})
    metrics_df = metrics_df.reset_index().rename(columns={"index": "Metric"})

    chart_data = {
        "original_equity": df["Original_Equity"],
        "filtered_equity": df["Filtered_Equity"],
        "original_dd": df["Original_Drawdown"],
        "filtered_dd": df["Filtered_Drawdown"],
    }

    return metrics_df, df, chart_data


# ---------------------------------------------------------------------------
# VISUALISATION
# ---------------------------------------------------------------------------
def plot_charts(df: pd.DataFrame, chart_data: Dict, output_path: Path):
    """Generate the requested advisory charts in a single figure."""
    x = df["Trade_Index"]
    dates = df["Date_Time"]

    fig, axes = plt.subplots(4, 2, figsize=(16, 18))
    axes = axes.flatten()

    # 1. Equity curves
    ax = axes[0]
    ax.plot(dates, chart_data["original_equity"], label="Original", linewidth=1.2)
    ax.plot(dates, chart_data["filtered_equity"], label="Kelly Filtered", linewidth=1.2)
    ax.set_title("Original vs Kelly-Filtered Equity Curve")
    ax.set_ylabel("Cumulative PnL")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Rolling Kelly
    ax = axes[1]
    ax.plot(dates, df["Rolling_Kelly"], color="tab:purple", linewidth=1.2)
    ax.axhline(KELLY_THRESHOLD, color="red", linestyle="--", label=f"Threshold ({KELLY_THRESHOLD})")
    ax.set_title("Rolling Kelly Criterion")
    ax.set_ylabel("Kelly")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Rolling Win Rate
    ax = axes[2]
    ax.plot(dates, df["Rolling_WinRate"] * 100, color="tab:green", linewidth=1.2)
    ax.axhline(WIN_RATE_THRESHOLD * 100, color="red", linestyle="--", label=f"Threshold ({WIN_RATE_THRESHOLD:.0%})")
    ax.set_title("Rolling Win Rate")
    ax.set_ylabel("Win Rate (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Rolling Profit Factor
    ax = axes[3]
    ax.plot(dates, df["Rolling_ProfitFactor"], color="tab:orange", linewidth=1.2)
    ax.axhline(PROFIT_FACTOR_THRESHOLD, color="red", linestyle="--", label=f"Threshold ({PROFIT_FACTOR_THRESHOLD})")
    ax.set_title("Rolling Profit Factor")
    ax.set_ylabel("Profit Factor")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 5. Drawdown comparison
    ax = axes[4]
    ax.fill_between(dates, chart_data["original_dd"], alpha=0.4, label="Original")
    ax.fill_between(dates, chart_data["filtered_dd"], alpha=0.4, label="Kelly Filtered")
    ax.set_title("Drawdown Comparison")
    ax.set_ylabel("Absolute Drawdown")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 6. Kelly Score
    ax = axes[5]
    ax.plot(dates, df["Kelly_Score"], color="tab:blue", linewidth=1.2)
    ax.set_ylim(-5, 105)
    ax.set_title("Kelly Score Over Time")
    ax.set_ylabel("Score (0-100)")
    ax.grid(True, alpha=0.3)

    # 7. Advisory decision timeline
    ax = axes[6]
    take_mask = df["Advisory_Decision"] == "TAKE"
    skip_mask = df["Advisory_Decision"] == "SKIP"
    ins_mask = df["Advisory_Decision"] == "INSUFFICIENT_DATA"
    ax.scatter(dates[take_mask], np.ones(take_mask.sum()), color="green", marker="|", s=100, label="TAKE")
    ax.scatter(dates[skip_mask], np.zeros(skip_mask.sum()), color="red", marker="|", s=100, label="SKIP")
    ax.scatter(dates[ins_mask], np.full(ins_mask.sum(), 0.5), color="gray", marker="|", s=50, label="N/A")
    ax.set_title("Advisory Decision Timeline")
    ax.set_ylabel("Decision")
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["SKIP", "N/A", "TAKE"])
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 8. Rolling Expectancy
    ax = axes[7]
    ax.plot(dates, df["Rolling_Expectancy"], color="tab:cyan", linewidth=1.2)
    ax.axhline(EXPECTANCY_THRESHOLD, color="red", linestyle="--", label=f"Threshold ({EXPECTANCY_THRESHOLD})")
    ax.set_title("Rolling Expectancy")
    ax.set_ylabel("Expectancy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    for ax in axes:
        ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------------------------
def save_excel(df: pd.DataFrame, metrics: pd.DataFrame, chart_path: Path, output_path: Path):
    """Write the extended trade data, metrics summary, and embedded chart."""
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Trade_Data", index=False)
        metrics.to_excel(writer, sheet_name="Summary", index=False)

    # Embed chart image into the Summary sheet
    wb = load_workbook(output_path)
    ws = wb["Summary"]
    img = XLImage(chart_path)
    img.anchor = "E2"
    ws.add_image(img)

    # Auto-size the metric columns a little
    for column in ws.columns:
        max_length = 0
        col_letter = column[0].column_letter
        for cell in column:
            try:
                if cell.value:
                    max_length = max(max_length, len(str(cell.value)))
            except Exception:
                pass
        ws.column_dimensions[col_letter].width = min(max_length + 4, 40)

    wb.save(output_path)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    base_path = Path(__file__).parent
    input_path = base_path / INPUT_FILE
    output_path = base_path / OUTPUT_FILE
    chart_path = base_path / CHART_FILE

    print(f"Loading trades from: {input_path}")
    df = load_trade_data(input_path, SHEET_NAME)
    print(f"Loaded {len(df):,} trades.")

    print("Computing rolling Kelly advisory statistics...")
    df = compute_rolling_kelly(df, BATCH_SIZE)

    print("Comparing original vs Kelly-filtered performance...")
    metrics_df, df, chart_data = compute_performance_comparison(df)

    print("Generating charts...")
    plot_charts(df, chart_data, chart_path)

    print(f"Saving results to: {output_path}")
    save_excel(df, metrics_df, chart_path, output_path)

    print("\n===== Performance Comparison =====")
    print(metrics_df.to_string(index=False))

    take_count = (df["Advisory_Decision"] == "TAKE").sum()
    skip_count = (df["Advisory_Decision"] == "SKIP").sum()
    print(f"\nAdvisory counts: TAKE={take_count}, SKIP={skip_count}, "
          f"INSUFFICIENT_DATA={BATCH_SIZE}")
    print("Done.")


if __name__ == "__main__":
    main()
