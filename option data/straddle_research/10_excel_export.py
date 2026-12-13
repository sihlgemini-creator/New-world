"""10 - Excel workbook + CSV exports."""
import logging
import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from config import OUTPUT_DIR, LOG_DIR, CACHE_DIR

log = logging.getLogger("export")

XLSX = OUTPUT_DIR / "NIFTY_ATM_STRADDLE_HISTORICAL_ANALYSIS.xlsx"

CSV_EXPORTS = {
    "daily_summary.csv": "01_daily_summary.csv",
    "expiry_calendar.csv": "02_expiry_calendar.csv",
    "expiry_day_summary.csv": "03_expiry_day_summary.csv",
    "probability_summary.csv": "04_probability_summary.csv",
    "time_based_summary.csv": "05_time_based_summary.csv",
    "premium_buckets.csv": "06_premium_buckets.csv",
    "data_quality_report.csv": "07_data_quality_report.csv",
    "directional_comparison.csv": "08_directional_comparison.csv",
    "validation_log.csv": "09_validation_log.csv",
}


def _fmt_sheet(ws, df, pct_cols=(), money_cols=(), max_w=42):
    header_fill = PatternFill("solid", fgColor="1F4E78")
    for j, col in enumerate(df.columns, 1):
        c = ws.cell(row=1, column=j)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = header_fill
        width = min(max(12, int(df[col].astype(str).str.len().quantile(0.95)) + 2, len(str(col)) + 2), max_w)
        ws.column_dimensions[get_column_letter(j)].width = width
        if col in pct_cols:
            for i in range(2, len(df) + 2):
                ws.cell(row=i, column=j).number_format = "0.0"
        if col in money_cols:
            for i in range(2, len(df) + 2):
                ws.cell(row=i, column=j).number_format = "#,##0.0"
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def executive_summary(days):
    rows = [
        ("Trading days analyzed", len(days)),
        ("Date range", f"{days['Date'].min().date()} to {days['Date'].max().date()}"),
        ("Avg opening straddle", round(days["Opening Straddle"].mean(), 1)),
        ("Avg max intraday decay %", round(days["Max Decay %"].mean(), 2)),
        ("Median max intraday decay %", round(days["Max Decay %"].median(), 2)),
        ("Avg closing change %", round(days["Net Change %"].mean(), 2)),
        ("P(10% intraday decay)", f"{(days['Max Decay %'] >= 10).mean() * 100:.1f}%"),
        ("P(20% intraday decay)", f"{(days['Max Decay %'] >= 20).mean() * 100:.1f}%"),
        ("Expiry days", int(days['Is Expiry Day'].sum())),
        ("Synthetic-spot days (2021-2023)", int((days['Spot Source'] != 'nse_spot').sum())),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def run_export():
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
        Avg_Close_Change_Pct=("Net Change %", "mean"),
        P10_Decay=("Max Decay %", lambda v: (v >= 10).mean() * 100),
        P20_Decay=("Max Decay %", lambda v: (v >= 20).mean() * 100)).reset_index()
    weekly = days.groupby("Weekday").agg(
        Days=("Date", "count"), Avg_Max_Decay_Pct=("Max Decay %", "mean"),
        Median_Max_Decay_Pct=("Max Decay %", "median"),
        Avg_Close_Change_Pct=("Net Change %", "mean")).reset_index()
    monthly = days.assign(Month=days["Date"].dt.to_period("M").astype(str)).groupby("Month").agg(
        Days=("Date", "count"), Avg_Max_Decay_Pct=("Max Decay %", "mean"),
        Avg_Close_Change_Pct=("Net Change %", "mean")).reset_index()

    methodology = pd.DataFrame({"Methodology": [
        "Source: Global Data Feeds NFO 1-minute OHLC files, one file per trading day, 2021-2026.",
        "Ticker parsed for expiry/strike/CE-PE; NIFTY options only.",
        "All timestamps kept as exchange local time (Asia/Kolkata).",
        "Data cleaning: duplicates on (time,expiry,strike,type) removed; non-positive OHLC and high<low rows removed; no fabricated candles.",
        "ATM = strike nearest to NIFTY at first regular-session observation (09:15), 50-point grid; nearest available expiry.",
        "FIXED straddle: same strike+expiry all session. ROLLING straddle: ATM recomputed each minute.",
        "Straddle OHLC = component-wise CE+PE OHLC (synchronized, not executable combined extremes).",
        "Spot: real NSE 1m spot for 2024-2026; synthetic put-call parity spot (median of K+CE-PE) for 2021-2023 - flagged as derived.",
        "Expiry calendar derived from actual contract expiries observed in data; Thursday regime before Sep-2025, Tuesday regime after; weekday mismatches flagged HOLIDAY_ADJUSTED.",
        "2026 is a partial year and flagged as such in all comparisons.",
    ]})

    sheets = {
        "Executive Summary": executive_summary(days),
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

    with pd.ExcelWriter(XLSX, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
            _fmt_sheet(xw.sheets[name[:31]], df)
    log.info("excel written: %s", XLSX)

    # CSV exports
    for src, dst in CSV_EXPORTS.items():
        p = OUTPUT_DIR / src
        if p.exists():
            (OUTPUT_DIR / "csv" ).mkdir(exist_ok=True)
            (OUTPUT_DIR / "csv" / dst).write_bytes(p.read_bytes())
    log.info("csv exports done")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, filename=LOG_DIR / "10_export.log", filemode="w")
    run_export()
