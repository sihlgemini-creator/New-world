"""OHLC data validation and report generation."""

import logging
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

import config

log = logging.getLogger(__name__)


def _expected_session_times() -> list[time]:
    start = datetime.combine(date(2000, 1, 1), datetime.strptime(
        config.MARKET_OPEN, "%H:%M").time())
    return [(start + timedelta(minutes=15 * i)).time()
            for i in range(config.CANDLES_PER_SESSION)]


def validate(frame: pd.DataFrame) -> dict:
    """Run all data-quality checks and return a metrics dict."""
    ts = pd.to_datetime(frame["timestamp"])
    report: dict = {"total_candles": len(frame)}

    if frame.empty:
        report.update({"error": "dataset is empty"})
        return report

    report["first_candle"] = str(ts.min())
    report["last_candle"] = str(ts.max())
    dates = ts.dt.date.unique()
    report["trading_days"] = len(dates)

    # Nulls in OHLC
    report["null_ohlc"] = int(frame[["open", "high", "low", "close"]]
                              .isna().any(axis=1).sum())

    # OHLC relationships
    bad_high = frame["high"] < frame[["open", "close", "low"]].max(axis=1)
    bad_low = frame["low"] > frame[["open", "close", "high"]].min(axis=1)
    invalid = frame[bad_high | bad_low]
    report["invalid_ohlc"] = len(invalid)
    report["invalid_ohlc_examples"] = [
        str(t) for t in invalid["timestamp"].head(10)]

    # Duplicates and ordering
    report["duplicate_timestamps"] = int(ts.duplicated().sum())
    report["chronological"] = bool(ts.is_monotonic_increasing)

    # Interval check within each trading day
    diffs = ts.groupby(ts.dt.date).diff().dropna()
    report["non_15min_intervals"] = int((diffs != pd.Timedelta(minutes=15)).sum())

    # Missing candles during market hours. Dhan sometimes includes an extra
    # closing candle at 15:30; it is valid data, not a gap.
    required_times = {t.strftime("%H:%M") for t in _expected_session_times()}
    close_candle = datetime.strptime(config.MARKET_CLOSE, "%H:%M").strftime("%H:%M")
    missing_candles = 0
    close_candle_days = 0
    out_of_session: list[str] = []
    partial_days: dict[str, list[str]] = {}
    for day, group in frame.groupby(ts.dt.date):
        have = pd.to_datetime(group["timestamp"]).dt.strftime("%H:%M")
        have_set = set(have)
        if close_candle in have_set:
            close_candle_days += 1
        outside = sorted(have_set - required_times - {close_candle})
        if outside:
            out_of_session.append(f"{day}: {', '.join(outside)}")
        missing = sorted(required_times - have_set)
        if missing:
            missing_candles += len(missing)
            partial_days[str(day)] = missing
    report["missing_candles_in_sessions"] = missing_candles
    report["partial_days"] = partial_days
    report["days_with_1530_close_candle"] = close_candle_days
    report["out_of_session_candles"] = out_of_session

    # Weekdays with zero candles: holiday or suspicious gap?
    weekdays = pd.bdate_range(ts.min().normalize(), ts.max().normalize()).date
    present = set(dates)
    holidays = config.NSE_HOLIDAYS_2026
    report["holiday_weekdays_no_data"] = sorted(
        str(d) for d in weekdays if d not in present and d in holidays)
    report["suspicious_empty_weekdays"] = sorted(
        str(d) for d in weekdays if d not in present and d not in holidays)

    # Future candles
    report["future_candles"] = int((ts > pd.Timestamp.now()).sum())

    return report


def write_report(report: dict, path: Path,
                 succeeded_ranges: list[str], failed_ranges: list[str],
                 failed_api_requests: int, incremental: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "DHAN NIFTY 15-MIN OHLC DATA VALIDATION REPORT",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S} IST",
        "=" * 60,
        f"Mode:                      {'incremental update' if incremental else 'full download'}",
        f"Total candles downloaded:  {report.get('total_candles', 0)}",
        f"First candle timestamp:    {report.get('first_candle', 'n/a')}",
        f"Last candle timestamp:     {report.get('last_candle', 'n/a')}",
        f"Total trading days:        {report.get('trading_days', 0)}",
        "",
        "QUALITY CHECKS",
        "-" * 60,
        f"Null OHLC values:                    {report.get('null_ohlc', 'n/a')}",
        f"Invalid OHLC candles:                {report.get('invalid_ohlc', 'n/a')}",
        f"Duplicate timestamps:                {report.get('duplicate_timestamps', 'n/a')}",
        f"Chronological order:                 {report.get('chronological', 'n/a')}",
        f"Non-15min intervals within sessions: {report.get('non_15min_intervals', 'n/a')}",
        f"Missing candles during market hours: {report.get('missing_candles_in_sessions', 'n/a')}",
        f"Days with 15:30 close candle:        {report.get('days_with_1530_close_candle', 'n/a')}",
        f"Out-of-session candles:              {len(report.get('out_of_session_candles', []))}",
        f"Future candles:                      {report.get('future_candles', 'n/a')}",
        f"Failed API requests:                 {failed_api_requests}",
        "",
        "SUCCESSFULLY DOWNLOADED DATE RANGES",
        "-" * 60,
    ]
    lines += [f"  {r}" for r in succeeded_ranges] or ["  (none)"]
    lines += ["", "FAILED DATE RANGES", "-" * 60]
    lines += [f"  {r}" for r in failed_ranges] or ["  (none)"]

    if report.get("partial_days"):
        lines += ["", "DAYS WITH MISSING INTRA-SESSION CANDLES", "-" * 60]
        for day, missing in report["partial_days"].items():
            lines.append(f"  {day}: missing {len(missing)} -> {', '.join(missing)}")

    if report.get("out_of_session_candles"):
        lines += ["", "CANDLES OUTSIDE 09:15-15:30 SESSION", "-" * 60]
        lines += [f"  {d}" for d in report["out_of_session_candles"]]

    lines += ["", "WEEKDAYS WITH NO CANDLES", "-" * 60]
    lines.append(f"  NSE holidays ({len(report.get('holiday_weekdays_no_data', []))}): "
                 + ", ".join(report.get("holiday_weekdays_no_data", [])))
    lines.append(f"  Suspicious non-holiday gaps ({len(report.get('suspicious_empty_weekdays', []))}): "
                 + (", ".join(report.get("suspicious_empty_weekdays", [])) or "none"))

    if report.get("invalid_ohlc_examples"):
        lines += ["", "INVALID OHLC EXAMPLES", "-" * 60]
        lines += [f"  {t}" for t in report["invalid_ohlc_examples"]]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Validation report written to %s", path)
