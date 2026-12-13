"""Date-range downloading and merging logic."""

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import pandas as pd

import config
from dhan_client import DhanApiError, DhanClient

log = logging.getLogger(__name__)

COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "open_interest"]


@dataclass
class ChunkResult:
    from_date: date
    to_date: date
    candles: int = 0
    error: str | None = None


@dataclass
class DownloadResult:
    frame: pd.DataFrame
    succeeded: list[ChunkResult] = field(default_factory=list)
    failed: list[ChunkResult] = field(default_factory=list)


def generate_chunks(start: date, end: date,
                    chunk_days: int = config.CHUNK_DAYS) -> list[tuple[date, date]]:
    """Split [start, end] into chunks of at most `chunk_days` days."""
    chunks = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks


def response_to_frame(data: dict) -> pd.DataFrame:
    """Convert Dhan's parallel-array response into a tidy IST DataFrame.

    Dhan returns epoch timestamps. The official SDK reference converts them
    as UTC epochs shifted to Asia/Kolkata; some responses are instead encoded
    as wall-clock IST epochs. We detect which interpretation puts the first
    candle of each day at the 09:15 session open.
    """
    n = len(data.get("timestamp", []))
    if n == 0:
        return pd.DataFrame(columns=COLUMNS)

    raw = pd.Series(data["timestamp"], dtype="int64")
    unit = "ms" if raw.abs().max() > 10**12 else "s"

    frame = pd.DataFrame({
        "open": pd.to_numeric(pd.Series(data["open"]), errors="coerce"),
        "high": pd.to_numeric(pd.Series(data["high"]), errors="coerce"),
        "low": pd.to_numeric(pd.Series(data["low"]), errors="coerce"),
        "close": pd.to_numeric(pd.Series(data["close"]), errors="coerce"),
        "volume": pd.to_numeric(pd.Series(data.get("volume", [0] * n)),
                               errors="coerce").fillna(0).astype("int64"),
        "open_interest": pd.to_numeric(
            pd.Series(data.get("open_interest", [0] * n)),
            errors="coerce").fillna(0).astype("int64"),
    })
    frame.insert(0, "timestamp", _decode_timestamps(raw, unit))
    return frame


def _decode_timestamps(raw: pd.Series, unit: str) -> pd.Series:
    as_ist = pd.to_datetime(raw, unit=unit, utc=True).dt.tz_convert("Asia/Kolkata")
    as_naive = pd.to_datetime(raw, unit=unit)

    def open_score(ts: pd.Series) -> float:
        """Fraction of days whose first candle is at the 09:15 session open."""
        per_day_first = ts.groupby(ts.dt.date).min()
        return (per_day_first.dt.strftime("%H:%M") == config.MARKET_OPEN).mean()

    if open_score(as_naive) > open_score(as_ist):
        log.info("Timestamps interpreted as wall-clock IST epochs")
        return as_naive
    return as_ist.dt.tz_localize(None)


def fetch_range(client: DhanClient, start: date, end: date) -> DownloadResult:
    """Download the full [start, end] range in API-sized chunks."""
    chunks = generate_chunks(start, end)
    log.info("Downloading %s -> %s in %d chunk(s) of up to %d days",
             start, end, len(chunks), config.CHUNK_DAYS)

    frames = []
    result = DownloadResult(frame=pd.DataFrame(columns=COLUMNS))
    for idx, (chunk_start, chunk_end) in enumerate(chunks, start=1):
        chunk = ChunkResult(chunk_start, chunk_end)
        log.info("Chunk %d/%d: %s -> %s", idx, len(chunks), chunk_start, chunk_end)
        try:
            data = client.fetch_intraday(
                security_id=config.INSTRUMENT["security_id"],
                exchange_segment=config.INSTRUMENT["exchange_segment"],
                instrument=config.INSTRUMENT["instrument"],
                interval=config.INTERVAL,
                from_date=chunk_start,
                to_date=chunk_end,
            )
            frame = response_to_frame(data)
            frame = frame[(frame["timestamp"].dt.date >= chunk_start)
                          & (frame["timestamp"].dt.date <= chunk_end)]
            chunk.candles = len(frame)
            log.info("Chunk %d/%d: fetched %d candles", idx, len(chunks), len(frame))
            frames.append(frame)
            result.succeeded.append(chunk)
        except DhanApiError as exc:
            chunk.error = str(exc)
            result.failed.append(chunk)
            log.error("Chunk %d/%d FAILED (%s -> %s): %s",
                      idx, len(chunks), chunk_start, chunk_end, exc)
        client.polite_pause()

    if frames:
        result.frame = pd.concat(frames, ignore_index=True)
    return result


def merge_frames(existing: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    """Merge old and new candles; fresh data wins on overlapping timestamps."""
    combined = pd.concat([existing, fresh], ignore_index=True)
    combined = combined.drop_duplicates(subset=["timestamp"], keep="last")
    return combined.sort_values("timestamp").reset_index(drop=True)


def drop_future_candles(frame: pd.DataFrame) -> pd.DataFrame:
    now = datetime.now()
    return frame[frame["timestamp"] <= now].reset_index(drop=True)
