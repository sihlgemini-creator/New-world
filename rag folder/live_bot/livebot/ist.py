"""IST clock helpers and candle-boundary math (all boundaries anchored to
09:15 IST market open, matching the strategy doc's 09:15-09:25 candle)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))

MARKET_OPEN_HM = (9, 15)
MARKET_CLOSE_HM = (15, 30)
EOD_SQUAREOFF_HM = (15, 15)  # MIS square-off; directional positions exit here


def now_ist() -> datetime:
    return datetime.now(IST)


def at_hm(now: datetime, hm: tuple[int, int]) -> datetime:
    return now.replace(hour=hm[0], minute=hm[1], second=0, microsecond=0)


def is_market_open(now: datetime | None = None) -> bool:
    now = now or now_ist()
    return at_hm(now, MARKET_OPEN_HM) <= now <= at_hm(now, MARKET_CLOSE_HM)


def is_after_squareoff(now: datetime | None = None) -> bool:
    now = now or now_ist()
    return now >= at_hm(now, EOD_SQUAREOFF_HM)


def floor_boundary(t: datetime, minutes: int) -> datetime:
    """Session-anchored floor: boundaries run 09:15, 09:15+n*minutes."""
    open_dt = at_hm(t, MARKET_OPEN_HM)
    if t < open_dt:
        return open_dt - timedelta(minutes=minutes)
    elapsed = int((t - open_dt).total_seconds() // 60)
    return open_dt + timedelta(minutes=(elapsed // minutes) * minutes)


def next_boundary(t: datetime, minutes: int) -> datetime:
    """Next candle close strictly after t (session-anchored)."""
    b = floor_boundary(t, minutes)
    if b <= t:
        b += timedelta(minutes=minutes)
    return b


def completed_closes(minutes: int, now: datetime) -> list[datetime]:
    """All completed candle-close timestamps of `minutes` up to `now`."""
    closes: list[datetime] = []
    first = at_hm(now, MARKET_OPEN_HM) + timedelta(minutes=minutes)
    while first <= now:
        closes.append(first)
        first += timedelta(minutes=minutes)
    return closes
