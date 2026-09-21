"""Tests for supertrend and Hawkes indicators."""

from livebot.indicators import hawkes_events, hawkes_intensity, supertrend_direction


def _bars(closes, width=2.0):
    return [
        {"high": c + width / 2, "low": c - width / 2, "close": c}
        for c in closes
    ]


def test_supertrend_stays_down_in_downtrend():
    closes = [100 - i for i in range(30)]
    dirs = supertrend_direction(_bars(closes))
    assert dirs[-1] == "DOWN"
    assert set(dirs[10:]) == {"DOWN"}


def test_supertrend_flips_up_after_sustained_rally():
    closes = [100 - 0.5 * i for i in range(20)] + [90 + 2.5 * i for i in range(1, 16)]
    dirs = supertrend_direction(_bars(closes))
    assert dirs[10] == "DOWN"
    assert dirs[-1] == "UP"


def test_supertrend_short_series_defaults():
    dirs = supertrend_direction(_bars([100, 101, 102]))
    assert len(dirs) == 3


def test_hawkes_intensity_grows_with_recent_events():
    lam0 = hawkes_intensity([], 10, mu=0.3, alpha=1.0, beta=0.5)
    assert lam0 == 0.3
    lam1 = hawkes_intensity([8, 9], 10, mu=0.3, alpha=1.0, beta=0.5)
    lam2 = hawkes_intensity([0, 1], 10, mu=0.3, alpha=1.0, beta=0.5)
    assert lam1 > lam0 > 0.3 - 1e-9
    assert lam1 > lam2  # recent events excite more than old ones


def test_hawkes_events_flag_wide_bars():
    bars = [{"high": 10, "low": 8}, {"high": 10.2, "low": 9.8}, {"high": 12, "low": 8}]
    events = hawkes_events(bars, k=0.6)
    assert 2 in events  # the wide bar only


def test_hawkes_ignores_future_events():
    lam = hawkes_intensity([15], 10, mu=0.3, alpha=1.0, beta=0.5)
    assert lam == 0.3
