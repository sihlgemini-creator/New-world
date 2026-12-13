"""Low-level Dhan API client with retries and rate-limit handling."""

import logging
import random
import time
from datetime import date

import requests

log = logging.getLogger(__name__)


class DhanApiError(Exception):
    """Raised when a request fails permanently (non-retryable or retries exhausted)."""


class DhanClient:
    BASE_URL = "https://api.dhan.co/v2"

    def __init__(self, client_id: str, access_token: str,
                 max_retries: int = 6, timeout: int = 90,
                 request_delay: float = 1.2):
        if not client_id or not access_token:
            raise DhanApiError(
                "DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN are not set. "
                "Put them in dhan_15min_downloader/.env or export them."
            )
        self.max_retries = max_retries
        self.timeout = timeout
        self.request_delay = request_delay
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Accept": "application/json",
            "client-id": client_id,
            "access-token": access_token,
        })
        self.stats = {"requests": 0, "retries": 0, "failed_requests": 0}

    def fetch_intraday(self, security_id: str, exchange_segment: str,
                       instrument: str, interval: str,
                       from_date: date, to_date: date,
                       oi: bool = False) -> dict:
        """Fetch one chunk of intraday candles. Raises DhanApiError on failure."""
        payload = {
            "securityId": security_id,
            "exchangeSegment": exchange_segment,
            "instrument": instrument,
            "interval": interval,
            "oi": oi,
            # Dhan's toDate is non-inclusive, so request one extra day.
            "fromDate": from_date.strftime("%Y-%m-%d"),
            "toDate": (to_date.fromordinal(to_date.toordinal() + 1)).strftime("%Y-%m-%d"),
        }
        url = f"{self.BASE_URL}/charts/intraday"

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                self.stats["requests"] += 1
                resp = self.session.post(url, json=payload, timeout=self.timeout)

                if resp.status_code == 200:
                    data = resp.json()
                    if not isinstance(data, dict) or "open" not in data:
                        raise DhanApiError(
                            f"Unexpected response body: {str(data)[:300]}")
                    return data

                if resp.status_code == 429 or resp.status_code >= 500:
                    raise _RetryableError(
                        f"HTTP {resp.status_code}: {resp.text[:200]}")

                # Other 4xx errors (bad params, auth) will not heal by retrying.
                raise DhanApiError(
                    f"HTTP {resp.status_code}: {resp.text[:300]}")

            except _RetryableError as exc:
                last_error = exc
            except requests.RequestException as exc:
                last_error = exc
            except ValueError as exc:  # JSON decode errors etc.
                last_error = exc

            if attempt < self.max_retries:
                self.stats["retries"] += 1
                wait = (2 ** attempt) + random.uniform(0, 1)
                log.warning("Request failed (attempt %d/%d): %s — retrying in %.1fs",
                            attempt, self.max_retries, last_error, wait)
                time.sleep(wait)

        self.stats["failed_requests"] += 1
        raise DhanApiError(
            f"Request failed after {self.max_retries} attempts: {last_error}")

    def polite_pause(self) -> None:
        time.sleep(self.request_delay)


class _RetryableError(Exception):
    pass
