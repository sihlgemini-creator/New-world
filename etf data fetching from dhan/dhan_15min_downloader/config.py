"""Configuration for the Dhan 15-minute OHLC downloader.

Credentials are read from environment variables or a .env file placed
next to this module. Instrument settings can be overridden here for
other instruments.
"""

import os
from datetime import date
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


def load_dotenv(path: Path = PROJECT_DIR / ".env") -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().lstrip("\ufeff")
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


load_dotenv()

# --- Credentials -----------------------------------------------------------
DHAN_CLIENT_ID = os.environ.get("DHAN_CLIENT_ID", "")
DHAN_ACCESS_TOKEN = os.environ.get("DHAN_ACCESS_TOKEN", "")

# --- Instrument ------------------------------------------------------------
# NIFTY 50 index on the NSE index segment (IDX_I).
# securityId 13 is the exchange-standard ID for Nifty 50 in the
# Dhan security master (IDX_I segment, instrument INDEX).
INSTRUMENT = {
    "name": "NIFTY 50",
    "security_id": "13",
    "exchange_segment": "IDX_I",
    "instrument": "INDEX",
}

# --- Request settings ------------------------------------------------------
INTERVAL = "15"                     # minutes; allowed: 1, 5, 15, 25, 60
START_DATE = date(2026, 1, 1)
CHUNK_DAYS = 89                     # API hard limit is 90 days per request
REQUEST_DELAY_SECONDS = 1.2         # historical API is limited to ~1 req/sec
MAX_RETRIES = 6
REQUEST_TIMEOUT = 90
OVERLAP_TRADING_DAYS = 2            # re-fetch window to pick up revised candles

# --- Market hours (NSE equity/index session, Asia/Kolkata) -----------------
MARKET_OPEN = "09:15"
MARKET_CLOSE = "15:30"              # last 15-min candle starts at 15:15
CANDLES_PER_SESSION = 25            # 09:15, 09:30, ... 15:15

# --- Output ----------------------------------------------------------------
DATA_DIR = PROJECT_DIR / "data"
REPORTS_DIR = PROJECT_DIR / "reports"
CSV_PATH = DATA_DIR / "dhan_nifty_15min_ohlc_2026.csv"
PARQUET_PATH = DATA_DIR / "dhan_nifty_15min_ohlc_2026.parquet"
REPORT_PATH = REPORTS_DIR / "data_validation_report.txt"
LOG_PATH = REPORTS_DIR / "downloader.log"

# --- NSE trading holidays 2026 (from NSE circulars NSE/CMTR/71775 & 72260) --
# Used only to classify weekdays with zero candles. A weekday missing from
# this list that has no candles is reported as a suspicious gap, so an
# imperfect list cannot silently hide missing data.
NSE_HOLIDAYS_2026 = {
    date(2026, 1, 15),   # Municipal Corporation Election - Maharashtra
    date(2026, 1, 26),   # Republic Day
    date(2026, 3, 3),    # Holi
    date(2026, 3, 26),   # Shri Ram Navami
    date(2026, 3, 31),   # Shri Mahavir Jayanti
    date(2026, 4, 3),    # Good Friday
    date(2026, 4, 14),   # Dr. Baba Saheb Ambedkar Jayanti
    date(2026, 5, 1),    # Maharashtra Day
    date(2026, 5, 28),   # Bakri Id (Id-ul-Zuha)
    date(2026, 6, 26),   # Muharram
    date(2026, 9, 14),   # Ganesh Chaturthi
    date(2026, 10, 2),   # Mahatma Gandhi Jayanti
    date(2026, 10, 20),  # Dussehra
    date(2026, 11, 9),   # Diwali - Balipratipada
    date(2026, 11, 24),  # Gurunanak Jayanti
}
