import os
from pathlib import Path

# Dhan API Credentials
DHAN_CLIENT_ID = "1105863843"
DHAN_ACCESS_TOKEN = "eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzUxMiJ9.eyJ1c2VyUmVnaW9uIjoiUjEiLCJpc3MiOiJkaGFuIiwicGFydG5lcklkIjoiIiwiZXhwIjoxNzg4Nzc4Mzc0LCJpYXQiOjE3ODg2OTE5NzQsInRva2VuQ29uc3VtZXJUeXBlIjoiU0VMRiIsIndlYmhvb2tVcmwiOiIiLCJkaGFuQ2xpZW50SWQiOiIxMTA1ODYzODQzIn0.-4998W5Zdbv7IAN6vYXgNPWStpbWSp0b3dXM3kfVMiKx9XKINDSt69ws12eRhh2gqDfJj8ce06f0tsmFw9NJzA"

# Symbol & Instrument Details
SECURITY_ID = "13"           # NIFTY 50 Index Security ID in Dhan
EXCHANGE_SEGMENT = "IDX_I"   # Index segment
INSTRUMENT_TYPE = "INDEX"    # Instrument type
SYMBOL_NAME = "NIFTY_50"     # Base output filename prefix

# Directory paths
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = BASE_DIR / "data_timeframes"
DB_PATH = BASE_DIR / "nifty_timeframes.db"

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
