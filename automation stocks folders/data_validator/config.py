import os
import json
from pathlib import Path
from typing import List, Union, Dict, Any

class ValidationConfig:
    """
    Configuration manager for the Python Data Integrity Validation Engine.
    Handles default settings and parsing configuration files.
    """
    # Comprehensive list of NSE Weekday Trading Holidays (2015 to 2026)
    DEFAULT_HOLIDAYS = [
        # 2015 Holidays
        "2015-01-26", "2015-02-17", "2015-03-06", "2015-04-02", "2015-04-03", 
        "2015-04-14", "2015-05-01", "2015-09-17", "2015-09-25", "2015-10-02", 
        "2015-10-22", "2015-11-11", "2015-11-12", "2015-11-25", "2015-12-25",

        # 2016 Holidays
        "2016-01-26", "2016-03-07", "2016-03-24", "2016-03-25", "2016-04-14", 
        "2016-04-15", "2016-04-19", "2016-07-06", "2016-08-15", "2016-09-12", 
        "2016-10-11", "2016-11-01", "2016-11-14", "2016-12-12", "2016-12-13",

        # 2017 Holidays
        "2017-01-26", "2017-02-24", "2017-03-13", "2017-04-04", "2017-04-14", 
        "2017-05-01", "2017-06-26", "2017-08-15", "2017-08-25", "2017-10-02", 
        "2017-10-19", "2017-10-20", "2017-12-25",

        # 2018 Holidays
        "2018-01-26", "2018-02-13", "2018-03-02", "2018-03-29", "2018-03-30", 
        "2018-05-01", "2018-08-15", "2018-08-22", "2018-09-13", "2018-09-20", 
        "2018-10-02", "2018-10-18", "2018-11-07", "2018-11-08", "2018-11-23", 
        "2018-12-25",

        # 2019 Holidays
        "2019-03-04", "2019-03-21", "2019-04-17", "2019-04-19", "2019-05-01", 
        "2019-06-05", "2019-08-12", "2019-08-15", "2019-09-02", "2019-09-10", 
        "2019-10-02", "2019-10-08", "2019-10-28", "2019-11-12", "2019-12-25",

        # 2020 Holidays
        "2020-02-21", "2020-03-10", "2020-04-02", "2020-04-06", "2020-04-10", 
        "2020-04-14", "2020-05-01", "2020-05-25", "2020-10-02", "2020-11-16", 
        "2020-11-30", "2020-12-25",

        # 2021 Holidays
        "2021-01-26", "2021-03-11", "2021-03-29", "2021-04-02", "2021-04-14", 
        "2021-04-21", "2021-05-13", "2021-07-21", "2021-08-19", "2021-09-10", 
        "2021-10-15", "2021-11-04", "2021-11-05", "2021-11-19",

        # 2022 Holidays
        "2022-01-26", "2022-03-01", "2022-03-18", "2022-04-14", "2022-04-15", 
        "2022-05-03", "2022-08-09", "2022-08-15", "2022-08-31", "2022-10-05", 
        "2022-10-24", "2022-10-26", "2022-11-08",

        # 2023 Holidays
        "2023-01-26", "2023-03-07", "2023-03-30", "2023-04-04", "2023-04-07", 
        "2023-04-14", "2023-05-01", "2023-06-29", "2023-08-15", "2023-09-19", 
        "2023-10-02", "2023-10-24", "2023-11-14", "2023-11-27", "2023-12-25",

        # 2024 Holidays
        "2024-01-26", "2024-03-08", "2024-03-25", "2024-03-29", "2024-04-11", 
        "2024-04-17", "2024-05-01", "2024-06-17", "2024-07-17", "2024-08-15", 
        "2024-10-02", "2024-11-01", "2024-11-15", "2024-12-25",

        # 2025 Holidays (NSE standard tentative)
        "2025-01-26", "2025-03-14", "2025-03-31", "2025-04-10", "2025-04-14", 
        "2025-04-18", "2025-05-01", "2025-08-15", "2025-09-05", "2025-10-02", 
        "2025-10-23", "2025-11-05", "2025-12-25",
        
        # 2026 Holidays (NSE standard tentative)
        "2026-01-26", "2026-03-05", "2026-03-20", "2026-04-02", "2026-04-03", 
        "2026-04-14", "2026-05-01", "2026-08-15", "2026-10-02", "2026-10-22", 
        "2026-11-10", "2026-11-24", "2026-12-25",

        # Extra NSE holidays and market halts identified dynamically
        "2021-02-24", "2022-03-07", "2024-01-22", "2024-05-20", "2024-11-20",
        "2025-02-26", "2025-08-27", "2025-10-21", "2025-10-22", "2026-01-15",
        "2026-03-03", "2026-03-26", "2026-03-31", "2026-05-28", "2026-06-26"
    ]

    DEFAULT_SCORE_WEIGHTS = {
        "duplicate": 1.0,           # Points deducted per duplicate candle
        "missing": 0.5,             # Points deducted per missing candle
        "nan": 2.0,                 # Points deducted per row with any NaN/Inf/Null
        "ohlc": 5.0,                # Points deducted per candle with invalid OHLC relationship
        "timestamp_order": 10.0,    # Points deducted per reversed or unordered timestamp occurrence
        "timeframe_consistency": 5.0,# Points deducted per candle that does not fit on the time grid
        "weekend": 2.0,             # Points deducted per weekend candle
        "holiday": 2.0              # Points deducted per holiday candle
    }

    def __init__(self, config_path: Union[str, Path] = None):
        # Set base directory relative to this file
        self.base_dir = Path(__file__).resolve().parent.parent
        
        # Default Settings
        self.data_source: str = "parquet"  # "parquet", "duckdb", or "both"
        self.duckdb_path: Path = self.base_dir / "market_data" / "market_data.duckdb"
        self.parquet_dir: Path = self.base_dir / "market_data"
        self.timeframes: List[str] = ["15m", "4h"]
        self.symbols: Union[str, List[str]] = "ALL"  # "ALL" or list of symbol strings
        self.market_open: str = "09:15"
        self.market_close: str = "15:30"
        self.timezone: str = "Asia/Kolkata"
        self.allow_weekends: bool = False
        self.holidays: List[str] = self.DEFAULT_HOLIDAYS.copy()
        self.score_weights: Dict[str, float] = self.DEFAULT_SCORE_WEIGHTS.copy()
        self.output_dir: Path = self.base_dir / "market_data" / "reports"
        self.start_date: Union[str, None] = None
        self.end_date: Union[str, None] = None
        
        # Mapping from timeframes to DuckDB schema names
        self.duckdb_schema_mapping: Dict[str, str] = {
            "15m": "master_15m",
            "4h": "tf_4h"
        }
        
        # Mapping from timeframes to Parquet directory names
        self.parquet_dir_mapping: Dict[str, str] = {
            "15m": "master_15m"
        }

        if config_path:
            self.load_from_file(config_path)

    def load_from_file(self, config_path: Union[str, Path]):
        """Loads configuration from a JSON file and overrides defaults."""
        path = Path(config_path)
        if not path.exists():
            print(f"[Warning] Config file not found at {path}. Using default settings.")
            return

        try:
            with open(path, "r") as f:
                data = json.load(f)
                
            self.data_source = data.get("data_source", self.data_source)
            
            if "duckdb_path" in data:
                self.duckdb_path = Path(data["duckdb_path"]).resolve()
            if "parquet_dir" in data:
                self.parquet_dir = Path(data["parquet_dir"]).resolve()
            if "output_dir" in data:
                self.output_dir = Path(data["output_dir"]).resolve()
                
            self.timeframes = data.get("timeframes", self.timeframes)
            self.symbols = data.get("symbols", self.symbols)
            self.market_open = data.get("market_open", self.market_open)
            self.market_close = data.get("market_close", self.market_close)
            self.timezone = data.get("timezone", self.timezone)
            self.allow_weekends = data.get("allow_weekends", self.allow_weekends)
            self.start_date = data.get("start_date", self.start_date)
            self.end_date = data.get("end_date", self.end_date)
            
            # Load holidays if provided
            if "holidays" in data:
                holidays_input = data["holidays"]
                if isinstance(holidays_input, list):
                    self.holidays = holidays_input
                elif isinstance(holidays_input, str) and holidays_input.endswith((".csv", ".txt")):
                    self.holidays = self._load_holidays_from_file(Path(holidays_input))
            
            # Merge score weights
            if "score_weights" in data:
                self.score_weights.update(data["score_weights"])
                
            # Merge schema mapping
            if "duckdb_schema_mapping" in data:
                self.duckdb_schema_mapping.update(data["duckdb_schema_mapping"])
                
            # Merge parquet dir mapping
            if "parquet_dir_mapping" in data:
                self.parquet_dir_mapping.update(data["parquet_dir_mapping"])
                
        except Exception as e:
            print(f"[Error] Failed to parse config file: {e}. Using defaults.")

    def _load_holidays_from_file(self, file_path: Path) -> List[str]:
        """Helper to load holiday dates from a CSV or text file."""
        if not file_path.exists():
            # Try loading relative to base directory
            resolved_path = self.base_dir / file_path
            if resolved_path.exists():
                file_path = resolved_path
            else:
                print(f"[Warning] Holidays file not found: {file_path}. Using default holidays.")
                return self.DEFAULT_HOLIDAYS.copy()

        holidays = []
        try:
            with open(file_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    # Handle CSV format
                    if "," in line:
                        parts = line.split(",")
                        for p in parts:
                            p_clean = p.strip()
                            if self._is_valid_date_format(p_clean):
                                holidays.append(p_clean)
                    else:
                        if self._is_valid_date_format(line):
                            holidays.append(line)
            return holidays
        except Exception as e:
            print(f"[Warning] Failed to read holiday file {file_path}: {e}")
            return self.DEFAULT_HOLIDAYS.copy()

    @staticmethod
    def _is_valid_date_format(date_str: str) -> bool:
        """Simple format check for YYYY-MM-DD."""
        import re
        return bool(re.match(r"^\d{4}-\d{2}-\d{2}$", date_str))

    def get_duckdb_schema(self, timeframe: str) -> str:
        """Retrieves schema name for a given timeframe."""
        # Check mapping or default to tf_<timeframe>
        return self.duckdb_schema_mapping.get(timeframe, f"tf_{timeframe}")

    def get_parquet_subdir(self, timeframe: str) -> str:
        """Retrieves subdirectory name for a given timeframe."""
        return self.parquet_dir_mapping.get(timeframe, timeframe)
