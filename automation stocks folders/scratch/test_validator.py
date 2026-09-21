import os
import sys
import shutil
import unittest
import pandas as pd
import numpy as np
import duckdb
from pathlib import Path

# Add workspace directory to path
SCRATCH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRATCH_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_validator.config import ValidationConfig
from data_validator.calendar import generate_expected_timestamps
from data_validator.checks import (
    check_duplicates, check_missing, check_timestamp_order,
    check_timeframe_consistency, check_ohlc_validation,
    check_volume_validation, check_nan_validation,
    check_gap_analysis, check_weekends, check_holidays
)
from data_validator.engine import validate_stock_timeframe_data, cross_compare_datasets

class TestDataIntegrityValidator(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Create temp directory for testing
        cls.test_dir = SCRATCH_DIR / "test_data"
        cls.test_dir.mkdir(exist_ok=True)
        
        # Setup configs
        cls.config = ValidationConfig()
        cls.config.base_dir = cls.test_dir
        cls.config.parquet_dir = cls.test_dir / "parquet"
        cls.config.duckdb_path = cls.test_dir / "test_market_data.duckdb"
        cls.config.output_dir = cls.test_dir / "reports"
        cls.config.holidays = ["2025-01-01", "2025-01-26"]  # Injected holidays
        cls.config.allow_weekends = False
        cls.config.market_close = "10:30"
        
        # Build normal series (5 rows, 15m interval on a normal trading day 2025-01-02 Thursday)
        times = pd.date_range("2025-01-02 09:15:00", "2025-01-02 10:15:00", freq="15min")
        cls.df_normal = pd.DataFrame({
            "Open": [100.0, 101.0, 100.5, 102.0, 101.5],
            "High": [102.0, 103.0, 102.5, 103.0, 102.5],
            "Low": [99.5, 100.5, 99.8, 101.0, 100.8],
            "Close": [101.0, 100.5, 102.0, 101.5, 102.2],
            "Volume": [1000.0, 1200.0, 900.0, 1500.0, 1100.0]
        }, index=times)
        cls.df_normal.index.name = "Datetime"

    @classmethod
    def tearDownClass(cls):
        # Clean up testing data
        if cls.test_dir.exists():
            shutil.rmtree(cls.test_dir)

    def test_duplicate_candle_check(self):
        # Inject duplicate timestamp
        df = self.df_normal.copy()
        # Change second timestamp to match first
        idx = df.index.tolist()
        idx[1] = idx[0]
        df.index = pd.DatetimeIndex(idx)
        
        res = check_duplicates(df, "TEST", "15m")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["Number of duplicates"], 2)
        self.assertEqual(res[0]["Duplicate timestamp"], str(idx[0]))

    def test_missing_candle_check(self):
        # Drop third candle to create a missing gap
        df = self.df_normal.copy()
        df_dropped = df.drop(df.index[2])
        
        expected = generate_expected_timestamps(df.index.min(), df.index.max(), "15m", self.config)
        res = check_missing(df_dropped, "TEST", "15m", self.config, expected)
        
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["Missing timestamp"], str(df.index[2]))
        self.assertEqual(res[0]["Previous candle"], str(df.index[1]))
        self.assertEqual(res[0]["Next candle"], str(df.index[3]))

    def test_timestamp_order_check(self):
        # Inject reversed timestamp sequence
        df = self.df_normal.copy()
        idx = df.index.tolist()
        # Swap 3rd and 4th timestamps
        idx[2], idx[3] = idx[3], idx[2]
        df.index = pd.DatetimeIndex(idx)
        
        res = check_timestamp_order(df, "TEST", "15m")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["Error Type"], "Reversed Timestamp")

    def test_timeframe_consistency_check(self):
        # Inject invalid grid alignment (e.g. 09:22:00 for 15m)
        df = self.df_normal.copy()
        idx = df.index.tolist()
        idx[1] = idx[1].replace(minute=22)
        df.index = pd.DatetimeIndex(idx)
        
        res = check_timeframe_consistency(df, "TEST", "15m", self.config)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["Error Type"], "Incorrect Grid Alignment")

    def test_ohlc_validation(self):
        df = self.df_normal.copy()
        # High < Open
        df.loc[df.index[0], "High"] = 90.0
        # Low > Close
        df.loc[df.index[1], "Low"] = 110.0
        # Negative Open
        df.loc[df.index[2], "Open"] = -50.0
        
        res = check_ohlc_validation(df, "TEST", "15m")
        self.assertEqual(len(res), 3)
        self.assertTrue("High (90.0) < Open (100.0)" in res[0]["Error Details"])
        self.assertTrue("Low (110.0) > Close (100.5)" in res[1]["Error Details"])
        self.assertTrue("Non-positive price" in res[2]["Error Details"])

    def test_volume_validation(self):
        df = self.df_normal.copy()
        # Negative Volume
        df.loc[df.index[0], "Volume"] = -100.0
        # Infinite Volume
        df.loc[df.index[1], "Volume"] = np.inf
        # NaN Volume
        df.loc[df.index[2], "Volume"] = np.nan
        
        res = check_volume_validation(df, "TEST", "15m")
        self.assertEqual(len(res), 3)
        self.assertEqual(res[0]["Error Type"], "Negative Volume (-100.0)")
        self.assertEqual(res[1]["Error Type"], "Infinite Volume")
        self.assertEqual(res[2]["Error Type"], "NaN/Null Volume")

    def test_nan_validation(self):
        df = self.df_normal.copy()
        # NaN Close
        df.loc[df.index[0], "Close"] = np.nan
        # Inf High
        df.loc[df.index[1], "High"] = np.inf
        
        res = check_nan_validation(df, "TEST", "15m")
        self.assertEqual(len(res), 2)
        close_err = [r for r in res if r["Column"] == "Close"][0]
        high_err = [r for r in res if r["Column"] == "High"][0]
        self.assertEqual(close_err["Error Type"], "NaN/Null Value")
        self.assertEqual(high_err["Error Type"], "Infinite Value")

    def test_gap_analysis(self):
        df = self.df_normal.copy()
        # Force a gap by dropping index[2]
        df_gap = df.drop(df.index[2])
        
        res = check_gap_analysis(df_gap, "TEST", "15m", self.config)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["Expected gap (min)"], 15)
        self.assertEqual(res[0]["Actual gap (min)"], 30)

    def test_weekend_check(self):
        df = self.df_normal.copy()
        # Move timestamp to a Saturday (2025-01-04)
        idx = df.index.tolist()
        idx[0] = idx[0].replace(day=4)
        df.index = pd.DatetimeIndex(idx)
        
        res = check_weekends(df, "TEST", "15m", self.config)
        self.assertEqual(len(res), 1)
        self.assertTrue("Weekend" in res[0]["Error Type"])

    def test_holiday_check(self):
        df = self.df_normal.copy()
        # Move timestamp to New Year holiday (2025-01-01)
        idx = df.index.tolist()
        idx[0] = idx[0].replace(day=1)
        df.index = pd.DatetimeIndex(idx)
        
        res = check_holidays(df, "TEST", "15m", self.config)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["Error Type"], "Candle on Market Holiday")

    def test_engine_scoring_and_stats(self):
        # Run entire validation on a normal series
        res_ok = validate_stock_timeframe_data("TEST", "15m", self.df_normal, self.config)
        self.assertEqual(res_ok["score"], 100.0)
        self.assertEqual(res_ok["status"], "Excellent")
        self.assertEqual(res_ok["stats"]["Total Rows"], 5)
        self.assertEqual(res_ok["stats"]["Missing Candles"], 0)
        self.assertEqual(res_ok["stats"]["Duplicate Candles"], 0)
        
        # Run on a corrupted series with missing & duplicates
        df_corrupt = self.df_normal.copy()
        idx = df_corrupt.index.tolist()
        idx[1] = idx[0]  # Duplicate
        df_corrupt.index = pd.DatetimeIndex(idx)
        
        res_err = validate_stock_timeframe_data("TEST", "15m", df_corrupt, self.config)
        self.assertLess(res_err["score"], 100.0)
        self.assertTrue(res_err["stats"]["Duplicate Candles"] > 0 or res_err["stats"]["Missing Candles"] > 0)

    def test_cross_comparison(self):
        # DB and Parquet matching
        df_db = self.df_normal.copy()
        df_pq = self.df_normal.copy()
        
        comp_ok = cross_compare_datasets("TEST", "15m", df_db, df_pq)
        self.assertEqual(len(comp_ok), 0)
        
        # Mismatch in values
        df_pq.loc[df_pq.index[1], "Close"] = 999.0
        comp_val = cross_compare_datasets("TEST", "15m", df_db, df_pq)
        self.assertEqual(len(comp_val), 1)
        self.assertEqual(comp_val[0]["Mismatch Type"], "Value Mismatch")
        self.assertTrue("Close" in comp_val[0]["Details"])

if __name__ == "__main__":
    unittest.main()
