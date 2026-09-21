# NIFTY Quantitative Research & Strategy Engine (Clean Package)

This package is a clean, lightweight clone of the entire `volume testing` workspace.

### Excluded Files (Heavy & Storage Intensive):
1. **All Parquet Files (`*.parquet`)**: Completely removed.
2. **Heavy Discovery Dumps (> 5 MB)**:
   - `DISCOVERY_ALL_STRATEGIES.csv` (133 MB)
   - `DEPTH_5_RESULTS.csv` (81 MB)
   - `DEPTH_4_RESULTS.csv` (37 MB)
   - `DEPTH_3_RESULTS.csv` (12 MB)
   - `NIFTY_ALL_RESULTS.csv` (13 MB)
3. **Heavy Resampled Files (> 5 MB)**: Extra-large raw resampled data files.
4. **Temporary Artifacts**: `__pycache__`, `.pytest_cache`, `.git` caches.

### Included & Preserved (100% Functional Code & Setups):
1. **All Python Engines & Scripts**:
   - `vwap_volume_discovery.py` (Fresh VWAP + Volume multi-depth discovery engine from 03/11/2025)
   - `discovery_engine.py` (Combinatorial 1-5 depth engine)
   - `test_pine_matched_engine.py` (TradingView bar-path matched execution engine)
   - `test_pure_20m_backtest.py` (Pure 20M candle backtester)
   - `test_nov2025_backtest.py` (Clean volume period tester)
   - `signal_rules.py`, `indicators.py`, `backtest_fast.py`, `config.py`, `data_loader.py`
2. **`Ta-lib universal backtest - Code Only`**:
   - Complete TA-Lib indicator registries, feature store, simulation core, metrics, and live strategy templates.
3. **Pine Script v6 Code**:
   - Fully compliant TradingView Pine Script v6 code for live deployment.
4. **Lightweight Trade Logs & Reports**:
   - `OBV_MFI_20M_TRADE_LIST.csv`
   - `OBV_MFI_20M_PURE_TRADE_LIST.csv`
   - `OBV_MFI_20M_POST_NOV2025_TRADE_LIST.csv`
   - `TRADINGVIEW_EXACT_MATCH_TRADES.csv`
   - `DEPTH_1_RESULTS.csv`, `DEPTH_2_RESULTS.csv`, and all summary reports.
