"""run_all.py — Entry point. Just run this file.

Usage:
    python run_all.py

Outputs to: d:\\volume testing\\nifty_momentum_model\\reports\\
  - NIFTY_BACKTEST_ALL_COMBINATIONS.xlsx  (multi-sheet)
  - NIFTY_ALL_RESULTS.csv                 (all combinations)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sweep import run_all_sweeps

if __name__ == "__main__":
    run_all_sweeps(save=True)
