"""main.py - orchestrator for the full NIFTY ATM straddle research pipeline.

Usage:
    python main.py            # run everything, resuming cached stages
    python main.py --force    # rebuild caches too
"""
import logging
import sys
import subprocess
from pathlib import Path

from config import LOG_DIR, OUTPUT_DIR

STEPS = [
    ("01_data_discovery.py", "data discovery"),
    ("02_data_cleaning.py", "CSV -> parquet conversion"),
    ("03_expiry_calendar.py", "expiry calendar"),
    ("04_atm_straddle_builder.py", "straddle builder"),
    ("05_daily_analytics.py", "daily analytics"),
    ("06_decay_probability.py", "decay/expansion probabilities"),
    ("07_expiry_analysis.py", "time-based / expiry / buckets"),
    ("08_directional_analysis.py", "directional analysis"),
    ("11_validation.py", "validation"),
    ("10_excel_export.py", "excel + csv export"),
    ("09_dashboard_generator.py", "html dashboard"),
    ("12_final_report.py", "final research report"),
]


def main():
    force = "--force" in sys.argv
    logging.basicConfig(level=logging.INFO,
                        handlers=[logging.FileHandler(LOG_DIR / "main.log", mode="w"),
                                  logging.StreamHandler()])
    log = logging.getLogger("main")
    here = Path(__file__).parent
    for script, desc in STEPS:
        log.info("=== %s ===", desc)
        cmd = [sys.executable, str(here / script)] + (["--force"] if force and script == "02_data_cleaning.py" else [])
        r = subprocess.run(cmd, cwd=here)
        if r.returncode != 0:
            log.error("step failed: %s (exit %d)", script, r.returncode)
            sys.exit(r.returncode)
    log.info("pipeline complete. Outputs in %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
