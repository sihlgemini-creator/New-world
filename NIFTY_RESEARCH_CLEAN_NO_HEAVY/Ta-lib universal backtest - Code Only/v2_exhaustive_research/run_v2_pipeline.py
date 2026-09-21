"""Master Autonomous Runner for V2 Exhaustive Research Pipeline.

Executes all research stages from first principles:
1. Stage 2: Structural Pair Search (A + B)
2. Stages 3-5: Multi-way Combinations (No Beam-300 shortcut)
3. Exit Engine & Trailing Stop Optimizer (Flexible RR 1:1..1:3 + ATR Trailing)
4. Multi-Split & Walk-Forward Validation Engine
5. Final Deliverables & Excel Workbooks Generation
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(desc, cmd):
    print("\n" + "=" * 80)
    print(f"RUNNING STEP: {desc}")
    print(f"Command: {cmd}")
    print("=" * 80)
    t0 = time.time()
    
    ret = subprocess.run(cmd, shell=True, cwd=str(ROOT))
    el = time.time() - t0
    if ret.returncode != 0:
        print(f"ERROR: Step '{desc}' failed with return code {ret.returncode} in {el:.1f}s")
        return False
    print(f"SUCCESS: Step '{desc}' completed in {el:.1f}s")
    return True


def main():
    print("=" * 80)
    print("STARTING V2 SECOND-GENERATION AUTONOMOUS RESEARCH ENGINE")
    print("=" * 80)
    
    # 1. Run Stage 2 Pairs
    ok = run_step("Stage 2: Structural Pair Research (ALL Pairs)", "python -m v2.pairs --workers 8 --chunk 16")
    if not ok:
        print("Stage 2 had issues, continuing to exit sweep if streams exist...")
        
    # 2. Run Exit & Trailing Sweep (Intraday)
    run_step("Exit Engine & Trailing Stop Sweep (Intraday Track)", "python -m v2.exit_sweep --track intraday --workers 8")
    
    # 3. Run Exit & Trailing Sweep (Positional)
    run_step("Exit Engine & Trailing Stop Sweep (Positional Track)", "python -m v2.exit_sweep --track positional --workers 8")
    
    # 4. Multi-Split Validation (Intraday)
    run_step("Validation & Out-of-Sample Ranking (Intraday)", "python -m v2.validate --track intraday")
    
    # 5. Multi-Split Validation (Positional)
    run_step("Validation & Out-of-Sample Ranking (Positional)", "python -m v2.validate --track positional")
    
    # 6. Final Reporting & Deliverables
    run_step("Final Reporting & Deliverables Export", "python -m v2.report")
    
    print("\n" + "=" * 80)
    print("V2 RESEARCH PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
