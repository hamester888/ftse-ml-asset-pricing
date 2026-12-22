"""
run_all.py — rebuild every result from the raw data with one command.

Runs each step in order, stops at the first error, and prints how long
each step took. Total: about 40 minutes.

Not included: step00_download_prices.py and check_yahoo.py. They were a
one-off cross-check against Yahoo Finance; their findings are already in
config.py (CORPORATE_ACTION_MONTHS).

Run from the project folder:   python src/run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent

STEPS = [
    "step01_clean_panel.py",       # one row per firm-month, returns
    "step02_build_features.py",    # 16 characteristics, no look-ahead
    "step02b_macro.py",            # macro data at publication dates
    "step03_prepare.py",           # rank within month, attach macro
    "step04_models.py",            # linear models and trees (~15 min)
    "step04b_neural_nets.py",      # NN1-NN3, base seed (~3 min)
    "step05_evaluate.py",          # quick scores of all forecasts
    "step06_nn_seeds.py",          # NN robustness across seeds (~14 min)
    "step07_importance.py",        # variable importance and figure
    "step08_final_tables.py",      # paper tables and figure
    "step09_latex_tables.py",      # LaTeX versions of the tables, in paper/tables
]


def main():
    start = time.time()
    for step in STEPS:
        print(f"\n{'=' * 70}\n>>> {step}\n{'=' * 70}", flush=True)
        t0 = time.time()
        # sys.executable = the Python of the active environment (ftse)
        result = subprocess.run([sys.executable, str(SRC / step)], cwd=SRC.parent)
        if result.returncode != 0:
            sys.exit(f"\nStopped: {step} failed (exit code {result.returncode}).")
        print(f"<<< {step} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"\nAll steps finished in {(time.time() - start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
