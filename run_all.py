"""
RUN ALL PHASES: Execute Phases 0-4 in sequence.
Usage: python run_all.py
"""

import subprocess
import sys
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
python = os.path.join(base_dir, "rl_project", "Scripts", "python.exe")

phases = [
    ("Phase 0: Setup Test",        "phase0_setup_test.py"),
    ("Phase 1: Baseline RL",       "phase1_baseline_rl.py"),
    ("Phase 2: Failure Logging",   "phase2_failure_logging.py"),
    ("Phase 3: Failure Prediction","phase3_failure_prediction.py"),
    ("Phase 4: Policy Repair",     "phase4_policy_repair.py"),
]

for name, script in phases:
    print(f"\n{'#' * 60}")
    print(f"# {name}")
    print(f"{'#' * 60}\n")

    result = subprocess.run(
        [python, os.path.join(base_dir, script)],
        cwd=base_dir,
    )

    if result.returncode != 0:
        print(f"\n[ERROR] {name} failed with exit code {result.returncode}")
        sys.exit(1)

print("\n" + "#" * 60)
print("# ALL PHASES COMPLETE!")
print("#" * 60)
