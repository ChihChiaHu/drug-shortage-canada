"""Run the whole project pipeline in order.

Usage:
    python run_all.py            # steps 2 to 4 and all analyses (uses data/raw)
    python run_all.py --pull     # also download fresh data from the API first (step 1)
    python run_all.py --only rq1 # run one analysis (names listed in ANALYSES)

All scripts run inside data/work (not tracked by git). Raw inputs are copied there
from data/raw once; final processed tables are copied back to data/processed and
result files to results/.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
WORK = ROOT / "data" / "work"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

RAW_INPUTS = ["shortages_all.csv", "formulary-coverage-data-tool-data-table-en.xlsx", "dpd"]
PIPELINE = [
    ("dpd_match", "src/pipeline/step2_dpd_match.py"),
    ("clean_and_eda", "src/pipeline/step3_clean_and_eda.py"),
    ("model_data", "src/pipeline/step4_build_model_data.py"),
]
ANALYSES = [
    ("effect_sizes", "src/analysis/effect_sizes.py"),
    ("foundational_eda", "src/analysis/foundational_eda.py"),
    ("trends_rates_target", "src/analysis/trends_rates_target.py"),
    ("alternatives_long_text", "src/analysis/alternatives_long_text.py"),
    ("fig_day90_target", "src/analysis/fig_day90_target.py"),
    ("rq1", "src/analysis/rq1_survival.py"),
    ("rq2", "src/analysis/rq2_classification.py"),
    ("rq3", "src/analysis/rq3_clustering.py"),
    ("rq4", "src/analysis/rq4_text.py"),
    ("dashboard", "src/dashboard/build_dashboard_data.py"),
]
TO_PROCESSED = ["shortages_clean.csv", "model_data.csv", "shortage_rate_by_atc.csv"]
ANNOTATIONS = ["annotation_annotator_1.xlsx", "annotation_annotator_2.xlsx", "rq4_consensus.xlsx"]


def run(name: str, script: str) -> None:
    """Run one script inside data/work and stop the pipeline if it fails."""
    t0 = time.time()
    print(f"\n=== {name} ===", flush=True)
    res = subprocess.run([sys.executable, str(ROOT / script)], cwd=WORK, env={"MPLBACKEND": "Agg", **__import__("os").environ})
    if res.returncode != 0:
        sys.exit(f"Step '{name}' failed (exit code {res.returncode}). Fix it before running later steps.")
    print(f"=== {name} done in {time.time() - t0:.0f}s ===", flush=True)


def prepare_work(pull: bool) -> None:
    """Copy raw inputs and annotation files into data/work."""
    WORK.mkdir(parents=True, exist_ok=True)
    for item in RAW_INPUTS:
        src, dst = RAW / item, WORK / item
        if item == "shortages_all.csv" and pull:
            continue  # step 1 downloads it
        if not src.exists():
            sys.exit(f"Missing input: {src}. See data/README.md for how to get it.")
        if not dst.exists():
            (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)
    for f in ANNOTATIONS:
        if (PROCESSED / f).exists():
            shutil.copy2(PROCESSED / f, WORK / f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pull", action="store_true", help="download fresh data from the API first")
    ap.add_argument("--only", help="run a single analysis by name")
    args = ap.parse_args()
    prepare_work(args.pull)
    if args.only:
        steps = [s for s in ANALYSES + PIPELINE if s[0] == args.only]
        if not steps:
            sys.exit(f"Unknown step '{args.only}'. Choose from: {[s[0] for s in PIPELINE + ANALYSES]}")
    else:
        steps = ([("pull", "src/pipeline/step1_pull_shortages_api.py")] if args.pull else []) + PIPELINE + ANALYSES
    for name, script in steps:
        run(name, script)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    for f in TO_PROCESSED:
        if (WORK / f).exists():
            shutil.copy2(WORK / f, PROCESSED / f)
    for f in WORK.glob("rq*_results.txt"):
        shutil.copy2(f, RESULTS / f.name)
    print("\nDone. Processed tables in data/processed, results in results/, figures in data/work.")


if __name__ == "__main__":
    main()
