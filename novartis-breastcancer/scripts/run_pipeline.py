"""Master End-to-End Pipeline Runner — Novartis Breast Cancer Survival Prediction.

Executes the complete Python pipeline converted from all project notebooks:
  01_eda.py                 (01_dataset_understanding + 02_eda)
  02_preprocess_and_fe.py   (03_preprocessing + 04_feature_engineering)
  03_baseline_models.py     (08_baseline_models)
  04_model_evaluation.py    (06_model_evaluation)
  05_tune_and_interpret.py  (09_model_tuning_and_interpretation; optional --run-tuning)
  06_predict_and_submit.py  (07_kaggle_submit)

Usage:
  python scripts/run_pipeline.py                 # Fast: verifies processed & reuses saved tuning results
  python scripts/run_pipeline.py --run-tuning    # Full: also re-runs Repeated 5x5 CV hyperparameter tuning
  python scripts/run_pipeline.py --write-processed  # Also regenerates data/processed/*.csv from data/raw/
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n{'=' * 72}\n>>> {label}\n{'=' * 72}")
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    print(f"<<< Finished {label} in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full end-to-end breast cancer survival pipeline.")
    parser.add_argument("--run-tuning", action="store_true", help="Re-run Repeated 5x5 CV tuning (slow, ~10 min).")
    parser.add_argument("--write-processed", action="store_true", help="Regenerate data/processed/*.csv from data/raw/.")
    args = parser.parse_args()

    py = sys.executable
    steps = [
        ("Stage 01: EDA", [py, str(SCRIPTS / "01_eda.py")]),
        (
            "Stage 02: Preprocessing & Feature Engineering",
            [py, str(SCRIPTS / "02_preprocess_and_fe.py")] + (["--write"] if args.write_processed else []),
        ),
        ("Stage 03: Baseline Survival Models", [py, str(SCRIPTS / "03_baseline_models.py")]),
        ("Stage 04: Comprehensive Baseline Evaluation", [py, str(SCRIPTS / "04_model_evaluation.py")]),
        (
            "Stage 05: Tuning Comparison & Interpretation",
            [py, str(SCRIPTS / "05_tune_and_interpret.py")] + (["--run-tuning"] if args.run_tuning else []),
        ),
        ("Stage 06: Final Inference & Submission Validation", [py, str(SCRIPTS / "06_predict_and_submit.py")]),
    ]

    t_start = time.perf_counter()
    for label, cmd in steps:
        run_step(label, cmd)
    print(f"\n{'=' * 72}\nALL 6 PIPELINE STAGES COMPLETED SUCCESSFULLY in {time.perf_counter() - t_start:.1f}s!\n{'=' * 72}")


if __name__ == "__main__":
    main()
