"""Run the full imputation grid and cache the results (≈20 min, KNN dominates).

Usage:
    uv run python scripts/run_imputation_experiment.py [--seeds 10]

Writes reports/imputation/results.csv (one row per mechanism × rate × seed × method ×
target) and summary.csv (mean ± SD over seeds). Notebook 04 reads these files.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from tvest.estimate import load_analysis
from tvest.impute import run_imputation_experiment, summarise

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "imputation"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_analysis(ROOT / "data" / "processed", with_replicates=False)
    t0 = time.time()
    res = run_imputation_experiment(df, seeds=range(args.seeds))
    res.to_csv(OUT / "results.csv", index=False)
    summarise(res).to_csv(OUT / "summary.csv", index=False)
    print(f"{len(res)} rows in {(time.time() - t0) / 60:.1f} min → {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
