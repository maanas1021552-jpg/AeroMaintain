"""Benchmark RUL predictions from operating age on held-out FD001 engines."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import RAW_DIR, load_fd001

RESULTS_DIR = RAW_DIR.parents[1] / "results" / "phase2"
SEED = 42
NEAR_FAILURE_CYCLES = 30


def split_engines(engine_ids: pd.Index) -> pd.Series:
    """Assign complete trajectories to model fitting, validation, or policy backtesting."""
    shuffled = np.random.default_rng(SEED).permutation(engine_ids.unique().sort_values())
    fit, validation, policy = np.split(shuffled, [60, 80])
    return pd.Series(
        ["fit"] * len(fit) + ["validation"] * len(validation) + ["policy_holdout"] * len(policy),
        index=pd.Index(shuffled, name="engine_id"),
        name="split",
    ).sort_index()


def score_predictions(validation: pd.DataFrame, predictions: dict) -> pd.DataFrame:
    """Score predicted RUL on all rows and the final 30 cycles."""
    summary = []
    for model, prediction in predictions.items():
        error = prediction - validation["rul"]
        for cohort, rows in (
            ("all_cycles", validation),
            ("rul_0_to_30", validation.loc[validation["rul"].le(NEAR_FAILURE_CYCLES)]),
        ):
            cohort_error = error.loc[rows.index]
            summary.append({
                "model": model,
                "cohort": cohort,
                "engines": rows["engine_id"].nunique(),
                "rows": len(rows),
                "mae_cycles": cohort_error.abs().mean(),
                "rmse_cycles": np.sqrt(cohort_error.pow(2).mean()),
                "mean_error_cycles": cohort_error.mean(),
            })

    return pd.DataFrame(summary)


def benchmark(data_dir: Path, output_dir: Path) -> pd.DataFrame:
    train, _, _ = load_fd001(data_dir)
    membership = split_engines(pd.Index(train["engine_id"]))
    split = train["engine_id"].map(membership)
    fit = train.loc[split.eq("fit")]
    validation = train.loc[split.eq("validation")]
    lifetimes = fit.groupby("engine_id")["cycle"].max().to_numpy()

    # For a given age, estimate median life left among fitting engines that reached it.
    # Beyond the observed age range, fall back to zero and report the coverage gap.
    age_predictions = {}
    for cycle in validation["cycle"].unique():
        remaining = lifetimes[lifetimes >= cycle] - cycle
        age_predictions[cycle] = np.median(remaining) if remaining.size else 0.0

    predictions = {
        "constant_median": fit["rul"].median(),
        "age_only": validation["cycle"].map(age_predictions),
    }
    metrics = score_predictions(validation, predictions)
    output_dir.mkdir(parents=True, exist_ok=True)
    membership.to_csv(output_dir / "engine_splits.csv")
    metrics.to_csv(output_dir / "baseline_metrics.csv", index=False, float_format="%.4f")
    unsupported = validation["cycle"].gt(lifetimes.max()).sum()
    print(f"Validation cycles above the oldest fitting engine: {unsupported}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    print(benchmark(args.data_dir, args.output_dir).to_string(index=False))
