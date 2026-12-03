"""Stress-test frozen policies with paired arrival, duration, and cost scenarios."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .capacity_replay import POLICIES, dispatch
from .data_loader import RAW_DIR, load_fd001
from .evaluate_holdouts import QUEUE_THRESHOLD, RESULTS_DIR, policy_splits
from .failure_risk import RISK_MODEL_PATH, predict_failure_risk
from .maintenance_cost import MaintenanceCosts
from .predict_rul import MODEL_PATH, predict_rul
from .scheduler import SCHEDULER, forecast_from_reference, replay_schedule
from .simulation import summarize

SEED = 2026
ARRIVAL_WINDOWS = (0, 30, 90)
BAYS = (2, 4)
REPLICATES = 8


def with_arrivals(rows: pd.DataFrame, offsets: pd.Series) -> pd.DataFrame:
    """Add a shared clock while retaining each engine's actual operating age."""
    delay = rows["engine_id"].map(offsets)
    if not np.isfinite(delay).all() or delay.lt(0).any() or delay.mod(1).ne(0).any():
        raise ValueError("Each engine needs a nonnegative integer arrival offset")
    return rows.assign(fleet_cycle=rows["cycle"] + delay.astype(int))


def compare(
    data_dir: Path, model_path: Path, risk_path: Path, output: Path,
) -> pd.DataFrame:
    train, _, _ = load_fd001(data_dir)
    reference, holdout = policy_splits(train)
    model = joblib.load(model_path)
    calibrator = joblib.load(risk_path)
    point = predict_rul(model, holdout.loc[holdout["rul"].gt(0)])
    reference_point = predict_rul(model, reference)
    risk = predict_failure_risk(calibrator, point)
    engine_ids = pd.Index(sorted(holdout["engine_id"].unique()), name="engine_id")
    rng = np.random.default_rng(SEED)
    runs = []
    arrivals = []
    for replicate in range(1, REPLICATES + 1):
        duration = int(rng.integers(6, 16))
        costs = MaintenanceCosts(disruption=int(rng.integers(0, 61)) * 1000,
                                 unused_life_per_cycle=int(rng.integers(250, 1001)))
        forecasts = forecast_from_reference(point, reference_point, reference["rul"], costs)
        # Reuse each draw across arrival windows so only the offsets change between them.
        arrival_quantiles = rng.random(len(engine_ids))
        for window in ARRIVAL_WINDOWS:
            offsets = pd.Series((arrival_quantiles * (window + 1)).astype(int), index=engine_ids)
            rows = with_arrivals(holdout, offsets)
            arrivals.append(offsets.rename("offset").reset_index().assign(
                replicate=replicate, arrival_window=window
            ))
            for bays in BAYS:
                queues = [
                    dispatch(rows, risk, bays, duration, QUEUE_THRESHOLD, rule)[0]
                    for rule in POLICIES
                ]
                schedule = replay_schedule(rows, risk, forecasts, bays, duration)
                events = pd.concat([*queues, schedule], ignore_index=True)
                runs.append(summarize(events, costs).assign(
                    replicate=replicate, arrival_window=window, bays=bays,
                    duration=duration, disruption=costs.disruption,
                    unused_life_per_cycle=costs.unused_life_per_cycle,
                ))

    outcomes = pd.concat(runs, ignore_index=True)
    scenario = ["arrival_window", "bays", "replicate"]
    is_lookahead = outcomes["policy"].eq(SCHEDULER)
    comparisons = ["mean_cost", "unplanned_failures"]
    paired = outcomes.loc[~is_lookahead, [*scenario, "policy", *comparisons]].merge(
        outcomes.loc[is_lookahead, [*scenario, *comparisons]],
        on=scenario, suffixes=("_queue", "_lookahead"), validate="many_to_one",
    )
    paired = paired.assign(
        cost_delta=paired["mean_cost_lookahead"] - paired["mean_cost_queue"],
        failure_delta=paired["unplanned_failures_lookahead"] - paired["unplanned_failures_queue"],
    )[[*scenario, "policy", "cost_delta", "failure_delta"]]
    summary = paired.assign(
        cheaper=paired["cost_delta"].lt(0),
        more_failures=paired["failure_delta"].gt(0),
    ).groupby(["arrival_window", "bays", "policy"], sort=True).agg(
        runs=("cost_delta", "size"),
        median_cost_delta=("cost_delta", "median"),
        min_cost_delta=("cost_delta", "min"),
        max_cost_delta=("cost_delta", "max"),
        cheaper_runs=("cheaper", "sum"),
        more_failure_runs=("more_failures", "sum"),
    ).reset_index()

    output.mkdir(parents=True, exist_ok=True)
    outcomes.to_csv(output / "stress_outcomes.csv", index=False, float_format="%.2f")
    paired.to_csv(output / "stress_deltas.csv", index=False, float_format="%.2f")
    summary.to_csv(output / "stress_summary.csv", index=False, float_format="%.2f")
    pd.concat(arrivals, ignore_index=True).to_csv(output / "stress_arrivals.csv", index=False)
    plot_comparison(paired, output / "stress_comparison.png")
    return summary


def plot_comparison(paired: pd.DataFrame, path: Path) -> None:
    fig = Figure(figsize=(8.6, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharey=True)
    for bays, ax in zip(BAYS, axes):
        points = paired.loc[paired["bays"].eq(bays) & paired["policy"].eq("highest_risk")]
        for window, group in points.groupby("arrival_window"):
            ax.scatter(np.arange(len(group)) * 1.7 + window - 6, group["cost_delta"] / 1000,
                       color="#23647d", s=23, alpha=0.85)
            ax.hlines(group["cost_delta"].median() / 1000, window - 8, window + 8,
                      color="#b34f25", lw=2)
        ax.axhline(0, color="#616b75", ls="--", lw=1)
        ax.set(title=f"{bays} service bays", xlabel="Maximum arrival offset (cycles)",
               xticks=ARRIVAL_WINDOWS)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    axes[0].set_ylabel("Lookahead minus highest-risk cost ($k/engine)")
    fig.suptitle("Policy sensitivity across 24 paired holdout scenarios")
    fig.savefig(path, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--risk-path", type=Path, default=RISK_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    print(compare(args.data_dir, args.model_path, args.risk_path, args.output_dir).to_string(index=False))
