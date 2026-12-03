"""Evaluate the frozen FD001 predictors and policies on their reserved splits."""

import argparse
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, root_mean_squared_error

from .benchmark_rul import NEAR_FAILURE_CYCLES, split_engines
from .capacity_replay import POLICIES, dispatch
from .data_loader import RAW_DIR, load_fd001
from .failure_risk import HORIZON, RISK_MODEL_PATH, predict_failure_risk
from .maintenance_cost import MaintenanceCosts
from .predict_rul import MODEL_PATH, predict_rul
from .scheduler import GUARDED_SCHEDULER, ServiceRiskLimit, forecast_from_reference, replay_schedule
from .simulation import replay, summarize

RESULTS_DIR = RAW_DIR.parents[1] / "results" / "evaluation"
CAPACITIES = (1, 2, 4)
SERVICE_DURATION = 10
QUEUE_THRESHOLD = 0.5
FIXED_AGE = 180


def score_endpoints(
    test: pd.DataFrame, labels: pd.Series, model, calibrator, development_rate: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score just the final observed cycle per official test engine."""
    endpoints = test.sort_values("cycle").drop_duplicates("engine_id", keep="last")
    endpoints = endpoints.set_index("engine_id").sort_index()
    predicted = predict_rul(model, endpoints)
    actual = labels.loc[endpoints.index]
    risk = predict_failure_risk(calibrator, predicted)
    observations = pd.DataFrame({
        "actual_rul": actual, "predicted_rul": predicted, "risk_20_cycles": risk,
    })
    operating = actual.gt(0)
    events = actual.loc[operating].le(HORIZON)
    probability = risk.loc[operating]
    reference = np.full(len(events), development_rate)
    metrics = pd.DataFrame([
        {"metric": "rul_mae", "value": mean_absolute_error(actual, predicted), "engines": len(actual)},
        {"metric": "rul_rmse", "value": root_mean_squared_error(actual, predicted), "engines": len(actual)},
        {"metric": "near_failure_mae",
         "value": mean_absolute_error(actual[actual.le(NEAR_FAILURE_CYCLES)],
                                      predicted[actual.le(NEAR_FAILURE_CYCLES)]),
         "engines": int(actual.le(NEAR_FAILURE_CYCLES).sum())},
        {"metric": "risk_brier", "value": brier_score_loss(events, probability), "engines": len(events)},
        {"metric": "reference_brier", "value": brier_score_loss(events, reference), "engines": len(events)},
        {"metric": "risk_log_loss", "value": log_loss(events, probability), "engines": len(events)},
        {"metric": "mean_risk", "value": probability.mean(), "engines": len(events)},
        {"metric": "observed_event_rate", "value": events.mean(), "engines": len(events)},
    ])
    return metrics, observations


def score_policies(
    rows: pd.DataFrame, risk: pd.Series, costs_by_start: pd.DataFrame,
    *, capacities=CAPACITIES, duration: int = SERVICE_DURATION,
    threshold: float = QUEUE_THRESHOLD, costs: MaintenanceCosts = MaintenanceCosts(),
    service_limit: Optional[ServiceRiskLimit] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_to_failure = replay(rows, {"run_to_failure": pd.Series(False, index=rows.index)})
    fixed_age_due = rows["cycle"].ge(FIXED_AGE).astype(float)
    scenarios = []
    exception_cycles = {}
    for bays in capacities:
        fixed_age, _ = dispatch(rows, fixed_age_due, bays, duration, .5, "first_come")
        fixed_age["policy"] = "fixed_age"
        queues = [
            dispatch(rows, risk, bays, duration, threshold, rule)[0]
            for rule in POLICIES
        ]
        schedules = [replay_schedule(rows, risk, costs_by_start, bays, duration)]
        if service_limit is not None:
            guarded = replay_schedule(
                rows, risk, costs_by_start, bays, duration, service_limit=service_limit,
            )
            exception_cycles[bays] = guarded.attrs["planning_cycles_with_exceptions"]
            schedules.append(guarded)
        scenarios.append(pd.concat([run_to_failure, fixed_age, *queues, *schedules], ignore_index=True)
                         .assign(bays=bays))
    events = pd.concat(scenarios, ignore_index=True)
    summary = pd.concat([
        summarize(run, costs).assign(bays=bays, duration=duration)
        for bays, run in events.groupby("bays")
    ], ignore_index=True)
    if service_limit is not None:
        summary["planning_cycles_with_exceptions"] = (
            summary["bays"].map(exception_cycles).where(summary["policy"].eq(GUARDED_SCHEDULER))
        )
    return summary, events


def plot_policies(metrics: pd.DataFrame, output: Path) -> None:
    fig = Figure(figsize=(9, 4.8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    for policy, points in metrics.groupby("policy", sort=False):
        label = policy.replace("_", " ").capitalize()
        axes[0].plot(points["bays"], points["unplanned_failures"], "o-", label=label)
        axes[1].plot(points["bays"], points["mean_cost"] / 1000, "o-", label=label)
    for ax, ylabel in zip(axes, ["Unplanned failures", "Mean cost per engine ($ thousands)"]):
        ax.set(xlabel="Service bays", ylabel=ylabel, xticks=CAPACITIES)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    axes[1].legend(frameon=False)
    fig.suptitle("Maintenance policies · 20 reserved FD001 engines")
    fig.savefig(output, dpi=180)


def policy_splits(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate pre-failure development references from complete policy holdout runs."""
    membership = split_engines(pd.Index(train["engine_id"]))
    split = train["engine_id"].map(membership)
    reference = train.loc[split.eq("validation") & train["rul"].gt(0)]
    holdout = train.loc[split.eq("policy_holdout")]
    return reference, holdout


def evaluate(data_dir: Path, model_path: Path, risk_path: Path,
             output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test, labels = load_fd001(data_dir)
    reference, holdout = policy_splits(train)
    operating = holdout.loc[holdout["rul"].gt(0)]

    model = joblib.load(model_path)
    calibrator = joblib.load(risk_path)
    development_rate = reference["rul"].le(HORIZON).mean()
    endpoint_metrics, endpoint_predictions = score_endpoints(
        test, labels, model, calibrator, development_rate
    )
    predictions = predict_rul(model, operating)
    risk = predict_failure_risk(calibrator, predictions)
    forecasts = forecast_from_reference(
        predictions, predict_rul(model, reference), reference["rul"], MaintenanceCosts()
    )
    policy_metrics, policy_events = score_policies(holdout, risk, forecasts)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame, include_index in [
        ("endpoint_metrics", endpoint_metrics, False),
        ("endpoint_predictions", endpoint_predictions, True),
        ("policy_metrics", policy_metrics, False),
        ("policy_events", policy_events, False),
    ]:
        frame.to_csv(output_dir / f"{name}.csv", index=include_index, float_format="%.6f")
    plot_policies(policy_metrics, output_dir / "holdout_policies.png")
    return endpoint_metrics, policy_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--risk-path", type=Path, default=RISK_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    endpoints, policies = evaluate(args.data_dir, args.model_path, args.risk_path, args.output_dir)
    print(endpoints.to_string(index=False))
    print(policies.to_string(index=False))
