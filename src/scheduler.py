"""Reserve maintenance bays with a rolling expected-cost optimizer."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Optional

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.model_selection import GroupKFold

from .capacity_replay import POLICIES, RESULTS_DIR, dispatch
from .data_loader import RAW_DIR
from .failure_risk import HORIZON, cross_fit
from .maintenance_cost import MaintenanceCosts
from .predict_rul import MODEL_PATH
from .simulation import development_predictions, summarize

REPLAN_INTERVAL = 5
NEIGHBORS = 150
SCHEDULER = "lookahead"
GUARDED_SCHEDULER = "risk_limited"
DEFAULT_RISK_LIMIT = 0.10


@dataclass(frozen=True)
class ServiceRiskLimit:
    by_delay: pd.DataFrame
    maximum: float

    def __post_init__(self) -> None:
        if not 0 <= self.maximum <= 1:
            raise ValueError("The service-date risk limit must be between 0 and 1")


def forecast_from_reference(
    predictions: pd.Series, reference_predictions: pd.Series, reference_rul: pd.Series,
    costs: MaintenanceCosts,
) -> pd.DataFrame:
    """Forecast each day using observed outcomes near the input point prediction."""
    return service_forecasts(predictions, reference_predictions, reference_rul, costs)[0]


def service_forecasts(
    predictions: pd.Series, reference_predictions: pd.Series, reference_rul: pd.Series,
    costs: MaintenanceCosts,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate cost and cumulative failure probability for each service delay."""
    delays = np.arange(HORIZON + 1)
    forecasts = np.empty((len(predictions), len(delays)))
    failure_risk = np.empty_like(forecasts)
    truth = reference_rul.loc[reference_predictions.index].to_numpy()
    point = reference_predictions.to_numpy()
    failure_cost = costs.realized(True, 0)
    for row, prediction in enumerate(predictions):
        nearest = np.argsort(np.abs(point - prediction), kind="stable")[:NEIGHBORS]
        remaining = truth[nearest, None] - delays
        # Each historical outcome contributes either a planned or a failure cost.
        failed = remaining <= 0
        estimated = np.where(failed, failure_cost,
                             costs.planned_service + costs.unused_life_per_cycle * remaining)
        forecasts[row] = estimated.mean(axis=0)
        failure_risk[row] = failed.mean(axis=0)
    return (pd.DataFrame(forecasts, index=predictions.index, columns=delays),
            pd.DataFrame(failure_risk, index=predictions.index, columns=delays))


def cost_forecasts(operating: pd.DataFrame, point_rul: pd.Series,
                   costs: MaintenanceCosts) -> pd.DataFrame:
    """Forecast development costs out of fold with entire engines kept together."""
    forecasts = pd.DataFrame(index=operating.index, columns=range(HORIZON + 1), dtype=float)
    folds = GroupKFold(n_splits=5)
    for fit, held in folds.split(point_rul, groups=operating["engine_id"]):
        held_predictions = point_rul.iloc[held]
        forecasts.loc[held_predictions.index] = forecast_from_reference(
            held_predictions, point_rul.iloc[fit], operating["rul"], costs
        )
    return forecasts


def reserve(savings: np.ndarray, available: np.ndarray, duration: int) -> list[tuple[int, int]]:
    """Maximize savings over deferring every job, given bay availability per cycle."""
    engines, starts = np.nonzero(savings > 0)
    if not len(engines):
        return []

    columns = np.arange(len(engines))
    one_job = np.zeros((len(savings), len(columns)))
    one_job[engines, columns] = 1
    cycles = np.arange(len(available))[:, None]
    occupancy = (starts <= cycles) & (cycles < starts + duration)
    constraints = LinearConstraint(
        np.vstack([one_job, occupancy]), 0, np.r_[np.ones(len(savings)), available]
    )
    result = milp(
        -savings[engines, starts], integrality=np.ones(len(columns)),
        bounds=Bounds(0, 1), constraints=constraints,
    )
    if not result.success:
        raise RuntimeError(f"Bay reservation failed: {result.message}")
    return [(int(engines[i]), int(starts[i])) for i in np.flatnonzero(result.x > 0.5)]


def reliability_savings(savings: np.ndarray, delay_risk: np.ndarray, limit: float) -> np.ndarray:
    """Score starts by violations avoided first, then by cost savings."""
    over_limit = (delay_risk > limit).astype(int)
    violations_avoided = over_limit[:, [-1]] - over_limit[:, :-1]
    # Include deferral (zero savings) in the range of possible fleet cost differences.
    cost_range = (np.maximum(savings.max(axis=1), 0) - np.minimum(savings.min(axis=1), 0)).sum()
    return savings + (2 * cost_range + 1) * violations_avoided


def replay_schedule(rows: pd.DataFrame, risk: pd.Series, forecasts: pd.DataFrame,
                    bays: int, duration: int, *,
                    service_limit: Optional[ServiceRiskLimit] = None) -> pd.DataFrame:
    """Refresh reservations every five cycles and execute their committed starts."""
    if bays < 1 or duration < 1:
        raise ValueError("Bays and duration must be positive")
    reservations: dict[int, tuple[int, float, Optional[float]]] = {}
    policy = SCHEDULER if service_limit is None else GUARDED_SCHEDULER
    forced_exceptions = 0
    planning_cycles_with_exceptions = 0
    release_cycles: list[int] = []
    resolved: set[int] = set()
    events = []
    clock = "fleet_cycle" if "fleet_cycle" in rows else "cycle"
    timeline = rows.assign(queue_risk=risk).groupby(clock, sort=True)
    for cycle, snapshot in timeline:
        release_cycles = [release for release in release_cycles if release > cycle]
        active = snapshot.loc[~snapshot["engine_id"].isin(resolved)]
        for row in active.loc[active["rul"].eq(0)].itertuples():
            reservations.pop(row.engine_id, None)
            events.append({
                "engine_id": row.engine_id, "policy": policy, "event_cycle": cycle,
                "unplanned_failure": True, "unused_cycles": 0,
                "plan_cycle": None, "risk_at_plan": None, "risk_at_service": None,
            })
            resolved.add(row.engine_id)

        operating = active.loc[active["rul"].gt(0)]
        if (cycle - 1) % REPLAN_INTERVAL == 0:
            reservations.clear()
            if not operating.empty:
                current_cost = forecasts.loc[operating.index].to_numpy()
                savings = current_cost[:, [-1]] - current_cost[:, :-1]
                cycles = np.arange(cycle, cycle + HORIZON + duration - 1)
                available = bays - (np.asarray(release_cycles)[:, None] > cycles).sum(axis=0)
                if service_limit is not None:
                    delay_risk = service_limit.by_delay.loc[operating.index].to_numpy()
                    savings = reliability_savings(savings, delay_risk, service_limit.maximum)
                starts = reserve(savings, available, duration)
                if service_limit is not None:
                    planned_delays = np.full(len(operating), HORIZON)
                    for row_number, delay in starts:
                        planned_delays[row_number] = delay
                    exceptions = int(
                        (delay_risk[np.arange(len(operating)), planned_delays] > service_limit.maximum).sum()
                    )
                    forced_exceptions += exceptions
                    planning_cycles_with_exceptions += int(exceptions > 0)
                for row_number, delay in starts:
                    row = operating.iloc[row_number]
                    booked_risk = None if service_limit is None else delay_risk[row_number, delay]
                    reservations[int(row["engine_id"])] = cycle + delay, row["queue_risk"], booked_risk
                plan_cycle = cycle

        for row in operating.itertuples():
            due, risk_at_plan, booked_risk = reservations.get(row.engine_id, (None, None, None))
            if due == cycle:
                event = {
                    "engine_id": row.engine_id, "policy": policy, "event_cycle": cycle,
                    "unplanned_failure": False, "unused_cycles": int(row.rul),
                    "plan_cycle": plan_cycle, "risk_at_plan": risk_at_plan,
                    "risk_at_service": row.queue_risk,
                }
                if service_limit is not None:
                    event["planned_service_risk"] = booked_risk
                events.append(event)
                resolved.add(row.engine_id)
                release_cycles.append(cycle + duration)
                del reservations[row.engine_id]
    if len(resolved) != rows["engine_id"].nunique():
        raise ValueError("Schedule replay requires complete run-to-failure trajectories")
    result = pd.DataFrame(events)
    if service_limit is not None:
        if "planned_service_risk" not in result:
            result["planned_service_risk"] = np.nan
        result.attrs.update(forced_exceptions=forced_exceptions,
                            planning_cycles_with_exceptions=planning_cycles_with_exceptions)
    return result


def compare(data_dir: Path, model_path: Path, output_dir: Path,
            capacities: list[int], duration: int, threshold: float) -> pd.DataFrame:
    rows, point_rul = development_predictions(data_dir, model_path)
    operating = rows.loc[point_rul.index]
    risk = cross_fit(point_rul, operating["rul"].le(HORIZON), operating["engine_id"])["sigmoid"]
    first_threshold_cycle = (
        operating.loc[risk.ge(threshold)].groupby("engine_id")["cycle"].min()
    )
    costs = MaintenanceCosts()
    forecasts = cost_forecasts(operating, point_rul, costs)
    results = []
    plans = []
    for bays in sorted(set(capacities)):
        queues = [dispatch(rows, risk, bays, duration, threshold, rule)[0] for rule in POLICIES]
        schedule = replay_schedule(rows, risk, forecasts, bays, duration)
        plans.append(schedule.assign(
            bays=bays,
            first_threshold_cycle=schedule["engine_id"].map(first_threshold_cycle),
        ))
        summary = summarize(pd.concat([*queues, schedule], ignore_index=True), costs)
        results.append(summary.assign(
            bays=bays, duration=duration, risk_threshold=threshold,
        ))

    metrics = pd.concat(results, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "scheduler_metrics.csv", index=False, float_format="%.2f")
    pd.concat(plans, ignore_index=True).to_csv(
        output_dir / "scheduler_events.csv", index=False, float_format="%.6f"
    )
    fig = Figure(figsize=(9, 4.2), layout="constrained")
    FigureCanvasAgg(fig)
    failure_ax, cost_ax = fig.subplots(1, 2)
    labels = {"first_come": "First come", "highest_risk": "Highest risk", SCHEDULER: "Lookahead"}
    for policy, points in metrics.groupby("policy", sort=False):
        failure_ax.plot(points["bays"], points["unplanned_failures"], "o-", label=labels[policy])
        cost_ax.plot(points["bays"], points["mean_cost"] / 1000, "o-", label=labels[policy])
    failure_ax.set_ylabel("Unplanned failures")
    cost_ax.set_ylabel("Mean cost per engine ($ thousands)")
    for ax in (failure_ax, cost_ax):
        ax.set(xlabel="Service bays", xticks=sorted(set(capacities)))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    cost_ax.legend(frameon=False)
    fig.suptitle("Rolling bay reservations versus queue rules · FD001 development fleet")
    fig.savefig(output_dir / "scheduler_comparison.png", dpi=180)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--bays", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--duration", type=int, default=10)
    parser.add_argument("--risk-threshold", type=float, default=0.5)
    args = parser.parse_args()
    started = perf_counter()
    print(compare(args.data_dir, args.model_path, args.output_dir, args.bays,
                  args.duration, args.risk_threshold).to_string(index=False))
    print(f"Comparison runtime: {perf_counter() - started:.2f} seconds")
