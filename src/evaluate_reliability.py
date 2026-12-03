"""Compare risk-limited reservations against cost-only reservations on paired scenarios."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .data_loader import RAW_DIR, load_fd001
from .evaluate_holdouts import RESULTS_DIR, policy_splits
from .failure_risk import RISK_MODEL_PATH, predict_failure_risk
from .maintenance_cost import MaintenanceCosts
from .predict_rul import MODEL_PATH, predict_rul
from .scheduler import (
    DEFAULT_RISK_LIMIT, SCHEDULER, ServiceRiskLimit, replay_schedule, service_forecasts,
)
from .simulation import summarize
from .stress_policies import with_arrivals


def evaluate(data_dir: Path, model_path: Path, risk_path: Path, scenarios_dir: Path,
             output_dir: Path, limits: list[float]) -> pd.DataFrame:
    train, _, _ = load_fd001(data_dir)
    reference, holdout = policy_splits(train)
    model = joblib.load(model_path)
    point = predict_rul(model, holdout.loc[holdout["rul"].gt(0)])
    risk = predict_failure_risk(joblib.load(risk_path), point)
    reference_point = predict_rul(model, reference)

    baseline = pd.read_csv(scenarios_dir / "stress_outcomes.csv").query("policy == @SCHEDULER")
    arrivals = pd.read_csv(scenarios_dir / "stress_arrivals.csv")
    evaluations = []
    for replicate, draw in baseline.groupby("replicate"):
        settings = draw.iloc[0]
        costs = MaintenanceCosts(disruption=settings.disruption,
                                 unused_life_per_cycle=settings.unused_life_per_cycle)
        expected_cost, risk_by_delay = service_forecasts(
            point, reference_point, reference["rul"], costs
        )
        risk_limits = [ServiceRiskLimit(risk_by_delay, maximum) for maximum in sorted(set(limits))]
        for scenario in draw.itertuples(index=False):
            offsets = arrivals.loc[
                arrivals["replicate"].eq(replicate)
                & arrivals["arrival_window"].eq(scenario.arrival_window)
            ].set_index("engine_id")["offset"]
            rows = with_arrivals(holdout, offsets)
            for limit in risk_limits:
                events = replay_schedule(rows, risk, expected_cost, scenario.bays, scenario.duration,
                                         service_limit=limit)
                metrics = summarize(events, costs).iloc[0]
                evaluations.append({
                    "replicate": replicate, "arrival_window": scenario.arrival_window,
                    "bays": scenario.bays, "risk_limit": limit.maximum,
                    "cost_only_mean_cost": scenario.mean_cost,
                    "risk_limited_mean_cost": metrics.mean_cost,
                    "cost_delta": metrics.mean_cost - scenario.mean_cost,
                    "cost_only_failures": scenario.unplanned_failures,
                    "risk_limited_failures": metrics.unplanned_failures,
                    "failure_delta": metrics.unplanned_failures - scenario.unplanned_failures,
                    "planned_services_over_limit": events["planned_service_risk"].gt(limit.maximum).sum(),
                    **events.attrs,
                })

    results = pd.DataFrame(evaluations)
    summary = results.assign(
        fewer_failures=results["failure_delta"].lt(0),
        more_failures=results["failure_delta"].gt(0),
    ).groupby(["risk_limit", "bays"]).agg(
        scenarios=("replicate", "size"),
        fewer_failure_runs=("fewer_failures", "sum"),
        more_failure_runs=("more_failures", "sum"),
        total_failure_change=("failure_delta", "sum"),
        median_cost_delta=("cost_delta", "median"),
        min_cost_delta=("cost_delta", "min"),
        max_cost_delta=("cost_delta", "max"),
        planned_services_over_limit=("planned_services_over_limit", "sum"),
    ).reset_index()
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "reliability_scenarios.csv", index=False, float_format="%.4f")
    summary.to_csv(output_dir / "reliability_summary.csv", index=False, float_format="%.4f")
    plot_comparison(results, output_dir / "reliability_tradeoff.png")
    return summary


def plot_comparison(results: pd.DataFrame, path: Path) -> None:
    groups = list(results.groupby("risk_limit"))
    fig = Figure(figsize=(4.8 * len(groups), 4.4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(groups), sharey=True, squeeze=False)[0]
    for ax, (maximum, group) in zip(axes, groups):
        for bays, points in group.groupby("bays"):
            ax.scatter(points["failure_delta"], points["cost_delta"] / 1000,
                       label=f"{bays} bays", alpha=.65, s=32)
        ax.axvline(0, color="#7c8792", lw=1)
        ax.axhline(0, color="#7c8792", lw=1)
        ax.set(title=f"{maximum:.0%} service-date risk limit", xlabel="Change in unplanned failures",
               xticks=sorted(set(results["failure_delta"])))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Change in mean cost ($ thousands per engine)")
    axes[-1].legend(frameon=False)
    fig.suptitle("Risk-limited versus cost-only lookahead · paired simulated scenarios")
    fig.savefig(path, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--risk-path", type=Path, default=RISK_MODEL_PATH)
    parser.add_argument("--scenarios-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--risk-limit", type=float, nargs="+", default=[0.05, DEFAULT_RISK_LIMIT])
    args = parser.parse_args()
    print(evaluate(args.data_dir, args.model_path, args.risk_path, args.scenarios_dir,
                   args.output_dir, args.risk_limit).to_string(index=False))
