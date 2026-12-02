"""Replay single-service maintenance policies on FD001 development engines."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .benchmark_rul import split_engines
from .data_loader import RAW_DIR, load_fd001
from .failure_risk import HORIZON, RESULTS_DIR, cross_fit
from .maintenance_cost import MaintenanceCosts
from .predict_rul import MODEL_PATH, predict_rul


def replay(rows: pd.DataFrame, triggers: dict[str, pd.Series]) -> pd.DataFrame:
    """Record the first pre-failure trigger per engine and policy, or failure."""
    events = []
    for engine_id, history in rows.sort_values("cycle").groupby("engine_id"):
        if history.iloc[-1]["rul"] != 0:
            raise ValueError(f"Engine {engine_id} must have a run-to-failure trajectory")
        for policy, trigger in triggers.items():
            planned = history.loc[history["rul"].gt(0) & trigger.loc[history.index]]
            failed = planned.empty
            event = history.iloc[-1] if failed else planned.iloc[0]
            events.append({
                "engine_id": engine_id,
                "policy": policy,
                "event_cycle": int(event["cycle"]),
                "unplanned_failure": failed,
                "unused_cycles": int(event["rul"]),
            })
    return pd.DataFrame(events)


def summarize(events: pd.DataFrame, costs: MaintenanceCosts) -> pd.DataFrame:
    amounts = [
        costs.realized(event.unplanned_failure, event.unused_cycles)
        for event in events.itertuples(index=False)
    ]
    return events.assign(cost=amounts).groupby("policy", sort=False).agg(
        engines=("engine_id", "size"),
        unplanned_failures=("unplanned_failure", "sum"),
        mean_unused_cycles=("unused_cycles", "mean"),
        mean_cost=("cost", "mean"),
    ).reset_index()


def development_predictions(data_dir: Path, model_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Return development trajectories and point predictions for operating engines."""
    train, _, _ = load_fd001(data_dir)
    split = train["engine_id"].map(split_engines(pd.Index(train["engine_id"])))
    development = train.loc[split.eq("validation")]
    operating = development.loc[development["rul"].gt(0)]
    point_rul = predict_rul(joblib.load(model_path), operating)
    return development, point_rul


def development_risk(data_dir: Path, model_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Return complete development trajectories and out-of-fold pre-failure risk."""
    development, point_rul = development_predictions(data_dir, model_path)
    operating = development.loc[point_rul.index]
    risk = cross_fit(point_rul, operating["rul"].le(HORIZON), operating["engine_id"])["sigmoid"]
    return development, risk


def evaluate(
    data_dir: Path, model_path: Path, output_dir: Path,
    costs: MaintenanceCosts, fixed_age: int, risk_threshold: float,
) -> pd.DataFrame:
    if fixed_age < 1 or not 0 <= risk_threshold <= 1:
        raise ValueError("Fixed age must be positive and risk threshold must be between 0 and 1")
    development, risk = development_risk(data_dir, model_path)
    triggers = {
        "run_to_failure": pd.Series(False, index=development.index),
        "fixed_age": development["cycle"].ge(fixed_age),
        "risk_triggered": risk.reindex(development.index).ge(risk_threshold),
    }
    events = replay(development, triggers)
    summary = summarize(events, costs)
    sensitivity = pd.concat([
        summarize(events, costs.with_disruption_multiplier(multiplier))
        .assign(disruption_multiplier=multiplier)
        for multiplier in (0, 0.5, 1, 2)
    ], ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "policy_metrics.csv", index=False, float_format="%.2f")
    sensitivity.to_csv(output_dir / "cost_sensitivity.csv", index=False, float_format="%.2f")
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for policy, rows in sensitivity.groupby("policy", sort=False):
        ax.plot(rows["disruption_multiplier"] * costs.disruption, rows["mean_cost"],
                marker="o", label=policy.replace("_", " ").capitalize())
    ax.set(title="Maintenance cost sensitivity · 20 FD001 development engines",
           xlabel="Assumed disruption cost per failure ($)", ylabel="Mean cost per engine ($)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output_dir / "cost_sensitivity.png", dpi=180)
    return summary


if __name__ == "__main__":
    defaults = MaintenanceCosts()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--fixed-age", type=int, default=180)
    parser.add_argument("--risk-threshold", type=float, default=0.5)
    parser.add_argument("--planned-service", type=float, default=defaults.planned_service)
    parser.add_argument("--unplanned-repair", type=float, default=defaults.unplanned_repair)
    parser.add_argument("--disruption", type=float, default=defaults.disruption)
    parser.add_argument("--unused-life-per-cycle", type=float, default=defaults.unused_life_per_cycle)
    args = parser.parse_args()
    costs = MaintenanceCosts(args.planned_service, args.unplanned_repair,
                             args.disruption, args.unused_life_per_cycle)
    print(evaluate(args.data_dir, args.model_path, args.output_dir, costs,
                   args.fixed_age, args.risk_threshold).to_string(index=False))
