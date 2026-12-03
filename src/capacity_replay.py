"""Compare maintenance queue priorities under a shared service-bay limit."""

import argparse
from heapq import heappop, heappush
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .data_loader import RAW_DIR
from .maintenance_cost import MaintenanceCosts
from .predict_rul import MODEL_PATH
from .simulation import development_risk, summarize

RESULTS_DIR = RAW_DIR.parents[1] / "results" / "phase4"
POLICIES = ("first_come", "highest_risk")


def dispatch(
    rows: pd.DataFrame, risk: pd.Series, bays: int, duration: int,
    threshold: float, policy: str,
) -> tuple[pd.DataFrame, int]:
    """Serve queued engines on the fleet clock, with failure before dispatch."""
    if bays < 1 or duration < 1 or not 0 <= threshold <= 1 or policy not in POLICIES:
        raise ValueError("Expected positive bays and duration, a valid threshold, and a known policy")

    pending: dict[int, int] = {}
    resolved: set[int] = set()
    releases: list[int] = []
    events = []
    peak_waiting = 0
    clock = "fleet_cycle" if "fleet_cycle" in rows else "cycle"
    timeline = rows.assign(risk=risk).groupby(clock, sort=True)

    for cycle, snapshot in timeline:
        while releases and releases[0] <= cycle:
            heappop(releases)
        active = snapshot.loc[~snapshot["engine_id"].isin(resolved)].set_index("engine_id")
        failures = active.index[active["rul"].eq(0)]
        for engine in failures:
            requested = pending.pop(engine, None)
            events.append({
                "engine_id": engine, "policy": policy, "event_cycle": cycle,
                "unplanned_failure": True, "unused_cycles": 0, "request_cycle": requested,
                "wait_cycles": None if requested is None else cycle - requested,
            })
            resolved.add(engine)

        operating = active.drop(index=failures)
        for engine in operating.index[operating["risk"].ge(threshold)]:
            pending.setdefault(engine, cycle)

        priority = sorted(
            pending,
            key=lambda engine: (
                -operating.at[engine, "risk"] if policy == "highest_risk" else 0,
                pending[engine], engine,
            ),
        )
        for engine in priority[:bays - len(releases)]:
            requested = pending.pop(engine)
            events.append({
                "engine_id": engine, "policy": policy, "event_cycle": cycle,
                "unplanned_failure": False, "unused_cycles": int(operating.at[engine, "rul"]),
                "request_cycle": requested, "wait_cycles": cycle - requested,
            })
            resolved.add(engine)
            heappush(releases, cycle + duration)
        peak_waiting = max(peak_waiting, len(pending))

    if len(resolved) != rows["engine_id"].nunique():
        raise ValueError("Capacity replay requires complete run-to-failure trajectories")
    return pd.DataFrame(events), peak_waiting


def evaluate(
    data_dir: Path, model_path: Path, output_dir: Path,
    capacities: list[int], duration: int, threshold: float,
) -> pd.DataFrame:
    rows, risk = development_risk(data_dir, model_path)
    summaries = []
    details = []
    for bays in sorted(set(capacities)):
        for policy in POLICIES:
            events, peak = dispatch(rows, risk, bays, duration, threshold, policy)
            metrics = summarize(events, MaintenanceCosts()).assign(
                bays=bays, duration=duration, risk_threshold=threshold, peak_waiting=peak,
                mean_wait_cycles=events["wait_cycles"].mean(),
                failures_while_waiting=(events["unplanned_failure"] & events["request_cycle"].notna()).sum(),
            )
            summaries.append(metrics)
            details.append(events.assign(bays=bays))
    summary = pd.concat(summaries, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "capacity_metrics.csv", index=False, float_format="%.2f")
    pd.concat(details, ignore_index=True).to_csv(output_dir / "capacity_events.csv", index=False)

    fig = Figure(figsize=(8.5, 4.2), layout="constrained")
    FigureCanvasAgg(fig)
    failures, costs = fig.subplots(1, 2)
    for policy, points in summary.groupby("policy", sort=False):
        label = {"first_come": "First come", "highest_risk": "Highest risk"}[policy]
        failures.plot(points["bays"], points["unplanned_failures"], "o-", label=label)
        costs.plot(points["bays"], points["mean_cost"] / 1000, "o-", label=label)
    failures.set_ylabel("Unplanned failures")
    costs.set_ylabel("Mean cost per engine ($ thousands)")
    for ax in (failures, costs):
        ax.set(xscale="log", xlabel="Service bays", xticks=sorted(set(capacities)),
               xticklabels=[str(bays) for bays in sorted(set(capacities))])
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    costs.legend(frameon=False)
    fig.suptitle(f"Maintenance capacity stress test · {duration} cycles per service")
    fig.savefig(output_dir / "capacity_comparison.png", dpi=180)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--bays", type=int, nargs="+", default=[1, 2, 4, 20])
    parser.add_argument("--duration", type=int, default=10)
    parser.add_argument("--risk-threshold", type=float, default=0.5)
    args = parser.parse_args()
    print(evaluate(args.data_dir, args.model_path, args.output_dir, args.bays,
                   args.duration, args.risk_threshold).to_string(index=False))
