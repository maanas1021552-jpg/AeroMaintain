"""Generate reproducible FD001 exploratory summaries and figures."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .data_loader import RAW_DIR, SENSORS, load_fd001

RESULTS_DIR = RAW_DIR.parents[1] / "results" / "phase1"


def _save_figure(fig: plt.Figure, output_dir: Path, name: str) -> None:
    fig.savefig(output_dir / f"{name}.png", dpi=200)
    fig.savefig(output_dir / f"{name}.pdf")
    plt.close(fig)


def explore(data_dir: Path, output_dir: Path) -> None:
    train, test, endpoint_rul = load_fd001(data_dir)
    lifetimes = train.groupby("engine_id")["cycle"].max()
    sensors = train[SENSORS]
    sensor_summary = sensors.describe().T.drop(columns="count")
    sensor_summary["unique_values"] = sensors.nunique()
    constant = sensor_summary.index[sensor_summary["unique_values"].eq(1)]
    varying = sensor_summary.index.difference(constant, sort=False)
    sensor_summary["pearson_rul"] = sensors[varying].corrwith(train["rul"])
    # Flag coarse resolution separately from constancy or predictive utility.
    low_cardinality = sensor_summary.index[sensor_summary["unique_values"].between(2, 5)]
    ranked = sensor_summary["pearson_rul"].dropna().abs().sort_values(ascending=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    sensor_summary.to_csv(output_dir / "sensor_summary.csv", float_format="%.6g")

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.hist(lifetimes, bins=12, color="#23647d", edgecolor="white")
    ax.axvline(lifetimes.median(), color="#b34f25", linestyle="--",
               label=f"Median {lifetimes.median():g} cycles")
    ax.set(title="FD001 training engine lifetimes", xlabel="Cycles to simulated failure",
           ylabel="Number of engines")
    ax.legend(frameon=False)
    _save_figure(fig, output_dir, "engine_lifetimes")

    # Choose trajectories across the lifetime range and the six strongest pooled associations.
    ordered_engines = lifetimes.sort_values(kind="stable")
    engine_ids = ordered_engines.iloc[[0, 24, 49, 74, 99]].index
    trajectories = [train.loc[train["engine_id"].eq(engine_id)] for engine_id in engine_ids]
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True, layout="constrained")
    fig.suptitle("FD001 sensor trajectories across training engine lifetimes")
    for ax, sensor in zip(axes.flat, ranked.index[:6]):
        for engine_id, trajectory in zip(engine_ids, trajectories):
            ax.plot(trajectory["cycle"], trajectory[sensor], lw=0.9, alpha=0.8,
                    label=f"Engine {engine_id}")
        correlation = sensor_summary.loc[sensor, "pearson_rul"]
        ax.set_title(f"{sensor.replace('_', ' ').title()}  |  r = {correlation:+.2f}")
        ax.grid(alpha=0.2)
    fig.supxlabel("Operating cycle")
    fig.supylabel("Sensor reading (original scale)")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center",
               ncols=len(engine_ids), frameon=False)
    _save_figure(fig, output_dir, "sensor_degradation")

    # Each training engine contributes exactly one reading per RUL in this window.
    window = min(75, int(lifetimes.min()) - 1)
    sensor = "sensor_11"
    near_failure = train.loc[train["rul"].le(window)]
    quantiles = near_failure.groupby("rul")[sensor].quantile([0.25, 0.5, 0.75]).unstack()
    fig, ax = plt.subplots(figsize=(9, 5.0625), layout="constrained")
    ax.fill_between(quantiles.index, quantiles[0.25], quantiles[0.75],
                    color="#23647d", alpha=0.20, label="Middle 50% of engines")
    ax.plot(quantiles.index, quantiles[0.5], color="#23647d", lw=2.5,
            label="Fleet median")
    ax.set(xlim=(window, 0), xlabel="Cycles remaining until simulated failure",
           ylabel="Sensor 11 reading",
           title="Sensor 11 rises as engines approach simulated failure")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper left", frameon=False, title=f"FD001 training fleet · {lifetimes.size} engines")
    _save_figure(fig, output_dir, "sensor_near_failure")

    print(f"Training: {len(train):,} rows, {lifetimes.size} engines")
    print(f"Test: {len(test):,} rows, {test['engine_id'].nunique()} engines, "
          f"{len(endpoint_rul)} endpoint labels")
    print(f"Training lifetimes: {lifetimes.min()}–{lifetimes.max()} cycles, "
          f"mean {lifetimes.mean():.2f}, median {lifetimes.median():g}")
    print(f"Constant training sensors: {', '.join(constant)}")
    print(f"Training sensors with 2–5 unique readings: {', '.join(low_cardinality) or 'none'}")
    print("Strongest pooled Pearson correlations with training RUL")
    print(sensor_summary.loc[ranked.index[:6], "pearson_rul"].to_string(float_format="%.3f"))
    print(f"Outputs saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    explore(args.data_dir, args.output_dir)
