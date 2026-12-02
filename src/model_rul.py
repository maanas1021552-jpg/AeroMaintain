"""Compare linear RUL models using current readings and causal sensor history."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .benchmark_rul import RESULTS_DIR, score_predictions, split_engines
from .data_loader import RAW_DIR, SENSORS, load_fd001

WINDOW = 20


def make_features(rows: pd.DataFrame, sensors: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return current features and a version augmented with within-engine history."""
    ordered = rows.sort_values(["engine_id", "cycle"])
    current = ordered[["cycle", *sensors]]
    windows = ordered.groupby("engine_id", sort=False)[sensors].rolling(WINDOW, min_periods=1)
    means = windows.mean().droplevel("engine_id").add_suffix("_mean")
    stds = windows.std(ddof=0).droplevel("engine_id").add_suffix("_std")
    history = current.join([means, stds])
    return current.reindex(rows.index), history.reindex(rows.index)


def predict_linear(fit: pd.DataFrame, target: pd.Series, validation: pd.DataFrame) -> pd.Series:
    """Fit ordinary least squares with training-only feature scaling."""
    center = fit.mean()
    scale = fit.std(ddof=0).replace(0, 1)
    fit_values = (fit - center) / scale
    coefficients, *_ = np.linalg.lstsq(fit_values, target - target.mean(), rcond=None)
    predictions = (validation - center) / scale @ coefficients + target.mean()
    return predictions.clip(lower=0)


def model_inputs(data_dir: Path):
    """Build matched feature sets from the fitting and validation engines."""
    train, _, _ = load_fd001(data_dir)
    split = train["engine_id"].map(split_engines(pd.Index(train["engine_id"])))
    fit = train.loc[split.eq("fit")]
    validation = train.loc[split.eq("validation")]
    sensors = [sensor for sensor in SENSORS if fit[sensor].nunique() > 1]
    return fit["rul"], validation, make_features(fit, sensors), make_features(validation, sensors)


def compare(data_dir: Path, output_dir: Path) -> pd.DataFrame:
    target, validation, fit_features, validation_features = model_inputs(data_dir)
    predictions = {
        name: predict_linear(fit_matrix, target, validation_matrix)
        for name, fit_matrix, validation_matrix in zip(
            ["linear_current", "linear_history"], fit_features, validation_features
        )
    }
    metrics = score_predictions(validation, predictions)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "linear_metrics.csv", index=False, float_format="%.4f")
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    limit = max(validation["rul"].max(), *(prediction.max() for prediction in predictions.values()))
    for ax, label, prediction in zip(axes, ["Current readings", "Current + 20-cycle history"],
                                     predictions.values()):
        ax.scatter(validation["rul"], prediction, s=4, alpha=0.15, color="#23647d", edgecolors="none")
        ax.plot([0, limit], [0, limit], "--", color="#b34f25", lw=1)
        ax.set(title=label, xlim=(0, limit), ylim=(0, limit), aspect="equal")
    fig.suptitle("Linear RUL predictions on 20 held-out FD001 engines")
    fig.supxlabel("Actual RUL (cycles)")
    fig.supylabel("Predicted RUL (cycles)")
    fig.savefig(output_dir / "linear_validation.png", dpi=180)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    print(compare(args.data_dir, args.output_dir).to_string(index=False))
