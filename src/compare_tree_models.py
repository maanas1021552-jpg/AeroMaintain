"""Evaluate nonlinear RUL models on the fixed FD001 validation split."""

import argparse
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from .benchmark_rul import NEAR_FAILURE_CYCLES, RESULTS_DIR, SEED, score_predictions
from .data_loader import RAW_DIR
from .model_rul import model_inputs


def plot_near_failure(metrics: pd.DataFrame, output: Path) -> None:
    near_failure = metrics.loc[metrics["cohort"].eq("rul_0_to_30")]
    labels = ["Random forest · current", "Random forest · history",
              "XGBoost · current", "XGBoost · history"]
    colors = ["#7294a3", "#23647d", "#c78d65", "#b34f25"]
    fig = Figure(figsize=(9, 4.2), layout="constrained")
    FigureCanvasAgg(fig)
    error_ax, rate_ax = fig.subplots(1, 2, sharey=True)
    error_ax.barh(labels, near_failure["mae_cycles"], color=colors)
    rate_ax.barh(labels, near_failure["overestimate_fraction"] * 100, color=colors)
    error_ax.set_xlabel("Mean absolute error (cycles)")
    rate_ax.set(xlabel="Predicted more life than observed (%)", xlim=(0, 105))
    error_ax.invert_yaxis()
    for ax, fmt in ((error_ax, "%.1f"), (rate_ax, "%.0f%%")):
        ax.margins(x=0.15)
        ax.bar_label(ax.containers[0], fmt=fmt, padding=3, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.20)
        ax.set_axisbelow(True)
    fig.suptitle("RUL prediction in the final 30 cycles · 20 validation engines")
    fig.savefig(output, dpi=180)


def compare(data_dir: Path, output_dir: Path) -> pd.DataFrame:
    target, validation, fit_features, validation_features = model_inputs(data_dir)

    models = {
        "random_forest": RandomForestRegressor(
            n_estimators=160, min_samples_leaf=5, max_features=0.7, random_state=SEED, n_jobs=2
        ),
        "xgboost": XGBRegressor(
            n_estimators=250, max_depth=4, learning_rate=0.05,
            objective="reg:squarederror", tree_method="hist", random_state=SEED, n_jobs=2
        ),
    }
    predictions = {}
    for model_name, model in models.items():
        for feature_name, fit_matrix, valid_matrix in zip(
            ("current", "history"), fit_features, validation_features
        ):
            model.fit(fit_matrix, target)
            prediction = pd.Series(model.predict(valid_matrix), index=valid_matrix.index)
            predictions[f"{model_name}_{feature_name}"] = prediction.clip(lower=0)

    metrics = score_predictions(validation, predictions)
    near_failure = validation["rul"].le(NEAR_FAILURE_CYCLES)
    overestimates = {
        name: prediction.gt(validation["rul"])
        for name, prediction in predictions.items()
    }
    rates = {
        (name, "all_cycles"): overestimate.mean()
        for name, overestimate in overestimates.items()
    }
    rates.update({
        (name, "rul_0_to_30"): overestimate.loc[near_failure].mean()
        for name, overestimate in overestimates.items()
    })
    metrics["overestimate_fraction"] = [
        rates[model, cohort] for model, cohort in zip(metrics["model"], metrics["cohort"])
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "tree_metrics.csv", index=False, float_format="%.4f")
    plot_near_failure(metrics, output_dir / "tree_near_failure.png")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    print(compare(args.data_dir, args.output_dir).to_string(index=False))
