"""Estimate the chance of simulated failure in the next 20 operating cycles."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold

from .benchmark_rul import split_engines
from .data_loader import RAW_DIR, load_fd001
from .predict_rul import MODEL_PATH, predict_rul

HORIZON = 20
RESULTS_DIR = RAW_DIR.parents[1] / "results" / "phase3"
RISK_MODEL_PATH = MODEL_PATH.with_name("fd001_risk_20_cycles.joblib")


def fit_calibrator(predicted_rul: pd.Series, failure: pd.Series) -> LogisticRegression:
    """Fit a sigmoid that maps point RUL estimates to 20-cycle failure risk."""
    return LogisticRegression().fit(predicted_rul.rename("predicted_rul").to_frame(), failure)


def predict_failure_risk(calibrator: LogisticRegression, predicted_rul: pd.Series) -> pd.Series:
    """Return the probability of failure over the next 20 cycles per observation."""
    scores = predicted_rul.rename("predicted_rul").to_frame()
    probabilities = calibrator.predict_proba(scores)[:, 1]
    return pd.Series(probabilities, index=predicted_rul.index, name="failure_risk_20_cycles")


def cross_fit(predicted_rul: pd.Series, failure: pd.Series, engine_ids: pd.Series) -> pd.DataFrame:
    """Generate one held-out probability per row, keeping entire engines together."""
    predictions = pd.DataFrame(index=predicted_rul.index, columns=["sigmoid", "base_rate"], dtype=float)
    splitter = GroupKFold(n_splits=5)
    for fit, held_out in splitter.split(predicted_rul, failure, groups=engine_ids):
        calibrator = fit_calibrator(predicted_rul.iloc[fit], failure.iloc[fit])
        scores = predict_failure_risk(calibrator, predicted_rul.iloc[held_out])
        predictions.loc[scores.index, "sigmoid"] = scores
        predictions.loc[scores.index, "base_rate"] = failure.iloc[fit].mean()
    return predictions


def plot_reliability(bins: pd.DataFrame, path: Path) -> None:
    fig = Figure(figsize=(8.5, 4.2), layout="constrained")
    FigureCanvasAgg(fig)
    reliability, volume = fig.subplots(1, 2)
    reliability.plot([0, 1], [0, 1], "--", lw=1, color="#7c8792", label="Perfect calibration")
    reliability.plot(bins["mean_probability"], bins["observed_rate"], "o-",
                     lw=1.6, color="#23647d", label="Out-of-fold risk")
    reliability.set(xlim=(0, 1), ylim=(0, 1), aspect="equal",
                    xlabel="Mean predicted probability", ylabel="Observed failure rate")
    reliability.legend(frameon=False, loc="upper left", fontsize=8)
    volume.bar(bins["bin_lower"] + 0.05, bins["observations"], width=0.085, color="#23647d")
    volume.set(xlim=(0, 1), xlabel="Predicted probability (0.10-wide bins)",
               ylabel="Number of observations")
    for ax in (reliability, volume):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("20-cycle simulated failure risk · 20 development engines")
    fig.savefig(path, dpi=180)


def estimate(data_dir: Path, model_path: Path, risk_path: Path, output_dir: Path) -> pd.DataFrame:
    train, _, _ = load_fd001(data_dir)
    split = train["engine_id"].map(split_engines(pd.Index(train["engine_id"])))
    # At RUL zero the simulated failure has already occurred.
    calibration = train.loc[split.eq("validation") & train["rul"].gt(0)]
    failure = calibration["rul"].le(HORIZON)
    predicted_rul = predict_rul(joblib.load(model_path), calibration)
    probabilities = cross_fit(predicted_rul, failure, calibration["engine_id"])
    metrics = pd.DataFrame([
        {
            "method": method,
            "engines": calibration["engine_id"].nunique(),
            "observations": len(failure),
            "events": int(failure.sum()),
            "mean_probability": probability.mean(),
            "observed_rate": failure.mean(),
            "brier_score": brier_score_loss(failure, probability),
            "log_loss": log_loss(failure, probability),
        }
        for method, probability in probabilities.items()
    ])

    # Probabilities exactly at 1 belong to the final interval.
    bin_number = np.minimum((probabilities["sigmoid"] * 10).astype(int), 9)
    bins = pd.DataFrame({"probability": probabilities["sigmoid"], "failure": failure})
    bins = bins.groupby(bin_number).agg(
        mean_probability=("probability", "mean"),
        observed_rate=("failure", "mean"),
        observations=("failure", "size"),
    )
    bins.insert(0, "bin_lower", bins.index / 10)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "risk_metrics.csv", index=False, float_format="%.5f")
    bins.to_csv(output_dir / "reliability_bins.csv", index=False, float_format="%.5f")
    plot_reliability(bins, output_dir / "reliability.png")

    # Refit on all development engines only after producing the out-of-fold evaluation.
    calibrator = fit_calibrator(predicted_rul, failure)
    risk_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrator, risk_path)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--risk-path", type=Path, default=RISK_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    print(estimate(args.data_dir, args.model_path, args.risk_path, args.output_dir).to_string(index=False))
    print(f"Saved 20-cycle risk calibrator to {args.risk_path}")
