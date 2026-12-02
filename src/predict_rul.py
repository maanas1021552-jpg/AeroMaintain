"""Train, save, and use the provisional FD001 point predictor."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .benchmark_rul import SEED, score_predictions, split_engines
from .data_loader import RAW_DIR, SENSORS, load_fd001

MODEL_PATH = RAW_DIR.parents[1] / "models" / "fd001_random_forest.joblib"


def make_random_forest() -> RandomForestRegressor:
    """Use the same configuration as the Phase 2 tree-model comparison."""
    return RandomForestRegressor(
        n_estimators=160, min_samples_leaf=5, max_features=0.7, random_state=SEED, n_jobs=2
    )


def predict_rul(model: RandomForestRegressor, readings: pd.DataFrame) -> pd.Series:
    """Predict RUL from current readings, preserving the input row index."""
    required = list(model.feature_names_in_)
    missing = [feature for feature in required if feature not in readings.columns]
    if missing:
        raise ValueError(f"Missing required inputs: {', '.join(missing)}")

    values = readings.loc[:, required].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Required inputs must be finite numbers")
    # Pass the named feature frame through scikit-learn's feature validation.
    features = pd.DataFrame(values, columns=required, index=readings.index)
    prediction = pd.Series(model.predict(features), index=readings.index, name="predicted_rul")
    return prediction.clip(lower=0)


def train_and_save(data_dir: Path, model_path: Path) -> pd.DataFrame:
    train, _, _ = load_fd001(data_dir)
    membership = split_engines(pd.Index(train["engine_id"]))
    split = train["engine_id"].map(membership)
    fit = train.loc[split.eq("fit")]
    validation = train.loc[split.eq("validation")]
    varying_sensors = [sensor for sensor in SENSORS if fit[sensor].nunique() > 1]
    features = ["cycle", *varying_sensors]
    model = make_random_forest().fit(fit[features], fit["rul"])

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=model_path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(model, temporary_path, compress=3)
        restored = joblib.load(temporary_path)
        predictions = predict_rul(restored, validation)
        metrics = score_predictions(validation, {"random_forest_current": predictions})
        temporary_path.replace(model_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    print(train_and_save(args.data_dir, args.model_path).to_string(index=False))
    print(f"Saved model to {args.model_path}")
