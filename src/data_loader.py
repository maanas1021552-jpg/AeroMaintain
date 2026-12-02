"""Load and validate the NASA C-MAPSS FD001 trajectories and labels."""

from pathlib import Path

import numpy as np
import pandas as pd

SENSORS = [f"sensor_{index}" for index in range(1, 22)]
COLUMNS = ["engine_id", "cycle", "setting_1", "setting_2", "setting_3", *SENSORS]
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
ENGINE_IDS = pd.RangeIndex(1, 101, name="engine_id")


def _read_table(path: Path, columns: list[str], expected_rows: int) -> pd.DataFrame:
    # Split on whitespace so trailing spaces in NASA's files are harmless.
    rows = []
    with path.open(encoding="ascii") as raw:
        for line_number, line in enumerate(raw, start=1):
            fields = line.split()
            if len(fields) != len(columns):
                raise ValueError(f"{path.name} line {line_number}: expected {len(columns)} fields")
            rows.append(fields)

    if len(rows) != expected_rows:
        raise ValueError(f"{path.name}: expected {expected_rows} rows, found {len(rows)}")
    try:
        values = np.asarray(rows, dtype=float)
    except ValueError as error:
        raise ValueError(f"{path.name}: all fields must be numeric") from error
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name}: missing or nonfinite values")
    return pd.DataFrame(values, columns=columns)


def _load_trajectories(path: Path, expected_rows: int) -> pd.DataFrame:
    data = _read_table(path, COLUMNS, expected_rows)
    if not np.array_equal(np.sort(data["engine_id"].unique()), ENGINE_IDS):
        raise ValueError(f"{path.name}: expected engine IDs 1 through 100")
    expected_cycle = data.groupby("engine_id", sort=False).cumcount() + 1
    if not data["cycle"].eq(expected_cycle).all():
        raise ValueError(f"{path.name}: each engine must have cycles 1 through its last cycle in order")
    return data.astype({"engine_id": int, "cycle": int})


def load_fd001(data_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Return labeled training rows, test rows, and endpoint RUL indexed by test engine ID."""
    data_dir = Path(data_dir)
    train = _load_trajectories(data_dir / "train_FD001.txt", 20_631)
    test = _load_trajectories(data_dir / "test_FD001.txt", 13_096)

    rul_path = data_dir / "RUL_FD001.txt"
    endpoint_rul = _read_table(rul_path, ["rul"], len(ENGINE_IDS))["rul"]
    if not (endpoint_rul.ge(0) & endpoint_rul.mod(1).eq(0)).all():
        raise ValueError(f"{rul_path.name}: expected nonnegative integer RUL labels")
    # NASA supplies one label per test engine in ascending engine ID order.
    endpoint_rul = endpoint_rul.astype(int).set_axis(ENGINE_IDS)

    final_cycles = train.groupby("engine_id")["cycle"].transform("max")
    train["rul"] = final_cycles - train["cycle"]
    return train, test, endpoint_rul
