# AeroMaintain

**Risk-aware maintenance planning for simulated turbofan engines**

![A reflective AeroMaintain wordmark above a pixel-art jet flying at sunset.](docs/assets/aeromaintain-glass-flyby.gif)

Can remaining useful life (RUL) estimates help schedule maintenance within fleet capacity and reduce expected costs and unplanned failures? AeroMaintain studies this question using NASA’s FD001 trajectories.

[Results](#results) · [Run locally](#run-locally) · [Figures](#presentation-figures) · [Roadmap](#roadmap)

## Results

### Phase 1 · Understand degradation

The loader validates column counts, numeric values, engine IDs, and contiguous cycles before calculating RUL as the final training cycle minus the current cycle. It keeps NASA’s official test labels indexed by engine ID for evaluation at the last observation per engine. [NASA C-MAPSS dataset](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)

| Check | Result |
| --- | --- |
| Training data | 20,631 observations from 100 run-to-failure engines |
| Official test data | 13,096 observations from 100 truncated trajectories |
| Training engine lifetime | Median 199 cycles, range 128–362 |
| Constant sensors | 1, 5, 10, 16, 18, and 19 |
| Strongest pooled association with RUL | Sensor 11, Pearson r = −0.696 |

The failure-aligned chart uses known outcomes for retrospective analysis. Pooled correlations weight longer trajectories more heavily and describe one simulated operating condition and failure mode. [Sensor summary](results/phase1/sensor_summary.csv)

### Phase 2 · Establish a benchmark

A seeded engine-level split assigns 60 complete trajectories to model fitting, 20 to validation, and 20 to future policy backtesting. The official test set is reserved for final evaluation. The constant baseline uses the median RUL across fitting rows. The age-only baseline uses the median future life of fitting engines that reached the current operating cycle. [Engine splits](results/phase2/engine_splits.csv)

| Baseline | Validation MAE | Validation RMSE | MAE at 0–30 cycles left |
| --- | ---: | ---: | ---: |
| Constant median | 56.22 | 67.08 | 87.00 |
| **Operating age only** | **29.43** | **39.06** | **21.98** |

Errors are in cycles and pooled across validation observations. Neither baseline uses sensor measurements. The age-only baseline overestimated RUL by **21.10 cycles on average** in the final 30 cycles, giving the next model a specific failure pattern to address. [Full metrics](results/phase2/baseline_metrics.csv)

### Phase 2 · Test sensor features

Two ordinary least-squares models use the same engine split. One uses operating age and current sensor readings. The other adds trailing means and standard deviations over up to 20 cycles per engine, including the current cycle. Sensor filtering and scaling use fitting engines only. Both models clip negative predictions to zero.

| Linear model | Validation MAE | Validation RMSE | MAE at 0–30 cycles left |
| --- | ---: | ---: | ---: |
| Current readings | 26.26 | 34.31 | 11.89 |
| Current readings and history | 26.40 | 34.56 | 10.73 |

Current readings give the lowest overall MAE among the models evaluated so far. Adding history improves MAE near failure, where the history model still overestimates remaining life by 4.85 cycles on average. These are validation results. [Model metrics](results/phase2/linear_metrics.csv) · [Predicted versus actual RUL](results/phase2/linear_validation.png)

## Run locally

Place `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` in `data/raw/`. Git ignores these files. The commands below were verified with Python 3.9.

```bash
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.explore_fd001
.venv/bin/python -m src.benchmark_rul
.venv/bin/python -m src.model_rul
```

The analysis commands accept `--data-dir` and `--output-dir`. Results are saved to `results/phase1/` and `results/phase2/` by default.

To regenerate the pixel-art flyby, run `.venv/bin/python -m src.animate_aircraft`.

## Presentation figures

| Figure | PNG | Vector PDF |
| --- | --- | --- |
| Engine lifetimes | [PNG](results/phase1/engine_lifetimes.png) | [PDF](results/phase1/engine_lifetimes.pdf) |
| Sensor histories by operating age | [PNG](results/phase1/sensor_degradation.png) | [PDF](results/phase1/sensor_degradation.pdf) |
| Sensor 11 aligned to simulated failure | [PNG](results/phase1/sensor_near_failure.png) | [PDF](results/phase1/sensor_near_failure.pdf) |

## Roadmap

| Stage | Status | Deliverable |
| --- | --- | --- |
| Data validation and exploration | Complete | Validated trajectories and degradation figures |
| RUL modeling | In progress | Age-only benchmark and sensor-model comparison |
| Failure risk and maintenance policy | Planned | Calibrated risk estimates and policy backtests |
| Scheduling and dashboard | Planned | Capacity-constrained schedules and an interactive dashboard |
