# AeroMaintain

**Risk-aware maintenance planning for simulated turbofan engines**

Can estimates of remaining useful life (RUL) help a fleet schedule maintenance within capacity limits and reduce expected costs and unplanned failures? AeroMaintain uses NASA’s FD001 trajectories to study that question, starting with a benchmark that predicts RUL from operating age alone.

[Results](#results) · [Run locally](#run-locally) · [Presentation figures](#presentation-figures) · [Roadmap](#roadmap)

![Sensor 11 fleet median and interquartile range during the last 75 cycles before simulated failure](results/phase1/sensor_near_failure.png)

*Sensor 11 rises as simulated failure approaches. The line shows the fleet median and the band shows the middle 50% of readings across 100 training engines.*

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
| Operating age only | 29.43 | 39.06 | 21.98 |

Errors are in cycles and pooled across validation observations. Neither baseline uses sensor measurements. The age-only baseline overestimated RUL by **21.10 cycles on average** in the final 30 cycles, giving the next model a specific failure pattern to address. [Full metrics](results/phase2/baseline_metrics.csv)

## Run locally

Place `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` in `data/raw/`. Git ignores these files. The commands below were verified with Python 3.9.

```bash
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.explore_fd001
.venv/bin/python -m src.benchmark_rul
```

Both commands accept `--data-dir` and `--output-dir`. Results are saved to `results/phase1/` and `results/phase2/` by default.

## Presentation figures

| Figure | PNG | Vector PDF |
| --- | --- | --- |
| Engine lifetimes | [PNG](results/phase1/engine_lifetimes.png) | [PDF](results/phase1/engine_lifetimes.pdf) |
| Sensor histories by operating age | [PNG](results/phase1/sensor_degradation.png) | [PDF](results/phase1/sensor_degradation.pdf) |
| Sensor 11 aligned to simulated failure | [PNG](results/phase1/sensor_near_failure.png) | [PDF](results/phase1/sensor_near_failure.pdf) |

## Roadmap

- **Complete** · Validate FD001 and characterize degradation.
- **In progress** · Compare sensor-based RUL models against the age-only benchmark using the same engine split and features available at prediction time.
- **Planned** · Estimate failure probabilities, compare maintenance policies under explicit cost and capacity assumptions, and present the results in an interactive dashboard.
