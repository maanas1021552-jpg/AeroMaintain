# AeroMaintain

AeroMaintain is an industrial engineering research prototype for risk-aware aircraft engine maintenance. Phase 1 validates NASA’s simulated FD001 turbofan trajectories and explores how sensor readings change as engines approach simulated failure. [NASA C-MAPSS dataset](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)

**Research question.** Can probabilistic remaining-useful-life (RUL) estimates and capacity-constrained maintenance scheduling reduce expected costs and unplanned failures compared with fixed-interval maintenance?

![Sensor 11 fleet median and interquartile range during the last 75 cycles before simulated failure](results/phase1/sensor_near_failure.png)

## Reproduce the FD001 analysis

Place `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` in `data/raw/`. The raw files are ignored by Git. The following commands were verified with Python 3.9 and the pinned analysis dependencies.

```bash
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.explore_fd001
```

Use `--data-dir` or `--output-dir` to override the default paths.

## Phase 1 workflow

| Step | Method | Why it matters |
| --- | --- | --- |
| Validate | Check file dimensions, numeric values, engine IDs, and contiguous cycles before computing labels. | Missing or duplicated cycles would distort the time to failure. |
| Label | Subtract each observed cycle from its engine’s last training cycle. Keep the official test endpoint labels indexed by engine ID. | Each training target measures cycles left, and each official test target applies to the last observed test row. |
| Explore | Summarize lifetimes, sensor distributions, and pooled correlations in the training fleet. | This identifies variation worth testing and reveals constant channels. |
| Visualize | Compare trajectories by operating age, then align Sensor 11 by cycles remaining. | Failure alignment lets every engine contribute equally at each point in the last 75 cycles. |

## Phase 1 results

The loader validated 20,631 training observations and 13,096 test observations, each with 26 input columns and 100 engine IDs per split. Every trajectory starts at cycle 1 and advances by one cycle per row for its engine. Training RUL equals the final observed cycle minus the current cycle, so each engine reaches RUL zero at its last row. The 100 official test labels give the remaining cycles after each engine's final recorded test observation and are returned separately, indexed by engine ID.

- [Engine lifetimes](results/phase1/engine_lifetimes.png) span 128–362 cycles across the 100 training engines. The median is 199 and the mean is 206.31 cycles.
- [Sensor summary](results/phase1/sensor_summary.csv) reports ranges, quartiles, unique counts, and pooled Pearson correlations with RUL. Sensors 1, 5, 10, 16, 18, and 19 are constant. Sensor 6 has just two distinct readings, 21.60 and 21.61. Its usefulness still needs to be evaluated on held-out engines.
- [Sensor degradation](results/phase1/sensor_degradation.png) shows the six strongest pooled linear associations with RUL across five engines selected to span the observed lifetime range. Sensor 11 has the strongest absolute Pearson correlation (−0.696), followed by sensor 4 (−0.679) and sensor 12 (+0.672).
- The fleet median for Sensor 11 increases from 47.525 at 75 cycles remaining to 48.175 at simulated failure. The shaded band spans the 25th to 75th percentiles across engines at each cycle.

The correlations pool repeated observations, so longer trajectories contribute more rows. Failure alignment uses the known training outcome and is suitable for retrospective analysis only. These figures describe one simulated operating condition and fault mode.

## Presentation figures

| Figure | PNG | Vector PDF |
| --- | --- | --- |
| Engine lifetimes | [PNG](results/phase1/engine_lifetimes.png) | [PDF](results/phase1/engine_lifetimes.pdf) |
| Sensor histories by operating age | [PNG](results/phase1/sensor_degradation.png) | [PDF](results/phase1/sensor_degradation.pdf) |
| Sensor 11 aligned to simulated failure | [PNG](results/phase1/sensor_near_failure.png) | [PDF](results/phase1/sensor_near_failure.pdf) |

## Next milestone

Create reproducible engine-level development and validation splits and measure an age-only baseline before testing sensor features. Record the split, benchmark, and limitations alongside the results for that milestone.
