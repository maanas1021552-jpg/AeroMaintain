# AeroMaintain

**Risk-aware maintenance planning for simulated turbofan engines**

![Eight pixel-art aircraft and starfighters fly past beneath a glistening AeroMaintain wordmark.](docs/assets/aeromaintain-eight-ship-flyby.gif)

Can remaining useful life (RUL) estimates help schedule maintenance within fleet capacity and reduce expected costs and unplanned failures? AeroMaintain studies this question using NASA’s FD001 trajectories.

[Dashboard](#streamlit-dashboard) · [Results](#results) · [Run locally](#run-locally) · [Figures](#presentation-figures) · [Roadmap](#roadmap)

## Streamlit dashboard

Explore the 20 reserved FD001 engines, inspect sensor readings and predicted failure risk, and replay maintenance policies under a shared service-bay limit.

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.predict_rul
.venv/bin/python -m src.failure_risk
.venv/bin/python -m streamlit run dashboard/app.py
```

If the local model artifacts already exist, run the Streamlit command directly. The dashboard uses Streamlit and Plotly from the Python environment.

| View | What to explore |
| --- | --- |
| Demo | Open the two-bay and four-bay benchmark scenarios without configuring the sidebar. |
| Fleet overview | Rank operating engines by estimated 20-cycle failure risk at a selected observation cycle. |
| Engine health | Inspect a sensor's history and see the RUL and failure-risk estimates available at a selected cycle. |
| Bay schedule | View actual occupancy in the simulation replay, identify failures, and export the event log. |
| Policy comparison | Compare failures, unused life, mean cost, and cost components across all five policies. |

Sidebar controls apply when you run a scenario. Fleet and engine histories represent original trajectories. The schedule and costs represent policy replays under the chosen hypothetical assumptions.

The dashboard uses the README banner's pixel-art sunset palette throughout. In its tracking shot, one aircraft flashes, transforms, and boosts out of frame. The one-line status label briefly flashes in place and switches between NASA C-MAPSS and Simulated Fleet. The next pass starts with the transformed aircraft, cycling through the airliner, space courier, racer, and crosswing. The loop includes a courier disappearing into the sunset and a brief lightsaber duel during the crosswing pass.

Enable **Limit risk at service** and run the scenario to compare cost-only and risk-limited lookahead side by side. The schedule hover text reports estimated failure risk before a booked start. The comparison view reports how many planning cycles could not keep every engine under the limit.

### A two-minute demo

1. On **Demo**, select **Run 4-bay demo**. Lookahead saves $4,400 per engine compared with either queue rule, with zero simulated failures.
2. Return to **Demo** and select **Run 2-bay demo**. The queue rules now cost less and avoid one failure relative to lookahead.
3. Open **Bay schedule** to show what the capacity limit means for individual jobs. Then open **Engine health** to trace a failure-risk estimate back to the sensor history.

Run through both presets once before presenting so their results are cached. The dashboard runs locally and needs the FD001 files and both model artifacts.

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

### Phase 2 · Compare tree models

Random Forest and XGBoost use the same fitting engines, validation engines, and feature sets as the linear models. Each uses one fixed hyperparameter configuration, with seed 42. Errors are in cycles.

| Model | Overall MAE | Overall RMSE | MAE at 0–30 cycles left | Overestimated at 0–30 cycles left |
| --- | ---: | ---: | ---: | ---: |
| Random Forest · current | 26.28 | 34.55 | 7.04 | 66.1% |
| Random Forest · history | 27.71 | 37.35 | **6.78** | **61.5%** |
| XGBoost · current | 27.16 | 35.25 | 7.12 | 63.9% |
| XGBoost · history | 29.98 | 40.19 | 7.18 | 67.6% |

Random Forest with current readings nearly matches the best linear model's overall MAE and cuts its near-failure MAE from 11.89 to 7.04 cycles. Adding history to Random Forest gives the lowest near-failure MAE in this comparison, at the cost of higher overall error. Even that model predicts too much remaining life in 61.5% of the near-failure observations. The official test engines and policy holdout were reserved. [Full metrics](results/phase2/tree_metrics.csv) · [Near-failure comparison](results/phase2/tree_near_failure.png)

### Phase 3 · Estimate failure risk

A logistic curve maps the Random Forest's point estimate to the probability of simulated failure in the **next 20 operating cycles**. A row counts as an event when actual RUL is between 1 and 20 cycles. Rows at RUL zero are excluded because failure has already occurred.

Five folds hold out whole engines within the 20-engine development split. Each probability is scored on an engine the calibrator did not use to fit that fold. The Random Forest stays fixed. The reference predicts the event rate observed in each fold's fitting engines.

| Probability estimate | Brier score ↓ | Log loss ↓ |
| --- | ---: | ---: |
| Fold event rate | 0.08622 | 0.31465 |
| RUL-based logistic curve | **0.02299** | **0.07406** |

The Brier score is the mean squared difference between the probability and the binary outcome. The curve predicts 9.54% on average across 4,197 pre-failure observations, versus 9.53% observed. Calibration varies by risk band. In the 40–50% band, 8 of 37 observations were events, even though the mean prediction was 44.6%.

These are development estimates on simulated data. The same 20 engines informed point-model selection, and several observations come from each engine. The official test set and policy holdout remain reserved. [Risk metrics](results/phase3/risk_metrics.csv) · [Reliability plot](results/phase3/reliability.png) · [Bin counts](results/phase3/reliability_bins.csv)

### Phase 3 · Compare maintenance policies

Replay one maintenance decision per engine on the 20 development trajectories. The risk-triggered policy acts at the first pre-failure observation with at least 50% estimated risk over the next 20 cycles. It uses out-of-fold probabilities. Fixed-age service triggers at cycle 180 if the engine is still operating. Failure takes priority if it occurs on the proposed service cycle.

Illustrative costs are $20,000 for planned service plus $500 per unused operating cycle, or $70,000 for unplanned repair plus $30,000 in disruption. Each engine incurs one event cost. For a future service date, the expected cost weights the failure cost by the probability of failure by that date and the planned cost by the probability of survival. The planned cost uses expected unused life conditional on surviving to service.

| Policy | Unplanned failures (out of 20) | Mean unused cycles per engine | Mean cost per engine |
| --- | ---: | ---: | ---: |
| Run to failure | 20 | 0.00 | $100,000 |
| Fixed age | 3 | 34.40 | $49,200 |
| Risk triggered | 0 | 24.35 | $32,175 |

The risk-triggered policy had the lowest simulated cost at all four disruption assumptions tested ($0 to $60,000 per failure). The replay assumes immediate service, unlimited capacity, and a single event per engine. The final policy backtest will use the reserved engines. [Policy metrics](results/phase3/policy_metrics.csv) · [Sensitivity plot](results/phase3/cost_sensitivity.png)

### Phase 4 · Stress-test service capacity

The same 20 development engines start together. Crossing the 50% risk threshold enters an engine into the service queue. Each planned job occupies one bay for 10 cycles. A bay can take another job at the end of that interval. A failure at the start of a cycle takes priority over service and incurs the unplanned event cost. Unplanned repairs are outside the planned bay queue in this scenario.

First-come-first-served uses request time. Highest-risk-first uses the latest out-of-fold 20-cycle risk, with request time and engine ID breaking ties. The replay uses realized RUL to record outcomes and costs.

| Bays | First come · failures / cost per engine | Highest risk · failures / cost per engine |
| ---: | ---: | ---: |
| 1 | 7 / $53,025 | 7 / $52,625 |
| 2 | 1 / $33,800 | 0 / $28,800 |
| 4 | 0 / $32,000 | 0 / $32,000 |
| 20 | 0 / $32,175 | 0 / $32,175 |

At two bays, highest-risk-first avoided one failure while increasing mean wait from 4.75 to 6.75 cycles. Its lower simulated cost than immediate service comes from using more remaining life before removing engines. These results describe a synchronized development-fleet scenario with hypothetical service times and costs. [Comparison plot](results/phase4/capacity_comparison.png) · [Summary metrics](results/phase4/capacity_metrics.csv) · [Engine event log](results/phase4/capacity_events.csv)

### Phase 4 · Reserve bays in advance

Every five cycles, a rolling scheduler estimates the cost of starting each operating engine's service at every delay from 0 to 20 cycles. It averages outcomes from the 150 most similar Random Forest RUL predictions on other development engines, excluding the candidate engine's entire calibration fold. An outcome incurs unplanned repair and disruption if failure occurs by the service date. Otherwise it incurs planned service and the cost of unused life.

For each prospective start at delay $d < 20$, the estimated savings are $C_i(20) - C_i(d)$, where $C_i(d)$ is the expected cost for engine $i$. Binary start decisions maximize total savings subject to at most one job per engine and enough available bays in every occupied cycle. Delay 20 is a proxy for deferral beyond the current plan. Starts in the next five cycles are executed if the engine survives. The next planning run refreshes later reservations. [SciPy MILP](https://docs.scipy.org/doc/scipy-1.13.1/reference/generated/scipy.optimize.milp.html)

| Bays | First come · failures / mean cost | Highest risk · failures / mean cost | Lookahead · failures / mean cost |
| ---: | ---: | ---: | ---: |
| 1 | 7 / $53,025 | 7 / $52,625 | 7 / $52,225 |
| 2 | 1 / $33,800 | 0 / $28,800 | 1 / $31,550 |
| 4 | 0 / $32,000 | 0 / $32,000 | 0 / $27,750 |

With four bays, the scheduler lowered the mean cost by $4,250 versus either queue while maintaining zero failures. With two bays, highest-risk-first performed better. Two lookahead jobs in that scenario were planned before their engines first crossed the queue threshold. The comparison varies both the planning rule and the forecast information it consumes. The empirical cost forecasts and policy outcomes are development results. [Comparison plot](results/phase4/scheduler_comparison.png) · [Metrics](results/phase4/scheduler_metrics.csv) · [Reservation events](results/phase4/scheduler_events.csv)

### Held-out evaluation

At the last observed cycle of each of NASA's 100 official test engines, the frozen Random Forest achieved **19.26 cycles MAE** and **27.80 cycles RMSE**. MAE was **8.88 cycles** among the 25 engines with at most 30 cycles left. The 20-cycle risk estimator had a Brier score of **0.0330**, versus **0.1386** when predicting the development event rate for every engine. Average predicted risk was 12.7% and the observed event rate was 16.0%. [Official endpoint metrics](results/evaluation/endpoint_metrics.csv)

Separately, we replayed the frozen policies on 20 reserved run-to-failure engines. The scheduler's forecast reference and risk calibrator used development engines only. All planned service policies shared the same bay limits and 10-cycle job duration. The fixed-age policy entered a first-come queue at cycle 180. Failure repairs stayed outside the planned bay queue.

| Bays | Run to failure | Fixed age | First come | Highest risk | Lookahead |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 20 / $100,000 | 12 / $74,500 | 5 / $45,725 | 5 / $45,775 | 5 / $45,650 |
| 2 | 20 / $100,000 | 11 / $74,775 | 0 / $30,500 | 0 / $30,500 | 1 / $31,875 |
| 4 | 20 / $100,000 | 8 / $65,175 | 0 / $31,675 | 0 / $31,675 | 0 / $27,275 |

Each cell shows unplanned failures and mean cost per engine. The four-bay lookahead policy saved $4,400 per engine versus both queue rules, with zero failures across all three risk-based policies. At two bays the queue rules were cheaper and avoided one failure. These are single-scenario results from simulated engines with synchronized starts and hypothetical costs. [Holdout comparison](results/evaluation/holdout_policies.png) · [Policy metrics](results/evaluation/policy_metrics.csv) · [Event log](results/evaluation/policy_events.csv)

### Sensitivity · Staggered arrivals and maintenance assumptions

We ran 24 seeded scenarios on the same reserved trajectories with two and four bays. Eight draws sample from ranges of 6–15 cycles for service duration, $0–$60,000 for disruption per failure, and $250–$1,000 for the unused-life charge per cycle. Each draw is replayed with synchronized arrivals and with entry offsets sampled over 0–30 or 0–90 fleet cycles. Model inputs retain each engine's own service age. Queues and the optimizer use the fleet clock. The optimizer considers engines once they have arrived and refreshes reservations every five fleet cycles.

Comparisons are paired so that the queue rules and lookahead scheduler see the same costs, service durations, and arrivals in each run. The runs reuse the same 20 engines, so the spread indicates sensitivity to the scenario assumptions. [Scenario results](results/evaluation/stress_outcomes.csv) · [Paired comparison](results/evaluation/stress_comparison.png)

| Bays | Arrival offset | Lookahead cheaper vs. highest-risk-first | Lookahead had more failures | Median cost difference per engine |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0 cycles | 7 / 8 | 0 / 8 | −$4,371 |
| 2 | 0–30 cycles | 8 / 8 | 2 / 8 | −$4,405 |
| 2 | 0–90 cycles | 5 / 8 | 5 / 8 | −$552 |
| 4 | 0 cycles | 8 / 8 | 0 / 8 | −$5,757 |
| 4 | 0–30 cycles | 7 / 8 | 2 / 8 | −$6,520 |
| 4 | 0–90 cycles | 8 / 8 | 1 / 8 | −$6,097 |

With four bays, lookahead reduced costs in 23 of 24 scenarios but increased failures in three. With two bays and the widest arrival spread, it caused more failures in five of eight scenarios. A policy that minimizes this cost model can accept more failures to avoid servicing engines early. [Full sensitivity summary](results/evaluation/stress_summary.csv)

### Reliability · Limit estimated risk before service

The scheduler estimates the chance an engine fails by each possible service start using the same 150 historical outcomes as the cost forecast. The risk-limited version minimizes the number of engines above the limit before it minimizes expected cost. This also applies to an engine deferred to the end of the 20-cycle planning window. If the bay constraints permit a plan within the limit, the optimizer selects one. Otherwise it uses the fewest exceptions without exceeding bay capacity.

The limit applies to the model's estimated risk when a reservation is made. It does not guarantee a realized failure rate or account for risk accumulated across repeated planning windows. The dashboard keeps both lookahead policies visible for comparison.

| Service-date risk limit | Bays | Scenarios with fewer failures | Scenarios with more failures | Median change in cost per engine |
| ---: | ---: | ---: | ---: | ---: |
| 5% | 2 | 2 / 24 | 4 / 24 | +$207 |
| 5% | 4 | 1 / 24 | 0 / 24 | $0 |
| 10% | 2 | 2 / 24 | 2 / 24 | $0 |
| 10% | 4 | 0 / 24 | 0 / 24 | $0 |

Relative to cost-only lookahead, the 5% limit prevented one failure in total with four bays and added three with two bays. The same simulated engines are replayed in every scenario. Tightening the limit can change who gets a scarce bay without improving realized fleet reliability. [Trade-off plot](results/evaluation/reliability_tradeoff.png) · [Scenario results](results/evaluation/reliability_scenarios.csv)

## Run locally

Place `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` in `data/raw/`. Git ignores these files. The commands below were verified with Python 3.9.

On macOS, install the OpenMP runtime with `brew install libomp` if it is missing. [XGBoost installation guide](https://xgboost.readthedocs.io/en/release_2.1.0/install.html)

```bash
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.explore_fd001
.venv/bin/python -m src.benchmark_rul
.venv/bin/python -m src.model_rul
.venv/bin/python -m src.compare_tree_models
.venv/bin/python -m src.predict_rul
.venv/bin/python -m src.failure_risk
.venv/bin/python -m src.simulation
.venv/bin/python -m src.capacity_replay
.venv/bin/python -m src.scheduler
.venv/bin/python -m src.evaluate_holdouts
.venv/bin/python -m src.stress_policies
.venv/bin/python -m src.evaluate_reliability
.venv/bin/python -m unittest discover -s tests
```

Analysis results are saved under `results/`. Run each command with `--help` to see its data and output options. For example, use `--bays 1 2 4 --duration 10` to customize the capacity replay.

To regenerate the README flyby, run `.venv/bin/python -m src.animate_aircraft`. For the dashboard's tracking shot, run `.venv/bin/python -m src.animate_cinematic`.

## Run RUL inference

The training command saves the provisional current-readings Random Forest to `models/fd001_random_forest.joblib`. It trains on the original 60 fitting engines, then reloads the artifact and scores it on the 20 validation engines. Git ignores the model directory.

Pass a pandas DataFrame containing the saved model's required columns to `predict_rul`. The artifact records the feature names and order. Use joblib only with artifacts you generated or trust.

```python
import joblib
from src.predict_rul import MODEL_PATH, predict_rul

model = joblib.load(MODEL_PATH)
required_columns = list(model.feature_names_in_)
predicted_cycles = predict_rul(model, readings)
```

Each row of `readings` represents one operating cycle and its sensor measurements. Predictions are point estimates in cycles. The failure-risk command fits a local calibrator for this specific forest and saves it to `models/fd001_risk_20_cycles.joblib`. Refit the calibrator whenever the forest changes.

```python
from src.failure_risk import RISK_MODEL_PATH, predict_failure_risk

calibrator = joblib.load(RISK_MODEL_PATH)
probability = predict_failure_risk(calibrator, predicted_cycles)
```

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
| RUL modeling | Evaluated | Model comparison and final scoring on official NASA test endpoints |
| Failure risk and maintenance policy | Development complete | 20-cycle risk estimate, cost model, and three policy baselines |
| Scheduling and dashboard | Implemented | Rolling reservations, held-out sensitivity tests, and an interactive Streamlit dashboard |
