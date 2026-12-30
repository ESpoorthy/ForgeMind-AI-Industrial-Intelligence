# ForgeMind | Measured equipment data • v1

Research and offline evaluation. Each table represents a different rig and unit of observation. Do not concatenate them, add simulated columns, or route them through ForgeMind's seven-column generator. No site telemetry, work orders or real production downtime are supplied. Controlled faults are deliberate physical interventions. Their frequency does not estimate field prevalence.

## Start here

Use Python 3.12 in an isolated environment. From the repository root install with `python -m pip install -r requirements.txt`. Run `python validate.py` from this directory to reproduce the pump and hydraulic baselines offline. The app reads the included Parquet tables. Rebuilding also produces CSV copies, pump_runs.csv and hydraulic_seconds.parquet. Read only allowlisted feature columns from schema.json. Example:

```python
import pandas as pd, json
table = "pump"
data = pd.read_parquet(table + ".parquet")
features = json.load(open("schema.json"))[table]["features"]
train = data[data.split == "train"]
X, y = train[features], train["anomaly"]
```

Fit preprocessing only on train. Tune on validation. Reserve test for final assessment. Never use labels, flags, IDs, split, timestamps or future measurements as predictors. No fabricated values, imputation, oversampling or added noise. The validation predictions are model outputs kept apart from observations.

## Pump | current anomaly classification

Iurii D. Katser and Vyacheslav O. Kozitsin, Skoltech Anomaly Benchmark (2020), https://doi.org/10.34740/KAGGLE/DSV/1693952. GPL v3 as indicated by project, see the repository LICENSE. Modified subset prepared 30 December 2026. Snapshot b2c0d46c2971dcbfe71e26087b6d231998bb91c2 at https://github.com/waico/SKAB. Only valve1 (inlet) and valve2 (outlet) physical valve closure experiments. Excludes other and anomaly-free directories. Renamed fields, retained recorded timestamps without timezone assumptions, added split, run ID and gap flag. run_id maps to data/<run_id>.csv. Source files have no duplicated timestamps or identical eight-channel rows in this subset.

22,472 readings including 7,826 annotated anomalies. Binary anomaly marks current state and changepoint marks source boundaries. Neither confirms a breakdown. Two RMS accelerations in g, motor current in amperes, pressure in bar, motor and fluid temperatures in degrees Celsius, voltage in volts and RMS flow in litres/minute. Preserve gaps. gap_over_1s marks 1,144 intervals exceeding one second within runs. Restart rolling windows at gaps and run boundaries. pump_runs.csv records coverage. Earlier runs within each valve type train the model, followed by validation and test runs (12/4/4). This is not a global chronological split or an unseen-machine test.

## Hydraulics | component condition after one complete 60-second cycle

N. Helwig, E. Pignanelli and A. Schütze, ZeMA, Condition monitoring of hydraulic systems, https://doi.org/10.24432/C5CW21. CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Changes include aggregation, feature extraction, renamed columns and group splits. Read UCI-description.txt for source definitions. cycle_id is the one-based profile.txt row, not a machine ID. No calendar dates supplied.

14 physical channels. PS1–6 pressure in bar and EPS1 motor power in watts at 100 Hz, FS1–2 flow in litres/minute at 10 Hz, TS1–4 temperature in Celsius and VS1 vibration velocity in mm/s at 1 Hz. Excluded CE, CP and SE. Each feature suffix represents mean, population standard deviation, minimum or maximum across all original samples within a cycle. hydraulic_seconds.parquet is the same data averaged within each second (index 0–59). Do not count it as additional independent examples. No rolling forecasts using full-cycle statistics before a cycle ends.

Targets are discrete source grades. Cooler 100/20/3 means full/reduced/near failure, valve 100/90/80/73 means optimal/slight lag/severe lag/near failure. Leakage 0/1/2 means none/weak/severe. Accumulator 130/115/100/90 bar means optimal/slightly reduced/severely reduced/near failure. unstable_flag=1 means a steady state may not have been reached. All occurrences of each joint four-component condition stay together. The split tests unseen condition combinations on the same rig, not independent factories. Class proportions differ. See validation.json for per-class scores and confusion matrices (actual rows, predicted columns).

## Rebuild

Place these original archives next to build.py and run python build.py. Archive hashes are enforced. If a publisher changes a bundle, verify the version before rebuilding.
* s.zip https://codeload.github.com/waico/SKAB/zip/refs/heads/master
* u.zip https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip

Review source terms before redistribution or product deployment. Use site-specific historical measurements paired with confirmed maintenance events for plant validation. Neither baseline estimates failure probability within a future time horizon.
