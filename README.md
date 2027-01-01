# ForgeMind AI | Industrial intelligence

Explore historical measurements from controlled equipment tests. The Streamlit dashboard fits random forests on the training partition, compares predictions with recorded labels on validation data and exports the results as CSV. No external download is required after installing dependencies.

| Dataset | Examples | Prediction | Split unit |
| --- | ---: | --- | --- |
| [SKAB pump](data/measured/README.md) | 22,472 readings | Current anomaly | Valve run |
| [ZeMA hydraulics](data/measured/README.md) | 2,205 cycles | Cooler, valve, leakage or accumulator condition | Joint component configuration |
| [PRONOSTIA bearings](data/measured/BEARINGS.md) | 7,534 snapshots | Nominal seconds to the final snapshot | Bearing |

## Field records

The [industrial field collection](data/field/README.md) includes independent equipment telemetry, maintenance expenses, stoppage logs and incident references. Rebuild both original ZIPs offline with `python data/field/restore.py`. These records are separate from the three dashboard training tables.

## Run locally

Use Python 3.12 from the repository root.

```shell
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_measured
python -m streamlit run app.py
```

Select a dataset and target in the sidebar. Inspect the sensor plot, review errors and export validation predictions. Classification uses macro F1. Bearing regression uses mean absolute error in seconds on one held-out bearing. The test partition stays reserved. Dataset integrity checks stop loading if a required file is missing or changed.

## Scope and reproducibility

The app uses only the three measured Parquet tables in [data/measured](data/measured). The source notes document units, labels, licences and optional rebuild commands. Run rebuild scripts in a separate working directory with the original archives and compare outputs before updating checksums. The repository GPLv3 licence covers the code. Respect each source's separate terms, especially the unresolved commercial rights for PRONOSTIA.

The previous dashboard's simulated fleet, maintenance history, cost estimates and failure probabilities have been retired. Legacy seven-channel scoring modules remain outside the app. Lab validation cannot establish field failure rates, plant service life or production performance.

## Team ForgeMind

Sahithi Rithvika Katakam and Sai Spoorthy Eturu · Tata Technologies Hackathon 2026

### Original prototype resources

| Resource | Link |
| --- | --- |
| 🎥 Demo Video         | https://drive.google.com/file/d/1jNz-bE_ieMWNWcXRPYZp_JH1s0fDf2gA/view?usp=sharing |
| 📊 Presentation (PPT) | https://drive.google.com/file/d/1QWKnbLyhb1Y3wDlxHqAYkKZhyskBzBKX/view?usp=sharing     |
| drive link            |https://drive.google.com/drive/folders/1vA5NphjBqNW6HphrO5ix6wKoz5CqyJZ6?usp=sharing |
