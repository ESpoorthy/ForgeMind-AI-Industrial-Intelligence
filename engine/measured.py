"""Train and evaluate on independent partitions of measured rig data."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1] / "data" / "measured"
TARGETS = {
    "pump": {"anomaly": "Pump anomaly"},
    "hydraulic": {"cooler_pct": "Cooler condition (%)", "valve_pct": "Valve condition (%)",
                  "leakage_grade": "Pump leakage grade", "accumulator_bar": "Accumulator (bar)"},
    "bearings": {"nominal_seconds_to_last": "Time to final snapshot (s)"},
}


def load(name):
    if name not in TARGETS:
        raise ValueError("Unknown dataset")
    schema = "bearing_schema.json" if name == "bearings" else "schema.json"
    hashes = {f: h for h, f in (line.split() for line in (ROOT / "SHA256SUMS").read_text().splitlines())}
    for filename in [schema, name + ".parquet"]:
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != hashes[filename]:
            raise ValueError(f"Integrity check failed for {filename}")
    spec = json.loads((ROOT / schema).read_text())
    if name != "bearings":
        spec = spec[name]
    df = pd.read_parquet(ROOT / (name + ".parquet"))
    features = spec["features"]
    if (df.split.value_counts().to_dict() != spec["split_counts"]
            or df.isna().any().any() or not np.isfinite(df[features]).all().all()
            or set(features).intersection(spec["labels"])):
        raise ValueError("Invalid data or feature schema")
    return df, features


def evaluate(name, target):
    if target not in TARGETS[name]:
        raise ValueError("Invalid target for this dataset")
    df, features = load(name)
    train = df.loc[df.split == "train"]
    val = df.loc[df.split == "validation"].copy()
    options = dict(n_estimators=150, random_state=42, n_jobs=2)
    if name == "bearings":
        model = RandomForestRegressor(**options)
    else:
        model = RandomForestClassifier(class_weight="balanced", **options)
    model.fit(train[features], train[target])
    val["prediction"] = model.predict(val[features])
    return val, features, len(train)
