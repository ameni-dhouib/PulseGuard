"""ETL: Extract SKAB sensor files, Transform them into clean tables, Load them into a
small SQLite data warehouse (star schema).

    dim_experiment   one row per experiment (file)
    dim_sensor       one row per sensor, with its physical unit
    fact_measurement one row per (experiment, timestamp, sensor) -> value   [long format]
    fact_label       ground-truth labels per (experiment, timestamp)
    fact_alert       written later by the detectors (see detect.py)

Run:  python -m anomaly.etl
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd
import requests

from . import config as C

FAMILY_DESCRIPTIONS = {
    "valve1": "Valve closed at the pump inlet",
    "valve2": "Valve closed at the pump outlet",
}
OTHER_DESCRIPTIONS = {
    1: "Fluid leaks and additions", 2: "Fluid leaks and additions",
    3: "Fluid leaks and additions", 4: "Fluid leaks and additions",
    5: "Rotor imbalance (sharp)", 6: "Rotor imbalance (linear)",
    7: "Rotor imbalance (step)", 8: "Rotor imbalance (dirac)",
    9: "Rotor imbalance (exponential)", 10: "Slow increase of water in circuit",
    11: "Sudden increase of water in circuit", 12: "Cavitation (inlet valve)",
    13: "Cavitation (outlet valve)", 14: "Fluid temperature increase",
}


# ---------------------------------------------------------------- Extract ---
def extract(raw_dir: Path = C.RAW_DIR, force: bool = False) -> list[Path]:
    """Download the SKAB CSV files (only the ones not already on disk)."""
    paths = []
    for rel in C.SKAB_FILES:
        if rel in C.EXCLUDED_FILES:
            continue
        dest = raw_dir / rel
        if force or not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            resp = requests.get(C.SKAB_RAW_URL.format(path=rel), timeout=60)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            print(f"  downloaded {rel}")
        paths.append(dest)
    return paths


# -------------------------------------------------------------- Transform ---
def describe_experiment(rel: str) -> tuple[str, str]:
    family, name = rel.split("/")
    number = int(name.removesuffix(".csv"))
    if family == "other":
        return family, OTHER_DESCRIPTIONS.get(number, "Other experiment")
    return family, FAMILY_DESCRIPTIONS[family]


def transform_file(path: Path, experiment_id: int) -> pd.DataFrame:
    """Clean one experiment file and return it in wide format.

    Cleaning steps: parse timestamps, sort, drop duplicate timestamps,
    coerce sensor values to numeric, interpolate short gaps.
    """
    df = pd.read_csv(path, sep=";")
    df["ts"] = pd.to_datetime(df["datetime"])
    df = df.drop(columns=["datetime"]).sort_values("ts")
    df = df.drop_duplicates(subset="ts", keep="first").reset_index(drop=True)
    df[C.SENSORS] = df[C.SENSORS].apply(pd.to_numeric, errors="coerce")
    df[C.SENSORS] = df[C.SENSORS].interpolate(limit=5).ffill().bfill()
    df["anomaly"] = df["anomaly"].fillna(0).astype(int)
    df["changepoint"] = df["changepoint"].fillna(0).astype(int)
    df.insert(0, "experiment_id", experiment_id)
    df.insert(2, "step", range(len(df)))  # seconds since experiment start
    return df


def to_long(wide: pd.DataFrame) -> pd.DataFrame:
    """Wide (one column per sensor) -> long (one row per sensor reading)."""
    sensor_ids = {name: i + 1 for i, name in enumerate(C.SENSORS)}
    long = wide.melt(
        id_vars=["experiment_id", "ts", "step"], value_vars=C.SENSORS,
        var_name="sensor", value_name="value",
    )
    long["sensor_id"] = long["sensor"].map(sensor_ids)
    return long[["experiment_id", "ts", "step", "sensor_id", "value"]]


# ------------------------------------------------------------------- Load ---
SCHEMA = """
DROP TABLE IF EXISTS fact_alert;
DROP TABLE IF EXISTS fact_label;
DROP TABLE IF EXISTS fact_measurement;
DROP TABLE IF EXISTS dim_sensor;
DROP TABLE IF EXISTS dim_experiment;

CREATE TABLE dim_experiment (
    experiment_id INTEGER PRIMARY KEY,
    file          TEXT NOT NULL,
    family        TEXT NOT NULL,
    description   TEXT,
    n_rows        INTEGER
);
CREATE TABLE dim_sensor (
    sensor_id INTEGER PRIMARY KEY,
    name      TEXT NOT NULL,
    unit      TEXT
);
CREATE TABLE fact_measurement (
    experiment_id INTEGER REFERENCES dim_experiment(experiment_id),
    ts            TEXT,
    step          INTEGER,
    sensor_id     INTEGER REFERENCES dim_sensor(sensor_id),
    value         REAL
);
CREATE TABLE fact_label (
    experiment_id INTEGER REFERENCES dim_experiment(experiment_id),
    ts            TEXT,
    step          INTEGER,
    anomaly       INTEGER,
    changepoint   INTEGER
);
CREATE TABLE fact_alert (
    experiment_id INTEGER REFERENCES dim_experiment(experiment_id),
    ts            TEXT,
    step          INTEGER,
    model         TEXT,
    score         REAL,
    rule          TEXT
);
CREATE INDEX idx_meas ON fact_measurement(experiment_id, sensor_id, step);
CREATE INDEX idx_label ON fact_label(experiment_id, step);
"""


def load(raw_dir: Path = C.RAW_DIR, db_path: Path = C.DB_PATH) -> dict:
    """Transform every downloaded file and load it into the warehouse."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    con.executemany(
        "INSERT INTO dim_sensor VALUES (?, ?, ?)",
        [(i + 1, s, C.SENSOR_UNITS[s]) for i, s in enumerate(C.SENSORS)],
    )
    stats = {"experiments": 0, "measurements": 0}
    rel_files = [r for r in C.SKAB_FILES if r not in C.EXCLUDED_FILES]
    for exp_id, rel in enumerate(rel_files, start=1):
        wide = transform_file(raw_dir / rel, exp_id)
        family, desc = describe_experiment(rel)
        con.execute(
            "INSERT INTO dim_experiment VALUES (?, ?, ?, ?, ?)",
            (exp_id, rel, family, desc, len(wide)),
        )
        long = to_long(wide)
        long["ts"] = long["ts"].astype(str)
        long.to_sql("fact_measurement", con, if_exists="append", index=False)
        labels = wide[["experiment_id", "ts", "step", "anomaly", "changepoint"]].copy()
        labels["ts"] = labels["ts"].astype(str)
        labels.to_sql("fact_label", con, if_exists="append", index=False)
        stats["experiments"] += 1
        stats["measurements"] += len(long)
    con.commit()
    con.close()
    return stats


def read_wide(db_path: Path = C.DB_PATH) -> pd.DataFrame:
    """Read the warehouse back into one wide table (used by the ML step).

    This is a pivot of fact_measurement joined with the labels and experiment info.
    """
    con = sqlite3.connect(db_path)
    meas = pd.read_sql(
        """SELECT m.experiment_id, m.step, m.ts, s.name AS sensor, m.value
           FROM fact_measurement m JOIN dim_sensor s USING (sensor_id)""",
        con,
    )
    labels = pd.read_sql("SELECT experiment_id, step, anomaly, changepoint FROM fact_label", con)
    exps = pd.read_sql("SELECT experiment_id, file, family, description FROM dim_experiment", con)
    con.close()
    wide = meas.pivot_table(
        index=["experiment_id", "step", "ts"], columns="sensor", values="value"
    ).reset_index()
    wide.columns.name = None
    wide = wide.merge(labels, on=["experiment_id", "step"]).merge(exps, on="experiment_id")
    return wide.sort_values(["experiment_id", "step"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ETL pipeline")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()
    print("[1/3] Extract")
    files = extract(force=args.force_download)
    print(f"  {len(files)} files ready in {C.RAW_DIR}")
    print("[2/3] Transform + [3/3] Load")
    stats = load()
    print(f"  loaded {stats['experiments']} experiments, "
          f"{stats['measurements']:,} measurements into {C.DB_PATH}")


if __name__ == "__main__":
    main()
