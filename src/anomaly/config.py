"""Central configuration for the pipeline.

Everything that you may want to tweak (paths, window sizes, thresholds) lives here,
so the rest of the code stays free of magic numbers.
"""
from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "warehouse.db"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# --- Data source ---------------------------------------------------------------
# SKAB: Skoltech Anomaly Benchmark (water-pump testbed), https://github.com/waico/SKAB
# The data is downloaded at run time and is NOT redistributed in this repository.
SKAB_RAW_URL = "https://raw.githubusercontent.com/waico/SKAB/master/data/{path}"
SKAB_FILES = (
    [f"valve1/{i}.csv" for i in range(16)]
    + [f"valve2/{i}.csv" for i in range(4)]
    + [f"other/{i}.csv" for i in range(1, 15)]
)
# other/2.csv already contains anomalies inside its first 400 rows, so it cannot
# provide a clean "normal" baseline. We exclude it (documented in the README).
EXCLUDED_FILES = {"other/2.csv"}

SENSORS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]
SENSOR_UNITS = {
    "Accelerometer1RMS": "g",
    "Accelerometer2RMS": "g",
    "Current": "A",
    "Pressure": "bar",
    "Temperature": "degC",
    "Thermocouple": "degC",
    "Voltage": "V",
    "Volume Flow RateRMS": "L/min",
}

# --- Feature engineering ----------------------------------------------------
BASELINE_ROWS = 400      # first N rows of each experiment are normal operation (SKAB convention)
ROLLING_WINDOW = 10      # seconds; data is sampled at 1 Hz

# --- Detection ---------------------------------------------------------------
THRESHOLD_PERCENTILE = 99.0   # alarm when score > this percentile of training scores
PERSISTENCE_WINDOW = 5        # post-processing: look at the last N points...
PERSISTENCE_MIN_HITS = 3      # ...and raise an alarm only if at least this many are flagged
RANDOM_STATE = 42

# --- Interpretable rules -----------------------------------------------------
RULE_TREE_DEPTH = 3
