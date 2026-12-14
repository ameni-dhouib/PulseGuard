# PulseGuard: Industrial Pump Anomaly Detection with ETL, Unsupervised ML and Human-Readable Rules

![tests](https://github.com/ameni-dhouib/pulseguard/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Detect faults in an industrial water pump (closed valves, leaks, rotor imbalance, cavitation)
from 8 sensors, **without using any labels for training**, and explain every alarm with an
**IF ... THEN rule** that a maintenance engineer can read.

The project is a complete small data pipeline:

```
 SKAB sensor files ──► ETL ──► SQLite data warehouse ──► features ──► 3 detectors ──► alarms
   (33 experiments)          (star schema)             (baseline-        │              │
                                                         relative)        ▼              ▼
                                                                   readable rules   fact_alert table
                                                                                    + dashboard
```

| | |
|---|---|
| **Topic** | Predictive maintenance, smart manufacturing, anomaly detection in multivariate time series |
| **Data** | [SKAB, the Skoltech Anomaly Benchmark](https://github.com/waico/SKAB): a real pump testbed with 1 Hz sensor data (vibration, current, voltage, pressure, temperatures, flow rate) |
| **Methods** | ETL into a star schema, Isolation Forest, PCA (Q statistic), neural autoencoder, persistence filter, decision-tree rule extraction |
| **Stack** | Python, pandas, scikit-learn, SQLite, Streamlit, pytest, GitHub Actions |

## Results

Evaluated on the 23,421 test points (every point after the first 400 s of normal operation in each experiment, 54 % of them anomalous):

| Detector | F1 | Precision | Recall | False alarm rate | Missed alarm rate | Median delay |
|---|---|---|---|---|---|---|
| Isolation Forest | 0.56 | 0.77 | 0.44 | 15.3 % | 56.2 % | 42 s |
| PCA (Q statistic) | 0.63 | **0.90** | 0.49 | **6.7 %** | 51.1 % | 63 s |
| **Autoencoder (MLP)** | **0.74** | 0.75 | **0.73** | 28.5 % | **27.2 %** | 47 s |
| **3 readable rules** (explaining the autoencoder) | 0.72 | 0.80 | 0.66 | 19.8 % | 34.1 % | 57 s |

* The autoencoder reaches F1 = 0.74, in the same range as the LSTM autoencoder (0.74) on the
  [SKAB leaderboard](https://github.com/waico/SKAB#outlier-detection-problem), with a much smaller model.
  The comparison is indicative only, because the train/test split is not exactly the same.
* **Only 3 rules reproduce 86 % of the autoencoder's decisions** (fidelity) and lose only 0.02 F1.
  They also produce fewer false alarms than the network they explain.
* PCA is the most "cautious" detector: very few false alarms, but it misses half of the faults.
  Which detector you choose depends on the cost of a false alarm compared with a missed fault.

![Detector comparison](reports/figures/metrics.png)

### The rules

These rules were learned automatically from the autoencoder's alarms (see [`reports/rules.txt`](reports/rules.txt)).
Deviations are measured in standard deviations from the machine's own normal baseline:

```
R1: IF flow rate (10 s average) <= -4.09 std            THEN ALARM   -> flow collapses (closed valve, leak)
R2: IF flow rate > -4.09 AND vibration #2 <= 1.51
       AND fluid temperature (10 s average) <= -4.11 std THEN ALARM   -> cold fluid added to the loop
R3: IF flow rate > -4.09 AND vibration #2 (10 s avg) > 1.51
       AND motor temperature variability > 0.15        THEN ALARM   -> mechanical problem (imbalance)
```

These rules make physical sense, which is a good sanity check that the model learned real fault signatures rather than noise.

### Example detections

The blue line is the anomaly score and the dashed line is the threshold learned on normal data only. The red band is the true fault and the red dots are the alarms.

![Timelines](reports/figures/timeline_examples.png)

**Limitation that the plots show:** after a fault ends, the pump does not always return to exactly
its initial state (for example, valve 1 in the middle plot). The detector compares against the *original*
baseline, so it keeps alarming. In production you would re-learn the baseline after each
maintenance intervention. This is a good direction for future work.

## How it works

### 1. ETL into a data warehouse (`src/anomaly/etl.py`)
* **Extract:** downloads 33 of the 34 SKAB experiment files. `other/2.csv` is left out because
  its "normal" baseline already contains a fault.
* **Transform:** parses timestamps, sorts, removes duplicate timestamps, coerces types, and interpolates short gaps.
* **Load:** writes everything into a SQLite **star schema**:

```
dim_experiment ─┐
                ├──< fact_measurement (experiment, time, sensor, value)   292,968 rows
dim_sensor ─────┘
                ├──< fact_label   (ground truth, used ONLY for evaluation)
                └──< fact_alert   (alarms + score + explaining rule, written by the detector)
```

Storing alerts back into the warehouse means other systems (dashboards, a maintenance
assistant, reports) can query them with plain SQL.

### 2. Features (`src/anomaly/features.py`)
Every experiment runs under slightly different conditions, so raw values are not comparable.
Each sensor is therefore expressed relative to the **first 400 s (normal operation) of its own
experiment**: the current deviation `z`, a 10 s rolling average and a 10 s rolling variability.
All windows look only at the past, so this could run online on a real machine.

### 3. Detectors (`src/anomaly/models.py`)
Each detector is trained **on normal data only**. The alarm threshold is the 99th percentile of the scores on
normal data. A **persistence filter** (at least 3 alarms in the last 5 s) removes one-off spikes caused by sensor noise.

### 4. Rule extraction (`src/anomaly/rules.py`)
A depth-3 decision tree is trained to imitate the best detector (a *surrogate model*). Each branch that
leads to "alarm" becomes a rule, and branches that are redundant are merged. No labels are used.

## Run it

```bash
git clone https://github.com/ameni-dhouib/pulseguard.git
cd pulseguard
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
make install          # or: pip install -r requirements.txt && pip install -e .
make etl              # download SKAB + build data/warehouse.db     (~15 s)
make detect           # train, evaluate, write reports/ and alerts  (~15 s on a laptop CPU)
make dashboard        # interactive Streamlit dashboard
make test             # unit tests on synthetic data
```

Example SQL query on the warehouse:

```sql
SELECT e.description, COUNT(*) AS alarms, MIN(a.step) AS first_alarm_s
FROM fact_alert a JOIN dim_experiment e USING (experiment_id)
GROUP BY e.description ORDER BY alarms DESC;
```

## Project structure

```
src/anomaly/
  config.py      all parameters in one place
  etl.py         extract / transform / load + star schema
  features.py    baseline-relative features
  models.py      Isolation Forest, PCA-Q, autoencoder, persistence filter
  rules.py       surrogate decision tree -> IF/THEN rules
  evaluate.py    F1, false/missed alarm rates, detection delay
  detect.py      end-to-end training, evaluation, reports, figures
app/dashboard.py Streamlit dashboard
tests/           pytest unit tests (synthetic data, run in CI)
reports/         metrics, rules and figures produced by `make detect`
```

## Future work
* Re-learn the baseline after maintenance (see the limitation above).
* Sequence models (1D-CNN / LSTM autoencoder) on sliding windows.
* Run the ETL incrementally (streaming) instead of in batch.
* Export the autoencoder to ONNX to run on an edge device next to the pump.

## Data and license
The code is released under the MIT license. The SKAB dataset is **not** included in this repository: it is downloaded
from its [official repository](https://github.com/waico/SKAB) at run time and remains under its own license (GPL-3.0).

> Katser, I. D., & Kozitsin, V. O. (2020). *Skoltech Anomaly Benchmark (SKAB)*. Kaggle. https://doi.org/10.34740/KAGGLE/DSV/1693952
