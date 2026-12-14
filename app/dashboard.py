"""Interactive dashboard for maintenance engineers.

Run:  streamlit run app/dashboard.py
(after `python -m anomaly.etl` and `python -m anomaly.detect`)
"""
import json
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DB = ROOT / "data" / "warehouse.db"

st.set_page_config(page_title="PulseGuard", layout="wide")
st.title("PulseGuard: industrial pump anomaly monitor")
st.caption("Unsupervised detection on the SKAB water-pump testbed, with readable rules "
           "explaining every alarm.")

if not (REPORTS / "predictions.csv.gz").exists():
    st.error("No results yet. Run `python -m anomaly.etl` then `python -m anomaly.detect`.")
    st.stop()


@st.cache_data
def load():
    preds = pd.read_csv(REPORTS / "predictions.csv.gz")
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    rules = (REPORTS / "rules.txt").read_text()
    return preds, metrics, rules


preds, metrics, rules = load()
models = [c.removeprefix("alarm__") for c in preds.columns if c.startswith("alarm__")]
sensors = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
           "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS"]

with st.sidebar:
    st.header("Settings")
    exps = preds.drop_duplicates("experiment_id")[["experiment_id", "family", "description"]]
    labels = {r.experiment_id: f"#{r.experiment_id} {r.family}: {r.description}"
              for r in exps.itertuples()}
    exp_id = st.selectbox("Experiment", list(labels), format_func=labels.get)
    model = st.selectbox("Detector", models, index=len(models) - 1)
    shown = st.multiselect("Sensors to plot", sensors,
                           default=["Accelerometer1RMS", "Volume Flow RateRMS", "Current"])

m = metrics[model]
c1, c2, c3, c4 = st.columns(4)
c1.metric("F1 (all experiments)", f"{m['F1']:.2f}")
c2.metric("False alarm rate", f"{m['FAR %']:.1f} %")
c3.metric("Missed alarm rate", f"{m['MAR %']:.1f} %")
c4.metric("Median detection delay", f"{m['Median delay (s)']:.0f} s")

e = preds[preds.experiment_id == exp_id].set_index("step")

st.subheader("Anomaly score")
chart = pd.DataFrame({
    "anomaly score": e[f"score__{model}"],
    "true anomaly (label)": e["anomaly"] * e[f"score__{model}"].quantile(0.99),
})
st.line_chart(chart, height=250)

st.subheader("Sensor signals")
if shown:
    norm = e[shown].apply(lambda s: (s - s.mean()) / (s.std() or 1))
    st.line_chart(norm, height=250)
    st.caption("Signals are standardised so they fit on one axis.")

st.subheader("Alarms and the rule that explains them")
alarms = e[e[f"alarm__{model}"] == 1].reset_index()
if alarms.empty:
    st.success("No alarm in this experiment.")
else:
    first = int(alarms["step"].min())
    truth = e[e.anomaly == 1]
    start = int(truth.index.min()) if not truth.empty else None
    msg = f"{len(alarms)} alarm points. First alarm at t = {first} s"
    if start is not None:
        msg += f" (anomaly really started at t = {start} s, delay {first - start} s)."
    st.warning(msg)
    by_rule = alarms["rule"].fillna("no rule").value_counts().rename("points")
    st.dataframe(by_rule, width="stretch")

with st.expander("All rules (learned from the autoencoder's alarms)"):
    st.code(rules, language="text")

with st.expander("Alerts stored in the data warehouse (SQL)"):
    if DB.exists():
        con = sqlite3.connect(DB)
        q = ("SELECT a.step, a.score, a.rule FROM fact_alert a "
             "WHERE a.experiment_id = ? ORDER BY a.step LIMIT 200")
        st.dataframe(pd.read_sql(q, con, params=(int(exp_id),)), width="stretch")
        con.close()
