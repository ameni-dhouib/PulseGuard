"""Fast unit tests that do not need the real dataset (synthetic data only)."""
import numpy as np
import pandas as pd

from anomaly import config as C
from anomaly.evaluate import detection_delay, evaluate
from anomaly.features import build_features, feature_names
from anomaly.models import ALL_DETECTORS, persistence_filter
from anomaly.rules import RuleExtractor


def synthetic(n=700, start=500, exp_id=1, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({s: rng.normal(10, 1, n) for s in C.SENSORS})
    # a clear fault, like a closed valve: flow drops, motor current and vibration rise
    df.loc[start:, "Volume Flow RateRMS"] -= 8
    df.loc[start:, "Current"] += 6
    df.loc[start:, "Accelerometer1RMS"] += 6
    df["anomaly"] = (np.arange(n) >= start).astype(int)
    df["experiment_id"] = exp_id
    df["step"] = np.arange(n)
    return df


def test_features_shape_and_baseline():
    df = build_features(synthetic())
    assert set(feature_names()) <= set(df.columns)
    assert df["is_train"].sum() == C.BASELINE_ROWS
    base_z = df.loc[df.is_train, "Current__z"]
    assert abs(base_z.mean()) < 1e-6  # baseline is centred by construction


def test_detectors_find_obvious_fault():
    df = build_features(pd.concat([synthetic(exp_id=1), synthetic(exp_id=2, seed=1)],
                                  ignore_index=True))
    feats = feature_names()
    train, test = df[df.is_train], df[~df.is_train]
    for cls in ALL_DETECTORS:
        det = cls().fit(train[feats].to_numpy())
        flags = det.predict(test[feats].to_numpy())
        assert evaluate(test["anomaly"].to_numpy(), flags)["F1"] > 0.9, cls.name


def test_persistence_filter_removes_isolated_spikes():
    flags = np.array([0, 1, 0, 0, 0, 1, 1, 1, 1, 0])
    out = persistence_filter(flags, np.zeros(10), window=3, min_hits=2)
    assert out[1] == 0           # lone spike suppressed
    assert out[6:9].all()        # sustained alarm kept


def test_metrics_and_delay():
    y = np.array([0, 0, 1, 1, 1, 1])
    p = np.array([0, 0, 0, 1, 1, 1])
    m = evaluate(y, p)
    assert m["Precision"] == 1.0 and m["FAR %"] == 0.0
    assert detection_delay(y, p, np.zeros(6)) == 1


def test_rules_are_readable_and_faithful():
    df = build_features(synthetic())
    feats = feature_names()
    X = df[feats].to_numpy()
    y = df["anomaly"].to_numpy()
    rx = RuleExtractor().fit(X, y, feats)
    assert rx.fidelity(X, y) > 0.95
    faulty = ("Volume Flow RateRMS", "Current", "Accelerometer1RMS")
    assert any(f in r.short() for r in rx.rules.values() for f in faulty)
    assert rx.explain(X[-1:])[0].startswith("R")
