"""Feature engineering.

Each SKAB experiment runs the pump under slightly different conditions (e.g. the
water temperature differs between days), so raw values are not comparable across
experiments. We therefore express every sensor relative to the *normal baseline*
of its own experiment (its first BASELINE_ROWS seconds):

    z        = (value - baseline_mean) / baseline_std      how far from normal right now
    zmean    = rolling mean of z over ROLLING_WINDOW s      sustained drift
    zstd     = rolling std  of z over ROLLING_WINDOW s      sudden instability / vibration

All rolling windows look only at the past (causal), so the features could be
computed online on a real machine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

MIN_STD = 1e-3  # avoid dividing by ~0 for sensors that are almost constant


def feature_names() -> list[str]:
    names = []
    for s in C.SENSORS:
        names += [f"{s}__z", f"{s}__zmean", f"{s}__zstd"]
    return names


def _experiment_features(exp: pd.DataFrame) -> pd.DataFrame:
    base = exp.iloc[: C.BASELINE_ROWS]
    out = pd.DataFrame(index=exp.index)
    for s in C.SENSORS:
        mu, sd = base[s].mean(), max(base[s].std(), MIN_STD)
        z = (exp[s] - mu) / sd
        out[f"{s}__z"] = z
        out[f"{s}__zmean"] = z.rolling(C.ROLLING_WINDOW, min_periods=1).mean()
        out[f"{s}__zstd"] = z.rolling(C.ROLLING_WINDOW, min_periods=2).std().fillna(0.0)
    out["is_train"] = np.arange(len(exp)) < C.BASELINE_ROWS
    return out


def build_features(wide: pd.DataFrame) -> pd.DataFrame:
    """Return `wide` with feature columns and an `is_train` flag appended."""
    parts = [_experiment_features(g) for _, g in wide.groupby("experiment_id", sort=True)]
    feats = pd.concat(parts).loc[wide.index]
    return pd.concat([wide, feats], axis=1)


def pretty_feature(name: str) -> str:
    """'Current__zmean' -> 'Current (10 s average, in std. dev. from normal)'."""
    sensor, kind = name.split("__")
    return {
        "z": f"{sensor} (deviation from normal, in std. dev.)",
        "zmean": f"{sensor} ({C.ROLLING_WINDOW} s average deviation)",
        "zstd": f"{sensor} ({C.ROLLING_WINDOW} s variability)",
    }[kind]
