"""Unsupervised anomaly detectors.

All detectors share the same small interface:

    det.fit(X_train)          learn what "normal" looks like (no labels used!)
    det.score(X)              anomaly score, higher = more abnormal
    det.predict(X)            0/1 flags: score above the threshold learned on X_train

The threshold is the THRESHOLD_PERCENTILE-th percentile of the scores on the normal
training data, i.e. we accept ~1% false alarms on normal data by design.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from . import config as C


class Detector:
    name = "base"

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.threshold_: float | None = None

    # subclasses implement these two
    def _fit(self, X: np.ndarray) -> None: ...
    def _score(self, X: np.ndarray) -> np.ndarray: ...

    def fit(self, X: np.ndarray) -> "Detector":
        Xs = self.scaler.fit_transform(X)
        self._fit(Xs)
        self.threshold_ = float(np.percentile(self._score(Xs), C.THRESHOLD_PERCENTILE))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self._score(self.scaler.transform(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.score(X) > self.threshold_).astype(int)


class IsolationForestDetector(Detector):
    """Isolates points with random splits; anomalies are isolated in fewer splits."""
    name = "Isolation Forest"

    def _fit(self, X):
        self.model = IsolationForest(n_estimators=300, random_state=C.RANDOM_STATE, n_jobs=-1)
        self.model.fit(X)

    def _score(self, X):
        return -self.model.score_samples(X)


class PCADetector(Detector):
    """Classic process-monitoring method (Q / SPE statistic).

    PCA learns the main correlations between sensors on normal data. A point that
    breaks those correlations cannot be reconstructed well -> high error.
    """
    name = "PCA (Q statistic)"

    def _fit(self, X):
        self.model = PCA(n_components=0.95, random_state=C.RANDOM_STATE).fit(X)

    def _score(self, X):
        recon = self.model.inverse_transform(self.model.transform(X))
        return ((X - recon) ** 2).sum(axis=1)


class AutoencoderDetector(Detector):
    """Small neural network trained to copy its input through a bottleneck.

    Trained only on normal data, so it reconstructs normal behaviour well and
    abnormal behaviour badly. The reconstruction error is the anomaly score.
    """
    name = "Autoencoder (MLP)"

    def _fit(self, X):
        self.model = MLPRegressor(
            hidden_layer_sizes=(16, 6, 16), activation="tanh", alpha=1e-3,
            max_iter=400, early_stopping=True, random_state=C.RANDOM_STATE,
        )
        self.model.fit(X, X)

    def _score(self, X):
        return ((X - self.model.predict(X)) ** 2).mean(axis=1)


ALL_DETECTORS = [IsolationForestDetector, PCADetector, AutoencoderDetector]


def persistence_filter(flags: np.ndarray, groups: np.ndarray,
                       window: int = C.PERSISTENCE_WINDOW,
                       min_hits: int = C.PERSISTENCE_MIN_HITS) -> np.ndarray:
    """Keep an alarm only if >= min_hits of the last `window` points were flagged.

    This is a standard trick in industrial monitoring to suppress one-off spikes
    (sensor noise) that would otherwise create many false alarms. It is applied per
    experiment so that windows never cross experiment boundaries.
    """
    out = np.zeros_like(flags)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        f = flags[idx].astype(float)
        hits = np.convolve(f, np.ones(window), mode="full")[: len(f)]
        out[idx] = (hits >= min_hits).astype(int)
    return out
