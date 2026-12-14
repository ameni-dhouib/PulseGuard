"""Evaluation metrics, using the same definitions as the SKAB outlier leaderboard.

F1  : harmonic mean of precision and recall (higher is better)
FAR : False Alarm Rate  = FP / (FP + TN), share of normal points that raised an alarm
MAR : Missed Alarm Rate = FN / (FN + TP), share of anomalous points that were missed
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "FAR %": 100 * fp / max(fp + tn, 1),
        "MAR %": 100 * fn / max(fn + tp, 1),
    }


def detection_delay(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> float:
    """Median number of seconds between the start of an anomaly and the first alarm.

    Computed per experiment (each SKAB experiment contains one anomaly episode).
    Experiments where the anomaly is never detected are ignored here (they already
    count in MAR).
    """
    delays = []
    for g in np.unique(groups):
        idx = groups == g
        yt, yp = y_true[idx], y_pred[idx]
        if yt.sum() == 0:
            continue
        start = int(np.argmax(yt == 1))
        hits = np.where((yp == 1) & (np.arange(len(yp)) >= start))[0]
        if len(hits):
            delays.append(hits[0] - start)
    return float(np.median(delays)) if delays else float("nan")
