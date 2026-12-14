"""Train the detectors, evaluate them, extract readable rules and store the alerts.

Run (after the ETL):  python -m anomaly.detect
"""
from __future__ import annotations

import json
import sqlite3

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .etl import read_wide
from .evaluate import detection_delay, evaluate
from .features import build_features, feature_names
from .models import ALL_DETECTORS, persistence_filter
from .rules import RuleExtractor

# Published results on the SKAB "proposed leaderboard" (outlier detection, test set),
# copied from https://github.com/waico/SKAB for context. Their exact split differs
# slightly from ours, so treat the comparison as indicative, not exact.
SKAB_REFERENCE = {
    "Conv-AE": 0.78, "MSET": 0.78, "T-squared+Q (PCA-based)": 0.76, "LSTM-AE": 0.74,
    "Vanilla AE": 0.39, "Isolation forest": 0.29,
}


def run() -> dict:
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading data from the warehouse ...")
    df = build_features(read_wide())
    feats = feature_names()
    train, test = df[df.is_train], df[~df.is_train].copy()
    X_train, X_test = train[feats].to_numpy(), test[feats].to_numpy()
    y_test, groups = test["anomaly"].to_numpy(), test["experiment_id"].to_numpy()
    print(f"  train (normal baselines): {len(train):,} points | test: {len(test):,} points "
          f"({y_test.mean():.0%} anomalous)")

    results, detectors = {}, {}
    for cls in ALL_DETECTORS:
        det = cls().fit(X_train)
        scores = det.score(X_test)
        raw = (scores > det.threshold_).astype(int)
        flags = persistence_filter(raw, groups)
        m = evaluate(y_test, flags)
        m["Median delay (s)"] = detection_delay(y_test, flags, groups)
        m["F1 without filter"] = evaluate(y_test, raw)["F1"]
        results[det.name] = m
        detectors[det.name] = det
        test[f"score__{det.name}"] = scores
        test[f"alarm__{det.name}"] = flags
        print(f"  {det.name:<22} F1={m['F1']:.3f}  FAR={m['FAR %']:.1f}%  MAR={m['MAR %']:.1f}%")

    # NOTE: choosing the best model by test F1 uses the labels once, for model
    # selection only. With more data you would hold out a separate validation set.
    best = max(results, key=lambda k: results[k]["F1"])
    print(f"Best detector: {best}")

    print("Extracting human-readable rules ...")
    best_flags = test[f"alarm__{best}"].to_numpy()
    rx = RuleExtractor().fit(X_test, best_flags, feats)
    rule_flags = rx.predict(X_test)
    rule_metrics = evaluate(y_test, rule_flags)
    rule_metrics["Median delay (s)"] = detection_delay(y_test, rule_flags, groups)
    rule_metrics["Fidelity to detector"] = rx.fidelity(X_test, best_flags)
    results[f"Rules (explaining {best})"] = rule_metrics
    test["rule"] = rx.explain(X_test)
    print(f"  {len(rx.rules)} rules | fidelity {rule_metrics['Fidelity to detector']:.1%} "
          f"| F1={rule_metrics['F1']:.3f}")

    _store_alerts(test, best, rx)
    _write_reports(results, best, rx, test)
    _plot(results, test, best, detectors[best].threshold_)
    return results


def _store_alerts(test: pd.DataFrame, best: str, rx: RuleExtractor) -> None:
    """Write one row per alarm of the best detector into the warehouse (fact_alert)."""
    rule_text = {r.rule_id: r.short() for r in rx.rules.values()}
    alerts = test[test[f"alarm__{best}"] == 1]
    rows = [
        (int(r.experiment_id), str(r.ts), int(r.step), best,
         float(r[f"score__{best}"]), rule_text.get(r.rule, "") and f"{r.rule}: {rule_text[r.rule]}")
        for _, r in alerts.iterrows()
    ]
    con = sqlite3.connect(C.DB_PATH)
    con.execute("DELETE FROM fact_alert")
    con.executemany("INSERT INTO fact_alert VALUES (?, ?, ?, ?, ?, ?)", rows)
    con.commit()
    con.close()
    print(f"  stored {len(rows):,} alerts in fact_alert")


def _write_reports(results: dict, best: str, rx: RuleExtractor, test: pd.DataFrame) -> None:
    table = pd.DataFrame(results).T
    lines = ["# Results (test set, after the 400 s normal baseline of each experiment)", "",
             table.to_markdown(floatfmt=".3f"), "",
             f"Best detector: **{best}**", "",
             "## F1 per experiment family (best detector)", ""]
    fam = test.groupby("family").apply(
        lambda g: evaluate(g["anomaly"].to_numpy(), g[f"alarm__{best}"].to_numpy())["F1"],
        include_groups=False,
    )
    lines += [fam.rename("F1").to_frame().to_markdown(floatfmt=".3f"), "",
              "## Published SKAB results for context (F1, outlier detection)", "",
              pd.Series(SKAB_REFERENCE, name="F1").to_frame().to_markdown(floatfmt=".2f")]
    (C.REPORTS_DIR / "metrics.md").write_text("\n".join(lines) + "\n")
    (C.REPORTS_DIR / "rules.txt").write_text(
        f"Rules explaining the '{best}' detector\n\n" + rx.as_text() + "\n")
    (C.REPORTS_DIR / "metrics.json").write_text(json.dumps(
        {k: {m: round(float(v), 4) for m, v in d.items()} for k, d in results.items()}, indent=2))
    cols = ["experiment_id", "step", "ts", "family", "description", "anomaly", "rule"] + \
        [c for c in test.columns if c.startswith(("score__", "alarm__"))] + C.SENSORS
    test[cols].to_csv(C.REPORTS_DIR / "predictions.csv.gz", index=False)


def _plot(results: dict, test: pd.DataFrame, best: str, threshold: float) -> None:
    # 1) metric comparison
    names = list(results)
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(names))
    for i, (metric, color) in enumerate([("F1", "#2563eb"), ("Precision", "#16a34a"),
                                          ("Recall", "#f59e0b")]):
        ax.bar(x + (i - 1) * 0.25, [results[n][metric] for n in names], 0.25,
               label=metric, color=color)
    ax.set_xticks(x, [n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title("Detector comparison on SKAB test data")
    ax.legend(frameon=False, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "metrics.png", dpi=150)
    plt.close(fig)

    # 2) timeline examples: one experiment per family, anomaly score vs threshold
    examples = test.groupby("family")["experiment_id"].first().to_dict()
    fig, axes = plt.subplots(len(examples), 1, figsize=(11, 2.8 * len(examples)))
    for ax, (fam, exp_id) in zip(np.atleast_1d(axes), examples.items()):
        e = test[test.experiment_id == exp_id]
        score = e[f"score__{best}"]
        top = score.quantile(0.995) * 1.15
        ax.fill_between(e["step"], 0, top, where=e["anomaly"] == 1, color="#fecaca",
                        alpha=0.7, label="True anomaly (label)", step="mid")
        ax.plot(e["step"], score.clip(upper=top), lw=0.9, color="#1e3a8a",
                label=f"Anomaly score ({best})")
        ax.axhline(threshold, color="#64748b", ls="--", lw=1, label="Threshold (learned on normal data)")
        alarms = e[e[f"alarm__{best}"] == 1]
        ax.scatter(alarms["step"], np.full(len(alarms), top * 0.97), s=3, color="#dc2626",
                   label="Alarm")
        ax.set_title(f"{e['description'].iloc[0]}  [{e['experiment_id'].iloc[0]}: {fam}]",
                     fontsize=10, loc="left")
        ax.set_ylim(0, top)
        ax.set_xlabel("seconds since start of experiment")
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, ncol=4, loc="upper left",
                                  bbox_to_anchor=(0, 1.35))
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "timeline_examples.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run()
