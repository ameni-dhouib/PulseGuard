"""Human-interpretable rules that explain the ML detector.

A black-box detector says "anomaly" but not *why*. Maintenance engineers need the
why. We train a shallow decision tree (a *surrogate model*) to imitate the detector's
alarms, then turn every tree branch that ends in "alarm" into an IF ... THEN rule,
for example:

    R1: IF Accelerometer1RMS (10 s variability) > 2.4
        AND Current (deviation from normal) <= 1.8   THEN ALARM

Labels are never used to build the rules (only the detector's own output), so the
whole pipeline stays unsupervised. Labels are used afterwards only to *evaluate*.

Fidelity = how often the rules agree with the detector they explain.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .features import pretty_feature


@dataclass
class Rule:
    rule_id: str
    leaf: int
    conditions: list[str] = field(default_factory=list)
    support: int = 0  # number of points that reach this rule in the data it was fitted on

    def text(self) -> str:
        return f"{self.rule_id}: IF " + "\n      AND ".join(self.conditions) + "  THEN ALARM"

    def short(self) -> str:
        return " AND ".join(self.conditions)


class RuleExtractor:
    def __init__(self, max_depth: int = C.RULE_TREE_DEPTH):
        self.tree = DecisionTreeClassifier(
            max_depth=max_depth, min_samples_leaf=50, random_state=C.RANDOM_STATE
        )
        self.rules: dict[int, Rule] = {}

    def fit(self, X: np.ndarray, detector_flags: np.ndarray, names: list[str]) -> "RuleExtractor":
        self.names = names
        self.tree.fit(X, detector_flags)
        self._extract()
        nodes = self._rule_nodes(X)
        for node, rule in self.rules.items():
            rule.support = int((nodes == node).sum())
        return self

    def _extract(self) -> None:
        t = self.tree.tree_
        found: list[tuple[int, list[str]]] = []

        def is_alarm(node: int) -> bool:
            return np.argmax(t.value[node][0]) == 1

        def all_alarm(node: int) -> bool:
            """True if every leaf below `node` is an alarm (then the split is useless)."""
            if t.children_left[node] == -1:
                return is_alarm(node)
            return all_alarm(t.children_left[node]) and all_alarm(t.children_right[node])

        def walk(node: int, bounds: dict[int, list[float | None]]) -> None:
            if t.children_left[node] == -1 or all_alarm(node):  # (merged) leaf
                if is_alarm(node) or all_alarm(node):
                    found.append((node, self._format(bounds)))
                return
            f, thr = t.feature[node], t.threshold[node]
            lo, hi = bounds.get(f, [None, None])
            walk(t.children_left[node], {**bounds, f: [lo, thr if hi is None else min(hi, thr)]})
            walk(t.children_right[node], {**bounds, f: [thr if lo is None else max(lo, thr), hi]})

        walk(0, {})
        self.rules = {
            node: Rule(rule_id=f"R{i + 1}", leaf=node, conditions=conds)
            for i, (node, conds) in enumerate(found)
        }
        # map every real leaf of the tree to the (possibly merged) rule node above it
        self._leaf_to_node: dict[int, int] = {}

        def leaves_below(node: int) -> list[int]:
            if t.children_left[node] == -1:
                return [node]
            return leaves_below(t.children_left[node]) + leaves_below(t.children_right[node])

        for node in self.rules:
            for leaf in leaves_below(node):
                self._leaf_to_node[leaf] = node

    def _format(self, bounds: dict[int, list[float | None]]) -> list[str]:
        conds = []
        for f, (lo, hi) in bounds.items():
            label = pretty_feature(self.names[f])
            if lo is not None and hi is not None:
                conds.append(f"{lo:.2f} < {label} <= {hi:.2f}")
            elif lo is not None:
                conds.append(f"{label} > {lo:.2f}")
            else:
                conds.append(f"{label} <= {hi:.2f}")
        return conds

    def _rule_nodes(self, X: np.ndarray) -> np.ndarray:
        """Rule node reached by each row (-1 if the row reaches a 'normal' leaf)."""
        return np.array([self._leaf_to_node.get(l, -1) for l in self.tree.apply(X)])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.tree.predict(X)

    def explain(self, X: np.ndarray) -> list[str]:
        """For each row, the id of the rule that fires, or '' if no alarm rule fires."""
        return [self.rules[n].rule_id if n in self.rules else "" for n in self._rule_nodes(X)]

    def fidelity(self, X: np.ndarray, detector_flags: np.ndarray) -> float:
        return float((self.predict(X) == detector_flags).mean())

    def as_text(self) -> str:
        return "\n\n".join(r.text() + f"\n      (covers {r.support} points)"
                           for r in self.rules.values())
