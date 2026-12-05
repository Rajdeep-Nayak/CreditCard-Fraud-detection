"""Probability calibration that keeps the model explainable.

Class weights (needed for the 0.17 % fraud rate) and boosting distort predicted probabilities, so a
raw score of 0.3 is not a 30 % chance of fraud. Platt scaling on the log-odds, fitted on the
validation window, maps scores to real-world probabilities. It is monotonic, so the ranking, PR-AUC and the
cost-optimal *set* of flagged transactions are unchanged; only the numbers become meaningful.

`CalibratedPipeline` wraps the fitted sklearn Pipeline and still exposes `named_steps`, so the
app's TreeSHAP explanations keep working on the underlying model.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

_CLIP = 1e-15  # tiny, so near-zero scores keep their order (no ties, ranking unchanged)


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _CLIP, 1 - _CLIP)
    return np.log(p / (1 - p))


class CalibratedPipeline:
    """A fitted pipeline + Platt scaling: p = sigmoid(a * logit(raw) + b)."""

    def __init__(self, pipeline, a: float, b: float):
        self.pipeline = pipeline
        self.a = float(a)
        self.b = float(b)

    @property
    def named_steps(self):
        return self.pipeline.named_steps

    @property
    def classes_(self):
        return self.pipeline.classes_

    def raw_proba(self, X) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def predict_proba(self, X) -> np.ndarray:
        z = self.a * _logit(self.raw_proba(X)) + self.b
        p = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def fit_platt(raw_scores, y_true) -> tuple[float, float]:
    """Fit a, b of sigmoid(a * logit(raw) + b) by (nearly unregularised) logistic regression."""
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(_logit(raw_scores).reshape(-1, 1), np.asarray(y_true).astype(int))
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    if a <= 0:
        raise ValueError("Calibration produced a non-increasing mapping; the model scores carry no signal.")
    return a, b


def calibrate(pipeline, X_cal, y_cal) -> CalibratedPipeline:
    a, b = fit_platt(pipeline.predict_proba(X_cal)[:, 1], y_cal)
    return CalibratedPipeline(pipeline, a, b)


def reliability_table(y_true, y_score, bins=(0, 0.001, 0.01, 0.05, 0.2, 0.5, 1.0000001)) -> list[dict]:
    """Mean predicted vs. observed fraud rate per score bin (for a calibration plot)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, dtype=float)
    idx = np.digitize(s, bins[1:-1])
    rows = []
    for k in range(len(bins) - 1):
        mask = idx == k
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin": f"{bins[k]:g}-{min(bins[k + 1], 1):g}",
                "n": int(mask.sum()),
                "mean_predicted": float(s[mask].mean()),
                "observed_rate": float(y[mask].mean()),
                "frauds": int(y[mask].sum()),
            }
        )
    return rows
