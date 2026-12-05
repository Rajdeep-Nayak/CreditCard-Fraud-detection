"""Production-style monitoring: data drift (PSI) and score drift, framework-free.

PSI (population stability index) compares how a feature is distributed in a live window against a
reference window (the most recent data before deployment). Rule of thumb used by credit-risk teams:
    PSI < 0.10  stable      0.10 - 0.25  moderate shift, investigate      > 0.25  major shift, retrain
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

PSI_WARN, PSI_ALERT = 0.10, 0.25
SCORE_BINS = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0000001]
EPS = 1e-4


def _finite_edges(edges: Sequence[float]) -> np.ndarray:
    e = np.asarray(edges, dtype=float)
    return np.where(np.isinf(e), np.sign(e) * 1e300, e)


def _proportions(values: np.ndarray, edges, weights: np.ndarray | None = None) -> np.ndarray:
    edges = _finite_edges(edges)
    counts, _ = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges, weights=weights)
    total = counts.sum()
    props = counts / total if total else np.zeros_like(counts, dtype=float)
    return np.clip(props, EPS, None)


def psi_from_proportions(expected: Sequence[float], actual: Sequence[float]) -> float:
    e, a = np.clip(np.asarray(expected, float), EPS, None), np.clip(np.asarray(actual, float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def build_reference(df: pd.DataFrame, features: Sequence[str], scores=None, n_bins: int = 10) -> dict:
    """Quantile bin edges and proportions per feature (and for the score) from a reference window."""
    ref: dict = {"features": {}, "n_rows": int(len(df))}
    for feature in features:
        values = df[feature].to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        ref["features"][feature] = {
            "edges": [float(x) for x in edges],
            "proportions": [float(x) for x in _proportions(values, edges)],
        }
    if scores is not None:
        edges = np.asarray(SCORE_BINS)
        ref["score"] = {"edges": SCORE_BINS, "proportions": [float(x) for x in _proportions(np.asarray(scores), edges)]}
    return ref


def drift_table(reference: dict, window: pd.DataFrame, weights=None, scores=None) -> pd.DataFrame:
    """PSI of every reference feature (and the score) for one live window, worst first."""
    w = None if weights is None else np.asarray(weights, dtype=float)
    rows = []
    for feature, spec in reference["features"].items():
        actual = _proportions(window[feature].to_numpy(dtype=float), _finite_edges(spec["edges"]), w)
        rows.append({"signal": feature, "psi": psi_from_proportions(spec["proportions"], actual)})
    if scores is not None and "score" in reference:
        spec = reference["score"]
        actual = _proportions(np.asarray(scores, dtype=float), np.asarray(spec["edges"]), w)
        rows.append({"signal": "model score", "psi": psi_from_proportions(spec["proportions"], actual)})
    table = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    table["status"] = [status(p) for p in table["psi"]]
    return table


def status(psi: float) -> str:
    if psi >= PSI_ALERT:
        return "major shift"
    if psi >= PSI_WARN:
        return "investigate"
    return "stable"


def inject_drift(window: pd.DataFrame, kind: str, strength: float = 1.0) -> pd.DataFrame:
    """Simulated incidents for the demo, so viewers can watch the monitor react."""
    out = window.copy()
    if kind == "amount_spike":  # e.g. a new merchant category with much larger tickets
        out["Amount"] = out["Amount"] * (1 + 4 * strength)
    elif kind == "feature_shift":  # e.g. an upstream pipeline bug that shifts a key signal
        out["V14"] = out["V14"] - 2.5 * strength
        out["V12"] = out["V12"] - 2.0 * strength
    elif kind != "none":
        raise ValueError(f"Unknown drift kind {kind!r}")
    return out


MONITORED_FEATURES = ["Amount", "V12", "V14", "V11", "V4", "V10", "V17", "V16", "V3", "V1", "V7"]


def sample_stream(window: pd.DataFrame, legit_frac: float = 0.1, seed: int = 42, target: str = "Class") -> pd.DataFrame:
    """Every fraud plus a random share of legitimate rows, in time order, with a `weight` column so the
    sample still stands for the full window (each kept legitimate row represents 1/legit_frac rows)."""
    fraud = window[window[target] == 1].assign(weight=1.0)
    legit = window[window[target] == 0].sample(frac=legit_frac, random_state=seed).assign(weight=1.0 / legit_frac)
    return pd.concat([fraud, legit]).sort_values("Time", kind="mergesort").reset_index(drop=True)


def capacity_curve(scores, labels, amounts, weights=None, capacities: Sequence[int] | None = None) -> pd.DataFrame:
    """What a fixed review team catches if it reviews the top-K riskiest transactions.

    Capacities are alerts per 10,000 transactions. `weights` lets a down-sampled batch stand for the
    full population (each legitimate row may represent several real ones).
    """
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    amt = np.asarray(amounts, float)
    w = np.ones(len(s)) if weights is None else np.asarray(weights, float)
    order = np.argsort(-s, kind="mergesort")
    s, y, amt, w = s[order], y[order], amt[order], w[order]
    cum_w = np.cumsum(w)
    total, frauds, fraud_amount = w.sum(), (w * y).sum(), (w * y * amt).sum()
    capacities = capacities or [1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 75, 100]
    rows = []
    for k in capacities:
        budget = k / 10_000 * total
        n = int(np.searchsorted(cum_w, budget, side="right"))
        reviewed = w[:n].sum()
        caught = (w[:n] * y[:n]).sum()
        rows.append(
            {
                "alerts_per_10k": k,
                "reviews": float(reviewed),
                "frauds_caught": float(caught),
                "precision": float(caught / reviewed) if reviewed else 0.0,
                "recall": float(caught / frauds) if frauds else 0.0,
                "fraud_amount_caught_pct": float((w[:n] * y[:n] * amt[:n]).sum() / fraud_amount * 100)
                if fraud_amount
                else 0.0,
                "score_cutoff": float(s[n - 1]) if n else 1.0,
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    """Drift report for an API prediction log:  python -m fraudguard.monitoring --log logs/predictions.jsonl"""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="PSI drift report for logged predictions.")
    parser.add_argument("--log", required=True, help="JSONL file written by the API (FRAUD_PREDICTION_LOG)")
    parser.add_argument("--reference", default="app/monitoring_reference.json")
    args = parser.parse_args(argv)

    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    window = pd.read_json(args.log, lines=True)
    table = drift_table(reference, window, scores=window.get("fraud_probability"))
    print(f"{len(window):,} logged predictions vs. a reference of {reference['n_rows']:,} rows")
    print(table.to_string(index=False, formatters={"psi": "{:.3f}".format}))


if __name__ == "__main__":
    main()
