import json

import numpy as np
import pandas as pd
import pytest

from fraudguard.calibration import CalibratedPipeline, calibrate, fit_platt, reliability_table
from fraudguard.data import FEATURE_COLS, TARGET
from fraudguard.monitoring import (
    build_reference,
    capacity_curve,
    drift_table,
    inject_drift,
    psi_from_proportions,
    sample_stream,
)
from fraudguard.serving import load_local_bundle
from fraudguard.synthetic import make_synthetic_creditcard
from fraudguard.ui_core import LocalBackend, replay_stream
from test_serving import trained_run_dir


# ---------------------------------------------------------------- PSI
def test_psi_is_zero_for_identical_and_grows_with_shift():
    assert psi_from_proportions([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert psi_from_proportions([0.5, 0.5], [0.6, 0.4]) < psi_from_proportions([0.5, 0.5], [0.9, 0.1])


def test_drift_table_flags_a_shifted_feature_only():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"a": rng.normal(size=5000), "b": rng.normal(size=5000)})
    reference = build_reference(ref, ["a", "b"], scores=rng.random(5000) * 0.1)
    live = pd.DataFrame({"a": rng.normal(size=2000) + 1.5, "b": rng.normal(size=2000)})
    table = drift_table(reference, live, scores=rng.random(2000) * 0.1).set_index("signal")
    assert table.loc["a", "status"] == "major shift"
    assert table.loc["b", "status"] == "stable"
    assert table.loc["model score", "status"] == "stable"
    json.dumps(reference)  # the reference must be storable as JSON


def test_inject_drift_changes_only_the_targeted_columns():
    df = make_synthetic_creditcard(200, seed=1)[FEATURE_COLS]
    shifted = inject_drift(df, "amount_spike")
    assert (shifted["Amount"] >= df["Amount"]).all() and shifted["V14"].equals(df["V14"])
    assert inject_drift(df, "none").equals(df)
    with pytest.raises(ValueError):
        inject_drift(df, "meteor")


def test_sample_stream_keeps_every_fraud_and_reweights_legit():
    df = make_synthetic_creditcard(5000, fraud_rate=0.02, seed=2)
    stream = sample_stream(df, legit_frac=0.1, seed=0)
    assert stream[TARGET].sum() == df[TARGET].sum()
    assert stream["weight"].sum() == pytest.approx(len(df), rel=0.02)
    assert stream["Time"].is_monotonic_increasing


# ---------------------------------------------------------------- capacity
def test_capacity_curve_is_monotonic_and_correct_at_the_top():
    scores = np.array([0.9, 0.8, 0.7, 0.1, 0.05, 0.01] * 1000)
    labels = np.array([1, 0, 1, 0, 0, 0] * 1000)
    curve = capacity_curve(scores, labels, np.ones(len(scores)), capacities=[100, 1000, 3000, 10_000])
    assert curve["recall"].is_monotonic_increasing
    assert curve.iloc[0]["precision"] == pytest.approx(1.0)  # the top 60 rows all score 0.9 and are fraud
    assert curve.iloc[-1]["recall"] == pytest.approx(1.0)


# ---------------------------------------------------------------- calibration
class _Raw:
    """Stand-in pipeline whose scores are overconfident."""

    named_steps = {"clf": None}
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        p = np.asarray(X, dtype=float).ravel()
        return np.column_stack([1 - p, p])


def test_platt_scaling_fixes_overconfidence_and_keeps_order():
    rng = np.random.default_rng(3)
    true_p = rng.uniform(0.01, 0.3, 20_000)
    y = (rng.random(20_000) < true_p).astype(int)
    raw = 1 / (1 + np.exp(-3 * np.log(true_p / (1 - true_p))))  # overconfident version of true_p
    model = calibrate(_Raw(), raw.reshape(-1, 1), y)
    assert isinstance(model, CalibratedPipeline)
    cal = model.predict_proba(raw.reshape(-1, 1))[:, 1]
    assert abs(cal.mean() - y.mean()) < abs(raw.mean() - y.mean())
    assert (np.argsort(cal, kind="mergesort") == np.argsort(raw, kind="mergesort")).all()
    assert model.named_steps is _Raw.named_steps
    rows = reliability_table(y, cal)
    assert sum(r["n"] for r in rows) == len(y)


def test_fit_platt_rejects_scores_without_signal():
    with pytest.raises(ValueError):
        fit_platt(np.linspace(0.9, 0.1, 100), np.r_[np.zeros(50), np.ones(50)])


# ---------------------------------------------------------------- replay
def test_replay_stream_summarises_windows_and_reacts_to_an_incident():
    backend = LocalBackend(load_local_bundle(trained_run_dir()))
    df = make_synthetic_creditcard(4000, fraud_rate=0.03, seed=4)
    reference = build_reference(df.iloc[:2000], ["Amount", "V14"], scores=np.full(2000, 0.01))
    stream = df.iloc[2000:].assign(weight=1.0)
    calm, tables, scored = replay_stream(backend, stream, reference, 0.5, window_minutes=60 * 6)
    assert len(calm) == len(tables) and calm["transactions"].sum() == len(stream)
    assert {"fraud_probability", "flagged", "window"} <= set(scored.columns)
    hit, _, _ = replay_stream(backend, stream, reference, 0.5, window_minutes=60 * 6, incident="amount_spike")
    late = hit[hit["incident"]]
    assert len(late) and (late["max_feature_psi"] > calm.loc[late.index, "max_feature_psi"]).all()
