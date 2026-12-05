"""Create the demo data for the Streamlit app from the real dataset (held-out test window only).

    python scripts/make_demo_samples.py

Writes app/demo_samples.json (a few single transactions chosen to show hits, misses and a false alarm
of the champion in deploy/champion) and app/demo_batch.csv (a small labelled batch).
The rows are an excerpt of the public Kaggle dataset (ULB Machine Learning Group); none were used for training.
"""

from __future__ import annotations

import json
from pathlib import Path

from fraudguard.config import load_config
from fraudguard.data import FEATURE_COLS, TARGET, load_data, split_data
from fraudguard.monitoring import MONITORED_FEATURES, build_reference, sample_stream
from fraudguard.serving import load_local_bundle
from fraudguard.ui_core import build_demo_batch, pick_demo_samples, pick_showcase_samples

OUT = Path("app")


def main() -> None:
    cfg = load_config("configs/train.yaml")
    df, _ = load_data(cfg["data"]["path"], cfg["data"]["drop_duplicates"])
    splits = split_data(df, **{k: cfg["split"][k] for k in ("strategy", "test_size", "val_size", "seed")})
    test = splits.test

    OUT.mkdir(exist_ok=True)
    model_dir = Path("deploy/champion")
    if (model_dir / "model.joblib").exists():
        # pick cases that show the champion's hits, misses and false alarms
        bundle = load_local_bundle(model_dir)
        scores = bundle.model.predict_proba(test[FEATURE_COLS])[:, 1]
        samples = pick_showcase_samples(test, scores, bundle.threshold)
    else:
        samples = pick_demo_samples(test, n_each=3, seed=cfg["split"]["seed"])
    (OUT / "demo_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")

    if (model_dir / "model.joblib").exists():
        # live-monitoring demo: the test window as a (down-sampled) stream, and a drift reference built from
        # the validation window, the most recent data before "deployment". (Against the older training window,
        # V1 and V3 already show PSI > 1: a real day-over-day shift that a monitor would flag constantly.)
        stream = sample_stream(test, legit_frac=0.1, seed=cfg["split"]["seed"])
        stream[FEATURE_COLS] = stream[FEATURE_COLS].round(5)
        stream.to_csv(OUT / "demo_stream.csv.gz", index=False, compression="gzip")
        val_scores = bundle.model.predict_proba(splits.val[FEATURE_COLS])[:, 1]
        reference = build_reference(splits.val, MONITORED_FEATURES, scores=val_scores)
        (OUT / "monitoring_reference.json").write_text(json.dumps(reference, indent=1), encoding="utf-8")
        print(f"Wrote a {len(stream):,}-row stream ({int(stream[TARGET].sum())} frauds) and the drift reference")

    batch = build_demo_batch(test, n_legit=300, seed=cfg["split"]["seed"])
    batch.to_csv(OUT / "demo_batch.csv", index=False)

    print(f"Wrote {len(samples)} samples and a {len(batch)}-row weighted batch ({int(batch[TARGET].sum())} frauds, "
          f"weights sum to {batch['weight'].sum():,.0f} = test window size) to {OUT}/")


if __name__ == "__main__":
    main()
