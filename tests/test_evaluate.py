import numpy as np
import pandas as pd

from fraudguard.evaluate import bootstrap_ci, walk_forward_folds
from fraudguard.serving import default_model_dir


def test_walk_forward_folds_never_validate_on_the_past():
    dev = pd.DataFrame({"Time": np.random.default_rng(0).permutation(1000)})
    folds = list(walk_forward_folds(dev, n_folds=4, min_train_frac=0.4))
    assert len(folds) == 4
    previous_end = None
    for train_idx, val_idx in folds:
        assert dev.loc[train_idx, "Time"].max() < dev.loc[val_idx, "Time"].min()
        assert not set(train_idx) & set(val_idx)
        if previous_end is not None:
            assert len(train_idx) > previous_end  # expanding window
        previous_end = len(train_idx)
    assert sum(len(v) for _, v in folds) == 600


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(1)
    y = (rng.random(3000) < 0.05).astype(int)
    score = np.clip(y * 0.3 + rng.random(3000) * 0.7, 0, 1)
    ci = bootstrap_ci(y, score, threshold=0.5, n_boot=200)
    for key in ("pr_auc", "precision", "recall"):
        assert ci[key]["low"] <= ci[key]["point"] <= ci[key]["high"]
        assert 0 <= ci[key]["low"] < ci[key]["high"] <= 1 + 1e-9


def test_committed_champion_is_found_from_a_fresh_clone():
    assert (default_model_dir() / "model.joblib").exists()
