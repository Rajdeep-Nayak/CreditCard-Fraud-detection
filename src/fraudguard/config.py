"""Config loading: YAML file + defaults + CLI overrides, with basic validation."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "data": {"path": "data/raw/creditcard.csv", "drop_duplicates": True},
    "split": {"strategy": "time", "test_size": 0.2, "val_size": 0.2, "seed": 42},
    "features": {"use_time_features": True, "log_amount": True},
    "imbalance": "class_weight",
    "calibration": "none",  # none | sigmoid (Platt scaling on the validation window)
    "model": {"name": "hgb", "params": {}},
    "threshold": {
        "strategy": "cost",
        "fn_cost_mode": "amount",
        "cost_fn": 100.0,
        "cost_fp": 5.0,
        "min_precision": 0.8,
    },
    "tracking": {"enabled": True, "uri": "sqlite:///mlflow.db", "experiment": "credit-card-fraud"},
    "registry": {
        "model_name": "fraud-detector",
        "champion_alias": "champion",
        "promote_metric": "val_pr_auc",   # threshold-free, so not biased by the tuned threshold
        "min_improvement": 0.0,           # a challenger must beat the champion by more than this
    },
    "outputs": {"dir": "models"},
}

_CHOICES = {
    ("split", "strategy"): {"time", "stratified"},
    ("threshold", "strategy"): {"cost", "f1", "precision_floor"},
    ("threshold", "fn_cost_mode"): {"amount", "fixed"},
}
IMBALANCE_CHOICES = {"class_weight", "smote", "none"}
CALIBRATION_CHOICES = {"none", "sigmoid"}


def deep_update(base: dict, new: dict) -> dict:
    """Recursively merge `new` into a copy of `base`."""
    out = copy.deepcopy(base)
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def validate(cfg: dict) -> None:
    for (section, key), allowed in _CHOICES.items():
        if cfg[section][key] not in allowed:
            raise ValueError(f"{section}.{key} must be one of {sorted(allowed)}, got {cfg[section][key]!r}")
    if cfg["imbalance"] not in IMBALANCE_CHOICES:
        raise ValueError(f"imbalance must be one of {sorted(IMBALANCE_CHOICES)}, got {cfg['imbalance']!r}")
    if cfg["calibration"] not in CALIBRATION_CHOICES:
        raise ValueError(f"calibration must be one of {sorted(CALIBRATION_CHOICES)}, got {cfg['calibration']!r}")
    split = cfg["split"]
    if not (0 < split["test_size"] < 0.5 and 0 < split["val_size"] < 0.5):
        raise ValueError("split.test_size and split.val_size must be in (0, 0.5)")


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            cfg = deep_update(cfg, yaml.safe_load(fh) or {})
    if overrides:
        cfg = deep_update(cfg, overrides)
    env_uri = os.environ.get("FRAUD_TRACKING_URI")  # e.g. http://127.0.0.1:5000 for the compose MLflow server
    if env_uri:
        cfg["tracking"]["uri"] = env_uri
    validate(cfg)
    return cfg


def flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    """{'a': {'b': 1}} -> {'a.b': 1}; handy for logging params."""
    flat: dict[str, Any] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat
