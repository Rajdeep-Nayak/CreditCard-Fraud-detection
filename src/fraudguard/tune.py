"""Hyperparameter search:  python -m fraudguard.tune --model lightgbm --trials 40

Optuna searches the model's hyperparameters and scores every trial with the mean PR-AUC of the
same walk-forward folds used in `fraudguard.evaluate`. Only the development window (train + val)
is used, so the test window stays untouched. The best parameters are written to a YAML file that
can be merged into the training config.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score

from .config import load_config
from .data import FEATURE_COLS, TARGET, load_data, split_data
from .evaluate import walk_forward_folds
from .models import build_model


def search_space(trial, model: str) -> dict:
    if model == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 900, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 96, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
            "n_jobs": -1,
        }
    if model == "hgb":
        return {
            "max_iter": trial.suggest_int("max_iter", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 8, 96, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 200, log=True),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 30.0, log=True),
        }
    raise ValueError(f"No search space for {model!r}")


def cv_pr_auc(cfg: dict, dev: pd.DataFrame, folds: list, params: dict) -> list[float]:
    model_cfg = {**cfg, "model": {"name": cfg["model"]["name"], "params": params}}
    scores = []
    for train_idx, val_idx in folds:
        model = build_model(model_cfg)
        model.fit(dev.loc[train_idx, FEATURE_COLS], dev.loc[train_idx, TARGET])
        score = model.predict_proba(dev.loc[val_idx, FEATURE_COLS])[:, 1]
        scores.append(float(average_precision_score(dev.loc[val_idx, TARGET], score)))
    return scores


def main(argv: list[str] | None = None) -> None:
    import optuna

    parser = argparse.ArgumentParser(description="Optuna search scored by walk-forward PR-AUC.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--model", default="lightgbm")
    parser.add_argument("--imbalance", default="class_weight")
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--out", default="configs/tuned_lightgbm.yaml")
    parser.add_argument("--report", default="reports/tuning.json")
    args = parser.parse_args(argv)

    cfg = load_config(
        args.config,
        {"tracking": {"enabled": False}, "model": {"name": args.model, "params": {}}, "imbalance": args.imbalance},
    )
    df, _ = load_data(cfg["data"]["path"], cfg["data"]["drop_duplicates"])
    splits = split_data(df, **{k: cfg["split"][k] for k in ("strategy", "test_size", "val_size", "seed")})
    dev = pd.concat([splits.train, splits.val], ignore_index=True)
    folds = list(walk_forward_folds(dev, args.folds))

    def objective(trial):
        scores = cv_pr_auc(cfg, dev, folds, search_space(trial, args.model))
        trial.set_user_attr("fold_pr_auc", scores)
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg["split"]["seed"]))
    started = time.time()
    study.optimize(objective, n_trials=args.trials, show_progress_bar=False)

    best = study.best_trial
    params = {**search_space(optuna.trial.FixedTrial(best.params), args.model)}
    folds_best = best.user_attrs["fold_pr_auc"]
    print(f"Best walk-forward PR-AUC {best.value:.3f} +/- {np.std(folds_best, ddof=1):.3f} after {args.trials} trials "
          f"({time.time() - started:.0f}s)")
    print(json.dumps(params, indent=2))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        "# Written by `python -m fraudguard.tune`; merge with configs/train.yaml\n"
        + yaml.safe_dump({"model": {"name": args.model, "params": params}, "imbalance": args.imbalance}, sort_keys=False)
    )
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(
        json.dumps(
            {
                "model": args.model,
                "imbalance": args.imbalance,
                "trials": args.trials,
                "best_cv_pr_auc_mean": best.value,
                "best_cv_pr_auc_std": float(np.std(folds_best, ddof=1)),
                "best_fold_pr_auc": folds_best,
                "best_params": params,
                "history": [t.value for t in study.trials],
            },
            indent=2,
        )
    )
    print(f"Params -> {args.out}; report -> {args.report}")


if __name__ == "__main__":
    main()
