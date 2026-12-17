"""Robustness report:  python -m fraudguard.evaluate --config configs/train.yaml

Answers the questions a single train/val/test split cannot:

1. Rolling-origin (walk-forward) cross-validation on the development window only
   (the test window is never touched). Each fold trains on all transactions up to a
   point in time and validates on the next block, so no fold ever sees the future.
   Gives mean +/- std PR-AUC per model and per imbalance strategy.
2. Bootstrap 95 % confidence intervals for the champion on the test window, because
   74 frauds is a small sample and point estimates alone overstate precision.
   With --baseline-model-dir, a paired bootstrap of the PR-AUC difference between the
   champion and a previous model on the same test rows.
3. SHAP explanations of the champion (global feature importance), using the exact
   TreeExplainer on the model's own preprocessed features.

Outputs: reports/evaluation.json and the charts in docs/ used by the README.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import FEATURE_COLS, TARGET, load_data, split_data
from .metrics import compute_metrics, recall_at_precision
from .models import build_model

# Candidates compared in walk-forward CV: (label, model, imbalance strategy)
CANDIDATES = (
    ("Logistic regression, no reweighting", "logreg", "none", {}),
    ("Logistic regression, class weights", "logreg", "class_weight", {}),
    ("Logistic regression, SMOTE", "logreg", "smote", {}),
    ("Random forest, class weights", "rf", "class_weight", {}),
    ("Gradient boosting, class weights", "hgb", "class_weight", {}),
)
TUNED_CONFIG = Path("configs/tuned_lightgbm.yaml")


def candidates() -> list[tuple]:
    """The fixed candidates plus the Optuna-tuned LightGBM, if `fraudguard.tune` has been run."""
    out = list(CANDIDATES)
    if TUNED_CONFIG.exists():
        import yaml

        tuned = yaml.safe_load(TUNED_CONFIG.read_text())
        out.append(("LightGBM, class weights, tuned", tuned["model"]["name"], tuned["imbalance"],
                    tuned["model"]["params"]))
    return out

BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#c8c8c8", "#191919", "#666666"


# ---------------------------------------------------------------- walk-forward CV
def walk_forward_folds(dev: pd.DataFrame, n_folds: int = 4, min_train_frac: float = 0.4):
    """Yield (train_idx, val_idx) on time-ordered data with an expanding training window.

    The first `min_train_frac` of the window is always training; the rest is cut into
    `n_folds` consecutive validation blocks.
    """
    ordered = dev.sort_values("Time", kind="mergesort").index.to_numpy()
    n = len(ordered)
    start = int(n * min_train_frac)
    edges = np.linspace(start, n, n_folds + 1).astype(int)
    for k in range(n_folds):
        yield ordered[: edges[k]], ordered[edges[k] : edges[k + 1]]


def cross_validate(cfg: dict, dev: pd.DataFrame, n_folds: int = 4) -> list[dict]:
    rows = []
    for label, model_name, imbalance, params in candidates():
        model_cfg = {**cfg, "model": {"name": model_name, "params": params}, "imbalance": imbalance}
        fold_scores = []
        t0 = time.time()
        for train_idx, val_idx in walk_forward_folds(dev, n_folds):
            train, val = dev.loc[train_idx], dev.loc[val_idx]
            model = build_model(model_cfg)
            model.fit(train[FEATURE_COLS], train[TARGET])
            score = model.predict_proba(val[FEATURE_COLS])[:, 1]
            m = compute_metrics(val[TARGET], score, 0.5)
            fold_scores.append(
                {
                    "pr_auc": m["pr_auc"],
                    "roc_auc": m["roc_auc"],
                    "recall_at_p80": recall_at_precision(val[TARGET], score, 0.8),
                    "val_frauds": int(val[TARGET].sum()),
                }
            )
        pr = np.array([f["pr_auc"] for f in fold_scores])
        rec = np.array([f["recall_at_p80"] for f in fold_scores])
        rows.append(
            {
                "label": label,
                "model": model_name,
                "imbalance": imbalance,
                "pr_auc_mean": float(pr.mean()),
                "pr_auc_std": float(pr.std(ddof=1)),
                "recall_at_p80_mean": float(rec.mean()),
                "folds": fold_scores,
                "seconds": round(time.time() - t0, 1),
            }
        )
        print(f"  {label:<40} PR-AUC {pr.mean():.3f} +/- {pr.std(ddof=1):.3f}   ({rows[-1]['seconds']}s)")
    return rows


# ---------------------------------------------------------------- bootstrap
def bootstrap_ci(y_true, y_score, threshold: float, n_boot: int = 1000, seed: int = 0) -> dict:
    """Percentile bootstrap 95 % CI for PR-AUC, precision and recall at a fixed threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    rng = np.random.default_rng(seed)
    stats = {"pr_auc": [], "precision": [], "recall": []}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, ys = y_true[idx], y_score[idx]
        if yt.sum() == 0:
            continue
        m = compute_metrics(yt, ys, threshold)
        for k in stats:
            stats[k].append(m[k])
    point = compute_metrics(y_true, y_score, threshold)
    return {
        k: {"point": point[k], "low": float(np.percentile(v, 2.5)), "high": float(np.percentile(v, 97.5))}
        for k, v in stats.items()
    }


def paired_bootstrap_diff(y_true, score_a, score_b, n_boot: int = 1000, seed: int = 0) -> dict:
    """Paired bootstrap 95 % CI for PR-AUC(A) - PR-AUC(B) on the same rows.

    Each resample draws one set of row indices and scores both models on it, so the
    noise that comes from *which* transactions landed in the test window cancels out.
    If the interval contains 0, the test window cannot tell the two models apart.
    """
    from sklearn.metrics import average_precision_score

    y_true = np.asarray(y_true).astype(int)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    if not len(y_true) == len(score_a) == len(score_b):
        raise ValueError("y_true, score_a and score_b must have the same length")
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if yt.sum() == 0:
            continue
        diffs.append(average_precision_score(yt, score_a[idx]) - average_precision_score(yt, score_b[idx]))
    diffs = np.asarray(diffs)
    low, high = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {
        "pr_auc_a": float(average_precision_score(y_true, score_a)),
        "pr_auc_b": float(average_precision_score(y_true, score_b)),
        "diff_point": float(average_precision_score(y_true, score_a) - average_precision_score(y_true, score_b)),
        "diff_low": low,
        "diff_high": high,
        "significant": not (low <= 0.0 <= high),
        "n_boot": int(len(diffs)),
    }


# ---------------------------------------------------------------- SHAP
def shap_values_for(model, X: pd.DataFrame):
    """Exact TreeSHAP for a fitted Pipeline(prep, tree model). Returns (values, transformed X)."""
    import shap

    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    Xt = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out(), index=X.index)
    explainer = shap.TreeExplainer(clf)
    values = explainer.shap_values(Xt, check_additivity=False)
    values = np.asarray(values)
    if values.ndim == 3:  # (n, features, classes) -> fraud class
        values = values[..., 1]
    if hasattr(model, "a"):  # CalibratedPipeline: Platt scaling is linear in log-odds
        values = values * model.a
    return values, Xt


def shap_units(model) -> str:
    """Random forests explain probabilities; boosted models (and their calibration) explain log-odds."""
    return "change in fraud probability" if hasattr(model.named_steps["clf"], "estimators_") and not hasattr(
        model.named_steps["clf"], "booster_"
    ) else "log-odds of fraud"


# ---------------------------------------------------------------- charts
def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_cv(rows: list[dict], path: Path) -> Path:
    import matplotlib.pyplot as plt

    rows = sorted(rows, key=lambda r: r["pr_auc_mean"])
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    y = np.arange(len(rows))
    best = max(r["pr_auc_mean"] for r in rows)
    colors = [BLUE if r["pr_auc_mean"] == best else "#9fc3ee" for r in rows]
    ax.barh(y, [r["pr_auc_mean"] for r in rows], height=0.55, color=colors)
    ax.errorbar(
        [r["pr_auc_mean"] for r in rows], y, xerr=[r["pr_auc_std"] for r in rows],
        fmt="none", ecolor=INK, elinewidth=1.2, capsize=3,
    )
    for yi, r in zip(y, rows, strict=True):
        ax.text(r["pr_auc_mean"] + r["pr_auc_std"] + 0.01, yi, f"{r['pr_auc_mean']:.2f}",
                va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [r["label"] for r in rows], fontsize=9, color=INK)
    ax.set_xlim(0, 1)
    ax.set_xlabel("PR-AUC, mean ± std over walk-forward folds (higher is better)", fontsize=9, color=MUTED)
    ax.set_title("Walk-forward cross-validation on the development window", loc="left", fontsize=11, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_shap_global(values: np.ndarray, Xt: pd.DataFrame, path: Path, top: int = 12,
                     units: str = "change in fraud probability") -> Path:
    import matplotlib.pyplot as plt
    import shap

    plt.figure(dpi=150)
    shap.summary_plot(values, Xt, max_display=top, show=False, plot_size=(8, 5.2))
    fig = plt.gcf()
    fig.axes[0].set_xlabel(f"SHAP value ({units})", fontsize=10, color=INK)
    fig.axes[0].set_title("What drives the fraud score (SHAP, test window)", loc="left", fontsize=11, color=INK)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_cost_curve(y_true, y_score, amounts, cost_fp: float, threshold: float, path: Path) -> Path:
    import matplotlib.pyplot as plt

    y_true = np.asarray(y_true).astype(int)
    thresholds = np.unique(np.r_[np.linspace(0.01, 0.99, 99), threshold])
    baseline = float(amounts[y_true == 1].sum())
    cost, recall = [], []
    for t in thresholds:
        m = compute_metrics(y_true, y_score, t, fn_costs=amounts, cost_fp=cost_fp)
        cost.append(m["total_cost"] / baseline * 100)
        recall.append(m["recall"] * 100)
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ax.plot(thresholds, cost, color=BLUE, linewidth=2, label="Total cost, % of no-model cost")
    ax.plot(thresholds, recall, color=ORANGE, linewidth=2, label="Fraud recall, %")
    ax.axvline(threshold, color=INK, linewidth=1, linestyle="--")
    ax.text(threshold + 0.01, 95, f"tuned on validation: {threshold:.2f}", fontsize=9, color=INK)
    ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=":")
    ax.text(0.51, 5, "default 0.5", fontsize=9, color=MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Decision threshold", fontsize=9, color=MUTED)
    ax.set_title("Threshold vs. cost and recall (test window)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    _style(ax)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_calibration(rows_by_model: dict[str, list[dict]], path: Path) -> Path:
    """Reliability diagram on log axes: predicted fraud probability vs. observed fraud rate per bin."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=150)
    lims = [1e-4, 1]
    ax.plot(lims, lims, color=GREY, linewidth=1, linestyle="--", label="perfectly calibrated")
    for (name, rows), color in zip(rows_by_model.items(), (ORANGE, BLUE), strict=False):
        pts = [r for r in rows if r["observed_rate"] > 0]
        ax.plot([r["mean_predicted"] for r in pts], [r["observed_rate"] for r in pts], marker="o", markersize=6,
                linewidth=2, color=color, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lims)
    ax.set_ylim(*lims)
    ax.set_xlabel("Predicted fraud probability (bin average)", fontsize=9, color=MUTED)
    ax.set_ylabel("Observed fraud rate", fontsize=9, color=MUTED)
    ax.set_title("Calibration on the test window", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.grid(color="#ececec", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    import joblib

    parser = argparse.ArgumentParser(description="Walk-forward CV, bootstrap CIs and SHAP report.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--model-dir", default="deploy/champion", help="champion to evaluate on the test window")
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--baseline-model-dir", default=None,
                        help="optional previous model to compare with the champion (paired bootstrap on PR-AUC)")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--shap-rows", type=int, default=2000)
    parser.add_argument("--out", default="reports/evaluation.json")
    parser.add_argument("--figures", default="docs")
    parser.add_argument("--skip-cv", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, {"tracking": {"enabled": False}})
    df, info = load_data(cfg["data"]["path"], cfg["data"]["drop_duplicates"])
    splits = split_data(df, **{k: cfg["split"][k] for k in ("strategy", "test_size", "val_size", "seed")})
    dev = pd.concat([splits.train, splits.val], ignore_index=True)
    figs = Path(args.figures)
    figs.mkdir(parents=True, exist_ok=True)
    report: dict = {"data": info, "splits": splits.describe()}

    previous = Path(args.out)
    if args.skip_cv and previous.exists():  # keep the last CV results when only refreshing the rest
        report["cross_validation"] = json.loads(previous.read_text()).get("cross_validation")
    if not args.skip_cv:
        print(f"Walk-forward CV ({args.folds} folds) on {len(dev):,} development rows:")
        report["cross_validation"] = cross_validate(cfg, dev, args.folds)
        plot_cv(report["cross_validation"], figs / "cv_pr_auc.png")

    model = joblib.load(Path(args.model_dir) / "model.joblib")
    meta = json.loads((Path(args.model_dir) / "metadata.json").read_text())
    threshold = float(meta["threshold"])
    test = splits.test
    score = model.predict_proba(test[FEATURE_COLS])[:, 1]
    amounts = test["Amount"].to_numpy(dtype=float)
    cost_fp = cfg["threshold"]["cost_fp"]

    report["champion"] = {"model": meta.get("model"), "threshold": threshold}
    report["champion"]["test_bootstrap_95ci"] = bootstrap_ci(test[TARGET], score, threshold, args.n_boot)
    report["champion"]["test_at_0.5"] = compute_metrics(test[TARGET], score, 0.5, fn_costs=amounts, cost_fp=cost_fp)
    report["champion"]["test_at_tuned"] = compute_metrics(
        test[TARGET], score, threshold, fn_costs=amounts, cost_fp=cost_fp
    )
    for k, v in report["champion"]["test_bootstrap_95ci"].items():
        print(f"  test {k:<9} {v['point']:.3f}  95% CI [{v['low']:.3f}, {v['high']:.3f}]")

    if args.baseline_model_dir:  # champion vs. a previous model on the same test rows
        baseline = joblib.load(Path(args.baseline_model_dir) / "model.joblib")
        base_meta = json.loads((Path(args.baseline_model_dir) / "metadata.json").read_text())
        base_score = baseline.predict_proba(test[FEATURE_COLS])[:, 1]
        cmp = paired_bootstrap_diff(test[TARGET], score, base_score, args.n_boot)
        cmp["baseline_model"] = base_meta.get("model")
        report["champion"]["vs_baseline_paired_bootstrap"] = cmp
        verdict = "a real difference" if cmp["significant"] else "no real difference"
        print(f"  PR-AUC champion - {cmp['baseline_model']}: {cmp['diff_point']:+.3f}  "
              f"95% CI [{cmp['diff_low']:+.3f}, {cmp['diff_high']:+.3f}] -> {verdict}")
    plot_cost_curve(test[TARGET], score, amounts, cost_fp, threshold, figs / "cost_threshold.png")

    if hasattr(model, "raw_proba"):  # calibrated champion: compare before / after Platt scaling
        from .calibration import reliability_table

        raw = model.raw_proba(test[FEATURE_COLS])
        tables = {
            "before calibration": reliability_table(test[TARGET], raw),
            "after Platt scaling": reliability_table(test[TARGET], score),
        }
        report["champion"]["calibration"] = {
            "brier_before": compute_metrics(test[TARGET], raw, 0.5)["brier"],
            "brier_after": report["champion"]["test_at_tuned"]["brier"],
            "mean_predicted_before": float(np.mean(raw)),
            "mean_predicted_after": float(np.mean(score)),
            "observed_fraud_rate": float(test[TARGET].mean()),
            "reliability": tables,
        }
        plot_calibration(tables, figs / "calibration.png")

    # SHAP: all test frauds plus a random sample of legitimate transactions
    frauds = test[test[TARGET] == 1]
    legit = test[test[TARGET] == 0].sample(min(args.shap_rows, (test[TARGET] == 0).sum()), random_state=0)
    sample = pd.concat([frauds, legit])
    values, Xt = shap_values_for(model, sample[FEATURE_COLS])
    importance = pd.Series(np.abs(values).mean(axis=0), index=Xt.columns).sort_values(ascending=False)
    report["champion"]["shap_mean_abs_top10"] = {k: float(v) for k, v in importance.head(10).items()}
    plot_shap_global(values, Xt, figs / "shap_summary.png", units=shap_units(model))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"Report -> {out}; figures -> {figs}/")


if __name__ == "__main__":
    main()
