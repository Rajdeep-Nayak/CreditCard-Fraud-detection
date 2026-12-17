# fraudguard: credit card fraud detection, built like a product

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://creditcard-fraud-detection-7jjggtjcmbbgr99ckpcbde.streamlit.app)
[![CI](https://github.com/Rajdeep-Nayak/CreditCard-Fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Rajdeep-Nayak/CreditCard-Fraud-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-Optuna--tuned-green)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

**[▶ Try the live demo](https://creditcard-fraud-detection-7jjggtjcmbbgr99ckpcbde.streamlit.app)**: score real held-out transactions, see *why* the
model flagged them (SHAP), size an analyst team, and break the data feed to watch the drift monitor catch it.

An end-to-end fraud-detection system on 284k real card transactions (0.17 % fraud): leakage-free time-based
evaluation, class-imbalance handling, Optuna tuning, calibrated probabilities, a decision threshold chosen from
business costs, SHAP explanations, drift monitoring, an MLflow model registry, a FastAPI service, a Streamlit app,
Docker and CI.

![Demo: scoring with SHAP, then a simulated data incident caught by the drift monitor](docs/demo.gif)

## Results at a glance

Champion: **LightGBM, tuned with Optuna and calibrated with Platt scaling**. It was trained on the past and tested on
the most recent 20 % of transactions (56,745 transactions, 74 frauds), which no step of model selection, tuning
or calibration ever saw.

| On the unseen test window | Value | 95 % bootstrap CI |
|---|---|---|
| PR-AUC | **0.79** | 0.70 to 0.88 |
| Fraud recall (frauds caught) | **74 %** (55 of 74) | 65 % to 83 % |
| Fraud precision (alerts that are fraud) | **92 %** | 84 % to 98 % |
| False alarms | **5 in 56,671** legitimate transactions | |
| Fraud cost avoided vs. no model | **53 %** | |

Because the scores are calibrated, the cost-optimal threshold chosen on the validation window is a readable
**0.51**: flag a transaction when it is more likely fraud than not. The cost and capacity trade-offs are
interactive in the app.

## Why the numbers can be trusted

Fraud data makes it easy to fool yourself. This project avoids the usual traps:

| Trap | What this project does |
|---|---|
| Accuracy looks great (99.8 % by flagging nothing) | Reports **PR-AUC** and **fraud-class** precision and recall only |
| Random splits leak the future into training | **Time-based split**: train on the past, tune on the next window, test on the most recent one |
| One lucky split | **Walk-forward cross-validation** (4 expanding-window folds) to compare and tune models, plus **bootstrap CIs** on the test result |
| Oversampling before splitting leaks test rows | **SMOTE runs inside the pipeline**, so it only ever sees each fold's training data |
| Preprocessing fitted on all data | Scaling and feature engineering live **inside the sklearn Pipeline** |
| Picking the model that looks best on the test set | The champion is chosen by a fixed rule (**validation PR-AUC**) and kept even when the test set disagrees (see below) |
| Threshold left at 0.5 or tuned on the test set | Threshold chosen on **validation** from explicit costs (a missed fraud costs its amount, a false alarm costs 5) |
| Scores that are not probabilities | **Platt scaling** on validation; monotonic, so ranking and PR-AUC are unchanged |
| A black box | **Exact TreeSHAP** explanations for every prediction in the app, plus a global summary |
| Silent failure after launch | **PSI drift monitoring** on every input and on the score, plus prediction logging in the API |

### Model comparison and tuning: walk-forward cross-validation

Each fold trains on every transaction up to a point in time and validates on the next block; the test window is
not used. Imbalance handling matters: class weights or SMOTE add about 0.1 PR-AUC to logistic regression. An
Optuna search (40 trials, scored by this same walk-forward PR-AUC) took LightGBM to the top.

![Walk-forward cross-validation](docs/cv_pr_auc.png)

| Model and imbalance strategy | PR-AUC (mean ± std over folds) | Recall at 80 % precision |
|---|---|---|
| **LightGBM, class weights, Optuna-tuned** | **0.77 ± 0.07** | 0.77 |
| Random forest, class weights | 0.74 ± 0.09 | 0.79 |
| Logistic regression, SMOTE | 0.72 ± 0.13 | 0.69 |
| Gradient boosting (sklearn), class weights | 0.71 ± 0.08 | 0.72 |
| Logistic regression, class weights | 0.71 ± 0.14 | 0.57 |
| Logistic regression, no reweighting | 0.61 ± 0.10 | 0.47 |

**Not peeking at the test set.** Tuned LightGBM beat the previous random-forest champion on walk-forward CV (0.77
vs 0.74) and on validation PR-AUC (0.78 vs 0.76), so the promotion rule made it champion. On the test window it
scores 0.79 against the random forest's 0.81. A gap of 0.02 is well inside the champion's own 95 % bootstrap interval
(0.70 to 0.88), so the test window cannot tell the two apart. To check it directly, run a paired bootstrap on the same
test rows: `python -m fraudguard.evaluate --skip-cv --baseline-model-dir <random-forest model dir>`. Switching back
because the test set looked better would quietly overfit to it.
An amount-aware expected-loss decision rule was also tried; it lost on validation, so it was not adopted.

### Calibration

![Calibration before and after Platt scaling](docs/calibration.png)

After Platt scaling, transactions scored around 0.2 % are fraud about 0.2 % of the time, and the average
predicted probability (0.132 %) matches the observed fraud rate (0.130 %). The Brier score improves from
0.00045 to 0.00040.

### Explainability (SHAP)

![SHAP summary](docs/shap_summary.png)

Low values of V14, V12 and V10 and high values of V4 and V11 push transactions towards fraud; time of day matters
too. V1-V28 are anonymised PCA components, so SHAP shows *what the model relies on*, not a business rule. In the
app every scored transaction gets its own exact SHAP breakdown, which adds up to its calibrated log-odds.

### Monitoring: a real finding

The app replays the test window as a live feed and computes the population stability index (PSI) of every key
input against a reference window. Against the **training** window (day 1), V1 and V3 already have a PSI above 1,
a major shift. Against the most recent pre-deployment window they are stable. Card behaviour moves day to day,
so the monitor uses a recent reference and the model should be retrained often. Injecting a simulated upstream bug
pushes PSI above 5 within one window.

Reproduce every number and chart above with `python -m fraudguard.tune` (about 12 minutes) and
`python -m fraudguard.evaluate` (about 5 minutes); raw results are in [reports/](reports/).

## The app

Seven tabs, running the real champion model in-process:

- **Score a transaction**: real held-out examples chosen to show the full picture: a confident catch, a close call,
  **a fraud the model misses** and **a false alarm**. Edit any feature and get a risk gauge plus a SHAP explanation.
- **Batch analysis**: upload a CSV (or use the demo batch) for precision, recall, a ranked risk table and a download.
- **Cost & capacity**: drag the threshold and the cost of a false alarm, then set how many transactions your
  analysts can review per 10,000 and see how much fraud they would catch.
- **Live monitoring**: the test window as a live feed with alerts, a review queue and PSI drift checks; inject an
  incident and press Replay.
- **Validation & SHAP**: confidence intervals, walk-forward CV and the global SHAP chart.
- **How it works** and **Model card**: the pipeline and an honest list of limitations.

![The app: score a transaction and explain it](docs/ui_score.png)

Run it locally:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py        # uses the committed model in deploy/champion
```

### Deploy your own copy (free, about 3 minutes)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository `Rajdeep-Nayak/CreditCard-Fraud-detection`, branch `main`, main file `app/streamlit_app.py`.
4. Optionally set a short **App URL**, open **Advanced settings** and pick **Python 3.12**.
5. Click **Deploy**. Dependencies come from `app/requirements.txt` (and `packages.txt`); no secrets or API server
   are needed.

If you choose a different URL, update the two demo links at the top of this README.

## Architecture

```
creditcard.csv ─► data.py (validate, de-duplicate, time split)
                 ├► tune.py: Optuna, scored by walk-forward PR-AUC ─► configs/tuned_lightgbm.yaml
                 └► train.py: Pipeline[features.py ► model] ─► Platt calibration + cost threshold (validation)
                        │                                    └► test report, MLflow run + registry version
                        ▼
              registry.py promote (best validation PR-AUC ► "champion") ─► export ─► deploy/champion
                                                                                   ├► FastAPI /predict (+ prediction log)
                                                                                   └► Streamlit app (SHAP, monitoring)
evaluate.py: walk-forward CV, bootstrap CIs, calibration, SHAP     monitoring.py: PSI drift on a feed or the API log
CI: ruff + pytest + champion load check + Docker build
```

## Model registry

Every trained model is registered as a version of `fraud-detector` with its threshold and validation
metrics as tags. `python -m fraudguard.registry promote` gives the best version the `champion` alias,
ranked by **validation PR-AUC** (never the test set), and only replaces an existing champion if the
challenger is better.

![Model registry](docs/registry.png)

<details>
<summary>MLflow experiment tracking screenshots</summary>

![MLflow runs](docs/mlflow_run1.png)
![MLflow run comparison](docs/mlflow_run2.png)

</details>

## API

```bash
python -m fraudguard.registry export --out artifacts/champion   # champion -> model.joblib + metadata.json
uvicorn fraudguard.api.main:app --reload                        # http://127.0.0.1:8000/docs
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Score one transaction (optional `?threshold=0.5` override) |
| `POST /predict/batch` | Score up to 1,000 transactions |
| `GET /model-info` | Model version, threshold, validation metrics |
| `GET /health` | Liveness; returns 503 with the reason if the model failed to load |

Requests are validated strictly: unknown fields, negative amounts and non-numeric values return 422.
A sample payload is in [docs/sample_transaction.json](docs/sample_transaction.json). To point the Streamlit app
at the API instead of the in-process model, set `FRAUD_API_URL=http://127.0.0.1:8000`.

Set `FRAUD_PREDICTION_LOG=logs/predictions.jsonl` to log every scored transaction, then check the log for drift:

```bash
python -m fraudguard.monitoring --log logs/predictions.jsonl     # PSI per feature and for the score
```

![API docs](docs/api_docs.png)

## Docker

One command starts the API, the UI and an MLflow server:

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| API (FastAPI docs) | http://localhost:8000/docs |
| UI (Streamlit) | http://localhost:8501 |
| MLflow | http://localhost:5000 |

The API image serves the exported champion from `deploy/champion/`. The images pin the library versions the
model was trained with, because a pickled model must be loaded by the same library versions.

## Reproduce from scratch

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt && pip install -e .

python scripts/download_data.py                        # real data via Kaggle CLI (needs ~/.kaggle/kaggle.json)
# or: python scripts/download_data.py --synthetic      # instant demo data, never report results from it

python -m fraudguard.train --config configs/train.yaml --models logreg,rf,hgb
python -m fraudguard.tune --trials 40                  # Optuna on LightGBM -> configs/tuned_lightgbm.yaml
python -m fraudguard.train --override configs/tuned_lightgbm.yaml   # add `calibration: sigmoid` to calibrate
python -m fraudguard.registry promote
python scripts/make_demo_samples.py                    # demo samples, live-feed replay, drift reference
python -m fraudguard.evaluate                          # walk-forward CV, bootstrap CIs, calibration, SHAP
pytest
```

Every knob (split, features, imbalance strategy, model, costs, tracking, registry) is in
[configs/train.yaml](configs/train.yaml). The `Makefile` wraps these commands for Linux and macOS.

## Project layout

```
app/                      Streamlit app, its requirements (used by Streamlit Cloud), demo data and live-feed replay
deploy/champion/          the exported champion model the app and the API serve
reports/                  evaluation.json (CV, bootstrap CIs, calibration, SHAP) and tuning.json (Optuna)
configs/                  train.yaml (every knob) and tuned_lightgbm.yaml (Optuna's best parameters)
docs/                     charts, screenshots, findings on the original notebooks, sample payload
notebooks/legacy/         the original exploratory notebooks, kept for history
src/fraudguard/
  data.py                 schema validation, de-duplication, time / stratified split
  features.py             preprocessing (log-amount, hour-of-day, scaling) as a ColumnTransformer
  models.py               logreg, random forest, hist-gradient-boosting, lightgbm (+ optional SMOTE)
  metrics.py              fraud-class metrics, cost-based threshold selection
  train.py                training CLI
  tune.py                 Optuna search scored by walk-forward PR-AUC
  calibration.py          Platt scaling that keeps the pipeline explainable
  evaluate.py             walk-forward CV, bootstrap confidence intervals, calibration and SHAP report
  monitoring.py           PSI drift checks, incident simulation, analyst-capacity curve
  registry.py, tracking.py  MLflow registry (register, promote, export) and tracking
  serving.py, api/        framework-free scoring and the FastAPI app
  ui_core.py, ui_viz.py   app logic (backends, SHAP, batch scoring, cost analysis) and charts
tests/                    metrics checked against a brute-force reference; API tested end to end
.github/workflows/ci.yml  lint, tests, champion load check, Docker build
```

## From notebook to product

This project started as two exploratory notebooks (kept in [notebooks/legacy](notebooks/legacy)). They reported
specificity as "recall" and a weighted F1 of 0.99, used random splits and kept duplicate rows. What was wrong and
how each issue was fixed is written up in [docs/findings.md](docs/findings.md).

## Limitations

- The test window holds only 74 frauds, hence the wide confidence intervals.
- The data covers two days of European transactions from 2013; fraud patterns have changed since.
- The costs (a missed fraud costs its amount, a false alarm costs 5) are illustrative assumptions.
- V1-V28 are anonymised, so explanations cannot be turned into business rules, and no fairness analysis is possible.

## Data and credits

Dataset: *Credit Card Fraud Detection*, Machine Learning Group, ULB, distributed on Kaggle
(<https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>). The small demo excerpt in `app/` comes from the
held-out test window.
