# fraudguard: credit card fraud detection, built like a product

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rajdeep-fraudguard.streamlit.app)
[![CI](https://github.com/Rajdeep-Nayak/CreditCard-Fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Rajdeep-Nayak/CreditCard-Fraud-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)

**[▶ Try the live demo](https://rajdeep-fraudguard.streamlit.app)**: score real held-out transactions, see *why* the
model flagged them (SHAP), and drag the decision threshold to watch the cost of fraud change.

An end-to-end fraud-detection system on 284k real card transactions (0.17 % fraud): leakage-free time-based
evaluation, class-imbalance handling, a decision threshold chosen from business costs, SHAP explanations,
an MLflow model registry, a FastAPI scoring service, a Streamlit app, Docker and CI.

![The app: score a transaction and explain it](docs/ui_score.png)

## Results at a glance

Champion: **random forest with class weights**, trained on the past and tested on the most recent 20 % of
transactions (56,745 transactions, 74 frauds), which no step of model selection or tuning ever saw.

| On the unseen test window | Value | 95 % bootstrap CI |
|---|---|---|
| PR-AUC | **0.81** | 0.71 to 0.89 |
| Fraud recall (frauds caught) | **76 %** (56 of 74) | 66 % to 85 % |
| Fraud precision (alerts that are fraud) | **90 %** | 82 % to 97 % |
| False alarms | **6 in 56,671** legitimate transactions | |
| Fraud cost avoided vs. no model | **65 %** | |

**The cost-tuned threshold matters.** With the default 0.5 cut-off the same model catches 50 frauds and avoids
46 % of the fraud cost. The threshold tuned on the validation window (0.30) catches 56 and avoids **65 %**, for 5
more false alarms.

![Threshold vs. cost and recall](docs/cost_threshold.png)

## Why the numbers can be trusted

Fraud data makes it easy to fool yourself. This project avoids the usual traps:

| Trap | What this project does |
|---|---|
| Accuracy looks great (99.8 % by flagging nothing) | Reports **PR-AUC** and **fraud-class** precision and recall only |
| Random splits leak the future into training | **Time-based split**: train on the past, tune on the next window, test on the most recent one |
| One lucky split | **Walk-forward cross-validation** (4 expanding-window folds) to compare models, plus **bootstrap CIs** on the test result |
| Oversampling before splitting leaks test rows | **SMOTE runs inside the pipeline**, so it only ever sees each fold's training data |
| Preprocessing fitted on all data | Scaling and feature engineering live **inside the sklearn Pipeline** |
| Threshold left at 0.5 or tuned on the test set | Threshold chosen on **validation** from explicit costs (a missed fraud costs its amount, a false alarm costs 5) |
| Duplicates in both train and test | 1,081 exact duplicates removed first |
| A black box | **Exact TreeSHAP** explanations for every prediction in the app, plus a global summary |

### Model comparison: walk-forward cross-validation

Each fold trains on every transaction up to a point in time and validates on the next block. The test window is
not used. This also shows why imbalance handling matters: class weights or SMOTE add about 0.1 PR-AUC to
logistic regression.

![Walk-forward cross-validation](docs/cv_pr_auc.png)

| Model and imbalance strategy | PR-AUC (mean ± std over folds) | Recall at 80 % precision |
|---|---|---|
| **Random forest, class weights** | **0.74 ± 0.09** | **0.79** |
| Logistic regression, SMOTE | 0.72 ± 0.13 | 0.69 |
| Gradient boosting, class weights | 0.71 ± 0.08 | 0.72 |
| Logistic regression, class weights | 0.71 ± 0.14 | 0.57 |
| Logistic regression, no reweighting | 0.61 ± 0.10 | 0.47 |

The spread across folds is large (each fold has only 25 to 84 frauds), so the honest reading is "the random
forest is consistently at or near the top", not "it wins by 0.02".

### Explainability (SHAP)

![SHAP summary](docs/shap_summary.png)

Low values of V12, V14, V10 and V17 and high values of V4 and V11 push transactions towards fraud. V1-V28 are
anonymised PCA components, so SHAP shows *what the model relies on*, not a business rule. In the app every
scored transaction gets its own exact SHAP breakdown that adds up to its fraud probability.

Reproduce every number and chart in this section with `python -m fraudguard.evaluate` (about 5 minutes on a
laptop); the raw results are in [reports/evaluation.json](reports/evaluation.json).

## The app

Six tabs, running the real champion model in-process:

- **Score a transaction**: real held-out examples chosen to show the full picture: a confident catch, a close call,
  **a fraud the model misses** and **a false alarm**. Edit any feature and get a risk gauge plus a SHAP explanation.
- **Batch analysis**: upload a CSV (or use the demo batch) for precision, recall, a ranked risk table and a download.
- **Cost simulator**: drag the threshold and the cost of a false alarm; watch cost, recall and precision trade off.
- **Validation & SHAP**: confidence intervals, walk-forward CV and the global SHAP chart.
- **How it works** and **Model card**: the pipeline and an honest list of limitations.

![Validation tab](docs/ui_validation.png)

Run it locally:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py        # uses the committed model in deploy/champion
```

### Deploy your own copy (free, about 3 minutes)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository `Rajdeep-Nayak/CreditCard-Fraud-detection`, branch `main`, main file `app/streamlit_app.py`.
4. Set **App URL** to `rajdeep-fraudguard` (or any free name), open **Advanced settings** and pick **Python 3.12**.
5. Click **Deploy**. Dependencies come from `app/requirements.txt`; no secrets or API server are needed.

If you choose a different URL, update the two demo links at the top of this README.

## Architecture

```
creditcard.csv ─► data.py (validate, de-duplicate, time split)
                 └► train.py: Pipeline[features.py ► model] ─► threshold from costs (validation) ─► test report
                        │                                       └► MLflow run + registry version
                        ▼
              registry.py promote (best validation PR-AUC ► "champion") ─► export ─► deploy/champion
                                                                                   ├► FastAPI  /predict
                                                                                   └► Streamlit app (+ SHAP)
evaluate.py: walk-forward CV, bootstrap CIs, SHAP report        CI: ruff + pytest + champion load check + Docker build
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
model was trained with, because a pickled scikit-learn model must be loaded by the same version.

## Reproduce from scratch

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt && pip install -e .

python scripts/download_data.py                        # real data via Kaggle CLI (needs ~/.kaggle/kaggle.json)
# or: python scripts/download_data.py --synthetic      # instant demo data, never report results from it

python -m fraudguard.train --config configs/train.yaml --models logreg,rf,hgb
python -m fraudguard.registry promote
python -m fraudguard.evaluate                          # walk-forward CV, bootstrap CIs, SHAP charts
pytest
```

Every knob (split, features, imbalance strategy, model, costs, tracking, registry) is in
[configs/train.yaml](configs/train.yaml). The `Makefile` wraps these commands for Linux and macOS.

## Project layout

```
app/                      Streamlit app, its requirements (used by Streamlit Cloud) and demo data
deploy/champion/          the exported champion model the app and the API serve
reports/evaluation.json   walk-forward CV, bootstrap CIs and SHAP importances
configs/train.yaml        every knob: split, features, imbalance handling, model, costs, tracking, registry
docs/                     charts, screenshots, findings on the original notebooks, sample payload
notebooks/legacy/         the original exploratory notebooks, kept for history
src/fraudguard/
  data.py                 schema validation, de-duplication, time / stratified split
  features.py             preprocessing (log-amount, hour-of-day, scaling) as a ColumnTransformer
  models.py               logreg, random forest, hist-gradient-boosting, lightgbm (+ optional SMOTE)
  metrics.py              fraud-class metrics, cost-based threshold selection
  train.py                training CLI
  evaluate.py             walk-forward CV, bootstrap confidence intervals, SHAP report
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
