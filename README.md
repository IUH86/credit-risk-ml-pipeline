# Credit Risk ML Pipeline

A machine learning pipeline that classifies loan applicants as good or bad
credit risks, built on the German Credit (`credit-g`) dataset.

## Project Purpose

Lenders need to decide, at the point of application, whether an applicant
is likely to repay a loan ("good" credit risk) or default ("bad" credit
risk). This project builds and compares baseline classification models
for that decision, with an emphasis on doing the surrounding ML
engineering correctly: reproducible, leakage-free preprocessing; a
train/validation/test split appropriate for an imbalanced target;
metrics that reflect the asymmetric cost of the two error types; and a
comparison of several models with a look at where the best one fails.

It is a baseline / proof-of-concept pipeline, not a production credit
scoring system — see [Limitations](#limitations) below.

## Dataset

[German Credit (`credit-g`)](https://www.openml.org/d/31), version 1, as
hosted on OpenML: 1,000 loan applicants, 20 features (7 numeric, 13
categorical — e.g. `checking_status`, `duration`, `credit_amount`,
`purpose`, `credit_history`, `age`, `housing`) and a binary target,
`class` ∈ {`good`, `bad`}, which is imbalanced at roughly 70% good / 30%
bad. There are no missing values in the raw data.

No manual download is required. [`src/data.py`](src/data.py) exposes a
single function, `load_credit_data()`, which fetches the dataset on
demand via `sklearn.datasets.fetch_openml("credit-g", version=1,
as_frame=True)`. scikit-learn caches the download locally after the
first call, so the dataset is never committed to this repository.

```python
from src.data import load_credit_data

df = load_credit_data()
```

## Project Structure

```
.
├── src/
│   ├── data.py          # load_credit_data() — fetches credit-g on demand
│   ├── features.py      # target encoding, numeric/categorical column detection
│   ├── pipeline.py       # ColumnTransformer + Pipeline (impute, scale, encode)
│   ├── train.py          # trains one baseline model, saves it with joblib
│   └── evaluate.py       # trains & compares several models, error analysis
├── notebooks/
│   ├── 01_eda.ipynb           # exploratory data analysis
│   └── 02_baseline_model.ipynb # first baseline model, walked through in notebook form
├── tests/                 # pytest suite (data loading, no-leakage, missing values, e2e)
├── data/processed/        # cached processed data (gitignored; nothing stored here yet)
├── models/                 # fitted pipelines saved by src/train.py & src/evaluate.py (gitignored)
├── reports/
│   ├── model_comparison.csv    # metrics table produced by src/evaluate.py
│   └── figures/                 # model comparison bar chart, confusion matrix, etc.
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # makes `src` importable as a package everywhere
```

## Running the Pipeline End to End

All commands are run from the repository root.

1. **Explore the data** (optional, for context):
   ```bash
   jupyter notebook notebooks/01_eda.ipynb
   ```

2. **Train the baseline model** — loads the data, fits a preprocessing +
   `LogisticRegression` pipeline on the training split only, logs
   validation metrics, and saves the fitted pipeline to
   `models/baseline_logreg.joblib`:
   ```bash
   python -m src.train
   ```

3. **Compare models and analyze errors** — trains logistic regression,
   random forest, and gradient boosting through the same pipeline, saves
   a metrics table to `reports/model_comparison.csv` and plots to
   `reports/figures/`, and runs an error analysis (confusion matrix +
   most-confidently-wrong examples) on the best model:
   ```bash
   python -m src.evaluate
   ```

4. **Run the tests**:
   ```bash
   pytest
   ```

Both `src/train.py` and `src/evaluate.py` accept `--random-state` (and
`src/train.py` accepts `--output`) if you want to change the seed or
output path; run either with `--help` for details.

### No leakage, by construction

All preprocessing (median/most-frequent imputation, standard scaling,
one-hot encoding) is expressed as a scikit-learn `ColumnTransformer`
wrapped in a `Pipeline` alongside the model (see
[`src/pipeline.py`](src/pipeline.py)). Calling `.fit(X_train, y_train)`
fits those preprocessing statistics only on the training split; every
later `.transform()`/`.predict()` call on validation or test data reuses
the already-fitted statistics rather than recomputing them, so no
information from validation or test data leaks into training. This is
verified explicitly in [`tests/test_pipeline.py`](tests/test_pipeline.py).

## Model Comparison Results

Validation-set metrics from `python -m src.evaluate` (stratified 60/20/20
train/val/test split, `random_state=42`; `bad` is the positive class):

| Model | Precision (bad) | Recall (bad) | F1 (bad) | ROC-AUC |
|---|---|---|---|---|
| Random Forest | 0.679 | 0.317 | 0.432 | **0.823** |
| Gradient Boosting | 0.667 | 0.500 | 0.571 | 0.811 |
| Logistic Regression | 0.489 | 0.767 | 0.597 | 0.806 |

`src/evaluate.py` selects the "best" model by ROC-AUC (threshold-independent,
a reasonable way to compare classifiers under class imbalance), which
picks **Random Forest**. Worth noting explicitly: Random Forest's
recall on the `bad` class is the *worst* of the three (0.317) — its
confusion matrix shows it misses 41 of 60 actual bad-risk applicants on
the validation set. If the deployment goal is to catch as many risky
applicants as possible (the more expensive error in lending), Logistic
Regression or Gradient Boosting may be the more appropriate choice
despite the lower ROC-AUC. This is a deliberate illustration of why a
single aggregate metric shouldn't be used to pick a model without
checking it against the actual business objective — see the error
analysis in `reports/most_confident_errors.csv` and
`reports/figures/confusion_matrix_random_forest.png` for the concrete
failure cases.

## Limitations

This pipeline demonstrates sound ML engineering practice on a small,
clean benchmark dataset. It is **not** production-ready. Before it could
inform real lending decisions, it would need:

**Data**
- A larger, more representative, and more recent dataset — 1,000 rows
  from a decades-old benchmark is far too little and too stale to
  generalize to a real applicant population or economic conditions.
- Real-world data validation: the imputation logic (median /
  most-frequent) is currently untested against genuine missingness,
  since `credit-g` itself has none.
- A proper data pipeline (versioned, snapshotted training data) instead
  of fetching directly from OpenML at train time, which depends on an
  external service staying available and unchanged.

**Modeling**
- Hyperparameter tuning via cross-validation — all three models are run
  with mostly default settings.
- A model-selection metric and decision threshold chosen deliberately
  around the business cost of false negatives vs. false positives (see
  the comparison table above), rather than defaulting to ROC-AUC.
- Probability calibration (e.g. a calibration curve / Brier score) —
  `predict_proba` outputs are not currently checked for calibration,
  which matters if scores are used for risk-based pricing rather than a
  single accept/reject threshold.
- Final evaluation on the held-out test set (currently split but never
  scored) before any generalization claims are trusted.

**Fairness & compliance**
- A fairness audit. `credit-g` includes `personal_status` (which
  conflates marital status and sex) and `foreign_worker`, both
  historically-documented proxies for protected characteristics in
  credit scoring; using them (or correlated features) without auditing
  for disparate impact is a legal and ethical risk in most jurisdictions.
- Explainability tooling (e.g. SHAP) to support adverse-action
  explanations, which is a regulatory requirement for credit decisions
  in many jurisdictions (e.g. ECOA in the US).
- Legal/compliance review specific to the jurisdiction of deployment.

**Engineering & operations**
- Monitoring for data/model drift and a retraining process.
- Model versioning and a model registry beyond a local `.joblib` file.
- An inference service (API) and integration tests around it.
- CI to run `pytest` and re-run `src/evaluate.py` on every change.
