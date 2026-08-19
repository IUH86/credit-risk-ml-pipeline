"""Train and compare several baseline models on the credit risk dataset.

Loads the credit-g dataset, splits it into stratified train/validation/test
sets (matching src/train.py), fits several candidate models through the
same preprocessing pipeline, and reports precision/recall/F1/ROC-AUC for
each on the validation set. Results are saved to reports/model_comparison.csv
and reports/figures/. The best model (by ROC-AUC) is also run through a
short error analysis: a confusion matrix plot and a list of the validation
examples it got most confidently wrong.

Usage:
    python -m src.evaluate [--random-state INT] [--top-n-errors INT]
"""

import argparse
import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import load_credit_data
from src.features import identify_feature_types, split_features_target
from src.pipeline import build_model_pipeline

logger = logging.getLogger(__name__)

REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"
COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"
ERRORS_CSV = REPORTS_DIR / "most_confident_errors.csv"
MODELS_DIR = Path("models")

# ROC-AUC is threshold-independent, which makes it a fair way to rank
# classifiers under class imbalance without committing to a decision
# threshold up front. All four metrics are still reported for every model.
SELECTION_METRIC = "roc_auc"

# A few columns that read well in a human-facing error-analysis table;
# falls back gracefully if any are absent.
DISPLAY_COLUMNS = ["checking_status", "duration", "credit_amount", "purpose", "credit_history", "age"]


def build_candidate_models(random_state: int) -> dict:
    """Return the candidate estimators to compare, keyed by short name."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=random_state
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=random_state),
    }


def evaluate_model(name: str, pipeline: Pipeline, X_val: pd.DataFrame, y_val: pd.Series) -> dict:
    """Compute validation metrics for a fitted pipeline."""
    pred = pipeline.predict(X_val)
    proba = pipeline.predict_proba(X_val)[:, 1]
    return {
        "model": name,
        "precision": precision_score(y_val, pred, pos_label=1),
        "recall": recall_score(y_val, pred, pos_label=1),
        "f1": f1_score(y_val, pred, pos_label=1),
        "roc_auc": roc_auc_score(y_val, proba),
    }


def plot_model_comparison(comparison_df: pd.DataFrame) -> Path:
    """Save a grouped bar chart of validation metrics per model."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    comparison_df[["precision", "recall", "f1", "roc_auc"]].plot(kind="bar", ax=ax)
    ax.set_title("Validation metrics by model")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    path = FIGURES_DIR / "model_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_confusion_matrix(y_val: pd.Series, pred: np.ndarray, model_name: str) -> Path:
    """Save a confusion matrix plot for one model's validation predictions."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_val, pred, display_labels=["good", "bad"], ax=ax, colorbar=False
    )
    ax.set_title(f"Confusion matrix -- {model_name} (validation)")
    plt.tight_layout()

    path = FIGURES_DIR / f"confusion_matrix_{model_name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def most_confident_errors(
    X_val: pd.DataFrame,
    y_val: pd.Series,
    pred: np.ndarray,
    proba: np.ndarray,
    top_n: int,
) -> pd.DataFrame:
    """Return the `top_n` misclassified validation examples the model was most confident about.

    "Confidence" here is the predicted probability assigned to whichever
    class the model actually predicted (i.e. how sure it was about its
    -- wrong -- answer), not the probability of the true class.
    """
    label_map = {0: "good", 1: "bad"}
    confidence = np.where(pred == 1, proba, 1 - proba)

    analysis = X_val.copy()
    analysis["true_label"] = y_val.map(label_map).values
    analysis["predicted_label"] = pd.Series(pred, index=X_val.index).map(label_map)
    analysis["predicted_proba_bad"] = proba
    analysis["confidence"] = confidence

    misclassified = analysis[pred != y_val.values]
    return misclassified.sort_values("confidence", ascending=False).head(top_n)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for splitting and model fitting (default: 42)",
    )
    parser.add_argument(
        "--top-n-errors",
        type=int,
        default=5,
        help="Number of most-confidently-wrong examples to report (default: 5)",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()

    logger.info("Loading credit-g dataset...")
    df = load_credit_data()
    logger.info("Loaded dataset with shape %s", df.shape)

    X, y = split_features_target(df)
    numeric_features, categorical_features = identify_feature_types(X)
    logger.info(
        "Identified %d numeric and %d categorical features",
        len(numeric_features),
        len(categorical_features),
    )

    logger.info("Splitting into train/validation/test (60/20/20, stratified)...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=args.random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=args.random_state
    )
    logger.info(
        "Split sizes -- train: %d, val: %d, test: %d (test set held out, unused here)",
        len(X_train),
        len(X_val),
        len(X_test),
    )

    candidate_models = build_candidate_models(args.random_state)
    fitted_pipelines = {}
    results = []
    for name, model in candidate_models.items():
        logger.info("Training %s...", name)
        pipeline = build_model_pipeline(model, numeric_features, categorical_features)
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline

        metrics = evaluate_model(name, pipeline, X_val, y_val)
        results.append(metrics)
        logger.info(
            "%s -- precision: %.3f, recall: %.3f, f1: %.3f, roc_auc: %.3f",
            name,
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
            metrics["roc_auc"],
        )

    comparison_df = pd.DataFrame(results).set_index("model")
    comparison_df = comparison_df.sort_values(SELECTION_METRIC, ascending=False)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(COMPARISON_CSV)
    logger.info("Saved model comparison table to %s", COMPARISON_CSV.resolve())
    logger.info("Comparison table (sorted by %s):\n%s", SELECTION_METRIC, comparison_df.to_string())

    comparison_plot_path = plot_model_comparison(comparison_df)
    logger.info("Saved model comparison plot to %s", comparison_plot_path.resolve())

    best_model_name = comparison_df.index[0]
    best_pipeline = fitted_pipelines[best_model_name]
    logger.info("Best model by %s: %s", SELECTION_METRIC, best_model_name)

    best_pred = best_pipeline.predict(X_val)
    best_proba = best_pipeline.predict_proba(X_val)[:, 1]

    logger.info("Running error analysis for %s...", best_model_name)
    cm_path = plot_confusion_matrix(y_val, best_pred, best_model_name)
    logger.info("Saved confusion matrix plot to %s", cm_path.resolve())

    top_errors = most_confident_errors(X_val, y_val, best_pred, best_proba, args.top_n_errors)
    top_errors.to_csv(ERRORS_CSV, index=False)
    logger.info("Saved %d most-confidently-wrong examples to %s", len(top_errors), ERRORS_CSV.resolve())

    display_cols = [c for c in DISPLAY_COLUMNS if c in top_errors.columns]
    log_cols = display_cols + ["true_label", "predicted_label", "predicted_proba_bad", "confidence"]
    logger.info(
        "Top %d most confidently wrong predictions (%s):\n%s",
        len(top_errors),
        best_model_name,
        top_errors[log_cols].to_string(),
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = MODELS_DIR / f"best_model_{best_model_name}.joblib"
    joblib.dump(best_pipeline, best_model_path)
    logger.info("Saved best model pipeline to %s", best_model_path.resolve())


if __name__ == "__main__":
    main()
