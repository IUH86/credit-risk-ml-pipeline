"""Train a baseline credit risk classifier and persist the fitted pipeline.

Loads the credit-g dataset, splits it into stratified train/validation/test
sets, fits a preprocessing + LogisticRegression pipeline on the training
split only, reports validation metrics, and saves the fitted pipeline to
disk with joblib.

Usage:
    python -m src.train [--output PATH] [--random-state INT]
"""

import argparse
import logging
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.data import load_credit_data
from src.features import identify_feature_types, split_features_target
from src.pipeline import build_model_pipeline

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT = Path("models") / "baseline_logreg.joblib"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Where to save the fitted pipeline (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed used for splitting and model fitting (default: 42)",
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

    logger.info("Building preprocessing + model pipeline...")
    model = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=args.random_state
    )
    pipeline = build_model_pipeline(model, numeric_features, categorical_features)

    logger.info("Fitting pipeline on training data only...")
    pipeline.fit(X_train, y_train)
    logger.info("Training complete.")

    logger.info("Evaluating on validation set...")
    val_pred = pipeline.predict(X_val)
    val_proba = pipeline.predict_proba(X_val)[:, 1]
    logger.info(
        "Validation metrics -- precision: %.3f, recall: %.3f, f1: %.3f, roc_auc: %.3f",
        precision_score(y_val, val_pred, pos_label=1),
        recall_score(y_val, val_pred, pos_label=1),
        f1_score(y_val, val_pred, pos_label=1),
        roc_auc_score(y_val, val_proba),
    )
    logger.debug(
        "Full validation classification report:\n%s",
        classification_report(y_val, val_pred, target_names=["good", "bad"]),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.output)
    logger.info("Saved fitted pipeline to %s", args.output.resolve())


if __name__ == "__main__":
    main()
