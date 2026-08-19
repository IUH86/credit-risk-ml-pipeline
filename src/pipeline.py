"""Preprocessing and modeling pipeline for the credit risk classification project.

All preprocessing (imputation, scaling, encoding) is expressed as
scikit-learn transformers composed with `ColumnTransformer`/`Pipeline`.
Wrapping the model in the same `Pipeline` means a single `.fit(X_train,
y_train)` call fits the preprocessing statistics (medians, means,
categories, ...) *only* on the training split; every subsequent
`.transform()`/`.predict()` call on validation or test data reuses those
already-fitted statistics instead of recomputing them, so no information
from validation/test ever leaks into training.
"""

from typing import Iterable

from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    numeric_features: Iterable[str], categorical_features: Iterable[str]
) -> ColumnTransformer:
    """Build a ColumnTransformer that imputes, scales, and encodes features.

    - Numeric features: median imputation, then standard scaling.
    - Categorical features: most-frequent imputation, then one-hot
      encoding (unknown categories seen only at inference time are
      ignored rather than raising).
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numeric_features)),
            ("cat", categorical_pipeline, list(categorical_features)),
        ]
    )


def build_model_pipeline(
    model: ClassifierMixin,
    numeric_features: Iterable[str],
    categorical_features: Iterable[str],
) -> Pipeline:
    """Combine the preprocessing ColumnTransformer and an estimator into one Pipeline.

    Args:
        model: An unfitted scikit-learn classifier.
        numeric_features: Names of numeric feature columns.
        categorical_features: Names of categorical feature columns.

    Returns:
        A Pipeline with steps "preprocess" then "model", ready to `.fit()`.
    """
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )
