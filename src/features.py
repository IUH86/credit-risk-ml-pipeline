"""Feature engineering utilities for the credit risk classification project."""

from typing import List, Tuple

import pandas as pd

TARGET_COLUMN = "class"
# The costlier error in credit risk is approving a risky applicant, so
# "bad" is treated as the positive class (1) throughout the project.
POSITIVE_LABEL = "bad"


def make_target(df: pd.DataFrame) -> pd.Series:
    """Encode the raw 'class' column as a binary target.

    Returns a Series where 1 = bad (credit risk) and 0 = good.
    """
    return (df[TARGET_COLUMN] == POSITIVE_LABEL).astype(int).rename("target")


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a raw credit-g dataframe into a feature matrix X and target y."""
    y = make_target(df)
    X = df.drop(columns=[TARGET_COLUMN])
    return X, y


def identify_feature_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Identify numeric and categorical feature columns in X.

    Columns are classified dynamically from dtypes (rather than a
    hardcoded list) so the pipeline stays correct if upstream columns
    change.

    Returns:
        (numeric_features, categorical_features)
    """
    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]
    return numeric_features, categorical_features
