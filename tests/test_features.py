"""Tests for src.features."""

import pandas as pd

from src.features import identify_feature_types, make_target, split_features_target


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "duration": [6, 12, 24],
            "credit_amount": [1000.0, 2000.0, 3000.0],
            "purpose": ["car", "radio/tv", "car"],
            "housing": ["own", "rent", "own"],
            "class": ["good", "bad", "good"],
        }
    )


def test_make_target_encodes_bad_as_one():
    df = _sample_df()
    target = make_target(df)
    assert target.tolist() == [0, 1, 0]
    assert target.name == "target"


def test_split_features_target_drops_class_column():
    df = _sample_df()
    X, y = split_features_target(df)
    assert "class" not in X.columns
    assert list(X.columns) == ["duration", "credit_amount", "purpose", "housing"]
    assert y.tolist() == [0, 1, 0]


def test_identify_feature_types_separates_numeric_and_categorical():
    df = _sample_df()
    X, _ = split_features_target(df)
    numeric_features, categorical_features = identify_feature_types(X)
    assert set(numeric_features) == {"duration", "credit_amount"}
    assert set(categorical_features) == {"purpose", "housing"}
