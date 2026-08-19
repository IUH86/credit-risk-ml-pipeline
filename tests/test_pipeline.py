"""Tests for src.pipeline.

These focus on the "no leakage" guarantee: preprocessing statistics
(imputation values, scaling parameters, categories) must be derived only
from the data passed to `.fit()`, and reused unchanged when transforming
other splits.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.pipeline import build_model_pipeline, build_preprocessor


def _train_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "amount": [100.0, 200.0, 300.0, 400.0],
            "category": ["a", "b", "a", "b"],
        }
    )


def test_preprocessor_scaling_uses_only_fit_data_statistics():
    train_df = _train_df()
    # A validation row far outside the training range: if scaling were
    # accidentally refit on this data, the transformed value would shift.
    val_df = pd.DataFrame({"amount": [10_000.0], "category": ["a"]})

    preprocessor = build_preprocessor(["amount"], ["category"])
    preprocessor.fit(train_df)

    train_mean = train_df["amount"].mean()
    train_std = train_df["amount"].std(ddof=0)

    val_transformed = preprocessor.transform(val_df)
    expected_scaled_amount = (val_df["amount"].iloc[0] - train_mean) / train_std

    assert np.isclose(val_transformed[0, 0], expected_scaled_amount)


def test_preprocessor_ignores_unknown_category_at_transform_time():
    train_df = _train_df()
    val_df = pd.DataFrame({"amount": [150.0], "category": ["unseen_category"]})

    preprocessor = build_preprocessor(["amount"], ["category"])
    preprocessor.fit(train_df)

    # Should not raise, and the one-hot block for "category" should be all zeros.
    transformed = preprocessor.transform(val_df)
    one_hot_block = transformed[0, 1:]
    assert np.allclose(one_hot_block, 0)


def test_build_model_pipeline_fits_and_predicts():
    train_df = _train_df()
    y_train = pd.Series([0, 1, 0, 1])
    val_df = pd.DataFrame({"amount": [250.0], "category": ["b"]})

    pipeline = build_model_pipeline(
        LogisticRegression(), ["amount"], ["category"]
    )
    pipeline.fit(train_df, y_train)

    predictions = pipeline.predict(val_df)
    probabilities = pipeline.predict_proba(val_df)

    assert predictions.shape == (1,)
    assert probabilities.shape == (1, 2)
