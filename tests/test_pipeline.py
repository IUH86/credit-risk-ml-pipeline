"""Tests for src.pipeline.

These focus on the "no leakage" guarantee: preprocessing statistics
(imputation values, scaling parameters, categories) must be derived only
from the data passed to `.fit()`, and reused unchanged when transforming
other splits.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


def test_preprocessor_fit_on_train_only_differs_from_fit_on_train_plus_val():
    """Fitting on train alone must not be influenced by validation data.

    This directly demonstrates the leakage bug the pipeline is meant to
    prevent: fitting a preprocessor on train+val (as a leaky pipeline
    would if it were accidentally fit on the full dataset before
    splitting) shifts the learned statistics away from a train-only fit.
    """
    train_df = _train_df()
    val_df = pd.DataFrame({"amount": [10_000.0, 20_000.0], "category": ["a", "b"]})

    correct_preprocessor = build_preprocessor(["amount"], ["category"])
    correct_preprocessor.fit(train_df)

    leaky_preprocessor = build_preprocessor(["amount"], ["category"])
    leaky_preprocessor.fit(pd.concat([train_df, val_df], ignore_index=True))

    correct_scaler = correct_preprocessor.named_transformers_["num"].named_steps["scaler"]
    leaky_scaler = leaky_preprocessor.named_transformers_["num"].named_steps["scaler"]

    # The train-only fit must match the train data's own statistics...
    assert np.isclose(correct_scaler.mean_[0], train_df["amount"].mean())
    # ...and must NOT match the statistics of the leaky (train+val) fit.
    assert not np.isclose(correct_scaler.mean_[0], leaky_scaler.mean_[0])

    # Consequently, the same validation row is transformed differently
    # depending on whether validation data leaked into fitting.
    probe = pd.DataFrame({"amount": [250.0], "category": ["a"]})
    correct_value = correct_preprocessor.transform(probe)[0, 0]
    leaky_value = leaky_preprocessor.transform(probe)[0, 0]
    assert not np.isclose(correct_value, leaky_value)


def test_preprocessor_imputes_missing_numeric_and_categorical_values():
    """NaN/None values (in either train or val) must be imputed, not raise."""
    train_df = pd.DataFrame(
        {
            "amount": [100.0, 200.0, 300.0, np.nan],
            "category": ["a", "b", "a", None],
        }
    )
    val_df = pd.DataFrame({"amount": [np.nan], "category": [None]})

    preprocessor = build_preprocessor(["amount"], ["category"])
    preprocessor.fit(train_df)

    transformed = preprocessor.transform(val_df)
    assert not np.isnan(transformed).any()

    # Independently replicate the expected numeric imputation (train
    # median) + scaling, fit only on the training data, as ground truth.
    ref_imputer = SimpleImputer(strategy="median")
    ref_scaler = StandardScaler()
    ref_scaler.fit(ref_imputer.fit_transform(train_df[["amount"]]))
    expected_numeric = ref_scaler.transform(ref_imputer.transform(val_df[["amount"]]))
    assert np.isclose(transformed[0, 0], expected_numeric[0, 0])

    # The missing category should be imputed with the most frequent
    # training category ("a") and one-hot encoded accordingly.
    ref_cat_imputer = SimpleImputer(strategy="most_frequent")
    ref_encoder = OneHotEncoder(handle_unknown="ignore")
    ref_encoder.fit(ref_cat_imputer.fit_transform(train_df[["category"]]))
    expected_categorical = ref_encoder.transform(
        ref_cat_imputer.transform(val_df[["category"]])
    ).toarray()
    assert np.allclose(transformed[0, 1:], expected_categorical[0])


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
