"""Tests for src.train.

These run the training script's main() end-to-end against a small,
synthetic in-memory dataset (load_credit_data is monkeypatched so no
network call happens) to confirm the whole flow -- split, fit, evaluate,
save -- completes without errors and produces a usable, loadable pipeline.
"""

import logging
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src import train


def _synthetic_credit_df(n: int = 60, seed: int = 0) -> pd.DataFrame:
    """A small dataframe shaped like credit-g: numeric + categorical + class."""
    rng = np.random.default_rng(seed)
    n_bad = n // 3
    n_good = n - n_bad
    classes = np.array(["bad"] * n_bad + ["good"] * n_good)
    rng.shuffle(classes)
    return pd.DataFrame(
        {
            "duration": rng.integers(6, 60, size=n),
            "credit_amount": rng.uniform(500, 10_000, size=n),
            "age": rng.integers(19, 70, size=n),
            "purpose": rng.choice(["car", "radio/tv", "business"], size=n),
            "housing": rng.choice(["own", "rent", "free"], size=n),
            "class": classes,
        }
    )


def test_train_main_runs_end_to_end_on_small_sample(monkeypatch, tmp_path, caplog):
    df = _synthetic_credit_df(n=60)
    monkeypatch.setattr(train, "load_credit_data", lambda: df)

    output_path = tmp_path / "model.joblib"
    monkeypatch.setattr(
        sys, "argv", ["train.py", "--output", str(output_path), "--random-state", "0"]
    )

    with caplog.at_level(logging.INFO):
        train.main()  # should not raise

    # The pipeline was fitted and saved.
    assert output_path.exists()
    loaded_pipeline = joblib.load(output_path)
    assert isinstance(loaded_pipeline, Pipeline)
    assert list(loaded_pipeline.named_steps.keys()) == ["preprocess", "model"]

    # And it's actually usable for inference on held-out-shaped data.
    sample = df.drop(columns=["class"]).head(3)
    predictions = loaded_pipeline.predict(sample)
    probabilities = loaded_pipeline.predict_proba(sample)
    assert predictions.shape == (3,)
    assert probabilities.shape == (3, 2)

    # Progress was reported via logging, not print().
    log_text = caplog.text
    assert "Loading credit-g dataset" in log_text
    assert "Fitting pipeline on training data only" in log_text
    assert "Validation metrics" in log_text
    assert "Saved fitted pipeline" in log_text
