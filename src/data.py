"""Data loading utilities for the credit risk classification project."""

import pandas as pd
from sklearn.datasets import fetch_openml


def load_credit_data() -> pd.DataFrame:
    """Fetch the German Credit (credit-g) dataset from OpenML.

    The dataset is downloaded on demand via scikit-learn, which also
    caches it locally on disk (in scikit-learn's data home directory),
    so it never needs to be manually downloaded or committed to the
    repository.

    Returns:
        pd.DataFrame: The credit-g dataset, including the 'class'
        target column, as a single combined DataFrame.
    """
    bunch = fetch_openml("credit-g", version=1, as_frame=True)
    return bunch.frame
