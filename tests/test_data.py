"""Tests for src.data."""

from unittest.mock import MagicMock, patch

import pandas as pd

from src.data import load_credit_data


@patch("src.data.fetch_openml")
def test_load_credit_data_returns_dataframe(mock_fetch_openml):
    """load_credit_data should return the frame from fetch_openml's Bunch."""
    expected_df = pd.DataFrame({"feature": [1, 2], "class": ["good", "bad"]})
    mock_bunch = MagicMock()
    mock_bunch.frame = expected_df
    mock_fetch_openml.return_value = mock_bunch

    result = load_credit_data()

    mock_fetch_openml.assert_called_once_with(
        "credit-g", version=1, as_frame=True
    )
    pd.testing.assert_frame_equal(result, expected_df)
