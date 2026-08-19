# Credit Risk ML Pipeline

A machine learning pipeline for credit risk classification, built on the
[German Credit (credit-g)](https://www.openml.org/d/31) dataset.

## Project Structure

```
.
├── src/                # Source code (importable package)
│   └── data.py         # Dataset loading utilities
├── notebooks/          # Jupyter notebooks for exploration and analysis
├── tests/              # Unit tests
├── data/
│   └── processed/      # Cached processed data (gitignored; raw data is
│                        # fetched on demand, never stored in the repo)
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Data

Raw data is not stored in this repository. `src/data.py` exposes
`load_credit_data()`, which fetches the credit-g dataset on demand via
`sklearn.datasets.fetch_openml`:

```python
from src.data import load_credit_data

df = load_credit_data()
```

## Testing

```bash
pytest
```
