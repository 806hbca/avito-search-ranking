"""Shared paths for the search ranking notebooks."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_FEATURES = DATA_DIR / "train_user2_features.parquet"
NORMALIZED_FEATURES = DATA_DIR / "train_user2_normalized_queries.parquet"
SUBMISSION_CSV = PROJECT_ROOT / "predictions" / "submission.csv"


def input_csv(name):
    """Prefer data/ and accept the organizer's original CSV or CSV.GZ files."""
    for folder in (DATA_DIR, PROJECT_ROOT / "case"):
        for suffix in (".csv", ".csv.gz"):
            path = folder / f"{name}{suffix}"
            if path.is_file():
                return path
    raise FileNotFoundError(f"Поместите {name}.csv или {name}.csv.gz в {DATA_DIR}")
