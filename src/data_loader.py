"""
Data loading utilities for the complaint-analysis RAG system.

Responsible only for getting raw complaint data into a pandas DataFrame.
Cleaning and filtering logic lives in `src.preprocessing`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import RAW_COMPLAINTS_FILE

logger = logging.getLogger(__name__)


class DataLoadError(RuntimeError):
    """Raised when the raw complaint dataset cannot be loaded."""


def load_raw_complaints(path: Path = RAW_COMPLAINTS_FILE) -> pd.DataFrame:
    """
    Load the raw consumer-complaint dataset from disk.

    Args:
        path: path to the raw CSV file (defaults to data/raw/complaints.csv).

    Returns:
        A DataFrame with the raw, unfiltered complaint records.

    Raises:
        DataLoadError: if the file is missing, empty, or unreadable.
    """
    if not path.exists():
        raise DataLoadError(
            f"Raw complaint file not found at {path}. "
            "Run `python -m src.generate_sample_data` to create a sample dataset, "
            "or place the real CFPB export (complaints.csv) at that path."
        )

    try:
        df = pd.read_csv(path, low_memory=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise DataLoadError(f"Failed to parse {path}: {exc}") from exc
    except OSError as exc:
        raise DataLoadError(f"Failed to read {path}: {exc}") from exc

    if df.empty:
        raise DataLoadError(f"Raw complaint file at {path} contains no rows.")

    logger.info("Loaded %d raw complaint records from %s", len(df), path)
    return df


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    """
    Persist a DataFrame to CSV, creating parent directories as needed.

    Args:
        df: the DataFrame to save.
        path: destination CSV path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved %d records to %s", len(df), path)
