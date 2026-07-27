"""
Preprocessing and text-cleaning utilities.

Covers:
  - Filtering the raw complaint dataset down to the five in-scope products
    and to records that actually contain a narrative.
  - Cleaning free-text narratives (lowercasing, boilerplate removal,
    special-character stripping) so embeddings are computed on clean,
    comparable text.
"""

from __future__ import annotations

import logging
import re

import pandas as pd

from src.config import DataConfig, CONFIG

logger = logging.getLogger(__name__)

# Common CFPB boilerplate / redaction placeholders that add no semantic value.
_BOILERPLATE_PATTERNS = [
    r"\bx{2,}\b",                # redacted tokens like "XXXX" or "XX"
    r"\bi am writing to file a complaint\b",
    r"\bthis is a complaint (?:regarding|about)\b",
]

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALPHANUMERIC_RE = re.compile(r"[^a-z0-9\s.,!?'-]")


def filter_complaints(df: pd.DataFrame, config: DataConfig = CONFIG.data) -> pd.DataFrame:
    """
    Restrict the dataset to the five target products with a non-empty narrative.

    Args:
        df: raw complaint DataFrame.
        config: data configuration specifying target products and columns.

    Returns:
        A filtered copy of the DataFrame.
    """
    missing_cols = {config.product_column, config.narrative_column} - set(df.columns)
    if missing_cols:
        raise ValueError(f"Input DataFrame is missing required columns: {missing_cols}")

    filtered = df[df[config.product_column].isin(config.target_products)].copy()
    filtered = filtered.dropna(subset=[config.narrative_column])
    filtered = filtered[filtered[config.narrative_column].str.strip() != ""]

    word_counts = filtered[config.narrative_column].str.split().str.len()
    filtered = filtered[word_counts >= config.min_narrative_word_count]

    logger.info(
        "Filtered %d raw records down to %d in-scope records with narratives",
        len(df),
        len(filtered),
    )
    return filtered.reset_index(drop=True)


def clean_narrative_text(text: str) -> str:
    """
    Clean a single complaint narrative for embedding.

    Steps: lowercase, strip boilerplate phrases and redaction tokens,
    remove non-alphanumeric noise, and collapse whitespace.

    Args:
        text: the raw narrative string.

    Returns:
        The cleaned narrative string.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    cleaned = text.lower()

    for pattern in _BOILERPLATE_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)

    cleaned = _NON_ALPHANUMERIC_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def clean_dataframe(
    df: pd.DataFrame, config: DataConfig = CONFIG.data
) -> pd.DataFrame:
    """
    Apply narrative cleaning across an entire DataFrame.

    Adds a new `cleaned_narrative` column and drops rows that become empty
    after cleaning.

    Args:
        df: filtered complaint DataFrame.
        config: data configuration.

    Returns:
        DataFrame with an added `cleaned_narrative` column.
    """
    df = df.copy()
    df["cleaned_narrative"] = df[config.narrative_column].apply(clean_narrative_text)
    before = len(df)
    df = df[df["cleaned_narrative"].str.len() > 0].reset_index(drop=True)
    logger.info("Cleaned narratives: %d -> %d non-empty records", before, len(df))
    return df


def run_preprocessing_pipeline(
    df: pd.DataFrame, config: DataConfig = CONFIG.data
) -> pd.DataFrame:
    """
    Full preprocessing pipeline: filter to target products, then clean text.

    Args:
        df: raw complaint DataFrame.
        config: data configuration.

    Returns:
        A fully filtered and cleaned DataFrame ready for chunking.
    """
    filtered = filter_complaints(df, config)
    cleaned = clean_dataframe(filtered, config)
    return cleaned
