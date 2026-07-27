"""Unit tests for src.preprocessing."""

import pandas as pd
import pytest

from src.preprocessing import (
    clean_narrative_text,
    clean_dataframe,
    filter_complaints,
    run_preprocessing_pipeline,
)
from src.config import DataConfig


@pytest.fixture
def raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Complaint ID": [1, 2, 3, 4, 5],
            "Product": [
                "Credit card",
                "Mortgage",  # out of scope
                "Personal loan",
                "Credit card",
                "Savings account",
            ],
            "Consumer complaint narrative": [
                "I was charged XXXX in hidden fees on my card statement this month.",
                "My mortgage servicer lost my paperwork.",
                None,  # missing narrative
                "ok",  # too short after split (below min word count)
                "My savings account was closed without notice and I am very upset about it.",
            ],
        }
    )


def test_filter_complaints_keeps_only_target_products_with_narrative(raw_df):
    filtered = filter_complaints(raw_df)
    assert set(filtered["Product"]) <= set(DataConfig().target_products)
    assert "Mortgage" not in filtered["Product"].values
    assert len(filtered) == 2  # row 1 (credit card) and row 5 (savings), row 4 too short


def test_filter_complaints_missing_columns_raises():
    bad_df = pd.DataFrame({"Product": ["Credit card"]})
    with pytest.raises(ValueError):
        filter_complaints(bad_df)


def test_clean_narrative_text_lowercases_and_strips_redactions():
    text = "I contacted XXXX support about my Credit Card!!"
    cleaned = clean_narrative_text(text)
    assert cleaned == cleaned.lower()
    assert "xxxx" not in cleaned


def test_clean_narrative_text_handles_empty_and_non_string():
    assert clean_narrative_text("") == ""
    assert clean_narrative_text(None) == ""
    assert clean_narrative_text("   ") == ""


def test_clean_dataframe_adds_column_and_drops_empty(raw_df):
    filtered = filter_complaints(raw_df)
    cleaned = clean_dataframe(filtered)
    assert "cleaned_narrative" in cleaned.columns
    assert (cleaned["cleaned_narrative"].str.len() > 0).all()


def test_run_preprocessing_pipeline_end_to_end(raw_df):
    result = run_preprocessing_pipeline(raw_df)
    assert "cleaned_narrative" in result.columns
    assert len(result) <= len(raw_df)
    assert set(result["Product"]) <= set(DataConfig().target_products)
