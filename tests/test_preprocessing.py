import sys
import os
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.preprocessing import clean_text, filter_products_and_narratives


def test_clean_text_lowercases():
    result = clean_text("HELLO World")
    assert result == "hello world"


def test_clean_text_removes_boilerplate():
    result = clean_text("I am writing to file a complaint about my card.")
    assert "i am writing to file a complaint" not in result
    assert "card" in result


def test_clean_text_handles_non_string():
    # Should not crash on NaN/None, just return empty string
    assert clean_text(None) == ""


def test_filter_products_and_narratives_drops_empty_narratives():
    df = pd.DataFrame({
        "Product": ["Credit card", "Credit card"],
        "Consumer complaint narrative": ["I have an issue with billing.", None],
    })
    filtered = filter_products_and_narratives(df)
    assert len(filtered) == 1
    assert filtered.iloc[0]["product_category"] == "Credit Card"


def test_filter_products_and_narratives_drops_other_products():
    df = pd.DataFrame({
        "Product": ["Mortgage", "Credit card"],
        "Consumer complaint narrative": ["Some text here.", "Another complaint text."],
    })
    filtered = filter_products_and_narratives(df)
    assert len(filtered) == 1
    assert filtered.iloc[0]["Product"] == "Credit card"
