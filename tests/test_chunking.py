
import sys
import os
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.chunking import chunk_text, chunk_dataframe


def test_chunk_text_basic_split():
    text = "a" * 1000  # 1000 character string
    chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)
    # step = 450, so chunks start at 0, 450, 900
    assert len(chunks) == 3
    assert len(chunks[0]) == 500


def test_chunk_text_empty_string():
    assert chunk_text("", chunk_size=500, chunk_overlap=50) == []


def test_chunk_text_shorter_than_chunk_size():
    text = "short text"
    chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_dataframe_creates_metadata():
    df = pd.DataFrame({
        "Complaint ID": [1],
        "product_category": ["Credit Card"],
        "cleaned_narrative": ["a" * 1000],
    })
    chunked = chunk_dataframe(
        df,
        text_col="cleaned_narrative",
        id_col="Complaint ID",
        category_col="product_category",
        chunk_size=500,
        chunk_overlap=50,
    )
    assert len(chunked) == 3
    assert set(chunked.columns) == {
        "complaint_id", "product_category", "chunk_text",
        "chunk_index", "total_chunks",
    }
    assert all(chunked["total_chunks"] == 3)
