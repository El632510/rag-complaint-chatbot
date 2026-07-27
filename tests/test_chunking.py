"""Unit tests for src.chunking."""

import pandas as pd
import pytest

from src.chunking import chunk_text, chunk_dataframe
from src.config import ChunkingConfig


def test_chunk_text_empty_returns_empty_list():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_chunk_text_short_text_returns_single_chunk():
    text = "This is a short complaint narrative."
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_long_text_splits_into_multiple_chunks():
    config = ChunkingConfig(chunk_size=50, chunk_overlap=10)
    long_text = " ".join(["word"] * 200)
    chunks = chunk_text(long_text, config=config)
    assert len(chunks) > 1
    assert all(len(c) <= config.chunk_size + 20 for c in chunks)  # splitter allows small slack


def test_chunk_dataframe_produces_one_row_per_chunk():
    df = pd.DataFrame(
        {
            "Complaint ID": [1, 2],
            "cleaned_narrative": [
                "short narrative one",
                " ".join(["complaint text"] * 100),
            ],
            "Product": ["Credit card", "Personal loan"],
        }
    )
    config = ChunkingConfig(chunk_size=50, chunk_overlap=10)
    chunked = chunk_dataframe(df, config=config)

    assert set(chunked.columns) >= {"chunk_id", "complaint_id", "chunk_index", "chunk_text", "Product"}
    # complaint 2 (long) should produce more than one chunk
    complaint_2_chunks = chunked[chunked["complaint_id"] == 2]
    assert len(complaint_2_chunks) > 1
    # chunk_ids must be unique
    assert chunked["chunk_id"].is_unique


def test_chunk_dataframe_skips_empty_narratives():
    df = pd.DataFrame(
        {"Complaint ID": [1, 2], "cleaned_narrative": ["", "a valid narrative here"], "Product": ["Credit card", "Credit card"]}
    )
    chunked = chunk_dataframe(df)
    assert set(chunked["complaint_id"]) == {2}
