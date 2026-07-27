"""
Chunking utilities: splits long, cleaned complaint narratives into smaller
overlapping text chunks suitable for embedding and retrieval.

Uses LangChain's RecursiveCharacterTextSplitter, which tries a sequence of
separators (paragraph -> sentence -> word -> character) so that chunk
boundaries fall on natural language breaks whenever possible.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import pandas as pd

from src.config import ChunkingConfig, CONFIG

logger = logging.getLogger(__name__)


def _get_text_splitter(config: ChunkingConfig):
    """
    Instantiate LangChain's RecursiveCharacterTextSplitter.

    Import is deferred (and tried from both the modern `langchain_text_splitters`
    package and the older `langchain.text_splitter` location) so this module can
    still be imported for unit testing even if only one of the two is installed.
    """
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        try:
            from langchain.text_splitter import RecursiveCharacterTextSplitter
        except ImportError as exc:
            raise ImportError(
                "LangChain is required for chunking. Install with "
                "`pip install langchain langchain-text-splitters`."
            ) from exc

    return RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=config.separators,
        length_function=len,
    )


def chunk_text(text: str, config: ChunkingConfig = CONFIG.chunking) -> List[str]:
    """
    Split a single piece of text into overlapping chunks.

    Args:
        text: the cleaned narrative text.
        config: chunking configuration (chunk size, overlap, separators).

    Returns:
        A list of text chunks. Returns an empty list for empty input.
    """
    if not text or not text.strip():
        return []

    splitter = _get_text_splitter(config)
    return splitter.split_text(text)


def chunk_dataframe(
    df: pd.DataFrame,
    text_column: str = "cleaned_narrative",
    id_column: str = "Complaint ID",
    config: ChunkingConfig = CONFIG.chunking,
    metadata_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Chunk every narrative in a DataFrame, producing one row per chunk.

    Args:
        df: DataFrame with cleaned narratives (one row per complaint).
        text_column: name of the column holding cleaned text.
        id_column: name of the column holding the original complaint ID.
        config: chunking configuration.
        metadata_columns: additional columns to carry over onto each chunk
            row (e.g. Product, Company, State). Defaults to a sensible set
            if present in `df`.

    Returns:
        A new DataFrame with columns: chunk_id, complaint_id, chunk_index,
        chunk_text, and any requested metadata columns.
    """
    if metadata_columns is None:
        candidate_defaults = ["Product", "Company", "State", "Date received"]
        metadata_columns = [c for c in candidate_defaults if c in df.columns]

    splitter = _get_text_splitter(config)
    records = []

    # Use iterrows() rather than itertuples(): itertuples() silently renames
    # columns with spaces (e.g. "Complaint ID") to positional fields like
    # "_1", which would break lookups by the original column name.
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        text = row_dict.get(text_column, "")
        complaint_id = row_dict.get(id_column)

        if not text or not str(text).strip():
            continue

        chunks = splitter.split_text(str(text))
        for idx, chunk in enumerate(chunks):
            record = {
                "chunk_id": f"{complaint_id}_{idx}",
                "complaint_id": complaint_id,
                "chunk_index": idx,
                "chunk_text": chunk,
            }
            for col in metadata_columns:
                record[col] = row_dict.get(col)
            records.append(record)

    chunked_df = pd.DataFrame(records)
    logger.info(
        "Chunked %d complaint narratives into %d chunks (avg %.1f chunks/complaint)",
        len(df),
        len(chunked_df),
        len(chunked_df) / len(df) if len(df) else 0.0,
    )
    return chunked_df
