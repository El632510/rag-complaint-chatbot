

from typing import List, Dict
import pandas as pd


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    """
    Split a single string into overlapping chunks of `chunk_size`
    characters, moving forward by (chunk_size - chunk_overlap) each time.

    Example: chunk_size=500, chunk_overlap=50
      chunk 1: characters 0-500
      chunk 2: characters 450-950   (overlaps last 50 chars of chunk 1)
      chunk 3: characters 900-1400
      ...
    """
    if not text:
        return []

    step = chunk_size - chunk_overlap
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += step

    return chunks


def chunk_dataframe(
    df: pd.DataFrame,
    text_col: str = "cleaned_narrative",
    id_col: str = "Complaint ID",
    category_col: str = "product_category",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> pd.DataFrame:
    """
    Apply chunk_text() to every row in df and return a NEW DataFrame
    where each row = one chunk, with metadata pointing back to its
    original complaint.

    Output columns: complaint_id, product_category, chunk_text,
                     chunk_index, total_chunks
    """
    records: List[Dict] = []

    for _, row in df.iterrows():
        text = row[text_col]
        chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        total = len(chunks)

        for i, chunk in enumerate(chunks):
            records.append({
                "complaint_id": row[id_col],
                "product_category": row[category_col],
                "chunk_text": chunk,
                "chunk_index": i,
                "total_chunks": total,
            })

    chunked_df = pd.DataFrame(records)
    print(f"Created {len(chunked_df):,} chunks from {len(df):,} complaints.")
    return chunked_df
