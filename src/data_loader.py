"""
Data Loader for CFPB Complaints
Why a separate file?
- Keeps "loading data" logic in ONE place.
- If the file path or format changes later, you only fix it here,
  not in every notebook/script that uses the data.

IMPORTANT - Memory safety:
The full CFPB dataset can be several GB with 18+ columns and 464K+ rows.
Loading it all at once with plain pd.read_csv() can crash low-RAM machines.
load_complaints() below avoids this by:
  1. Only reading the columns we actually need (usecols).
  2. Reading the file in small chunks instead of all at once.
"""

import pandas as pd


# We only need these columns for Task 1/2. Loading 18+ unused columns
# (lat/long, complaint narrative consent flags, etc.) wastes huge amounts
# of memory for no benefit.
NEEDED_COLUMNS = [
    "Complaint ID",
    "Product",
    "Issue",
    "Sub-issue",
    "Company",
    "State",
    "Date received",
    "Consumer complaint narrative",
]


def load_complaints(
    csv_path: str,
    usecols=None,
    chunksize: int = 100_000,
) -> pd.DataFrame:
    
    if usecols is None:
        usecols = NEEDED_COLUMNS

    print(f"Loading data from: {csv_path}")
    print(f"Reading in chunks of {chunksize:,} rows, using only columns: {usecols}")

    chunks = []
    rows_read = 0

    # low_memory=False here is fine because we restrict usecols,
    # so each chunk is small and column dtypes stay consistent.
    reader = pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize, low_memory=False)

    for i, chunk in enumerate(reader):
        chunks.append(chunk)
        rows_read += len(chunk)
        print(f"  ...read chunk {i + 1}, total rows so far: {rows_read:,}")

    df = pd.concat(chunks, ignore_index=True)
    print(f"Loaded {len(df):,} rows and {len(df.columns)} columns.")
    return df


def load_and_filter_complaints(
    csv_path: str,
    target_products: dict,
    narrative_col: str = "Consumer complaint narrative",
    product_col: str = "Product",
    usecols=None,
    chunksize: int = 100_000,
) -> pd.DataFrame:
    """
    Memory-safe version of loading + filtering combined.

    Instead of loading the ENTIRE raw file into memory and filtering
    afterwards, this reads the file in chunks and immediately throws
    away rows we don't need (wrong product, empty narrative) BEFORE
    moving to the next chunk.
    """
    if usecols is None:
        usecols = NEEDED_COLUMNS

    print(f"Loading + filtering data from: {csv_path}")
    print(f"Reading in chunks of {chunksize:,} rows...")

    kept_chunks = []
    total_seen = 0
    total_kept = 0

    reader = pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize, low_memory=False)

    for i, chunk in enumerate(reader):
        total_seen += len(chunk)

        # Map to standard category, drop rows that don't match a target product
        chunk = chunk.copy()
        chunk["product_category"] = chunk[product_col].map(target_products)
        chunk = chunk[chunk["product_category"].notna()]

        # Drop rows with no narrative
        chunk = chunk[chunk[narrative_col].notna()]
        chunk = chunk[chunk[narrative_col].str.strip() != ""]

        total_kept += len(chunk)
        if len(chunk) > 0:
            kept_chunks.append(chunk)

        print(f"  ...chunk {i + 1}: seen {total_seen:,} rows so far, kept {total_kept:,} so far")

    if not kept_chunks:
        raise ValueError("No rows matched the target products / narrative filter.")

    df = pd.concat(kept_chunks, ignore_index=True)
    print(f"Done. Kept {len(df):,} rows out of {total_seen:,} total rows read.")
    return df
