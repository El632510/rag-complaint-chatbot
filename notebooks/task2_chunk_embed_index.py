"""

Task 2: stratified sampling, chunking,
embedding, and vector store creation.


"""

import sys
import os
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.sampling import stratified_sample
from src.chunking import chunk_dataframe
from src.embedding import build_vector_store


INPUT_PATH = "data/filtered_complaints.csv"   # output of Task 1
SAMPLE_SIZE = 12000
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
VECTOR_STORE_DIR = "vector_store"


def main():
    # 1. Load Task 1 output
    df = pd.read_csv(INPUT_PATH)
    print(f"Loaded {len(df):,} cleaned complaints.")

    # 2. Stratified sample (10k-15k rows, proportional across categories)
    sample_df = stratified_sample(df, total_size=SAMPLE_SIZE)

    # 3. Chunk each narrative into overlapping pieces
    chunked_df = chunk_dataframe(
        sample_df,
        text_col="cleaned_narrative",
        id_col="Complaint ID",           # adjust if your CSV uses a different column name
        category_col="product_category",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    # 4. Embed chunks + build/persist ChromaDB vector store
    build_vector_store(
        chunked_df,
        persist_directory=VECTOR_STORE_DIR,
        collection_name="complaints",
    )

    print("Task 2 complete. Vector store saved in:", VECTOR_STORE_DIR)


if __name__ == "__main__":
    main()
