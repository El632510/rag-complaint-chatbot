"""

Turn text chunks into vector embeddings and store them in a
persistent ChromaDB vector store (so i don't have to re-embed
every time i run the app).

Model used: sentence-transformers/all-MiniLM-L6-v2
  - Small (~80MB) and fast, but still gives good quality embeddings.
  - 384-dimensional vectors.
  - Same model used to build the pre-built vector store in Tasks 3-4,
    so it's consistent with that resource too.
"""

from typing import List
import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Load the sentence-transformers embedding model (downloads once, then cached)."""
    print(f"Loading embedding model: {model_name}")
    return SentenceTransformer(model_name)


def embed_texts(model: SentenceTransformer, texts: List[str]) -> List[List[float]]:
    """
    Convert a list of strings into a list of embedding vectors.
    show_progress_bar=True gives you a nice progress bar for large lists.
    """
    embeddings = model.encode(texts, show_progress_bar=True)
    return embeddings.tolist()


def build_vector_store(
    chunked_df: pd.DataFrame,
    persist_directory: str = "vector_store",
    collection_name: str = "complaints",
    model_name: str = MODEL_NAME,
) -> chromadb.Collection:
    """
    Embed every chunk in chunked_df and store it in a persistent
    ChromaDB collection on disk at `persist_directory`.

    chunked_df must have columns: chunk_text, complaint_id,
    product_category, chunk_index, total_chunks
    (this is exactly what chunking.chunk_dataframe() produces).
    """
    model = load_embedding_model(model_name)

    # ChromaDB needs string IDs, unique per chunk
    ids = [
        f"{row.complaint_id}_{row.chunk_index}"
        for row in chunked_df.itertuples()
    ]

    texts = chunked_df["chunk_text"].tolist()
    embeddings = embed_texts(model, texts)

    metadatas = chunked_df[
        ["complaint_id", "product_category", "chunk_index", "total_chunks"]
    ].astype(str).to_dict(orient="records")

    # Create a persistent client -> data is saved to disk automatically
    client = chromadb.PersistentClient(path=persist_directory)
    collection = client.get_or_create_collection(name=collection_name)

    # Add in batches to avoid memory/timeout issues on large datasets
    batch_size = 1000
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            embeddings=embeddings[start:end],
            documents=texts[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"Added chunks {start} to {min(end, len(ids))} to vector store.")

    print(f"Vector store built and saved at: {persist_directory}")
    return collection
