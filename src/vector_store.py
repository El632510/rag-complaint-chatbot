"""
Vector store utilities: build, persist, and load a ChromaDB collection of
complaint-chunk embeddings.

ChromaDB is used in persistent (on-disk) mode so the index only needs to be
built once; subsequent runs (including the Gradio app) simply load it back
from `vector_store/`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.config import CHROMA_COLLECTION_NAME, VECTOR_STORE_DIR, CONFIG
from src.embeddings import EmbeddingModel

logger = logging.getLogger(__name__)

# Chroma metadata values must be str, int, float, or bool -- never None/NaN.
_METADATA_FILL_VALUE = "unknown"


class VectorStoreError(RuntimeError):
    """Raised when the vector store cannot be built, saved, or loaded."""


def _get_chroma_client(persist_directory: Path):
    try:
        import chromadb
    except ImportError as exc:
        raise VectorStoreError(
            "chromadb is required for the vector store. Install with `pip install chromadb`."
        ) from exc

    persist_directory.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_directory))


def _sanitize_metadata(record: Dict) -> Dict:
    """Coerce a metadata dict into Chroma-safe primitive types."""
    clean = {}
    for key, value in record.items():
        if value is None or (isinstance(value, float) and pd.isna(value)):
            clean[key] = _METADATA_FILL_VALUE
        elif isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = str(value)
    return clean


def build_vector_store(
    chunked_df: pd.DataFrame,
    embedding_model: Optional[EmbeddingModel] = None,
    persist_directory: Path = VECTOR_STORE_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    text_column: str = "chunk_text",
    id_column: str = "chunk_id",
    batch_size: int = 256,
):
    """
    Compute embeddings for every chunk and persist them into a Chroma collection.

    Args:
        chunked_df: DataFrame produced by `src.chunking.chunk_dataframe`.
        embedding_model: an `EmbeddingModel` instance (created if not given).
        persist_directory: on-disk directory for the Chroma database.
        collection_name: name of the Chroma collection to create/replace.
        text_column: column holding the chunk text.
        id_column: column holding a unique ID per chunk.
        batch_size: number of chunks to embed/insert per batch.

    Returns:
        The created (or replaced) Chroma collection object.

    Raises:
        VectorStoreError: on any failure building or persisting the store.
    """
    if chunked_df.empty:
        raise VectorStoreError("Cannot build a vector store from an empty chunk DataFrame.")

    embedding_model = embedding_model or EmbeddingModel()
    client = _get_chroma_client(persist_directory)

    # Replace any existing collection with the same name for a clean rebuild.
    try:
        client.delete_collection(collection_name)
    except Exception:  # noqa: BLE001 - collection may simply not exist yet
        pass

    collection = client.create_collection(
        name=collection_name, metadata={"embedding_model": CONFIG.embedding.model_name}
    )

    metadata_columns = [c for c in chunked_df.columns if c not in (text_column, id_column)]

    total = len(chunked_df)
    for start in range(0, total, batch_size):
        batch = chunked_df.iloc[start : start + batch_size]
        texts = batch[text_column].astype(str).tolist()
        ids = batch[id_column].astype(str).tolist()
        metadatas = [
            _sanitize_metadata(row) for row in batch[metadata_columns].to_dict("records")
        ]

        embeddings = embedding_model.embed_texts(texts)

        collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
        )
        logger.info("Indexed chunks %d-%d of %d", start, min(start + batch_size, total), total)

    logger.info(
        "Vector store built: %d chunks in collection '%s' at %s",
        total,
        collection_name,
        persist_directory,
    )
    return collection


def load_vector_store(
    persist_directory: Path = VECTOR_STORE_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
):
    """
    Load an existing, previously-built Chroma collection from disk.

    Args:
        persist_directory: directory the vector store was persisted to.
        collection_name: name of the collection to load.

    Returns:
        The loaded Chroma collection object.

    Raises:
        VectorStoreError: if the store or collection does not exist.
    """
    if not persist_directory.exists():
        raise VectorStoreError(
            f"Vector store directory {persist_directory} does not exist. "
            "Run the vector store build step first."
        )

    client = _get_chroma_client(persist_directory)
    try:
        collection = client.get_collection(collection_name)
    except Exception as exc:  # noqa: BLE001
        raise VectorStoreError(
            f"Collection '{collection_name}' not found in {persist_directory}: {exc}"
        ) from exc

    return collection
