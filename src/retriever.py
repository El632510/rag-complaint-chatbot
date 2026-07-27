"""
Retrieval utilities: given a natural-language question, embed it and fetch
the most semantically similar complaint chunks from the Chroma vector store.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import VECTOR_STORE_DIR, CHROMA_COLLECTION_NAME, RetrievalConfig, CONFIG
from src.embeddings import EmbeddingModel
from src.vector_store import load_vector_store, VectorStoreError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    """A single retrieved complaint chunk with its similarity score and metadata."""

    chunk_id: str
    text: str
    metadata: Dict[str, Any]
    distance: float

    @property
    def similarity(self) -> float:
        """Convert Chroma's L2/cosine distance into a rough 0-1 similarity score."""
        return max(0.0, 1.0 - self.distance)


class Retriever:
    """Encapsulates embedding a query and searching the Chroma collection."""

    def __init__(
        self,
        persist_directory: Path = VECTOR_STORE_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        embedding_model: Optional[EmbeddingModel] = None,
        config: RetrievalConfig = CONFIG.retrieval,
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embedding_model = embedding_model or EmbeddingModel()
        self.config = config
        self._collection = None

    def _get_collection(self):
        if self._collection is None:
            self._collection = load_vector_store(self.persist_directory, self.collection_name)
        return self._collection

    def retrieve(
        self, query: str, top_k: Optional[int] = None, product_filter: Optional[str] = None
    ) -> List[RetrievedChunk]:
        """
        Retrieve the most relevant complaint chunks for a query.

        Args:
            query: the user's natural-language question.
            top_k: number of chunks to return (defaults to config.top_k).
            product_filter: optional exact-match filter on the `Product` metadata
                field (e.g. "Credit card") to scope retrieval to one product line.

        Returns:
            A list of `RetrievedChunk`, ordered from most to least similar.

        Raises:
            VectorStoreError: if the vector store cannot be loaded.
            ValueError: if the query is empty.
        """
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        top_k = top_k or self.config.top_k
        collection = self._get_collection()
        query_embedding = self.embedding_model.embed_query(query)

        where_clause = {"Product": product_filter} if product_filter else None

        try:
            results = collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
                where=where_clause,
            )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(f"Retrieval query failed: {exc}") from exc

        chunks: List[RetrievedChunk] = []
        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
            chunk = RetrievedChunk(chunk_id=chunk_id, text=doc, metadata=meta or {}, distance=dist)
            if self.config.score_threshold <= 0.0 or chunk.similarity >= self.config.score_threshold:
                chunks.append(chunk)

        logger.info("Retrieved %d chunks for query: %r", len(chunks), query[:80])
        return chunks
