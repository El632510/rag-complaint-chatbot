"""
Embedding generation utilities.

Wraps `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional, fast, and
well suited for semantic similarity search over short-to-medium text
chunks) behind a small, reusable class so the rest of the pipeline never
has to know which embedding library or model is in use underneath.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

from src.config import EmbeddingConfig, CONFIG

logger = logging.getLogger(__name__)


class EmbeddingModelError(RuntimeError):
    """Raised when the embedding model fails to load or run."""


class EmbeddingModel:
    """
    Thin, lazily-initialized wrapper around a SentenceTransformer model.

    Lazy initialization means importing this module (and even constructing
    this class) never requires `sentence-transformers` or a downloaded
    model checkpoint -- only calling `.embed_texts()` does. This keeps the
    module importable in lightweight contexts such as unit tests.
    """

    def __init__(self, config: EmbeddingConfig = CONFIG.embedding):
        self.config = config
        self._model = None  # loaded lazily on first use

    def _load_model(self):
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingModelError(
                "sentence-transformers is required for embeddings. Install with "
                "`pip install sentence-transformers`."
            ) from exc

        try:
            logger.info("Loading embedding model %s ...", self.config.model_name)
            self._model = SentenceTransformer(self.config.model_name)
        except Exception as exc:  # noqa: BLE001 - surface any load failure clearly
            raise EmbeddingModelError(
                f"Failed to load embedding model '{self.config.model_name}': {exc}"
            ) from exc

        return self._model

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed a batch of texts into dense vectors.

        Args:
            texts: list of text chunks to embed.

        Returns:
            A numpy array of shape (len(texts), embedding_dimension).

        Raises:
            EmbeddingModelError: if the model fails to load or encode.
        """
        if not texts:
            return np.empty((0, self.config.embedding_dimension), dtype=np.float32)

        model = self._load_model()
        try:
            embeddings = model.encode(
                texts,
                batch_size=self.config.batch_size,
                normalize_embeddings=self.config.normalize_embeddings,
                show_progress_bar=len(texts) > 500,
                convert_to_numpy=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingModelError(f"Failed to compute embeddings: {exc}") from exc

        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string (convenience wrapper around embed_texts).

        Args:
            query: the user's natural-language question.

        Returns:
            A 1-D numpy array of length embedding_dimension.
        """
        if not query or not query.strip():
            raise ValueError("Query text must be non-empty.")
        return self.embed_texts([query])[0]


def get_langchain_embedding_function(config: EmbeddingConfig = CONFIG.embedding):
    """
    Build a LangChain-compatible embedding function (for use with Chroma's
    LangChain integration, which expects an object with `embed_documents`
    and `embed_query` methods).

    Args:
        config: embedding configuration.

    Returns:
        A `langchain_huggingface.HuggingFaceEmbeddings` instance.
    """
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings
        except ImportError as exc:
            raise EmbeddingModelError(
                "langchain-huggingface (or langchain-community) is required. Install with "
                "`pip install langchain-huggingface`."
            ) from exc

    return HuggingFaceEmbeddings(
        model_name=config.model_name,
        encode_kwargs={"normalize_embeddings": config.normalize_embeddings},
    )
