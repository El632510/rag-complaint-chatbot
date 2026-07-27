"""Unit tests for src.retriever, using mocks so no real vector store or
embedding model needs to be built/downloaded to run these tests."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.retriever import Retriever, RetrievedChunk


def _mock_collection_query_result():
    return {
        "ids": [["101_0", "102_0"]],
        "documents": [["unauthorized charge on my card", "loan payoff never processed"]],
        "metadatas": [[{"Product": "Credit card"}, {"Product": "Personal loan"}]],
        "distances": [[0.1, 0.4]],
    }


def test_retrieve_raises_on_empty_query():
    retriever = Retriever(embedding_model=MagicMock())
    with pytest.raises(ValueError):
        retriever.retrieve("")


@patch("src.retriever.load_vector_store")
def test_retrieve_returns_ranked_chunks(mock_load_store):
    mock_collection = MagicMock()
    mock_collection.query.return_value = _mock_collection_query_result()
    mock_load_store.return_value = mock_collection

    mock_embedding_model = MagicMock()
    mock_embedding_model.embed_query.return_value = np.zeros(384, dtype=np.float32)

    retriever = Retriever(embedding_model=mock_embedding_model)
    results = retriever.retrieve("Why are cards charging extra fees?", top_k=2)

    assert len(results) == 2
    assert isinstance(results[0], RetrievedChunk)
    assert results[0].chunk_id == "101_0"
    assert results[0].metadata["Product"] == "Credit card"
    # Lower distance => higher similarity, and results should preserve store order.
    assert results[0].similarity > results[1].similarity


@patch("src.retriever.load_vector_store")
def test_retrieve_applies_product_filter(mock_load_store):
    mock_collection = MagicMock()
    mock_collection.query.return_value = _mock_collection_query_result()
    mock_load_store.return_value = mock_collection

    mock_embedding_model = MagicMock()
    mock_embedding_model.embed_query.return_value = np.zeros(384, dtype=np.float32)

    retriever = Retriever(embedding_model=mock_embedding_model)
    retriever.retrieve("card fees", product_filter="Credit card")

    _, kwargs = mock_collection.query.call_args
    assert kwargs["where"] == {"Product": "Credit card"}


def test_retrieved_chunk_similarity_never_negative():
    chunk = RetrievedChunk(chunk_id="1", text="t", metadata={}, distance=5.0)
    assert chunk.similarity == 0.0
