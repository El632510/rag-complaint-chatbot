"""Unit tests for src.rag_pipeline, using mocks for the retriever and LLM
so these tests run without a real vector store or downloaded model."""

from unittest.mock import MagicMock

import pytest

from src.llm import LLMError
from src.rag_pipeline import RAGPipeline, RAGResponse
from src.retriever import RetrievedChunk
from src.vector_store import VectorStoreError


def _make_pipeline_with_mocks(retrieved_chunks, llm_output="Customers report billing issues."):
    pipeline = RAGPipeline(embedding_model=MagicMock(), llm=MagicMock())
    pipeline.retriever = MagicMock()
    pipeline.retriever.retrieve.return_value = retrieved_chunks
    pipeline.llm.generate.return_value = llm_output
    return pipeline


def test_answer_raises_on_empty_question():
    pipeline = _make_pipeline_with_mocks([])
    with pytest.raises(ValueError):
        pipeline.answer("")


def test_answer_returns_response_with_sources():
    chunks = [RetrievedChunk(chunk_id="1_0", text="fee issue", metadata={"Product": "Credit card"}, distance=0.1)]
    pipeline = _make_pipeline_with_mocks(chunks, llm_output="Customers report unexpected fees.")

    response = pipeline.answer("What do customers complain about?")

    assert isinstance(response, RAGResponse)
    assert response.answer == "Customers report unexpected fees."
    assert response.sources == chunks
    pipeline.retriever.retrieve.assert_called_once()


def test_answer_gracefully_handles_llm_failure():
    chunks = [RetrievedChunk(chunk_id="1_0", text="fee issue", metadata={"Product": "Credit card"}, distance=0.1)]
    pipeline = _make_pipeline_with_mocks(chunks)
    pipeline.llm.generate.side_effect = LLMError("model unavailable")

    response = pipeline.answer("What do customers complain about?")

    assert "unavailable" in response.answer.lower()
    assert response.sources == chunks


def test_answer_propagates_vector_store_errors():
    pipeline = _make_pipeline_with_mocks([])
    pipeline.retriever.retrieve.side_effect = VectorStoreError("no index built")

    with pytest.raises(VectorStoreError):
        pipeline.answer("What do customers complain about?")


def test_answer_passes_product_filter_through():
    chunks = []
    pipeline = _make_pipeline_with_mocks(chunks, llm_output="No data.")
    pipeline.answer("Any BNPL issues?", product_filter="Buy Now, Pay Later (BNPL)")

    _, kwargs = pipeline.retriever.retrieve.call_args
    assert kwargs["product_filter"] == "Buy Now, Pay Later (BNPL)"
