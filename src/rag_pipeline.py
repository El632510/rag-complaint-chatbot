"""
End-to-end RAG pipeline: question -> retrieve -> prompt -> generate -> answer.

This module is the single entry point the Gradio app (and evaluation
notebook) should import: it hides the retriever, prompt builder, and LLM
behind one `RAGPipeline.answer()` call.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from src.config import VECTOR_STORE_DIR, CHROMA_COLLECTION_NAME, CONFIG
from src.embeddings import EmbeddingModel
from src.llm import LocalLLM, LLMError
from src.prompt_template import build_prompt
from src.retriever import Retriever, RetrievedChunk
from src.vector_store import VectorStoreError

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """The full result of a RAG query: the generated answer plus its sources."""

    question: str
    answer: str
    sources: List[RetrievedChunk] = field(default_factory=list)


class RAGPipeline:
    """
    Orchestrates the full retrieval-augmented generation flow.

    Instantiate once (loads the embedding model, vector store, and LLM lazily)
    and reuse across multiple questions -- for example, from within the
    Gradio app's callback function.
    """

    def __init__(
        self,
        persist_directory: Path = VECTOR_STORE_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        embedding_model: Optional[EmbeddingModel] = None,
        llm: Optional[LocalLLM] = None,
        top_k: Optional[int] = None,
    ):
        self.embedding_model = embedding_model or EmbeddingModel()
        self.retriever = Retriever(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_model=self.embedding_model,
        )
        self.llm = llm or LocalLLM()
        self.top_k = top_k or CONFIG.retrieval.top_k

    def answer(
        self, question: str, top_k: Optional[int] = None, product_filter: Optional[str] = None
    ) -> RAGResponse:
        """
        Answer a question by retrieving relevant complaint chunks and generating
        a grounded response with the LLM.

        Args:
            question: the user's natural-language question.
            top_k: how many chunks to retrieve (defaults to pipeline's top_k).
            product_filter: optional product-line filter (e.g. "Credit card").

        Returns:
            A `RAGResponse` containing the answer text and the retrieved sources.

        Raises:
            ValueError: if the question is empty.
            VectorStoreError: if the vector store cannot be loaded or queried.
            LLMError: if the generation step fails.
        """
        if not question or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        chunks = self.retriever.retrieve(
            question, top_k=top_k or self.top_k, product_filter=product_filter
        )
        prompt = build_prompt(question, chunks)

        try:
            answer_text = self.llm.generate(prompt)
        except LLMError:
            # Surface a graceful, informative failure rather than crashing the UI.
            logger.exception("LLM generation failed; returning retrieved context only.")
            if chunks:
                answer_text = (
                    "The language model is unavailable right now, but here are the most "
                    "relevant complaint excerpts found for your question (see Sources)."
                )
            else:
                answer_text = (
                    "The language model is unavailable and no relevant complaints were found."
                )

        return RAGResponse(question=question, answer=answer_text, sources=chunks)
