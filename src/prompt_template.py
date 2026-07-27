"""
Prompt template for the complaint-analysis RAG assistant.

The template instructs the LLM to act as a financial-analyst assistant for
CrediTrust, answer strictly from the retrieved complaint excerpts, and
explicitly say when the context is insufficient (to reduce hallucination).
"""

from __future__ import annotations

from typing import List

from src.retriever import RetrievedChunk

SYSTEM_INSTRUCTIONS = (
    "You are a financial analyst assistant for CrediTrust Financial. "
    "Your job is to answer questions about customer complaints using ONLY the "
    "context excerpts provided below, which are real consumer complaint narratives. "
    "If the context does not contain enough information to answer the question, "
    "say so explicitly instead of guessing. Be concise, factual, and cite patterns "
    "you observe across the excerpts rather than inventing details."
)

RAG_PROMPT_TEMPLATE = """{system_instructions}

Context (retrieved consumer complaint excerpts):
{context}

Question: {question}

Answer:"""


def format_context(chunks: List[RetrievedChunk], max_chars_per_chunk: int = 500) -> str:
    """
    Format retrieved chunks into a numbered context block for the prompt.

    Args:
        chunks: retrieved complaint chunks, most relevant first.
        max_chars_per_chunk: truncate each chunk's text to this many characters
            to keep the prompt within the LLM's context window.

    Returns:
        A newline-separated, numbered string of excerpts with brief metadata.
    """
    if not chunks:
        return "No relevant complaint excerpts were found."

    lines = []
    for i, chunk in enumerate(chunks, start=1):
        product = chunk.metadata.get("Product", "unknown product")
        text = chunk.text[:max_chars_per_chunk]
        lines.append(f"[{i}] (Product: {product}) {text}")
    return "\n".join(lines)


def build_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """
    Build the full RAG prompt from a question and its retrieved context.

    Args:
        question: the user's natural-language question.
        chunks: retrieved complaint chunks to ground the answer in.

    Returns:
        A fully formatted prompt string ready to send to the LLM.

    Raises:
        ValueError: if the question is empty.
    """
    if not question or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    context = format_context(chunks)
    return RAG_PROMPT_TEMPLATE.format(
        system_instructions=SYSTEM_INSTRUCTIONS, context=context, question=question.strip()
    )
