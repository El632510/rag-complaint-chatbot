"""Unit tests for src.prompt_template."""

import pytest

from src.prompt_template import build_prompt, format_context
from src.retriever import RetrievedChunk


def _make_chunk(text: str, product: str = "Credit card", distance: float = 0.1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="1_0", text=text, metadata={"Product": product}, distance=distance
    )


def test_format_context_empty_list_returns_placeholder():
    result = format_context([])
    assert "No relevant" in result


def test_format_context_includes_product_and_text():
    chunks = [_make_chunk("late fee issue", product="Personal loan")]
    result = format_context(chunks)
    assert "Personal loan" in result
    assert "late fee issue" in result
    assert result.startswith("[1]")


def test_format_context_truncates_long_chunks():
    long_text = "a" * 2000
    chunks = [_make_chunk(long_text)]
    result = format_context(chunks, max_chars_per_chunk=100)
    # Only the truncated 100 chars should appear, not the full 2000.
    assert result.count("a") <= 100 + 20  # small slack for surrounding text


def test_build_prompt_raises_on_empty_question():
    with pytest.raises(ValueError):
        build_prompt("", [_make_chunk("text")])


def test_build_prompt_includes_question_and_context():
    chunks = [_make_chunk("unauthorized charge appeared on my account")]
    prompt = build_prompt("Why are customers unhappy?", chunks)
    assert "Why are customers unhappy?" in prompt
    assert "unauthorized charge" in prompt
    assert "Answer:" in prompt
