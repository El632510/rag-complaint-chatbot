"""
Gradio interface for the CrediTrust complaint-analysis RAG assistant.

Run with:
    python -m src.app

Shows both the generated answer and the retrieved source excerpts it was
grounded in, so a non-technical user can verify the answer is trustworthy.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

from src.config import CONFIG
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStoreError

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

_PRODUCT_CHOICES = ["All products"] + CONFIG.data.target_products

_SAMPLE_QUESTIONS = [
    "Why are customers unhappy with Buy Now, Pay Later services?",
    "What are the most common complaints about credit card billing?",
    "Are customers reporting unauthorized money transfers?",
    "What issues do people report when trying to close a savings account?",
    "Do personal loan customers complain about repayment difficulties?",
]

# Pipeline is created once, lazily, on first query -- not at import time --
# so importing this module (e.g. for tests) never triggers model loading.
_pipeline: RAGPipeline | None = None


def _get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


def format_sources_markdown(sources) -> str:
    """Render retrieved chunks as a readable Markdown block for the UI."""
    if not sources:
        return "_No relevant complaint excerpts were found._"

    lines = []
    for i, chunk in enumerate(sources, start=1):
        product = chunk.metadata.get("Product", "unknown product")
        company = chunk.metadata.get("Company", "unknown company")
        lines.append(
            f"**Source {i}** · Product: {product} · Company: {company} "
            f"· Similarity: {chunk.similarity:.2f}\n\n> {chunk.text}\n"
        )
    return "\n".join(lines)


def answer_question(question: str, product_choice: str) -> Tuple[str, str]:
    """
    Gradio callback: run the RAG pipeline and return (answer, sources_markdown).

    Args:
        question: the user's typed question.
        product_choice: selected product filter from the dropdown.

    Returns:
        A tuple of (answer_text, sources_markdown) for the two output widgets.
    """
    if not question or not question.strip():
        return "Please enter a question.", ""

    product_filter = None if product_choice == "All products" else product_choice

    try:
        pipeline = _get_pipeline()
        response = pipeline.answer(question, product_filter=product_filter)
    except VectorStoreError as exc:
        logger.error("Vector store error: %s", exc)
        return (
            "The complaint database isn't built yet. Run `python -m src.build_index` first.",
            "",
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error answering question.")
        return f"Something went wrong while answering: {exc}", ""

    return response.answer, format_sources_markdown(response.sources)


def build_interface():
    """Construct the Gradio Blocks interface."""
    import gradio as gr

    with gr.Blocks(title="CrediTrust Complaint Insights") as demo:
        gr.Markdown(
            "# CrediTrust Complaint Insights\n"
            "Ask a question about customer complaints and get an answer grounded "
            "in real complaint excerpts, with sources shown for trust and verification."
        )

        with gr.Row():
            question_box = gr.Textbox(
                label="Your question",
                placeholder="e.g. Why are customers unhappy with BNPL services?",
                lines=2,
            )
            product_dropdown = gr.Dropdown(
                choices=_PRODUCT_CHOICES, value="All products", label="Filter by product"
            )

        with gr.Row():
            submit_btn = gr.Button("Ask", variant="primary")
            clear_btn = gr.ClearButton()

        answer_box = gr.Textbox(label="Answer", lines=4, interactive=False)
        sources_box = gr.Markdown(label="Retrieved Sources")

        gr.Examples(examples=_SAMPLE_QUESTIONS, inputs=question_box)

        submit_btn.click(
            fn=answer_question,
            inputs=[question_box, product_dropdown],
            outputs=[answer_box, sources_box],
        )
        question_box.submit(
            fn=answer_question,
            inputs=[question_box, product_dropdown],
            outputs=[answer_box, sources_box],
        )
        clear_btn.add([question_box, answer_box, sources_box])

    return demo


def main() -> None:
    demo = build_interface()
    demo.launch()


if __name__ == "__main__":
    main()
