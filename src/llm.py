"""
Open-source LLM connector.

Wraps a local, open-source Hugging Face text2text-generation model
(default: google/flan-t5-base) behind a small class so the RAG pipeline
depends on a simple `.generate(prompt) -> str` interface rather than on any
particular library's API.

The model is loaded lazily so importing this module never requires
`transformers`/`torch` or a downloaded checkpoint -- only calling
`.generate()` does. This keeps the module importable in lightweight test
environments.
"""

from __future__ import annotations

import logging
from typing import Optional

from src.config import LLMConfig, CONFIG

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when the LLM fails to load or generate a response."""


class LocalLLM:
    """Thin wrapper around a local, open-source Hugging Face generation model."""

    def __init__(self, config: LLMConfig = CONFIG.llm):
        self.config = config
        self._pipeline = None  # loaded lazily on first use

    def _load_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline

        try:
            from transformers import pipeline
        except ImportError as exc:
            raise LLMError(
                "transformers is required for text generation. Install with "
                "`pip install transformers torch`."
            ) from exc

        try:
            logger.info("Loading LLM %s ...", self.config.model_name)
            self._pipeline = pipeline(
                "text2text-generation",
                model=self.config.model_name,
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Failed to load LLM '{self.config.model_name}': {exc}") from exc

        return self._pipeline

    def generate(self, prompt: str) -> str:
        """
        Generate a text response for the given prompt.

        Args:
            prompt: the fully-formatted RAG prompt (instructions + context + question).

        Returns:
            The generated answer text.

        Raises:
            LLMError: if the model fails to load or generate.
            ValueError: if the prompt is empty.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        generator = self._load_pipeline()
        try:
            outputs = generator(
                prompt,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=self.config.do_sample,
                temperature=self.config.temperature if self.config.do_sample else None,
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Text generation failed: {exc}") from exc

        if not outputs:
            raise LLMError("LLM returned no output.")

        return outputs[0]["generated_text"].strip()


def get_langchain_llm(config: LLMConfig = CONFIG.llm):
    """
    Build a LangChain-compatible LLM wrapping the same local Hugging Face model.

    Useful if you want to compose this LLM inside a LangChain `Chain` or
    `LangGraph` graph instead of calling `LocalLLM.generate()` directly.

    Args:
        config: LLM configuration.

    Returns:
        A `langchain_huggingface.HuggingFacePipeline` instance.
    """
    try:
        from langchain_huggingface import HuggingFacePipeline
    except ImportError as exc:
        raise LLMError(
            "langchain-huggingface is required. Install with `pip install langchain-huggingface`."
        ) from exc

    return HuggingFacePipeline.from_model_id(
        model_id=config.model_name,
        task="text2text-generation",
        pipeline_kwargs={"max_new_tokens": config.max_new_tokens},
    )
