"""
Offline indexing pipeline: load -> filter/clean -> chunk -> embed -> persist.

Run this once (and again any time the raw dataset changes) before launching
the Gradio app:

    python -m src.build_index

This script is idempotent: re-running it rebuilds the vector store from
scratch using whatever CSV currently sits at data/raw/complaints.csv.
"""

from __future__ import annotations

import logging
import sys

from src.chunking import chunk_dataframe
from src.config import CLEANED_COMPLAINTS_FILE, CHUNKED_COMPLAINTS_FILE
from src.data_loader import DataLoadError, load_raw_complaints, save_dataframe
from src.embeddings import EmbeddingModel, EmbeddingModelError
from src.preprocessing import run_preprocessing_pipeline
from src.vector_store import VectorStoreError, build_vector_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    """Run the full offline pipeline. Returns a process exit code."""
    try:
        logger.info("Step 1/4: Loading raw complaints ...")
        raw_df = load_raw_complaints()

        logger.info("Step 2/4: Filtering and cleaning narratives ...")
        cleaned_df = run_preprocessing_pipeline(raw_df)
        save_dataframe(cleaned_df, CLEANED_COMPLAINTS_FILE)

        logger.info("Step 3/4: Chunking narratives ...")
        chunked_df = chunk_dataframe(cleaned_df)
        save_dataframe(chunked_df, CHUNKED_COMPLAINTS_FILE)

        logger.info("Step 4/4: Generating embeddings and building the vector store ...")
        embedding_model = EmbeddingModel()
        build_vector_store(chunked_df, embedding_model=embedding_model)

        logger.info("Indexing complete. Vector store is ready at vector_store/.")
        return 0

    except DataLoadError as exc:
        logger.error("Data loading failed: %s", exc)
    except EmbeddingModelError as exc:
        logger.error("Embedding step failed: %s", exc)
    except VectorStoreError as exc:
        logger.error("Vector store step failed: %s", exc)
    except Exception:  # noqa: BLE001
        logger.exception("Unexpected error while building the index.")

    return 1


if __name__ == "__main__":
    sys.exit(main())
