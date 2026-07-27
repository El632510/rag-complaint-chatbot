"""
Central configuration for the Intelligent Complaint Analysis RAG system.

All tunable constants and settings live here so that every other module
imports configuration instead of hard-coding "magic numbers" or paths.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# ---------------------------------------------------------------------------
# Path configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
VECTOR_STORE_DIR: Path = PROJECT_ROOT / "vector_store"

RAW_COMPLAINTS_FILE: Path = RAW_DATA_DIR / "complaints.csv"
CLEANED_COMPLAINTS_FILE: Path = PROCESSED_DATA_DIR / "filtered_complaints.csv"
CHUNKED_COMPLAINTS_FILE: Path = PROCESSED_DATA_DIR / "chunked_complaints.csv"

CHROMA_COLLECTION_NAME: str = "complaint_narratives"


@dataclass(frozen=True)
class DataConfig:
    """Configuration for data loading, filtering, and cleaning."""

    # The five financial products this RAG system focuses on, matching the
    # business scope defined for CrediTrust's complaint-analysis tool.
    target_products: List[str] = field(
        default_factory=lambda: [
            "Credit card",
            "Personal loan",
            "Buy Now, Pay Later (BNPL)",
            "Savings account",
            "Money transfer, virtual currency, or money service",
        ]
    )
    min_narrative_word_count: int = 5
    narrative_column: str = "Consumer complaint narrative"
    product_column: str = "Product"
    id_column: str = "Complaint ID"
    date_column: str = "Date received"
    company_column: str = "Company"
    state_column: str = "State"


@dataclass(frozen=True)
class ChunkingConfig:
    """Configuration for splitting long narratives into retrievable chunks."""

    chunk_size: int = 300
    chunk_overlap: int = 50
    separators: List[str] = field(default_factory=lambda: ["\n\n", "\n", ". ", " ", ""])


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for the sentence embedding model."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    batch_size: int = 64
    normalize_embeddings: bool = True


@dataclass(frozen=True)
class RetrievalConfig:
    """Configuration for the retriever used inside the RAG pipeline."""

    top_k: int = 5
    score_threshold: float = 0.0  # 0.0 disables threshold filtering


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for the open-source generator model."""

    model_name: str = "google/flan-t5-base"
    max_new_tokens: int = 256
    temperature: float = 0.2
    do_sample: bool = False


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration bundling every sub-config."""

    data: DataConfig = field(default_factory=DataConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    random_seed: int = 42


# A single shared instance other modules can import directly.
CONFIG = AppConfig()
