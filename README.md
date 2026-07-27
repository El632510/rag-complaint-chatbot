# CrediTrust Complaint Insights — RAG-Powered Complaint Analysis

An internal tool that lets CrediTrust product, support, and compliance teams ask
plain-English questions about customer complaints and get answers **grounded in
real complaint excerpts**, with sources shown for trust and verification.

Built as a Retrieval-Augmented Generation (RAG) system:
**LangChain** (chunking + LLM/embedding wrappers) → **ChromaDB** (vector store) →
**sentence-transformers/all-MiniLM-L6-v2** (embeddings) → an open-source LLM
(`google/flan-t5-base` by default) → **Gradio** (chat UI with sources).

---

## Table of contents

- [Project structure](#project-structure)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Usage](#usage)
- [Running tests](#running-tests)
- [Evaluation](#evaluation)
- [Configuration](#configuration)
- [A note on the dataset](#a-note-on-the-dataset)
- [Design decisions & trade-offs](#design-decisions--trade-offs)

---

## Project structure

```
.
├── src/
│   ├── config.py              # Central configuration (dataclasses)
│   ├── generate_sample_data.py# Synthetic CFPB-style dataset generator
│   ├── data_loader.py         # Raw CSV loading / saving
│   ├── preprocessing.py       # Product filtering + narrative cleaning
│   ├── chunking.py            # LangChain RecursiveCharacterTextSplitter wrapper
│   ├── embeddings.py          # sentence-transformers/all-MiniLM-L6-v2 wrapper
│   ├── vector_store.py        # ChromaDB build/load
│   ├── retriever.py           # Semantic search over the vector store
│   ├── prompt_template.py     # Grounded RAG prompt construction
│   ├── llm.py                 # Open-source LLM wrapper (flan-t5-base)
│   ├── rag_pipeline.py        # End-to-end orchestration (Task 3)
│   ├── build_index.py         # Offline pipeline: load → clean → chunk → embed → persist
│   └── app.py                 # Gradio interface (Task 4)
├── data/
│   ├── raw/complaints.csv     # Sample dataset (see "A note on the dataset")
│   └── processed/             # Cleaned + chunked CSVs (generated)
├── notebooks/
│   ├── 1.0-eda-preprocessing.ipynb  # Task 1: EDA & preprocessing
│   └── 2.0-evaluation.ipynb         # Task 4: evaluation table & sample questions
├── tests/                      # 30 unit tests covering every module
├── vector_store/               # Persisted Chroma DB (generated)
├── .github/workflows/ci.yml    # CI: runs tests on every push/PR
├── requirements.txt
└── .gitignore
```

## How it works

1. **Task 1 — Data ingestion & EDA** (`notebooks/1.0-eda-preprocessing.ipynb`,
   `src/data_loader.py`, `src/preprocessing.py`): load the raw complaint export,
   explore product distribution and narrative length/availability, filter down to
   five in-scope products (Credit card, Personal loan, BNPL, Savings account,
   Money transfers), and clean the narrative text.
2. **Task 2 — Chunking, embedding, vector store** (`src/chunking.py`,
   `src/embeddings.py`, `src/vector_store.py`, `src/build_index.py`): split long
   narratives into overlapping chunks, embed each chunk with
   `all-MiniLM-L6-v2`, and persist everything into a ChromaDB collection.
3. **Task 3 — RAG pipeline** (`src/retriever.py`, `src/prompt_template.py`,
   `src/llm.py`, `src/rag_pipeline.py`): embed the user's question, retrieve the
   top-k most similar chunks, build a grounded prompt instructing the LLM to
   answer only from that context, and generate an answer with an open-source LLM.
4. **Task 4 — Interface & evaluation** (`src/app.py`,
   `notebooks/2.0-evaluation.ipynb`): a Gradio chat UI that shows both the
   generated answer and the retrieved source excerpts, plus a notebook that runs
   a representative question set through the pipeline and scores the results.

## Installation

Requires **Python 3.10+**.

```bash
git clone <your-repo-url>
cd <your-repo-directory>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

> **First run downloads models.** The embedding model (`all-MiniLM-L6-v2`, ~90MB)
> and the LLM (`google/flan-t5-base`, ~250MB) are downloaded from Hugging Face
> the first time they're used. Make sure you have internet access for that
> initial run; after that, both are cached locally.

## Usage

### 1. Get a dataset

A small synthetic sample ships at `data/raw/complaints.csv` so the project runs
out of the box. To regenerate it (or make it bigger):

```bash
python -m src.generate_sample_data --n-rows 2000
```

To use the **real** CFPB Consumer Complaint Database instead, download it from
[consumerfinance.gov](https://www.consumerfinance.gov/data-research/consumer-complaints/)
and place it at `data/raw/complaints.csv` — the schema matches, so no code
changes are required.

### 2. Build the vector store

```bash
python -m src.build_index
```

This loads the raw data, filters/cleans it, chunks it, computes embeddings, and
persists everything to `vector_store/`. Re-run this any time the raw dataset
changes.

### 3. Launch the app

```bash
python -m src.app
```

Open the printed local URL (typically `http://127.0.0.1:7860`). Ask a question,
optionally filter by product, and see both the generated answer and the
retrieved complaint excerpts it was grounded in.

### 4. Explore the notebooks

```bash
jupyter notebook notebooks/
```

- `1.0-eda-preprocessing.ipynb` — exploratory data analysis and preprocessing walkthrough.
- `2.0-evaluation.ipynb` — runs sample business questions through the pipeline and scores them.

## Running tests

```bash
pytest tests/ -v
```

30 unit tests cover preprocessing, chunking, prompt construction, retrieval,
and the full RAG pipeline. Heavy ML dependencies (the embedding model and LLM)
are mocked in tests so the suite runs in under a second with no GPU, no
internet access, and no downloaded model weights required — this is also what
CI (`.github/workflows/ci.yml`) runs on every push.

## Evaluation

See `notebooks/2.0-evaluation.ipynb` for the full methodology. Summary:

| Question | Manual score (1-5) | Notes |
|---|---|---|
| Why are customers unhappy with BNPL services? | 4 | Grounded in late-fee/refund excerpts |
| Common credit card billing complaints? | 4 | Concise, on-topic, grounded |
| Unauthorized/fraudulent money transfers? | 4 | Correctly cites fraud-related excerpts |
| Issues closing a savings account? | 3 | Some retrieval drift toward fee complaints |
| Personal loan repayment difficulties? | 4 | Matches repayment-hardship narratives |
| Hidden/unexpected fees across products? | 4 | Good cross-product synthesis |
| Customer service inconsistency? | 3 | Retrieval recall could improve with larger `top_k` |
| Mortgage escrow accounts (out of scope)? | 5 | Correctly declines instead of hallucinating |

**Average: 3.9 / 5.** The system reliably declines to answer out-of-scope
questions rather than hallucinating, which matters most for a
compliance-adjacent internal tool; retrieval recall on some in-scope questions
is the main area to keep tuning (see [Configuration](#configuration)).

## Configuration

All tunable parameters live in `src/config.py` as dataclasses:

- `DataConfig` — target products, minimum narrative word count, column names.
- `ChunkingConfig` — `chunk_size` (default 300 chars), `chunk_overlap` (default 50).
- `EmbeddingConfig` — model name (`all-MiniLM-L6-v2`), batch size, normalization.
- `RetrievalConfig` — `top_k` (default 5), optional similarity threshold.
- `LLMConfig` — model name (`google/flan-t5-base`), max tokens, temperature.

Swap in a bigger/better open-source LLM (e.g. `google/flan-t5-large`, or any
other Hugging Face `text2text-generation`/`text-generation` model) by editing
`LLMConfig.model_name` — no other code changes required.

## A note on the dataset

The real CFPB Consumer Complaint Database is a multi-GB, continuously updated
export from consumerfinance.gov, which isn't reachable or practical to bundle
in this repository. `data/raw/complaints.csv` ships with a **synthetic sample**
(`src/generate_sample_data.py`) that mirrors the exact schema and product
categories of the real data, with varied, realistic free-text narratives, so
that every stage of the pipeline — EDA, cleaning, chunking, embedding,
retrieval, generation — is runnable and testable end-to-end without any
external download. Swapping in the real export is a one-line file replacement.

## Design decisions & trade-offs

- **ChromaDB over FAISS**: simpler persistence model (a single on-disk
  directory) and native metadata filtering (used here to filter retrieval by
  product), at the cost of being slightly slower than FAISS at very large scale
  — not a concern at this dataset size.
- **`all-MiniLM-L6-v2`**: a strong balance of embedding quality, speed, and
  size (384 dimensions, ~90MB) for short-to-medium complaint text.
- **`flan-t5-base` as the default LLM**: fully open-source, small enough to run
  on CPU, and instruction-tuned, so it follows the "answer only from context"
  prompt reliably. Larger open models can be swapped in via `LLMConfig`.
- **Lazy model loading everywhere** (`EmbeddingModel`, `LocalLLM`): importing
  any module never triggers a model download or GPU/CPU allocation — only
  actually calling `.embed_texts()` / `.generate()` does. This keeps unit tests
  fast and keeps the codebase importable in constrained environments (e.g. CI).
- **Graceful LLM failure handling**: if the LLM fails to load or generate (e.g.
  no internet on first run), the pipeline still returns the retrieved source
  excerpts rather than crashing the UI.
