# RAG Complaint Chatbot — CrediTrust Financial

Intelligent complaint analysis chatbot using Retrieval-Augmented Generation (RAG).

## Project Structure

```
rag-complaint-chatbot/
├── data/
│   ├── raw/                # put downloaded CFPB CSV here
│   └── processed/           # EDA plots, intermediate files
├── vector_store/             # persisted ChromaDB vector store (Task 2)
├── notebooks/                # runnable scripts that call src/ modules
├── src/                      # all reusable logic (modular code)
│   ├── data_loader.py        # load raw CSV
│   ├── eda.py                 # exploratory data analysis functions
│   ├── preprocessing.py       # filtering + text cleaning
│   ├── sampling.py            # stratified sampling (Task 2)
│   ├── chunking.py            # text chunking (Task 2)
│   └── embedding.py           # embeddings + vector store (Task 2)
├── tests/                    # pytest unit tests for src/ modules
├── app.py                    # Gradio/Streamlit UI (Task 4 — later)
└── requirements.txt
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

### Task 1 — EDA + Preprocessing
1. Download the CFPB dataset and place it at `data/raw/complaints.csv`.
2. Run:
   ```bash
   python notebooks/task1_eda_preprocessing.py
   ```
3. Output: `data/filtered_complaints.csv` (cleaned + filtered to 4 products).

### Task 2 — Chunking, Embedding, Vector Store
1. Make sure Task 1 has run (need `data/filtered_complaints.csv`).
2. Run:
   ```bash
   python notebooks/task2_chunk_embed_index.py
   ```
3. Output: a persisted ChromaDB vector store inside `vector_store/`.

## Running tests

```bash
pytest tests/ -v
```

## Notes

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, fast, ~80MB).
- Chunking: 500 characters per chunk, 50 character overlap (tune as needed).
- Stratified sample size: ~12,000 complaints (proportional across 4 product categories).
