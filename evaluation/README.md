# RepoMind Evaluation Methodology

RepoMind includes [evaluator.py](evaluator.py) to measure real, verifiable metrics against manually verified reference sets. **No benchmark numbers are fabricated or hardcoded.**

## Metrics Supported
- **File Classification Accuracy** (`accuracy`)
- **Language Detection Accuracy** (`accuracy`)
- **API Extraction Precision & Recall** (`endpoint_precision_recall`)
- **Dependency Mapping Precision & Recall** (`dependency_accuracy`)
- **Retrieval Precision@K** (`precision_at_k`)
- **Source Citation Verification Rate** (`citation_verification_rate`)
- **Processing Time & Q&A Latency** (recorded live in SQLite `repositories.processing_time_ms` and `qa_history.latency_ms`)

## Running Locally
1. Ingest a public GitHub repository via the API or Streamlit UI.
2. Provide manually verified expected labels, endpoints, dependency edges, and relevant files.
3. Call the helper functions in `evaluation/evaluator.py` against the persisted SQLite/FAISS outputs and record the exact measured results with date, commit SHA, and hardware specs.

## Recorded Live Benchmark (2026-12-30)
- **Hardware:** Apple Silicon (`arm64`), 8 GB RAM, Python 3.11.15
- **Target Repo:** `sudeep-06/ONBOARDING-AGENT` (local workspace self-benchmark)

| Metric | Measured Value |
| --- | --- |
| Files analyzed | 93 (8,838 lines) |
| Static analysis pipeline time | 249 ms (329 ms incl. 6 docs + ZIP) |
| Peak process RSS (without Torch/ST) | 64.5 MB |
| API endpoints extracted | 27 (FastAPI) |
| Dependency edges | 424 (222 import + 202 cross-file call) |
| Python language detection accuracy | 1.0000 (79/79 `.py` files) |
| Frameworks detected | Docker, FAISS, FastAPI, Pydantic, Pytest, Sentence Transformers, Streamlit |
| Redacted secret findings | 2 (synthetic test fixtures) |
| Docs generated / ZIP size | 6 Markdown docs / 3,823 bytes |
| Live Ollama Q&A (`qwen2.5:3b`, cold start) | 66,894 ms |
| Citation verification rate (live Q&A) | 1.0000 (`app/core/auth.py:86-108`) |

> Note: `streamlit` and `sentence-transformers` were not installed in `.venv` during this benchmark; the live Q&A run used FAISS with a deterministic lexical embedder. Install `sentence-transformers` (or use the already-pulled `nomic-embed-text:latest` in Ollama) to benchmark dense neural embeddings.
