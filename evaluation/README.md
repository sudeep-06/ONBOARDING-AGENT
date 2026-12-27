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
