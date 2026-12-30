# RepoMind – AI-Powered Codebase Intelligence Platform

RepoMind analyzes public GitHub repositories using 100% free and open-source tools. It extracts structure, languages, frameworks, dependencies, symbols, API endpoints, and module dependency graphs, indexes source code locally with FAISS + Sentence Transformers, answers questions with verified citations via Ollama (or optional OpenRouter free models), and exports automated Markdown documentation.

## Architecture
- **Backend:** FastAPI (OpenAPI 3.x), Pydantic v2, SQLite, FAISS, NetworkX, Pyvis
- **Analysis:** Python `ast` + Tree-sitter (JavaScript, TypeScript, TSX)
- **RAG & LLM:** `sentence-transformers/all-MiniLM-L6-v2` (local CPU, lazy-loaded) + Ollama default (`qwen2.5-coder:3b`) + optional OpenRouter free models
- **Frontend:** Streamlit with 7 views (Dashboard, Repository Explorer, Codebase Analysis, Architecture Visualisation, API Documentation, AI Repository Assistant, Documentation Export)
- **Dual-mode deployment:** `REPOMIND_MODE=api` (local FastAPI + Streamlit) or `REPOMIND_MODE=embedded` (single-process Streamlit Community Cloud)

## Quick Start (8 GB RAM Mac)
```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install pytest pytest-asyncio ruff bandit
cp .env.example .env
```

Pull a lightweight local Ollama model (optional for Q&A):
```bash
ollama pull qwen2.5-coder:3b
```

Run the FastAPI backend:
```bash
uvicorn app.api.main:app --reload --port 8000
```

Run the Streamlit UI in another terminal:
```bash
streamlit run frontend/streamlit_app.py
```

For **Streamlit Community Cloud**, set `REPOMIND_MODE=embedded` in app secrets/environment variables and deploy `frontend/streamlit_app.py`.

## Security Highlights
- Strict `https://github.com/<owner>/<repo>` URL validation (no credentials, ports, query/fragment injection).
- Safe shallow `git clone` (`--depth 1`, `--no-recurse-submodules`, `core.hooksPath=/dev/null`, `core.symlinks=false`, `protocol.file.allow=never`, timeouts, size limits, and automatic cleanup).
- Never executes cloned code or install scripts.
- Path traversal checks, symlink rejection, `.env`/private-key exclusions, and redacted secret scanning.
- FastAPI CORS allowlist, request-size limit, sliding-window rate limiter, security headers, and sanitized errors.
- Prompt-injection fencing (`<repository_code>` tags), Pydantic JSON validation, and citation verification against SQLite.

## Golden Dataset Evaluation (50 Questions, 3 Public Repos)

Evaluated with [evaluation/run_golden_eval.py](evaluation/run_golden_eval.py) against [evaluation/golden_dataset.json](evaluation/golden_dataset.json) (17 questions on `pallets/click`, 17 on `pallets/flask`, 16 on `psf/requests`) using shallow clones on Apple Silicon (`arm64`), 8 GB RAM, Python 3.11.15 (2026-12-30).

| Embedder | Repository | Questions | Files | Chunks | Index Time | Recall@5 | Precision@5 | Citation Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ollama:nomic-embed-text:latest` | `pallets/click` | 17 | 228 | 1,337 | 158.6 s | 0.7059 | 0.3294 | 1.0000 |
| `ollama:nomic-embed-text:latest` | `pallets/flask` | 17 | 226 | 1,029 | 157.6 s | 0.9412 | 0.3765 | 1.0000 |
| `ollama:nomic-embed-text:latest` | `psf/requests` | 16 | 113 | 457 | 79.6 s | 0.8750 | 0.4625 | 1.0000 |
| **`ollama:nomic-embed-text:latest`** | **Overall** | **50** | **567** | **2,823** | **398.3 s** | **0.8400** | **0.3880** | **1.0000** |
| `lexical-hash-1024` (baseline) | Overall | 50 | 567 | 2,823 | 5.2 s | 0.3900 | 0.1200 | 1.0000 |

### Honest Caveats
- **Precision@5 ceiling:** Most questions have 1–2 expected files, so returning 5 chunks naturally caps Precision@5 even when the right file appears at rank 1 (chunk-level retrieval can also return multiple chunks from the same file or test/doc files).
- **Citation Accuracy definition:** `1.0000` measures structural validity (every returned `file_path:start_line-end_line` exists within the indexed file's real line bounds in SQLite) — it does **not** grade semantic correctness of a generated LLM prose answer.
- **Embedder note:** Dense neural numbers were measured with local Ollama `nomic-embed-text:latest` (274 MB) rather than `sentence-transformers/all-MiniLM-L6-v2` (not installed in `.venv` during this run).
- **Indexing speed:** Local CPU/Metal embedding of 2,823 chunks took ~6.6 minutes across all 3 repos on an 8 GB RAM Mac; smaller repos or GPU hosts are significantly faster.
- **Language scope:** All 3 golden repos are Python; multi-language retrieval accuracy (JS/TS, Java, Go, Rust, C++) is not yet represented in this dataset.
- **Dataset authorship:** Questions and expected file paths were written against real cloned `HEAD` snapshots on 2026-12-30; future upstream refactors may move files.

Reproduce:
```bash
python -m evaluation.run_golden_eval --embedder ollama --ollama-model nomic-embed-text:latest --repos-dir /tmp/repomind_golden_repos
```

## Verification
```bash
pytest -v
ruff check app tests evaluation frontend
bandit -r app frontend -q
```
