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

## Verification
```bash
pytest -v
ruff check app tests evaluation frontend
bandit -r app frontend -q
```
