<div align="center">

# RepoMind

### AI-Powered Codebase Intelligence and Repository Analysis Platform.

<div align="center">
<p align="center">
  Analyze repositories, explore architecture, understand code, and retrieve answers grounded in source files.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi" />
  <img src="https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/FAISS-Vector%20Search-green" />
  <img src="https://img.shields.io/badge/Tests-48%20Passing-success" />
</p>

## Overview

RepoMind is an AI-powered repository analysis platform that helps developers understand unfamiliar GitHub codebases without manually navigating every file.

It analyzes public GitHub repositories, extracts their structure and technical components, builds a searchable local codebase index, and provides source-grounded answers through an AI repository assistant.

The platform combines static code analysis, semantic retrieval, dependency mapping, and LLM-based question answering to turn repository exploration into a structured workflow.

## Features

### Repository Analysis
- Analyze public GitHub repositories directly from their URLs.
- Extract directory structures, programming languages, frameworks, and dependencies.
- Identify classes, functions, symbols, and API endpoints.
- Generate module-level dependency information.
- Explore repository components through a structured interface.

### Semantic Code Search
- Index source files locally using Sentence Transformers and FAISS.
- Retrieve relevant code chunks using semantic similarity.
- Support repository-specific question answering.
- Provide source-file and line-level citations with generated answers.
- Use a lexical retrieval baseline for comparison.

### AI Repository Assistant
- Ask questions about repository architecture, implementation, and dependencies.
- Generate answers grounded in retrieved repository content.
- Use Ollama as the default local model provider.
- Support optional OpenRouter integration for hosted models.

### Architecture Visualisation
- Visualise module dependencies and code relationships.
- Explore repository components and their connections.
- Generate interactive dependency graphs using NetworkX and Pyvis.

### Documentation Export
- Generate structured Markdown documentation.
- Export repository analysis and technical findings.
- Use extracted repository information to support codebase onboarding and documentation.

## Architecture

```mermaid
flowchart TD
    A[GitHub Repository URL] --> B[Repository Fetcher]
    B --> C[Repository Parser]
    C --> D[Code Analysis Engine]
    D --> E[Metadata and Dependency Extraction]
    D --> F[Code Chunking]
    F --> G[Embedding Model]
    G --> H[FAISS Vector Index]
    H --> I[Semantic Retrieval]
    I --> J[AI Repository Assistant]
    J --> K[Ollama / OpenRouter]
    K --> L[Grounded Answer with Citations]
    E --> M[FastAPI Backend]
    H --> M
    L --> M
    M --> N[Streamlit Interface]
    N --> O[Repository Explorer]
    N --> P[Architecture Visualisation]
    N --> Q[API Documentation]
    N --> R[Documentation Export]
```

## Technology Stack

| Layer | Technologies |
|---|---|
| Language | Python 3.11 |
| Backend | FastAPI, Pydantic v2 |
| Frontend | Streamlit |
| Code Parsing | Python AST, Tree-sitter |
| Embeddings | Sentence Transformers |
| Vector Search | FAISS |
| Graph Analysis | NetworkX, Pyvis |
| Database | SQLite |
| Local LLM | Ollama |
| Hosted LLM | OpenRouter |
| Testing | Pytest |
| API Documentation | FastAPI OpenAPI |

## Evaluation

RepoMind was evaluated using a **50-question golden dataset** designed to measure retrieval quality against a lexical search baseline.

### Retrieval Performance

| Metric | Semantic Retrieval | Lexical Baseline |
|---|---:|---:|
| Recall@5 | **0.84** | 0.39 |

Semantic retrieval achieved a Recall@5 of 0.84 compared with 0.39 for the lexical baseline, demonstrating a substantial improvement in retrieving relevant code chunks.

### Indexing Performance

| Operation | Time |
|---|---:|
| Cold indexing | ~145.6 seconds |
| Warm re-indexing | **0.68 seconds** |

Warm re-indexing reduces repeated indexing time by reusing existing indexed content rather than rebuilding the complete index.

### Test Coverage

- **48 tests** in the test suite.
- Tests cover core application and retrieval functionality.

### Evaluation Limitations

- Cold indexing takes approximately 145 seconds and can vary with repository size and available hardware.
- Citation accuracy is structural: it verifies that cited source locations are valid, not that the generated explanation is semantically correct.
- Retrieval performance is measured against the defined 50-question golden dataset and should not be treated as a universal benchmark across all repositories.

## Installation

### Prerequisites

- Python 3.11
- Git
- `uv`
- Ollama (optional, for local LLM inference)

### Setup

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate

uv pip install -r requirements.txt
uv pip install pytest pytest-asyncio ruff bandit

cp .env.example .env
```

### Local LLM Setup

Install Ollama and pull the default model:

```bash
ollama pull qwen2.5-coder:3b
```

### Run the Backend

```bash
uvicorn app.api.main:app --reload --port 8000
```

### Run the Frontend

```bash
streamlit run frontend/streamlit_app.py
```

## Deployment

RepoMind supports two deployment modes:

| Mode | Description |
|---|---|
| `api` | Runs FastAPI and Streamlit as separate application processes. |
| `embedded` | Runs the application within a single Streamlit process. |

For Streamlit Community Cloud, configure:

```env
REPOMIND_MODE=embedded
```

Use `frontend/streamlit_app.py` as the application entry point.

## Security

RepoMind applies safeguards during repository processing and AI-assisted analysis:

- Validates GitHub repository URLs before processing.
- Uses shallow cloning with restricted Git options.
- Applies repository size and execution time limits.
- Does not execute cloned repository code or installation scripts.
- Excludes sensitive files and checks for exposed secrets.
- Applies path traversal and symlink protections.
- Uses CORS restrictions, request limits, and rate limiting in the API.
- Treats repository content as untrusted input to reduce prompt-injection risks.
- Validates generated citations against stored repository metadata.

## Verification

Run the test suite:

```bash
pytest -v
```

Run lint checks:

```bash
ruff check app tests evaluation frontend
```

Run security checks:

```bash
bandit -r app frontend -q
```

## License

See the repository's `LICENSE` file for licensing information.
