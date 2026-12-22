# SecureDoc AI — Enterprise Legal Copilot

A Compound AI system for Vietnamese contract risk auditing, bidirectional PII protection, and Ministry of Justice-verified legal compliance verification via Hybrid Vector RAG.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Supabase%20Async-336791?style=flat&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-Multimodal%20%26%20Vision%20OCR-4285F4?style=flat&logo=google&logoColor=white)](https://ai.google.dev/)
[![Ollama](https://img.shields.io/badge/Ollama-Qwen%203.5%20Local-black?style=flat&logo=ollama&logoColor=white)](https://ollama.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/Pytest-71%2F71%20Passed-brightgreen?style=flat&logo=pytest&logoColor=white)](tests/)

**Live Demo:** https://securedocai.onrender.com

---

## Overview

**SecureDoc AI** assists businesses and legal teams with Vietnamese contract review. *(Technical decision-support tool; outputs should be reviewed by licensed legal counsel before execution.)*

- **Multi-Format ETL & Vision OCR:** Ingests PDF, Word (`.docx`), TXT, CSV, MD, scanned PDFs, and contract photos (`.png`, `.jpg`, `.webp`) via Gemini Multimodal Vision OCR.
- **Bidirectional Smart PII Token Vault:** Masks phone numbers, national IDs (CCCD), emails, and bank account numbers before sending text to cloud LLMs (without false-masking contract monetary sums such as `1000000000 VND`), with controlled PII restoration on export (`.docx`, `.pdf`, `.csv`, `.md`, `.json`).
- **Hybrid Vietnamese Legal RAG (591 MOJ-Verified Articles):** Combines pre-indexed BM25 lexical search, Dense Vector embeddings (`gemini-embedding-001`, 591 x 3072), and Reciprocal Rank Fusion (`k=60`) with an optional Vietnamese Cross-Encoder Reranker, governed by **Candidate Index Validation, SHA-256 `index_manifest.json`, and Atomic Swap/Rollback**. All 591 articles are sourced directly from the Ministry of Justice National Legal Database (`vbpl.vn`, 100% `reviewed == True`, currently in force: *Civil Code 2015, Commercial Law 2005, Labor Code 2019, Enterprise Law 2020 & Amendment 76/2025/QH15, Personal Data Protection Law 91/2025/QH15 & Decree 356/2025/ND-CP, IP Law 2005 & Amendment 131/2025/QH15*; expired Decree `13/2023/ND-CP` excluded).
- **Legal Reasoning & Review Tooling:** Supports a **Perspective Lens** (*Neutral / Party A / Party B / Employee*), **Internal Contradiction Detector** (Vietnamese digit-vs-word currency mismatches, payment deadline conflicts, jurisdiction conflicts, phantom clause references), **Devil's Advocate Red-Team Agent**, **Contract Version Diff (V1 -> V2 Risk Delta)**, and **Native Word Track Changes Export** (`.docx` `w:del`/`w:ins` + native comments) with a 3-scenario negotiation matrix.
- **Multi-Provider LLM Router, Observability & MCP Server:** Dispatches across **Google Gemini Cloud** (`3.5 Flash`, `3.8 Flash`, `3.5 Flash Lite`), **OpenRouter** (`Gemma 4 31B Free`, `OpenRouter Auto Free`), and **Ollama On-Premise** (`Qwen 3.5 Local`) with automatic failover, **Prompt Versioning (`v2.1`)**, N-gram Semantic Cache (`<50ms`), optional **Langfuse Span Tracing**, and a **Model Context Protocol (MCP) Server** (`src/mcp_legal_server.py`) exposing Legal RAG, PII Redaction, and Contradiction Detection to external AI agents.
- **Security & Access Control:** Supabase Google OAuth JWT, per-user data isolation, Admin RBAC for the AI System & RAG Inspector, Gmail/DNS validation, zero-token Topical Guardrails, and defenses against Path Traversal, SSRF, Prompt Injection Bypass, and Cache Poisoning.

---

## Architecture

```mermaid
flowchart LR
    U["User SPA (Google OAuth)"] --> GW["FastAPI Gateway (JWT & RBAC)"]
    GW --> ETL["ETL & OCR + PII Vault / Guardrails"]
    ETL --> CACHE{"N-gram Cache (SHA-256)"}
    CACHE -->|"Hit (<50ms)"| OUT["SSE Stream & Audit Canvas (.docx)"]
    CACHE -->|"Miss"| RAG["Legal Vector RAG + Hybrid LLM Router"]
    RAG --> OUT
    RAG --> DB["PostgreSQL (Supabase) + SQLite Failover"]
```

---

## Screenshots

| Auth Portal (Google OAuth) | Home Workspace | Live Contract Audit Canvas |
| :---: | :---: | :---: |
| ![Auth Portal](docs/screenshots/auth_portal.png) | ![Home Workspace](docs/screenshots/home_workspace.png) | ![Audit Canvas](docs/screenshots/audit_canvas.png) |

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & Auth** | Python 3.11+, FastAPI, Uvicorn, `slowapi`, Supabase JWT (HS256), Admin RBAC |
| **AI & Retrieval** | Google Gemini (`google-genai`, Vision OCR), OpenRouter, Ollama (`qwen3.5`), NumPy Hybrid RAG + optional Vietnamese cross-encoder reranker |
| **Documents & Export** | `pypdf`, `python-docx`, `beautifulsoup4`, `httpx` |
| **Database** | PostgreSQL (Supabase), SQLAlchemy 2.0 Async (`asyncpg`, `aiosqlite`, `greenlet`) |
| **Frontend & DevOps** | Vanilla HTML5/CSS3/ES6+, SSE Streaming, `pytest`, Docker, Render |

---

## Project Structure

```text
SecureDoc-AI/
├── data/laws/                # 591 MOJ-verified articles (vbpl.vn) + index_manifest.json + .vector_cache.pkl
├── docs/
│   ├── legal-sources.md      # Official VBPL IDs, MOJ review flags, and legal validity registry
│   └── screenshots/          # UI screenshots
├── scripts/
│   ├── build_legal_corpus.py # MOJ legal corpus builder + Candidate Index Validation & Atomic Swap
│   └── eval_rag.py           # Hybrid RAG ablation, offline CI gate (--ci-gate) & provider A/B (--compare-providers)
├── src/
│   ├── llm/                  # OpenRouter Gateway, Gemini Cloud, Ollama Local & Failover Router
│   ├── prompts/              # Versioned System Prompts (PROMPT_VERSION=v2.1, Perspective Lens, BLUF)
│   ├── routers/              # analytics, audit (/compare), feedback (/redline-docx), laws (/manifest), sessions
│   ├── services/             # Session management & PostgreSQL startup hydration service
│   ├── analyzer.py           # Auditor Orchestrator, Devil's Advocate Red-Team & Span Tracing
│   ├── auth.py               # Supabase JWT Verification, User Isolation & Admin RBAC
│   ├── cache.py              # Thread-safe N-gram Semantic Cache (Atomic Write)
│   ├── contradictions.py     # Internal Contradiction Detector (VN currency, deadlines, refs)
│   ├── database.py           # Async SQLAlchemy 2.0 + Auto SQLite Failover
│   ├── docx_redline.py       # Batch Word Track Changes exporter (w:del, w:ins & native comments)
│   ├── email_validator.py    # Gmail/disposable domain filter & DNS MX check
│   ├── exporter.py           # Multi-format report exporter (.docx, .pdf, .csv, .md, .json)
│   ├── guardrails.py         # Prompt Injection Defense & Zero-Token Topical Guardrails
│   ├── ingestion.py          # Multi-format ETL & Gemini Vision OCR
│   ├── legal_kb.py           # Hybrid RAG Engine (Pre-indexed BM25 + Dense + RRF + Atomic Candidate Swap)
│   ├── legal_sync.py         # Law scraper from URL with redirect-aware SSRF protection
│   ├── legal_verifier.py     # Clause Extractor, Multi-Query RAG & Citation Verifier
│   ├── mcp_legal_server.py   # MCP Server exposing Legal RAG, PII Redaction & Contradiction Detection
│   ├── models.py             # ORM Models (User, Document, AuditSession, HITLFeedback)
│   ├── privacy.py            # Bidirectional Smart PII Token Vault
│   ├── telemetry.py          # Token/Cost/p95 Latency Telemetry + Optional Langfuse Span Tracing
│   └── version_diff.py       # Contract Version Comparison (V1 -> V2) & Risk Delta
├── tests/
│   ├── test_core.py          # 16 Core Unit & Integration Tests
│   ├── test_qa_bootcamp.py   # 23 Security, Verifier, Guardrail, RBAC & Export Tests
│   └── test_upgrade.py       # 29 Regression Tests (MOJ provenance, Atomic Swap, CI gate, Langfuse, MCP, auth/JWT)
├── web/                      # index.html, auth.html, app.js, style.css (Desktop & Mobile responsive)
├── docker-compose.yml
├── Dockerfile
├── pytest.ini
├── requirements.txt
└── server.py
```

---

## Quick Start

### 1. Install Dependencies
```bash
git clone https://github.com/kietnguyenx/enterprise-legal-copilot.git
cd enterprise-legal-copilot

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment
Copy `.env.example` to `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
OPENROUTER_API_KEY=your_openrouter_api_key_here                 # Optional; enables OpenRouter Free models
DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/postgres  # Optional (auto-failover to SQLite)
ADMIN_EMAILS=admin@gmail.com                                    # Admin emails for AI System & RAG Inspector
SUPABASE_ANON_KEY=your_supabase_anon_key                        # Optional (Google OAuth / email verification)
OLLAMA_BASE_URL=http://localhost:11434                          # Optional (On-Premise Ollama Local LLM)
LANGFUSE_PUBLIC_KEY=pk-lf-your-public-key                       # Optional (enables Langfuse span tracing)
LANGFUSE_SECRET_KEY=sk-lf-your-secret-key                       # Optional (enables Langfuse span tracing)
```

### 3. Run
```bash
# Local development
uvicorn server:app --host 127.0.0.1 --port 8000 --reload

# Docker Compose
docker compose up --build -d
```

- **Home:** `http://127.0.0.1:8000`
- **Auth:** `http://127.0.0.1:8000/auth`
- **API Docs:** `http://127.0.0.1:8000/docs`

---

## Testing & Benchmarks

```bash
# Run all 71 automated tests (Core + Security/QA + Upgrade/MOJ Provenance)
pytest -v

# Run zero-token deterministic CI quality gate (MOJ Provenance + BM25 Recall@5 + PII + Guardrails)
python scripts/eval_rag.py --ci-gate

# Run full Hybrid RAG smoke benchmark or Multi-Provider A/B comparison
python scripts/eval_rag.py
python scripts/eval_rag.py --compare-providers

# Launch MCP Legal Knowledge Base Server (stdio JSON-RPC / FastMCP)
python -m src.mcp_legal_server
```

| Suite / Benchmark | Measured Results (2026-12-21) |
| :--- | :--- |
| **Automated Tests (`pytest`)** | **71 / 71 PASSED** (MOJ `vbpl.vn` provenance gate on 591 articles, Candidate Index Atomic Swap/Rollback, CI Gate, Langfuse tracing, MCP Server, RBAC/JWT/SSRF security) |
| **Legal RAG Smoke Set (591 MOJ Articles)** | **Dense-only:** Recall@3 `100.0%`, MRR@5 `1.000`, NDCG@5 `1.000` · **BM25-only:** Recall@3 `100.0%`, MRR@5 `0.950`, p95 `12.8 ms` · **Hybrid RRF:** Recall@3 `100.0%`, MRR@5 `0.950`, NDCG@5 `0.963` |
| **Smart PII Vault & Guardrails** | **100% Pass** on regression tests (masks phone/ID/email/bank accounts without masking contract sums; blocks prompt injection & zero-width bypasses) |
| **Full Ground-Truth Ablation (>=100 Qs / >=30 Contracts)** | Harness ready (`python scripts/eval_rag.py --dataset <file.json> --require-full`); no estimated metrics reported until human-labeled dataset is evaluated |

---

## API Reference

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/api/auth/me` | Authenticate & sync user profile from JWT / Database |
| `POST` | `/api/auth/validate-email` | Validate Gmail format, block disposable domains & check DNS MX |
| `GET` | `/api/health`, `/api/models` | System health check & available LLM list |
| `POST` | `/api/upload` | Upload & audit contracts (PDF, DOCX, TXT, CSV, MD, OCR images; optional `party_role`) |
| `POST` | `/api/contracts/compare` | Compare two contract versions (V1 -> V2 diff & risk delta) |
| `POST` | `/api/sessions/{sid}/redline-docx` | Export original `.docx` with native Word Track Changes & comments |
| `POST` | `/api/chat` | SSE-streaming legal Q&A (Guardrails + Semantic Cache) |
| `GET` | `/api/sessions` | Manage user-isolated audit session history |
| `GET` | `/api/sessions/{id}/export` | Multi-format report export (`?fmt=docx\|pdf\|csv\|md\|json` & `restore_original_pii`) |
| `POST` | `/api/feedback` | Record Human-in-the-Loop feedback (positive/negative) |
| `GET` / `POST` | `/api/laws/*` | Search Vector RAG, upload law files & scrape legal URLs *(Admin)* |
| `GET` / `POST` | `/api/telemetry`, `/api/cache/*` | Monitor `p95` latency, token cost & clear Semantic Cache *(Admin)* |
