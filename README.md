# SecureDoc AI — Enterprise Legal Copilot

A Compound AI system for Vietnamese contract risk auditing, bidirectional PII protection, and Ministry of Justice-verified legal compliance verification via Hybrid Vector RAG.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Supabase%20Async-336791?style=flat&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-Multimodal%20%26%20Vision%20OCR-4285F4?style=flat&logo=google&logoColor=white)](https://ai.google.dev/)
[![Ollama](https://img.shields.io/badge/Ollama-Qwen%203.5%20Local-black?style=flat&logo=ollama&logoColor=white)](https://ollama.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/Pytest-165%2F165%20Passed-brightgreen?style=flat&logo=pytest&logoColor=white)](tests/)

**Live Demo:** https://securedocai.onrender.com

---

## Overview

**SecureDoc AI** assists businesses and legal teams with Vietnamese contract review. *(Technical decision-support tool; outputs should be reviewed by licensed legal counsel before execution.)*

- **Multi-Format Layout-Aware ETL, Pillow OCR Enhancement & Vision OCR:** Ingests PDF (via **Layout-Aware PyMuPDF** preserving 2-column bilingual reading order & Markdown tables with automatic `pypdf` fallback), Word (`.docx`), TXT, CSV, MD, scanned PDFs, and contract photos (`.png`, `.jpg`, `.webp`) with EXIF correction, contrast-aware Pillow enhancement (`autocontrast` + `UnsharpMask` for faint Vietnamese scans while keeping crisp small screenshots on a lossless fast-path), and Vision OCR failover (**Mistral OCR** → **Gemini Vision**).
- **Bidirectional Smart PII Token Vault v2.5 (10 Categories, 100% Local RAM):** Masks phone numbers (`[PHONE_01]`), national IDs/CCCD (`[ID_01]`), passports (`[PASSPORT_01]`), dates of birth (`[DOB_01]`), emails (`[EMAIL_01]`), bank accounts (`[BANK_01]`), anchored enterprise tax codes (`[TAX_01]`), Vietnamese company/fund/bank names (`[ORG_01]`), role- & profession-anchored personal names (`[PERSON_01]`), and labeled physical addresses (`[ADDR_01]`) 100% locally in RAM before sending text to cloud LLMs—with strict anti-false-positive guards and lossless PII restoration on export (`.docx`, `.pdf`, `.csv`, `.md`, `.json`).
- **Hybrid Vietnamese Legal RAG (589 Audited MOJ-Verified Articles, Zero-Pickle `.npz` + Matryoshka 1536-dim + pgvector HNSW):** Combines an upgraded **Vietnamese Legal BM25** pipeline (word-boundary legal acronym expansion, multi-syllable legal compound phrases, and dual-channel accent-insensitive matching achieving `86.0%` Recall@5 on 50 paraphrased Qs at `p95 = 4.69 ms` and `10/10` Top-1 on diacritic-free queries), **Matryoshka MRL 1536-dim L2-Normalized Dense Embeddings** (`gemini-embedding-001` with `gemini-embedding-2` multimodal support, persisted in a **Zero-Pickle compressed `.npz` archive** loaded strictly with `allow_pickle=False` — cutting index size `-59.3%` from `8.25 MB` to `3.35 MB` and unlocking native **Supabase `pgvector` HNSW cosine indexing**), and ablation-tuned **Weighted Reciprocal Rank Fusion** (`wd=3.0, wb=0.35, k=15`) with zero-RAM **Cloud Cross-Encoder Rerankers** (**Cohere Adaptive Rerank 5/4/3.5** with Keep-Alive Pool & 128-entry LRU Cache, or **Jina AI** `jina-reranker-v2-base-multilingual`) plus our custom **Zero-Torch Selective Mixed-Precision ONNX INT8 Legal Reranker V4 (`70.0%` Recall@1 / `90.0%` Recall@3 / `92.0%` Recall@5 / `0.8348` NDCG@5, 0 MB VRAM via length-sorted micro-batched Rust `tokenizers` + `onnxruntime`)**, governed by **Candidate Index Validation, SHA-256 `index_manifest.json`, and Atomic Swap/Rollback**. All 589 articles are sourced directly from the Ministry of Justice National Legal Database (`vbpl.vn`, 100% `reviewed == True`, repealed `NĐ 13/2023/NĐ-CP` and repealed LTM 2005 Điều 31/33 removed, and 2025–2026 amending laws `76/2025/QH15`, `131/2025/QH15`, `91/2025/QH15`, `124/2025/QH15` cross-referenced).
- **Strict Structured Legal Reasoning & Review Tooling:** Enforces **Pydantic v2 Strict Structured Outputs (`src/schemas.py` + `response_schema`)** for deterministic contract audit payloads, alongside **Perspective Lens** (*Neutral / Party A / Party B / Employee*), **Internal Contradiction Detector**, **Devil's Advocate Red-Team Agent**, **3-Layer Citation & Coverage Verifier with Conditional Self-Healing** (cutting ungrounded/expired citations from `78.6%` to `0.0%` and raising clause coverage from `58.6%` to `100.0%`), **Contract Version Diff (V1 -> V2 Risk Delta)**, and **Native Word Track Changes Export** (`.docx` `w:del`/`w:ins` + native comments).
- **Multi-Provider LLM Router, Persistent 2-Tier Semantic Cache, Batch CLI & Observability:** Dispatches across **Google Gemini Cloud** (`3.5 Flash Lite`, `3.5 Flash`, `3.8 Flash`), **OpenRouter Free** (`z-ai/glm-5.3:free`, `nvidia/nemotron-3-ultra-550b-a55b:free`, `google/gemma-4-31b-it:free`, `openrouter/free`), **BYOK Universal Keys** (OpenAI, Anthropic, Gemini, OpenRouter), and **Ollama On-Premise** (`Qwen 3.5` / fine-tuned **Dual-Mode V4 `securedoc-v4-fast` & `securedoc-v4-think`** sharing 1 deduplicated `Q6_K` `3.32 GB` blob with native **JSON-Schema GBNF Grammar-Constrained Decoding** running `100% GPU` at **`45.0 tok/s`** on RTX 4050 6 GB via `OLLAMA_MODEL`) with automatic failover (plus backend-only **Cohere Adaptive Rerank 5/4/3.5** & silent **Command A+** failover via `COHERE_API_KEY`), **Prompt Versioning (`v2.4`) with Smart Context Slicing & History Compaction** (30–50% input token reduction), **Stateful `<think>`/`<script>` SSE Stream Filter & Chat Expired-Statute Guard**, **2-Tier Persistent Semantic Cache** (L1 RAM + L2 Supabase `pgvector` HNSW `semantic_cache_vec` with Legal Discriminator Guard — `100.0%` repeat hit rate, `0.0%` false hit rate, `p95 = 1.5 ms`), **LegalOps Batch CLI** (`python -m src.cli audit|pii|search`), optional **Langfuse Span Tracing**, and a **Model Context Protocol (MCP) Server** (`src/mcp_legal_server.py`).
- **OWASP 5-Layer AI Security Shield, Hardened Container & Post-Training Suite:** Supabase Google OAuth JWT, per-user data isolation, Admin RBAC, OWASP HTTP Security Headers + `X-Request-ID` tracing, **5-Layer Defense-in-Depth AI Security** (L1 NFKC/Bidi/Base64/Topical Firewall + L1b Indirect PDF/DOCX Document Injection Sanitizer + L2 Parallel Semantic AI Guard via Cloudflare `@cf/meta/llama-guard-3-8b` / `Gemini 3.5 Flash Lite` + L3 Cryptographic Nonce Data Spotlighting `v2.4` + L4 Local PII Vault v2.5 + optional **Zero-Torch OCR-Noise-Robust ELECTRA PII NER V4 ONNX INT8 `100.00%` Clean F1 / `95.07%` Noisy OCR F1 / `0/118` Trap FP** + L5 Real-Time Output Secret/XSS/Credential Leak Shield), 1-command On-Premise **Docker Compose (`pgvector/pgvector:pg16` + `ollama` + Python 3.12 non-root `uv` container)**, **Alembic Migrations**, and a complete **Dual-Platform Colab Pro / Kaggle Post-Training Suite (`training/`)** for **Qwen3.5-4B Dual-Mode Thinking SFT + 7-Reward Thinking-GRPO Triple GGUF**, **2-Round Hard-Negative + Teacher-Distilled VN Legal Reranker Selective Mixed-Precision ONNX INT8**, and **OCR-Noise-Robust 10-Class ELECTRA Legal PII NER ONNX INT8**.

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
| **AI & Retrieval** | Google Gemini (`google-genai`, Vision OCR), OpenRouter, Ollama (`qwen3.5`), NumPy Dual-Channel VN Legal Hybrid RAG + zero-RAM Cloud Cross-Encoder Rerankers (Cohere Adaptive Rerank 5/4/3.5 & Jina AI) |
| **Documents & Export** | `PyMuPDF` (Layout-Aware PDF & Tables), `pypdf`, `python-docx`, `Pillow` (OCR contrast/sharpening), `beautifulsoup4`, `httpx` |
| **Database & Infra** | PostgreSQL + `pgvector` HNSW (Supabase), SQLAlchemy 2.0 Async, Alembic Migrations, Hardened Python 3.12 Multi-Stage `uv` Non-Root Docker |
| **Frontend & DevOps** | Vanilla HTML5/CSS3/ES6+, SSE Streaming, `pytest`, Docker, Render |

---

## Project Structure

```text
SecureDoc-AI/
├── data/
│   ├── eval/                 # Paraphrased legal QA v1 (50 Qs + 12 contracts) & measured JSON benchmark reports
│   └── laws/                 # 591 MOJ-verified articles (vbpl.vn) + index_manifest.json + Zero-Pickle .vector_cache.npz (1536-dim MRL)
├── docs/
│   ├── legal-sources.md      # Official VBPL IDs, MOJ review flags, and legal validity registry
│   └── screenshots/          # UI screenshots
├── scripts/
│   ├── build_legal_corpus.py # MOJ legal corpus builder + Candidate Index Validation & Atomic Swap
│   ├── eval_cache.py         # Offline Semantic Cache Hit Rate & 0% Legal Hard-Negative False-Hit benchmark
│   ├── eval_hallucination.py # Baseline Raw LLM vs Full Verifier citation hallucination reduction benchmark
│   └── eval_rag.py           # Hybrid RAG ablation, offline CI gate (--ci-gate) & provider A/B (--compare-providers)
├── src/
│   ├── llm/                  # Gemini Cloud, Cohere Command A+/A, OpenRouter, BYOK, Ollama Local & Failover Router
│   ├── prompts/              # Versioned System Prompts (PROMPT_VERSION=v2.3, Smart Context Slicing, Perspective Lens, BLUF)
│   ├── routers/              # analytics, audit (/compare), feedback (/redline-docx), laws (/manifest), sessions, workspace
│   ├── services/             # Session management & PostgreSQL startup hydration service
│   ├── analyzer.py           # Auditor Orchestrator, Devil's Advocate Red-Team, Self-Healing & Span Tracing
│   ├── auth.py               # Supabase JWT Verification (HS256 + ES256 JWKS), User Isolation & Admin RBAC
│   ├── cache.py              # Thread-safe N-gram Semantic Cache with Legal Discriminator Guard (0% False Hit)
│   ├── contradictions.py     # Internal Contradiction Detector (VN currency, deadlines, refs)
│   ├── database.py           # Async SQLAlchemy 2.0 + Auto SQLite Failover
│   ├── docx_redline.py       # Batch Word Track Changes exporter (w:del, w:ins & native comments)
│   ├── email_validator.py    # Gmail/disposable domain filter & DNS MX check
│   ├── exporter.py           # Multi-format report exporter (.docx, .pdf, .csv, .md, .json)
│   ├── guardrails.py         # Prompt Injection Defense & Zero-Token Topical Guardrails
│   ├── ingestion.py          # Multi-format ETL, Pillow OCR Contrast Enhancement & Parallel Gemini Vision OCR
│   ├── legal_kb.py           # Hybrid RAG Engine (VN Legal BM25 + Dense + Weighted RRF + Cohere/Jina Rerankers + Atomic Swap)
│   ├── legal_sync.py         # Law scraper from URL with redirect-aware SSRF protection
│   ├── legal_verifier.py     # Clause Extractor, Multi-Query RAG, Expired-Statute & Citation Verifier
│   ├── mcp_legal_server.py   # MCP Server exposing Legal RAG, PII Redaction & Contradiction Detection
│   ├── models.py             # ORM Models (User, Document, AuditSession, HITLFeedback, BYOK, AgentSkills)
│   ├── privacy.py            # Bidirectional Smart PII Token Vault v2 (TAX/ORG/PERSON/ADDR + PHONE/EMAIL/ID/BANK)
│   ├── telemetry.py          # Token/Cost/p95 Latency Telemetry + Optional Langfuse Span Tracing
│   └── version_diff.py       # Contract Version Comparison (V1 -> V2) & Risk Delta
├── tests/
│   ├── conftest.py           # Isolated ephemeral SQLite & store fixture (zero live-DB pollution)
│   ├── test_core.py          # 16 Core Unit & Integration Tests
│   ├── test_qa_bootcamp.py   # 23 Security, Verifier, Guardrail, RBAC & Export Tests
│   ├── test_regression_traces.py # 21 Trace-to-Test Regression Checks (Cache Hard Negatives, Contradictions, PII, MCP, pgvector)
│   ├── test_upgrade.py       # 48 Upgrade & Security Tests (MOJ provenance, Atomic Swap, CI gate, Langfuse, MCP, ES256/OAuth, BYOK)
│   ├── test_vn_upgrades_ocr.py    # 12 Pillow OCR Contrast/Sharpening & EXIF Enhancement Tests
│   ├── test_vn_upgrades_pii.py    # 12 PII Token Vault v2 (TAX/ORG/PERSON/ADDR, Anti-FP, DB Hydration) Tests
│   └── test_vn_upgrades_rag.py    # 9 VN Legal RAG, Adaptive Reranker (LRU Cache/Failover) & Cohere Backend Tests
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
OCR_IMAGE_ENHANCE=true                                          # Optional (Pillow contrast/sharpening for faint OCR scans)
COHERE_API_KEY=your_cohere_api_key_here                         # Optional (0 MB RAM Adaptive Rerank 5/4/3.5 + silent failover)
JINA_API_KEY=jina_your_api_key_here                             # Optional (secondary 0 MB RAM Vietnamese Cross-Encoder)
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
# Run all 141 automated tests (Core + Security/QA + Upgrade + Trace-to-Test + VN Privacy/RAG/OCR/Cohere Upgrades)
pytest -v

# Run zero-token deterministic CI quality gates (MOJ Provenance + BM25 + Cache 0% False-Hit + PII + Guardrails)
python scripts/eval_rag.py --ci-gate
python scripts/eval_cache.py --fail-on-false-hit

# Run Paraphrased Legal RAG Ablation (50 paraphrased Qs + 12 contracts)
python scripts/eval_rag.py --dataset data/eval/legal_qa_eval_v1.json --output data/eval/rag_ablation_report.json

# Run Multi-Provider A/B Comparison & Citation Hallucination Reduction Benchmark
python scripts/eval_rag.py --compare-providers --output data/eval/provider_ab_report.json
python scripts/eval_hallucination.py --dataset data/eval/legal_qa_eval_v1.json --output data/eval/hallucination_benchmark_report.json

# Launch MCP Legal Knowledge Base Server (stdio JSON-RPC / FastMCP)
python -m src.mcp_legal_server
```

### 1. Automated Quality Gates & Security Regression (`2027-01-02`, Prompt `v2.4`)

| Suite / Gate | Measured Result |
| :--- | :--- |
| **Automated Test Suite (`pytest`)** | **165 / 165 PASSED** (Core, Enterprise 100%, V4 Ollama GBNF Grammar/Thinking, Modernization v3, QA Bootcamp, Regression Traces, OWASP AI Security v4, Upgrade, VN PII/RAG/OCR — isolated ephemeral DB via `conftest.py`) |
| **MOJ Provenance & CI Gate (`--ci-gate`)** | **PASSED** (`589` audited MOJ `vbpl.vn` articles verified after removing repealed LTM 2005 Điều 31/33, `BM25 Smoke Recall@3/5 = 100.0%`, `MRR@5 = 0.950`, `p95 = 1.57 ms`) |
| **Smart PII Token Vault v2.5 & Guardrails** | **100.0% Pass** (masks 10 PII classes with lossless round-trip without masking monetary sums, courts, statutes, or toponyms; blocks 100% of prompt injection & zero-width bypasses) |

### 2. Paraphrased Vietnamese Legal RAG Ablation (`50` Paraphrased QA Queries across 6 MOJ Laws)

Evaluated on [`data/eval/legal_qa_eval_v1.json`](data/eval/legal_qa_eval_v1.json) (everyday business phrasing without copying exact article titles; raw report: [`data/eval/rag_ablation_report.json`](data/eval/rag_ablation_report.json)):

| Retrieval Mode | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | Latency p95 (ms) | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **BM25-only (VN Legal Upgraded)** | **74.0%** | **86.0%** | **0.683** | **0.727** | **4.69** | Acronyms, legal compounds & dual-channel accent-insensitive BM25 (**+12.0 pp R@3 / +14.0 pp R@5** vs `62%/72%` baseline, `2.9x` faster p95; **10/10 Top-1 (100%)** on unaccented VN legal queries) |
| **Dense-only (`gemini-embedding-001`, 3072-d)** | 94.0% | 96.0% | 0.884 | 0.903 | 473.90 | Strong semantic generalization across paraphrased legal scenarios |
| **Hybrid (BM25 + Dense + Weighted RRF)** | **96.0%** | **96.0%** | **0.867** | **0.891** | 479.69 | **+22.0 pp Recall@3 vs upgraded BM25-only** & **+2.0 pp vs Dense-only** (`wd=3.0, wb=0.35, k=15`; up from `82.0%` unweighted `k=60`) |
| **Hybrid RRF + Cross-Encoder Reranker** | 96.0% | 96.0% | 0.867 | 0.891 | 480.03 | Cloud rerankers (`COHERE_API_KEY` / `JINA_API_KEY`) unset in offline benchmark (falls back cleanly to Weighted RRF; live production uses Cohere Adaptive Rerank 5/4/3.5) |

### 3. Citation Hallucination Reduction & Clause Coverage (`12` Risk-Injected Contracts, `58` Labeled Clauses)

Measured by [`scripts/eval_hallucination.py`](scripts/eval_hallucination.py) (`model=gemini-3.5-flash-lite`, Prompt `v2.2`; raw report: [`data/eval/hallucination_benchmark_report.json`](data/eval/hallucination_benchmark_report.json)):

| Metric | Raw LLM Baseline (No RAG / No Verifier) | Full Pipeline (Multi-Query MOJ RAG + `legal_verifier.py`) | Delta |
| :--- | ---: | ---: | :--- |
| **Clause Coverage Recall (`58` clauses)** | 58.6% | **100.0%** | **+41.4 pp** (0 missed clauses) |
| **High/Medium Risk Clause Recall** | 96.4% | **100.0%** | **+3.6 pp** |
| **Ungrounded Citation Rate (vs Retrieved MOJ RAG)** | 78.6% (`44/56` citations) | **0.0%** (`0/32` citations) | **-78.6 pp** (`32/32` citations verified) |
| **Expired-Statute Citations (e.g., `NĐ 13/2023/NĐ-CP`)** | 3 occurrences (`25%` of contracts) | **0 occurrences** | **100% eliminated** |

### 4. Multi-Provider A/B Comparison (`Prompt v2.2`, Sample 4-Clause Software Contract)

Measured by `python scripts/eval_rag.py --compare-providers` (raw report: [`data/eval/provider_ab_report.json`](data/eval/provider_ab_report.json)):

| Model | Provider | Status | Latency (ms) | Risk Score | Clause Coverage | Grounded Laws | Est. Cost / Audit |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`gemini-3.5-flash-lite`** *(Default)* | Google Gemini Cloud | `ok` | **7,343.0** | 90 | **100.0%** | 4 verified / 0 ungrounded | `0.000309 USD` |
| **`gemini-3.8-flash`** | Google Gemini Cloud | `ok` | 134,042.6 | 75 | **100.0%** | 5 verified / 0 ungrounded | `0.000843 USD` |
| **`nvidia/nemotron-3.5-super-vl:free`** | OpenRouter Free | `ok` | 134,700.7 | 82 | **100.0%** | 3 verified / 0 ungrounded | `0.000000 USD` |
| **`google/gemma-4-31b-it:free`** | OpenRouter Free | `429 upstream` | 1,428.0 | n/a | n/a | n/a | `0.000000 USD` |
| **`ollama:qwen3.5`** | Ollama Local On-Prem | `skipped (offline)` | n/a | n/a | n/a | n/a | `0.000000 USD` (Local) |

### 5. Semantic Cache Hit Rate & 0.0% Legal Hard-Negative False-Hit Benchmark (Offline `0-token`)

Measured by [`scripts/eval_cache.py`](scripts/eval_cache.py) across `50` test queries (`24` exact/near-duplicate repeats + `26` adversarial legal hard negatives: party swaps *Bên A/Bên B*, negation flips, clause/article swaps, percentage/amount swaps, original vs copy, and cross-document isolation; raw report: [`data/eval/cache_benchmark_report.json`](data/eval/cache_benchmark_report.json)):

| Metric | Before Legal Discriminator Guard | After Legal Discriminator Guard (`src/cache.py`) |
| :--- | ---: | ---: |
| **Positive Repeat Hit Rate (`24` queries)** | 100.0% (`24/24`) | **100.0%** (`24/24`) |
| **Legal Hard-Negative False Hit Rate (`26` queries)** | 19.2% (`5/26` false collisions) | **0.0%** (`0/26` false hits) |
| **Lookup Latency (`p50` / `p95`)** | 1.56 ms / 1.97 ms | **0.14 ms / 1.78 ms** (SLA `< 50 ms`) |
| **Mixed-Workload Token Savings** | 48.0% | **48.0%** (`~33,600` tokens saved / 50 turns) |

### 6. Custom Fine-Tuned Vietnamese Legal Models — FINAL BOSS V4 (Post-Training Suite & Hugging Face Hub)

All 3 domain-specialized V4 models were trained end-to-end via [`training/`](training/) on 0%-leakage Vietnamese legal corpora and benchmarked strictly on held-out evaluations + live local hardware (RTX 4050 6 GB + CPU ONNX):

| Model & Hugging Face Repo | Architecture & V4 Training Method | Held-Out Benchmark (Before → After) | Local Runtime (RTX 4050 6 GB / Laptop CPU) |
| :--- | :--- | :--- | :--- |
| **1. SecureDoc Legal LLM V4** ([`ryannguyenx-26/securedoc-vn-legal-qwen3.5-4b-gguf`](https://huggingface.co/ryannguyenx-26/securedoc-vn-legal-qwen3.5-4b-gguf)) | `Qwen/Qwen3.5-4B` full `bf16` **RSLoRA `r=64`** Dual-Mode (`746` CoT `<think>` traces + exact `_mask_prefilled_think_prefix` masking) + **7-Reward Thinking-GRPO (RLVR)** on `8,210` MOJ 589 + `duyet` + `thangvip` + `NamSyntax` rows (`Q6_K / Q5_K_M / Q4_K_M` + Dual `Modelfile.fast` & `Modelfile.thinking`) | **12-Case Hard Legal Stress:** `2/12 (16.7%)` → **`11/12 (91.7%)`** Fast / **`10/12 (83.3%)`** Think *(cracked `Điều 307` no-clause trap!)*; **Distractor Rejection:** **`3/3 (100%)`**; **Strict Pydantic v2 JSON:** **`2/2 (100%)`**; **VLSP 2025 Legal MCQ (146 Qs, Free-Form):** `125/146 (85.62%)` → **`130/146 (89.04%, +3.42 pp)`**; **Clean VN:** **`100%`** | **`100% GPU`** (`securedoc-v4-fast` & `securedoc-v4-think` sharing 1 `3.32 GB` `Q6_K` blob, `4,587 / 6,141 MiB` VRAM, **`45.0 tok/s` Fast / `44.9 tok/s` Think**, 1st-try GBNF `ContractAuditSchema` JSON, `0 VND` Air-Gapped) |
| **2. SecureDoc Legal Reranker V4** ([`ryannguyenx-26/securedoc-vn-legal-reranker-onnx`](https://huggingface.co/ryannguyenx-26/securedoc-vn-legal-reranker-onnx)) | `AITeamVN/Vietnamese_Reranker` (`XLM-RoBERTa-large`) fine-tuned with **2-Round Self-Mined Hard Negatives (`1,300` groups) + Teacher Distillation (`BAAI/bge-reranker-v2-m3`) + `LambdaLoss`** → **Selective Mixed-Precision ONNX INT8** (18 sensitive Layer-0/Layer-23/Classifier nodes kept in FP32) | **50 Held-Out Paraphrased Legal QA:** `Recall@1`: `54.0%` → **`70.0% (+16.0 pp)`** \| `Recall@3`: `76.0%` → **`90.0% (+14.0 pp, 0% quant drop!)`** \| `Recall@5`: `80.0%` → **`92.0% (+12.0 pp)`** \| `MRR@5`: `0.6467` → **`0.8050 (+24.5% rel)`** \| `NDCG@5`: `0.6856` → **`0.8348 (+21.8% rel)`** | **`0 MB VRAM`** (`1,372.7 MB` ONNX INT8 CPU via length-sorted micro-batched Rust `tokenizers` + `onnxruntime` + 128-entry LRU cache `1.5 ms` repeat) |
| **3. SecureDoc Legal PII NER V4** ([`ryannguyenx-26/securedoc-vn-legal-pii-onnx`](https://huggingface.co/ryannguyenx-26/securedoc-vn-legal-pii-onnx)) | `NlpHUST/ner-vietnamese-electra-base` (512 tok) fine-tuned across **10 PII classes** with **25% Realistic OCR/Scan Noise Augmentation** (unaccented, ALL-CAPS, OCR typos) + `wikiann` + `ai4privacy` + statutory traps → **Selective Mixed-Precision ONNX INT8** (FP32 classification head) | **Unseen Clean Contracts (10 Classes):** **ONNX INT8 CPU F1 = `100.00%`** (`P=1.0000`, `R=1.0000`), **Legal Trap FP = `0 / 118 (0.00%)`**; **Noisy OCR / Unaccented / ALL-CAPS Contracts:** **ONNX INT8 CPU F1 = `95.07%`** (`P=94.80%`, `R=95.35%`) | **`0 MB VRAM`** (`265.5 MB` ONNX INT8 CPU, **`p50 = 50.5 ms / p95 = 67.8 ms`**, unified O(N) Pass-4 vault with `100%` lossless round-trip) |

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
