# 📄 SecureDoc AI — Enterprise Legal Copilot
*Hệ thống Compound AI thẩm định rủi ro hợp đồng, bảo vệ PII hai chiều và đối chiếu Pháp luật Việt Nam bằng Vector RAG.*

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Supabase%20Async-336791?style=flat&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-Multimodal%20%26%20Vision%20OCR-4285F4?style=flat&logo=google&logoColor=white)](https://ai.google.dev/)
[![Ollama](https://img.shields.io/badge/Ollama-Qwen%203.5%20Local-black?style=flat&logo=ollama&logoColor=white)](https://ollama.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/Pytest-55%2F55%20Passed-brightgreen?style=flat&logo=pytest&logoColor=white)](tests/)

🌐 **Live Demo:** https://securedocai.onrender.com

---

## 📌 Tổng Quan

**SecureDoc AI** hỗ trợ rà soát hợp đồng cho doanh nghiệp và phòng pháp chế, với kết quả cần được chuyên gia pháp lý xác minh trước khi sử dụng:
* **Đa định dạng & OCR:** Đọc trực tiếp PDF, Word (`.docx`), TXT, CSV, MD, **PDF scan** và **ảnh chụp hợp đồng (`.png`, `.jpg`, `.webp`)** qua Gemini Multimodal Vision OCR.
* **Smart PII Token Vault (2 chiều):** Tự động ẩn danh SĐT, CCCD, Email, STK trước khi gửi lên Cloud LLM (không che nhầm giá trị tiền hợp đồng như `1000000000 VND`) và hỗ trợ giải mã PII gốc có kiểm soát khi xuất báo cáo đa định dạng (**`.docx`**, **`.pdf` A4**, **`.csv` Excel**, **`.md`**, **`.json`**).
* **Hybrid Vietnamese Legal RAG (591 điều luật chính thống Bộ Tư pháp):** Kết hợp **BM25 Lexical + Dense Vector (`gemini-embedding-001`, 591 × 3072) + Reciprocal Rank Fusion (`k=60`)** cùng tầng tùy chọn Vietnamese Cross-Encoder Reranker. Toàn bộ **591 điều luật** được nạp trực tiếp từ Cổng Quốc gia Bộ Tư pháp (`vbpl.vn`, 100% cờ `reviewed == True`, còn hiệu lực — gồm *Bộ luật Dân sự 2015, Luật Thương mại 2005, Bộ luật Lao động 2019, Luật Doanh nghiệp 2020 & Luật sửa đổi 76/2025/QH15, Luật Bảo vệ dữ liệu cá nhân 91/2025/QH15 & Nghị định 356/2025/NĐ-CP, Luật SHTT 2005 & Luật sửa đổi 131/2025/QH15*; đã loại bỏ Nghị định 13/2023/NĐ-CP hết hiệu lực).
* **Deep Legal Reasoning & Công cụ Pháp chế Thực tế:** Hỗ trợ **Party Role Lens** (chọn vị thế *Cân bằng / Bên A / Bên B / Người lao động*), **Internal Contradiction Detector** (bắt lệch tiền số–chữ tiếng Việt, lệch thời hạn thanh toán, xung đột cơ quan tài phán, tham chiếu ma), **Devil's Advocate Red-Team Agent**, **So sánh phiên bản hợp đồng (V1 → V2 Risk Delta)** và **Xuất Word Track Changes thật (`.docx` `w:del`/`w:ins` + native comments)** kèm **Ma trận 3 kịch bản đàm phán**.
* **Multi-provider LLM Router:** OpenRouter (Claude 3.5 Sonnet, DeepSeek-R1, GPT-4o, Qwen 2.5), Gemini Cloud và Ollama Local; OpenRouter fallback sang Gemini/Ollama; bộ đệm N-gram Semantic Cache (SHA-256 toàn văn bản) giảm độ trễ câu hỏi lặp xuống `<50ms`.
* **Xác thực, Phân quyền & Bảo mật:** Supabase Google OAuth JWT, cô lập dữ liệu theo user (`User Isolation`), phân quyền **Admin RBAC** cho bảng **AI System & RAG Inspector**, kiểm duyệt chuẩn Gmail/DNS, **Topical Guardrails** khóa phạm vi pháp lý/hợp đồng (0-token block), cùng lớp phòng thủ chống *Path Traversal, SSRF, Prompt Injection Bypass* và *Cache Poisoning*.

---

## 🏗️ Kiến Trúc Hệ Thống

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

## 🖼️ Giao Diện Chính

| Cổng Đăng Nhập (Google OAuth) | Trang Chủ (Workspace) | Không Gian Thẩm Định Hợp Đồng (Live Audit Canvas) |
| :---: | :---: | :---: |
| ![Auth Portal](docs/screenshots/auth_portal.png) | ![Home Workspace](docs/screenshots/home_workspace.png) | ![Audit Canvas](docs/screenshots/audit_canvas.png) |

---

## 🛠️ Công Nghệ Sử Dụng

| Thành Phần | Công Nghệ |
| :--- | :--- |
| **Backend & Auth** | Python 3.11+, FastAPI, Uvicorn, `slowapi`, Supabase JWT (HS256) & RBAC |
| **AI & OCR** | Google Gemini (`google-genai`, Vision OCR), OpenRouter multi-provider gateway, Ollama (`qwen3.5`), NumPy Hybrid RAG + optional Vietnamese cross-encoder reranker |
| **Document & Export** | `pypdf`, `python-docx`, `beautifulsoup4`, `httpx` |
| **Database** | PostgreSQL (Supabase), SQLAlchemy 2.0 Async (`asyncpg`, `aiosqlite`, `greenlet`) |
| **Frontend & DevOps** | Vanilla HTML5/CSS3/ES6+, SSE Streaming, `pytest`, Docker & Render |

---

## 📂 Cấu Trúc Thư Mục

```text
SecureDoc-AI/
├── data/laws/                # 591 điều luật chính thống Bộ Tư pháp (vbpl.vn, 100% reviewed=True) + .vector_cache.pkl
├── docs/
│   ├── legal-sources.md      # Danh mục nguồn VBPL ID, trạng thái kiểm duyệt MOJ & hiệu lực
│   └── screenshots/          # Ảnh chụp giao diện
├── scripts/
│   ├── build_legal_corpus.py # Script tái lập nạp & kiểm duyệt 591 điều luật từ Cổng Bộ Tư pháp
│   └── eval_rag.py           # Benchmark Hybrid RAG (Recall@3/@5, MRR@5, NDCG@5, p95), PII & Guardrails
├── src/
│   ├── llm/                  # OpenRouter Gateway, Gemini Cloud, Ollama Local & Hybrid Router
│   ├── prompts/              # System Prompts (Party Role Lens, BLUF & 3 Kịch bản đàm phán)
│   ├── routers/              # analytics, audit (/compare), feedback (/redline-docx), laws, sessions
│   ├── services/             # Session management service
│   ├── analyzer.py           # Auditor Orchestrator, Devil's Advocate Red-Team & Self-Healing
│   ├── auth.py               # Supabase JWT Verification, User Isolation & Admin RBAC
│   ├── cache.py              # Thread-safe N-gram Semantic Cache (Atomic Write)
│   ├── contradictions.py     # Bộ dò mâu thuẫn nội tại (số–chữ tiếng Việt, thời hạn, tài phán, tham chiếu ma)
│   ├── database.py           # Async SQLAlchemy 2.0 + Auto SQLite Failover
│   ├── docx_redline.py       # Xuất Word Track Changes batch (w:del, w:ins & native Word comments)
│   ├── email_validator.py    # Kiểm duyệt chuẩn Gmail, chặn email rác & DNS check
│   ├── exporter.py           # Xuất báo cáo đa định dạng (.docx, .pdf A4, .csv, .md, .json)
│   ├── guardrails.py         # Prompt Injection Defense & Topical Guardrails (Zero-Token)
│   ├── ingestion.py          # Multi-format ETL & Gemini Vision OCR
│   ├── legal_kb.py           # Hybrid RAG Engine (BM25 + Dense Vector + RRF + Optional Reranker)
│   ├── legal_sync.py         # Cào luật từ URL kèm SSRF Protection
│   ├── legal_verifier.py     # Clause Extractor, Multi-Query RAG & Citation Verifier (Chống sót & ảo giác)
│   ├── models.py             # ORM Models (User, Document, AuditSession, HITLFeedback)
│   ├── privacy.py            # Smart PII Token Vault 2 chiều
│   ├── telemetry.py          # Đo Token, Cost ($) & Latency p95
│   └── version_diff.py       # So sánh 2 phiên bản hợp đồng (V1 → V2) & tính Risk Delta
├── tests/
│   ├── test_core.py          # 16 Unit & Integration Tests cốt lõi
│   ├── test_qa_bootcamp.py   # 23 Security, Verifier, Topical Guardrail, RBAC & Export Tests
│   └── test_upgrade.py       # 16 Regression Tests (MOJ provenance, parser tiền, redline batch, reranker, bugfixes)
├── web/                      # index.html, auth.html, app.js, style.css (Desktop & Mobile responsive)
├── docker-compose.yml
├── Dockerfile
├── pytest.ini
├── requirements.txt
└── server.py
```

---

## 🚀 Cài Đặt & Chạy Dự Án

### 1. Cài đặt môi trường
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

### 2. Cấu hình `.env`
Sao chép `.env.example` thành `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
OPENROUTER_API_KEY=your_openrouter_api_key_here  # Tùy chọn; để trống nếu không dùng model OpenRouter
DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/postgres   # Tùy chọn (tự failover sang SQLite)
ADMIN_EMAILS=admin@gmail.com                                     # Email có quyền Admin xem AI System & RAG
SUPABASE_ANON_KEY=your_supabase_anon_key                         # Tùy chọn (gửi email xác nhận thật)
OLLAMA_BASE_URL=http://localhost:11434                           # Tùy chọn (Local LLM)
```

### 3. Khởi chạy
```bash
# Chạy cục bộ
uvicorn server:app --host 127.0.0.1 --port 8000 --reload

# Hoặc chạy bằng Docker Compose
docker compose up --build -d
```
* **Trang chủ:** `http://127.0.0.1:8000` · **Đăng nhập:** `http://127.0.0.1:8000/auth` · **API Docs:** `http://127.0.0.1:8000/docs`

---

## 🧪 Kiểm Thử & Đánh Giá

```bash
# Chạy toàn bộ 55 bài kiểm thử tự động (Core + Security/QA + Upgrade/MOJ Provenance)
pytest -v

# Chạy smoke benchmark Hybrid RAG (591 điều luật MOJ), PII Vault & Guardrails
python scripts/eval_rag.py
```

| Hạng mục | Kết quả đo thực tế (28/11/2026) |
| :--- | :--- |
| **Automated Test Suite (`pytest`)** | **55 / 55 PASSED** *(gồm test xác thực 100% 591 điều luật nguồn MOJ `vbpl.vn`, bảo mật RBAC/SSRF/Path Traversal, Word Track Changes batch, parser số–chữ tiếng Việt)* |
| **Legal RAG Smoke Set (trên 591 điều MOJ)** | **Dense-only:** Recall@3 `100.0%`, MRR@5 `1.000`, NDCG@5 `1.000` · **BM25-only:** Recall@3 `100.0%`, MRR@5 `0.950`, p95 `68.7 ms` · **Hybrid RRF:** Recall@3 `100.0%`, MRR@5 `0.950`, NDCG@5 `0.963` |
| **Smart PII Vault & Input Guardrails** | **100% Pass** trên tập regression tests (che đúng SĐT/CCCD/Email/STK, không che nhầm giá trị tiền hợp đồng; chặn Prompt Injection & zero-width bypass) |
| **Full Ground-Truth Ablation (≥100 câu / ≥30 HĐ)** | Harness sẵn sàng (`python scripts/eval_rag.py --dataset <file.json> --require-full`); không công bố số liệu ước đoán khi chưa gắn nhãn bộ dữ liệu lớn |

### Tóm tắt dự án (Google X–Y–Z)

Xây dựng **SecureDoc AI**, một hệ thống hỗ trợ rà soát hợp đồng tiếng Việt (X), bằng cách kết hợp Multi-provider LLM Router (OpenRouter/Gemini/Ollama), Hybrid BM25 + Dense Vector RRF RAG trên **591 điều luật chính thống từ Cổng Quốc gia Bộ Tư pháp (`vbpl.vn`)**, PII Vault 2 chiều, Citation Verifier, bộ phát hiện mâu thuẫn nội tại và xuất Word Track Changes gốc (Y), đạt **55/55 tests passed** và **100% Recall@3** trên smoke benchmark 591 điều luật, giúp chuẩn hóa quy trình review hợp đồng an toàn hơn (Z). *(Lưu ý: Hệ thống là công cụ hỗ trợ kỹ thuật, không thay thế tư vấn luật sư.)*

---

## 📡 API Endpoints Chính

| Method | Endpoint | Chức Năng |
| :---: | :--- | :--- |
| `GET` | `/api/auth/me` | Xác thực & đồng bộ hồ sơ user từ JWT / Database |
| `POST` | `/api/auth/validate-email` | Kiểm duyệt chuẩn Gmail, chặn email rác & kiểm tra DNS |
| `GET` | `/api/health`, `/api/models` | Kiểm tra sức khỏe hệ thống & danh sách model AI |
| `POST` | `/api/upload` | Tải lên & thẩm định hợp đồng (PDF, DOCX, TXT, CSV, MD, ảnh OCR; có tùy chọn party_role) |
| `POST` | `/api/contracts/compare` | So sánh hai phiên bản hợp đồng, trả về diff và risk delta heuristic |
| `POST` | `/api/sessions/{sid}/redline-docx` | Xuất file Word gốc kèm Track Changes và native comment |
| `POST` | `/api/chat` | Chat pháp lý SSE Streaming (Guardrails + Semantic Cache) |
| `GET` | `/api/sessions` | Quản lý lịch sử phiên thẩm định cô lập theo user |
| `GET` | `/api/sessions/{id}/export` | Xuất báo cáo đa định dạng (`?fmt=docx\|pdf\|csv\|md\|json` & `restore_original_pii`) |
| `POST` | `/api/feedback` | Ghi nhận phản hồi Human-in-the-Loop (👍/👎) |
| `GET` / `POST` | `/api/laws/*` | Tra cứu Vector RAG, upload file luật & cào luật từ URL *(Admin)* |
| `GET` / `POST` | `/api/telemetry`, `/api/cache/*` | Giám sát độ trễ `p95`, chi phí & xóa Semantic Cache *(Admin)* |
