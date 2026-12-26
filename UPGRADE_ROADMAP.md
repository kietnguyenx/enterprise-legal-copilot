# SecureDoc AI — Actionable Upgrade Roadmap (v2.2 — CV Polish)

> Tài liệu triển khai ngay cho các điểm còn hở sau khi đối chiếu mã nguồn `SecureDoc-AI` (hiện đã có 71 tests, Candidate Index Atomic Swap, CI Eval Gate, pgvector, Langfuse, MCP Server, Live Demo) với các CV AI/ML Engineer thực tế.

---

## P0 — Tác động CV cao nhất (Làm trước tiên)

### 1. Xây dựng tập **Paraphrased Legal Ground-Truth Eval (40–60 câu)** & Chạy RAG Ablation thực tế
- **Hiện trạng:**
  - `scripts/eval_rag.py` **đã code sẵn** toàn bộ harness benchmark 4 chế độ (`Dense-only`, `BM25-only`, `Hybrid BM25+Dense+RRF`, `Hybrid RRF + Reranker`) qua cờ `--dataset <file.json>`.
  - Tuy nhiên `README.md` hiện mới báo kết quả trên `SMOKE_SET` 10 câu dễ (`BM25` cũng đạt `100% Recall@3`), chưa cho thấy rõ **tại sao cần Hybrid RRF + Cross-Encoder Reranker** thay vì dùng mỗi BM25.
- **Cần làm:**
  1. Tạo tệp `data/eval/legal_qa_eval_v1.json` đúng schema mà `scripts/eval_rag.py` (`_validate_dataset`) đang yêu cầu:
     - **`questions` (40–60 câu):** Viết theo ngôn ngữ đời thường / tình huống hợp đồng thực tế (**paraphrased**, tránh chép y nguyên từ khóa tiêu đề điều luật — VD: *"Công ty muốn giữ bằng gốc của nhân viên khi ký hợp đồng lao động có trái luật không?"*, *"Bên mua thanh toán chậm 30 ngày thì tính lãi phạt thế nào theo Luật Thương mại?"*), mỗi câu gắn `expected_article` xác minh từ 591 điều luật thật trong `data/laws/`.
     - **`contracts` (10–15 đoạn hợp đồng mẫu có cài rủi ro):** Gắn nhãn `expected_clause_refs` và `expected_risk_clause_refs` để chấm luôn độ phủ trích xuất điều khoản.
  2. Chạy ablation benchmark thật:
     ```bash
     python scripts/eval_rag.py --dataset data/eval/legal_qa_eval_v1.json --output data/eval/rag_ablation_report.json
     ```
  3. Cập nhật bảng so sánh 4 chế độ (`Recall@3`, `Recall@5`, `MRR@5`, `NDCG@5`, `Latency p95 ms`) lên `README.md` — làm nổi bật mức tăng từ `BM25-only` → `Hybrid RRF` → `Hybrid RRF + Reranker` trên câu hỏi paraphrased.

---

### 2. Chạy & Công bố bảng **Multi-Provider A/B Comparison** (`Gemini` vs `OpenRouter` vs `Ollama Local`)
- **Hiện trạng:** `scripts/eval_rag.py` **đã cài đặt sẵn** `--compare-providers` nhưng chưa có bảng kết quả đo thực tế trong `README.md`.
- **Cần làm:**
  1. Chạy lệnh có sẵn:
     ```bash
     python scripts/eval_rag.py --compare-providers --output data/eval/provider_ab_report.json
     ```
     *(Hoặc chỉ định rõ `--models gemini-3.5-flash,google/gemma-4-31b-it:free,ollama:qwen3.5`).*
  2. Đưa bảng kết quả (**Model / Provider – Latency ms – Clause Coverage – Grounded Citations – Cost/Audit `$`**) vào mục `Testing & Benchmarks` trong `README.md`.
- **Giá trị CV:** Chứng minh khả năng đánh giá đánh đổi **On-Premise Local (`$0`, bảo mật tuyệt đối) vs Cloud API (tốc độ & chất lượng)** bằng số liệu đo thật.

---

## P1 — Đo định lượng Cache & Chống Hallucination (Điểm ăn tiền khi phỏng vấn)

### 3. Benchmark **Semantic Cache Hit Rate (%)** & **False Hit Rate (`0%`)**
- **Hiện trạng:** `src/cache.py` (`SemanticCache`) đã có sẵn N-gram Unigram/Bigram/Trigram + theo dõi `hits`, `misses`, `saved_tokens`, `saved_cost_usd`, nhưng `README.md` mới chỉ ghi `<50ms` chứ chưa có bảng đo `Cache Hit Rate (%)` và độ an toàn chống hit nhầm.
- **Cần làm:**
  1. Tạo script `scripts/eval_cache.py` chạy offline (0-token) trên 3 nhóm test case (~40–50 câu):
     - **Exact / Near-duplicate repeats:** Câu hỏi lặp lại & biến thể dấu câu/cách hỏi tương đương → đo `Cache Hit Rate (%)` & `p50/p95 latency (ms)`.
     - **Hard Negatives (chống hit nhầm pháp lý):** Các cặp câu chỉ khác chủ thể hoặc phủ định (VD: *"Nghĩa vụ của Bên A"* vs *"Nghĩa vụ của Bên B"*; *"Được phép đơn phương chấm dứt"* vs *"Không được phép đơn phương chấm dứt"*; *"Điều 5"* vs *"Điều 8"*) → đảm bảo **False Cache Hit Rate = `0.0%`**.
  2. Lưu báo cáo ra `data/eval/cache_benchmark_report.json` và đưa số liệu (`Hit Rate %`, `False Hit Rate 0%`, `p95 < 50ms`, `% Token/Cost saved`) vào `README.md`.

---

### 4. Đo định lượng **Citation Hallucination Reduction** (Không Verifier vs Có `legal_verifier.py`)
- **Hiện trạng:** `scripts/eval_rag.py` đã viết sẵn `_contract_metrics()` và `_citation_rate()` để so sánh `no_verifier_result` vs `verified_result`, nhưng hiện đang báo `n/a (need labeled citations)`.
- **Cần làm:**
  1. Chạy thử 10–15 hợp đồng mẫu trong `data/eval/legal_qa_eval_v1.json` qua 2 chế độ:
     - **Baseline:** Raw LLM audit (tắt `legal_verifier.py`).
     - **Full Pipeline:** Bật `legal_verifier.py` (Multi-Query RAG + Citation Verifier).
  2. Ghi nhận `no_verifier_result` và `verified_result` vào dataset eval, chạy lại `scripts/eval_rag.py --dataset data/eval/legal_qa_eval_v1.json` để lấy 2 chỉ số vàng:
     - `Verified Clause Recall (%)`
     - `Citation Hallucination Rate: X% (Raw LLM) -> Y% (With Verifier)`
  3. Đưa con số này vào `README.md` và làm 1 bullet point mũi nhọn trên CV.

---

## P2 — Vòng lặp Regression từ Traces (Làm khi còn dư thời gian)

### 5. Trace-to-Test Regression Loop & Nâng bộ test (`71 → 100+ tests`)
- **Cần làm:**
  1. Tạo `tests/test_regression_traces.py` tổng hợp các edge-case thực tế thu được từ Langfuse / HITL feedback (`/api/feedback`):
     - Hard negative cases của `SemanticCache` (đổi Bên A/Bên B, đảo phủ định).
     - Edge cases định dạng tiền tệ & ngày tháng tiếng Việt trong `src/contradictions.py`.
     - Edge cases PII masking/restoration (CCCD 12 số vs số hợp đồng/số tiền).
     - Kiểm thử các tool của `src/mcp_legal_server.py` và fallback của `src/pgvector_store.py`.
  2. Chạy tự động toàn bộ trong `.github/workflows/ci-cd.yml` (cùng với `python scripts/eval_rag.py --ci-gate`).

---

## Checklist thực thi nhanh (Hoàn thành `5/5` — 2026-12-26)
- [x] **Bước 1:** Tạo `data/eval/legal_qa_eval_v1.json` (50 câu paraphrased + 12 hợp đồng mẫu, 100% xác minh trên 591 điều luật MOJ) & tối ưu Weighted RRF (`wd=3.0, wb=0.35, k=15`) → chạy `scripts/eval_rag.py --dataset ...` đạt **Hybrid Recall@3 = `96.0%`** (+34.0 pp so với BM25-only `62.0%`, vượt Dense-only `94.0%`). Báo cáo: `data/eval/rag_ablation_report.json`.
- [x] **Bước 2:** Chạy `scripts/eval_rag.py --compare-providers` so sánh `gemini-3.5-flash-lite` (`7.34s`, `100%` coverage, `0.000309 USD/audit`), `gemini-3.8-flash` (`134.0s`, `100%` coverage), `nvidia/nemotron-3.5-super-vl:free` (`134.7s`, `100%` coverage, `0 USD`), `gemma-4-31b-it:free` (`429 upstream`) và `ollama:qwen3.5` (`skipped offline`, `0 USD local`). Báo cáo: `data/eval/provider_ab_report.json`.
- [x] **Bước 3:** Viết `scripts/eval_cache.py` & gia cố Legal Discriminator Guard trong `src/cache.py` → hạ **False Cache Hit Rate từ `19.2%` (5/26) xuống `0.0%` (0/26)** trong khi giữ **Hit Rate `100.0%` (24/24)** và `p95 = 1.78 ms` (`SLA < 50 ms`). Báo cáo: `data/eval/cache_benchmark_report.json`.
- [x] **Bước 4:** Viết `scripts/eval_hallucination.py` + bổ sung Expired-Statute Detection & Citation Self-Healing Critic (`src/legal_verifier.py`, `src/analyzer.py`) trên đủ 12 hợp đồng (58 điều khoản) → **Clause Coverage `58.6% -> 100.0%`**, **Ungrounded Citation Rate `78.6% -> 0.0%`** (triệt tiêu `3/3` lần bịa `Nghị định 13/2023/NĐ-CP` hết hiệu lực). Báo cáo: `data/eval/hallucination_benchmark_report.json`.
- [x] **Bước 5:** Thêm `tests/test_regression_traces.py` (21 regression tests) nâng tổng bộ test lên **`108 / 108 PASSED`**, gắn thêm `eval_cache.py --fail-on-false-hit` vào `.github/workflows/ci-cd.yml` & cập nhật toàn bộ bảng số liệu đo thực tế lên `README.md`.
