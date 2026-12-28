# SecureDoc AI — Colab Pro A100/L4 Post-Training & On-Premise Optimization Suite

Bộ pipeline huấn luyện **End-to-End ML Engineering** được thiết kế cho **Google Colab Pro (NVIDIA A100 40GB/80GB, G4 Blackwell 96GB, L4 24GB)** và triển khai suy luận **100% Offline ở hiệu năng đỉnh trên laptop RTX 4050 (6 GB VRAM)** hoặc máy chủ On-Premise doanh nghiệp.

---

## Kiến trúc 3 Trụ cột Huấn luyện & GPU Khuyên dùng

| # | Notebook Colab Pro | GPU Khuyên dùng | Base Model | Kỹ thuật huấn luyện | Định dạng đích & Tài nguyên chạy Local |
| :-: | :--- | :---: | :--- | :--- | :--- |
| **1** | [`01_train_qwen3_5_4b_sft_grpo_a100.ipynb`](01_train_qwen3_5_4b_sft_grpo_a100.ipynb) | **A100** *(hoặc L4 / G4)* | `Qwen/Qwen3.5-4B` | **SFT (`bf16` LoRA `r=32`) + GRPO (RLVR)** với 4 hàm thưởng xác định từ `src/schemas.py` & `src/legal_verifier.py` | **Dual GGUF:** `Q5_K_M` (~3.2 GB — độ chính xác cao nhất, full GPU trên RTX 4050 6 GB) & `Q4_K_M` (~2.7 GB — tốc độ cao nhất 65–85 tok/s, ngữ cảnh dài 16K+) |
| **2** | [`02_train_vn_legal_reranker_a100.ipynb`](02_train_vn_legal_reranker_a100.ipynb) | **L4** *(tiết kiệm 3–4× CU)* | `AITeamVN/Vietnamese_Reranker` | **Listwise `LambdaLoss` (NDCG)** + **6 Hard Negatives đa nguồn** (Dense Cosine `.vector_cache.npz` + BM25, 4 phong cách query) + `CrossEncoderRerankingEvaluator` | **ONNX INT8 `per_channel=True` (~550 MB)** chạy CPU ONNX Runtime (**0 MB VRAM**, `max_length=768`, benchmark 3 chiều + tự lưu Google Drive) |
| **3** | [`03_train_phobert_pii_onnx_a100.ipynb`](03_train_phobert_pii_onnx_a100.ipynb) | **L4** *(tiết kiệm 3–4× CU)* | `NlpHUST/ner-vietnamese-electra-base` | **10-Class Legal PII NER (`PERSON/ORG/ADDR/TAX/ID/PHONE/BANK/EMAIL/PASSPORT/DOB`, 512 tokens, transfer từ VLSP NER)** + **Unseen-Entity Val Split** (4.174 mẫu & 724 câu bẫy Tòa án/Tiền tệ/Luật) | **ONNX INT8 `per_channel=True` (~110 MB)** chạy CPU ONNX Runtime (**0 MB VRAM**, <20 ms/câu, 0% FP trap benchmark + tự lưu Google Drive) |

---

## Quy trình chạy nhanh (3 bước)

### Bước 1 — Tạo Hugging Face Write Token & gắn Secret trên Google Colab
1. Tạo **Write Token** tại `https://huggingface.co/settings/tokens`.
2. Trên giao diện Google Colab, bấm biểu tượng **Chìa khóa (Secrets)** ở thanh công cụ bên trái → Thêm bí mật tên **`HF_TOKEN`** → Bật quyền truy cập sổ tay (*Notebook access*).
3. Mở trực tiếp từng Notebook từ GitHub trên Colab:
   - NB1 (`Qwen3.5-4B SFT + GRPO`): `https://colab.research.google.com/github/kietnguyenx/enterprise-legal-copilot/blob/main/training/01_train_qwen3_5_4b_sft_grpo_a100.ipynb`
   - NB2 (`VN Legal Reranker ONNX`): `https://colab.research.google.com/github/kietnguyenx/enterprise-legal-copilot/blob/main/training/02_train_vn_legal_reranker_a100.ipynb`
   - NB3 (`PhoBERT PII NER ONNX`): `https://colab.research.google.com/github/kietnguyenx/enterprise-legal-copilot/blob/main/training/03_train_phobert_pii_onnx_a100.ipynb`

### Bước 2 — Chạy tự động trên Colab Pro
- Chọn **Runtime → Change runtime type**: chọn **GPU A100** (hoặc **L4**) cho NB1 và **GPU L4** cho NB2 & NB3.
- Bấm **Runtime → Run all**:
  - Cell 1 tự `git clone` repo mới nhất và chạy `python training/generate_datasets.py` để sinh **3.695 mẫu dữ liệu sạch (0% lộ đề Eval)** từ 591 điều luật Bộ Tư pháp (`data/laws/`).
  - Các cell tiếp theo tự train (`bf16` LoRA chuẩn khuyến nghị Unsloth cho Qwen3.5), chạy **Smoke Test / Benchmark Trước vs Sau**, export **Dual GGUF (`Q4_K_M` + `Q5_K_M`) / ONNX INT8**, và tự đẩy lên **Hugging Face Hub** kèm Model Card hoàn chỉnh.

### Bước 3 — Cắm thẳng vào SecureDoc AI trên Laptop RTX 4050 (6 GB VRAM)
```bash
# Bản Q5_K_M (~3.2 GB — nét nhất, khuyến nghị cho RTX 4050 6GB):
ollama run hf.co/ryannguyenx-26/securedoc-vn-legal-qwen3.5-4b-gguf:Q5_K_M

# Hoặc bản Q4_K_M (~2.7 GB — nhanh nhất & dư nhiều VRAM nhất cho hợp đồng dài):
ollama run hf.co/ryannguyenx-26/securedoc-vn-legal-qwen3.5-4b-gguf:Q4_K_M

# Cấu hình trong .env để mục Local On-Prem trên SecureDoc AI tự chạy model bạn vừa train:
# OLLAMA_MODEL=hf.co/ryannguyenx-26/securedoc-vn-legal-qwen3.5-4b-gguf:Q5_K_M

# Hoặc khởi chạy toàn bộ cụm doanh nghiệp 1 lệnh bằng Docker Compose (FastAPI + pgvector + Ollama)
docker compose up -d
```
