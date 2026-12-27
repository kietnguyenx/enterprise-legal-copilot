# SecureDoc AI — Colab Pro A100/G4 Post-Training & On-Premise Optimization Suite

Bộ pipeline huấn luyện **End-to-End ML Engineering** được thiết kế cho **Google Colab Pro (NVIDIA A100 40GB/80GB, G4 Blackwell 96GB, L4 24GB)** và triển khai suy luận **100% Offline ở hiệu năng đỉnh trên laptop RTX 4050 (6 GB VRAM)** hoặc máy chủ On-Premise doanh nghiệp (8 GB+ VRAM).

---

## Kiến trúc 3 Trụ cột Huấn luyện & GPU Khuyên dùng

| # | Notebook Colab Pro | GPU Khuyên dùng | Base Model | Kỹ thuật huấn luyện | Định dạng đích & Tài nguyên chạy Local |
| :-: | :--- | :---: | :--- | :--- | :--- |
| **1** | [`01_train_qwen3_8b_sft_grpo_a100.ipynb`](01_train_qwen3_8b_sft_grpo_a100.ipynb) | **A100** *(hoặc G4)* | `Qwen/Qwen3-8B` | **SFT (`bf16` LoRA `r=32`) + GRPO (RLVR)** với 4 hàm thưởng xác định từ `src/schemas.py` & `src/legal_verifier.py` | **Dual GGUF:** `Q3_K_M` (~4.0 GB — full GPU ~40–50 tok/s trên RTX 4050 6 GB) & `Q4_K_M` (~5.0 GB — chuẩn server 8 GB+ / Hugging Face) |
| **2** | [`02_train_vn_legal_reranker_a100.ipynb`](02_train_vn_legal_reranker_a100.ipynb) | **L4** *(tiết kiệm 3–4× CU)* | `AITeamVN/Vietnamese_Reranker` | **Hard-Negative Cross-Encoder Fine-Tuning** (1.182 cặp đào từ 591 điều luật MOJ) | **ONNX INT8 (~550 MB)** chạy CPU ONNX Runtime (**0 MB VRAM**, ~50–90 ms) |
| **3** | [`03_train_phobert_pii_onnx_a100.ipynb`](03_train_phobert_pii_onnx_a100.ipynb) | **L4** *(tiết kiệm 3–4× CU)* | `vinai/phobert-base-v2` | **Token Classification NER** (8 nhãn PII + hard O-only guards cho Tòa án/Địa danh/Tiền tệ) | **ONNX INT8 (~110 MB)** chạy CPU ONNX Runtime (**0 MB VRAM**, <30 ms/trang) |

---

## Quy trình chạy nhanh (3 bước)

### Bước 1 — Tạo Hugging Face Write Token & gắn Secret trên Google Colab
1. Tạo **Write Token** tại `https://huggingface.co/settings/tokens`.
2. Trên giao diện Google Colab, bấm biểu tượng **Chìa khóa (Secrets)** ở thanh công cụ bên trái → Thêm bí mật tên **`HF_TOKEN`** → Bật quyền truy cập sổ tay (*Notebook access*).
3. Mở trực tiếp từng Notebook từ GitHub trên Colab:
   - NB1 (`Qwen3-8B SFT + GRPO`): `https://colab.research.google.com/github/kietnguyenx/enterprise-legal-copilot/blob/main/training/01_train_qwen3_8b_sft_grpo_a100.ipynb`
   - NB2 (`VN Legal Reranker ONNX`): `https://colab.research.google.com/github/kietnguyenx/enterprise-legal-copilot/blob/main/training/02_train_vn_legal_reranker_a100.ipynb`
   - NB3 (`PhoBERT PII NER ONNX`): `https://colab.research.google.com/github/kietnguyenx/enterprise-legal-copilot/blob/main/training/03_train_phobert_pii_onnx_a100.ipynb`

### Bước 2 — Chạy tự động trên Colab Pro
- Chọn **Runtime → Change runtime type**: chọn **GPU A100** cho NB1 và **GPU L4** cho NB2 & NB3.
- Bấm **Runtime → Run all**:
  - Cell 1 tự `git clone` repo mới nhất và chạy `python training/generate_datasets.py` để sinh **3.695 mẫu dữ liệu sạch (0% lộ đề Eval)** từ 591 điều luật Bộ Tư pháp (`data/laws/`).
  - Các cell tiếp theo tự train, tự chạy **Benchmark Trước vs Sau**, tự export **GGUF / ONNX INT8**, và tự đẩy lên **Hugging Face Hub** kèm Model Card hoàn chỉnh.

### Bước 3 — Cắm thẳng vào SecureDoc AI trên Laptop RTX 4050 (6 GB VRAM)
```bash
# 1. Kéo bản Q3_K_M (~4.0 GB, full 100% GPU RTX 4050 6GB) từ Hugging Face về Ollama
ollama run hf.co/ryannguyenx-26/securedoc-vn-legal-qwen3-8b-gguf:Q3_K_M

# 2. Cấu hình trong .env để mục Local On-Prem trên SecureDoc AI tự chạy model bạn vừa train:
# OLLAMA_MODEL=hf.co/ryannguyenx-26/securedoc-vn-legal-qwen3-8b-gguf:Q3_K_M

# Hoặc khởi chạy toàn bộ cụm doanh nghiệp 1 lệnh bằng Docker Compose (FastAPI + pgvector + Ollama)
docker compose up -d
```
