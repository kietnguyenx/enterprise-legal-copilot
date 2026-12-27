# SecureDoc AI — Colab Pro A100 Post-Training & On-Premise Optimization Suite

Bộ pipeline huấn luyện **End-to-End ML Engineering** được thiết kế riêng cho **Google Colab Pro (NVIDIA A100 40GB/80GB)** và triển khai suy luận **100% Offline ở hiệu năng tối đa trên laptop RTX 4050 (6 GB VRAM)** hoặc máy chủ On-Premise doanh nghiệp.

---

## Kiến trúc 3 Trụ cột Huấn luyện

| # | Notebook Colab Pro A100 | Base Model | Kỹ thuật huấn luyện | Định dạng đích & Tài nguyên chạy Local |
| :-: | :--- | :--- | :--- | :--- |
| **1** | [`01_train_qwen3_4b_sft_grpo_a100.ipynb`](01_train_qwen3_4b_sft_grpo_a100.ipynb) | `Qwen/Qwen3-4B` | **SFT (`bf16` LoRA) + GRPO (RLVR)** dùng hàm thưởng xác định từ `src/schemas.py` & `src/legal_verifier.py` | **GGUF `Q4_K_M` (~2.6 GB)** chạy Ollama GPU (~3.6 GB VRAM, 65–85 tok/s trên RTX 4050 6GB) |
| **2** | [`02_train_vn_legal_reranker_a100.ipynb`](02_train_vn_legal_reranker_a100.ipynb) | `AITeamVN/Vietnamese_Reranker` | **Hard-Negative Cross-Encoder Fine-Tuning** (mined từ 591 điều luật MOJ) | **ONNX INT8 (~550 MB)** chạy CPU ONNX Runtime (**0 MB VRAM**, ~50–90 ms) |
| **3** | [`03_train_phobert_pii_onnx_a100.ipynb`](03_train_phobert_pii_onnx_a100.ipynb) | `vinai/phobert-base-v2` | **Token Classification NER** (8 nhãn PII + hard O-only guards cho Tòa án/Địa danh/Tiền tệ) | **ONNX INT8 (~110 MB)** chạy CPU ONNX Runtime (**0 MB VRAM**, <30 ms/trang) |

---

## Quy trình chạy nhanh (4 bước)

### Bước 1 — Sinh bộ dữ liệu sạch từ 591 điều luật Bộ Tư pháp (0% lộ đề Eval)
```bash
python training/generate_datasets.py
```
Lệnh này tự động tạo 4 tệp JSONL trong `training/data/` (đã loại trừ 100% câu hỏi thuộc `data/eval/legal_qa_eval_v1.json`):
- `legal_sft_train.jsonl`
- `legal_grpo_prompts.jsonl`
- `reranker_hard_negatives.jsonl`
- `pii_ner_vn_legal.jsonl`

### Bước 2 — Mở lần lượt 3 Notebook trên Google Colab Pro (chọn Runtime → A100 GPU)
1. Upload hoặc `git clone` repo `enterprise-legal-copilot` trực tiếp trong cell đầu của từng Notebook.
2. Điền `HF_TOKEN` (Hugging Face Write Token) để tự động đẩy trọng số **LoRA / GGUF / ONNX INT8** lên Hugging Face Hub.
3. Chạy tuần tự từ trên xuống dưới — mỗi notebook tự in bảng **Benchmark Trước vs Sau Fine-Tune**.

### Bước 3 — Triển khai 100% Offline trên Laptop RTX 4050 (6 GB VRAM) hoặc Server On-Premise
```bash
# Kéo thẳng model Qwen3-4B GGUF bạn vừa train từ Hugging Face vào Ollama
ollama run hf.co/<your-hf-username>/securedoc-vn-legal-qwen3-4b-gguf:Q4_K_M

# Hoặc khởi chạy toàn bộ cụm doanh nghiệp 1 lệnh bằng Docker Compose (FastAPI + pgvector + Ollama)
docker compose up -d
```
