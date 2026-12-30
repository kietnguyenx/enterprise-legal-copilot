# SecureDoc AI — Colab Pro Post-Training Suite (V2: MOJ 591 + Real Labeled Vietnamese Datasets)

Bộ pipeline huấn luyện **End-to-End ML Engineering (V2)** tối ưu chạy mượt trên **Google Colab Pro (GPU L4 24GB / A100 40–80GB / G4 96GB)** và triển khai suy luận **100% Offline ở hiệu năng đỉnh trên laptop RTX 4050 (6 GB VRAM)** hoặc máy chủ On-Premise doanh nghiệp.

---

## Kiến trúc 3 Trụ cột Huấn luyện V2 (MOJ + Real Vietnamese Datasets)

| # | Notebook Colab Pro | GPU Khuyên dùng | Base Model | Tập dữ liệu V2 (0% lộ đề Eval) & Kỹ thuật | Đầu ra lưu Google Drive & Local (RTX 4050 6 GB) |
| :-: | :--- | :---: | :--- | :--- | :--- |
| **1** | [`01_train_qwen3_5_4b_sft_grpo_a100.ipynb`](01_train_qwen3_5_4b_sft_grpo_a100.ipynb) | **A100 / G4** *(hoặc **L4** 24GB)* | `Qwen/Qwen3.5-4B` | **EXTREME V2:** `bf16` **RSLoRA `r=64`** + **Assistant-Only Loss Masking** + **NEFTune (`5.0`)** + **6-Reward GRPO RLVR** trên **~6.000 mẫu** (`MOJ 591` + `duyet/vietnamese-legal-instruct` `vbpl.vn` + `thangvip` 2024–2025 + `NamSyntax RAG`), benchmark held-out **VLSP 2025 Legal MCQ** | **Dual GGUF (`Q5_K_M` ~3.2 GB & `Q4_K_M` ~2.7 GB)** → `MyDrive/SecureDoc-AI-Models/qwen3_5_4b_extreme_v2_gguf` *(full 100% GPU ~55–85 tok/s)* |
| **2** | [`02_train_vn_legal_reranker_a100.ipynb`](02_train_vn_legal_reranker_a100.ipynb) | **L4** *(24GB)* | `AITeamVN/Vietnamese_Reranker` | **Listwise `LambdaLoss` (NDCG)** trên **MOJ 591 (6 Hard Negs Dense+BM25) + 4.000 nhóm gán nhãn thật từ `hoailebads/VLSP-Legal-Reranker-Train` (Zalo AI + VLSP)** + `CrossEncoderRerankingEvaluator` | **ONNX INT8 `per_channel=True`** → `MyDrive/SecureDoc-AI-Models/vn_legal_reranker_v2_onnx_int8` (**0 MB VRAM**, `max_length=768`) |
| **3** | [`03_train_phobert_pii_onnx_a100.ipynb`](03_train_phobert_pii_onnx_a100.ipynb) | **L4** *(24GB)* hoặc **T4** | `NlpHUST/ner-vietnamese-electra-base` | **10-Class Legal PII NER (512 tok)** trên **Unseen-Entity Legal PII + 724 câu bẫy + `unimelb-nlp/wikiann` (`vi`) + `ai4privacy/pii-masking-openpii-1.5m` (`vi`)** | **ONNX INT8 `per_channel=True` (~110 MB)** → `MyDrive/SecureDoc-AI-Models/vn_legal_pii_v2_onnx_int8` (**0 MB VRAM**, <20 ms/câu) |

---

## Quy trình chạy V2 (3 bước)

1. Mở trực tiếp từng Notebook từ GitHub trên Colab Pro (mặc định dùng **GPU L4** cho cả 3 notebook, gắn kết **Google Drive** trước ở thanh thư mục bên trái):
   - **NB1 V2 (`Qwen3.5-4B` RAG-SFT + 5-Reward GRPO):** https://colab.research.google.com/github/kietnguyenx/enterprise-legal-copilot/blob/main/training/01_train_qwen3_5_4b_sft_grpo_a100.ipynb
   - **NB2 V2 (`VN Legal Reranker` MOJ + Zalo/VLSP):** https://colab.research.google.com/github/kietnguyenx/enterprise-legal-copilot/blob/main/training/02_train_vn_legal_reranker_a100.ipynb
   - **NB3 V2 (`VN Legal ELECTRA PII NER` Legal + WikiANN + ai4privacy `vi`):** https://colab.research.google.com/github/kietnguyenx/enterprise-legal-copilot/blob/main/training/03_train_phobert_pii_onnx_a100.ipynb
2. Bấm **Thời gian chạy → Chạy tất cả**: mỗi notebook tự lưu bản **V2** vào thư mục `*_v2_*` riêng trên Google Drive (không ghi đè bản V1) và tự đẩy lên **Hugging Face Hub** nếu có gắn Secret `HF_TOKEN`.
3. Kéo về chạy **100% Offline trên RTX 4050 6 GB**:
```bash
ollama run hf.co/ryannguyenx-26/securedoc-vn-legal-qwen3.5-4b-gguf:Q5_K_M
```
