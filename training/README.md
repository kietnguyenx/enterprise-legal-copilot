# SecureDoc AI — FINAL BOSS V4 Post-Training Suite (Kaggle & Colab Pro Auto-Adaptive)

Bộ pipeline huấn luyện **End-to-End ML Engineering V4** tự động nhận diện và tối ưu cho cả **Kaggle (`GPU T4 x2` + Save & Run All tắt máy xuyên đêm)** lẫn **Google Colab Pro (`A100 / G4 / L4`)**, triển khai suy luận **100% Offline ở hiệu năng đỉnh trên laptop RTX 4050 (6 GB VRAM)** hoặc máy chủ On-Premise doanh nghiệp.

---

## Kiến trúc 3 Trụ cột Huấn luyện FINAL BOSS V4

| # | Notebook | GPU Khuyên dùng | Base Model | Đột phá Kiến trúc V4 (0% lộ đề Eval) | Đầu ra (`Kaggle /working` / `Drive` / HF Hub) |
| :-: | :--- | :---: | :--- | :--- | :--- |
| **1** | [`01_train_qwen3_5_4b_sft_grpo_a100.ipynb`](01_train_qwen3_5_4b_sft_grpo_a100.ipynb) | **Colab Pro `L4 / A100`** *(hoặc Kaggle `T4 x2`)* | `Qwen/Qwen3.5-4B` | **Hybrid Dual-Mode `Thinking-GRPO (RLVR)`:** Cold-Start Legal CoT `<think>` + Fast Direct Mode + MCQ 1-letter discipline + **7-Reward Task-Aware GRPO** (`reward_thinking_quality` + `reward_context_faithfulness`) + **Vietnamese Legal `llama-imatrix` calibrated GGUF** | **`qwen3_5_4b_v4_thinking_gguf`** (`Q6_K`, `Q5_K_M`, `Q4_K_M` + `Modelfile.fast` & `Modelfile.thinking`, `100% GPU` trên RTX 4050) |
| **2** | [`02_train_vn_legal_reranker_a100.ipynb`](02_train_vn_legal_reranker_a100.ipynb) | **Kaggle `T4 x2`** *(hoặc Colab `L4`)* | `AITeamVN/Vietnamese_Reranker` | **2-Round Iterative Hard-Negative Mining + Teacher Soft-Label Margin Distillation (`BAAI/bge-reranker-v2-m3`)** + **Selective Mixed-Precision ONNX INT8** (giữ FP32 cho Layer 0, Layer 23 & Classifier Head → xóa lỗi sụt `R@3`) | **`vn_legal_reranker_v4_onnx_int8`** (`0 MB VRAM` CPU via Rust `tokenizers` + `onnxruntime`) |
| **3** | [`03_train_phobert_pii_onnx_a100.ipynb`](03_train_phobert_pii_onnx_a100.ipynb) | **Kaggle `T4 x2`** *(~25–35 phút)* hoặc **Colab `L4`** | `NlpHUST/ner-vietnamese-electra-base` | **OCR/Scan Noise-Robust 10-Class PII NER:** Clean + OCR-corrupted Legal PII (mất dấu, ALL-CAPS, lỗi scan) + `WikiANN vi` + `ai4privacy vi` + mở rộng bẫy cơ quan nhà nước + **Selective ONNX INT8** (FP32 head) + **Dual Clean vs Noisy-OCR Eval** | **`vn_legal_pii_v4_onnx_int8`** (`0 MB VRAM` CPU, `~49 ms`, Clean & Noisy OCR F1) |

---

## Quy trình chạy V4 (An toàn 100% trên cả Kaggle & Colab Pro)

1. **Colab Pro (khuyên dùng cho NB1 V4 để mở khóa full `LORA_R=64/128`, `200–260` Thinking-GRPO steps & `llama-imatrix`):**
   - **NB1 V4 (`Hybrid Thinking-GRPO`):** https://colab.research.google.com/github/kietnguyenx/enterprise-legal-copilot/blob/main/training/01_train_qwen3_5_4b_sft_grpo_a100.ipynb
   - **NB2 V4 (`Hard-Negative + Distill Reranker`):** https://colab.research.google.com/github/kietnguyenx/enterprise-legal-copilot/blob/main/training/02_train_vn_legal_reranker_a100.ipynb
   - **NB3 V4 (`OCR-Robust PII NER`):** https://colab.research.google.com/github/kietnguyenx/enterprise-legal-copilot/blob/main/training/03_train_phobert_pii_onnx_a100.ipynb
2. **Kaggle (chạy treo tắt máy xuyên đêm miễn phí — đặc biệt mượt cho NB2 V4 & NB3 V4):**
   - Chọn **Accelerator: `GPU T4 x2`** (KHÔNG chọn P100), bật **`Internet: ON`**, gắn Secret **`HF_TOKEN`** (Write token), rồi bấm **Save Version → Save & Run All**.
   - Cả 3 notebook đều bọc `try/except` 100% ở bước đẩy Hugging Face nên **không bao giờ rớt commit nếu lỗi token** — toàn bộ file đầu ra vẫn được giữ nguyên trong `/kaggle/working/*_v4_*`.
