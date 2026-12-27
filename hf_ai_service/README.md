---
title: SecureDoc AI Vietnamese NLP Service
emoji: ⚖️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# SecureDoc AI — Vietnamese NLP Microservice (Hugging Face Spaces)

Microservice độc lập tối ưu cho gói **Hugging Face Spaces CPU Basic (16 GB RAM miễn phí, Docker SDK, cổng 7860)**, cung cấp 2 năng lực AI chuyên biệt tiếng Việt cho **SecureDoc AI**:

1. **Vietnamese Cross-Encoder Reranker (`POST /rerank`)**: Mặc định dùng `AITeamVN/Vietnamese_Reranker` để xếp hạng lại các điều luật ứng viên sau bước Hybrid BM25 + Vector RRF.
2. **Vietnamese PII NER (`POST /ner`)**: Mặc định dùng `NlpHUST/ner-vietnamese-electra-base` để nhận diện thực thể tên người (`PERSON`), tổ chức (`ORG`), địa điểm (`LOC`) không có nhãn neo trong hợp đồng.
3. **Health Check (`GET /health`)**: Luôn công khai (không cần token) và dùng cơ chế **Lazy Loading** để container vượt qua kiểm tra khởi động của Hugging Face Spaces ngay lập tức.

---

## Hướng dẫn triển khai thủ công lên Hugging Face Spaces (5 phút)

### Bước 1: Tạo Hugging Face Space mới
1. Truy cập [https://huggingface.co/new-space](https://huggingface.co/new-space).
2. Điền tên Space (ví dụ: `securedoc-vn-nlp`), chọn:
   - **License**: `mit` (hoặc tùy chọn)
   - **Space SDK**: **Docker** -> chọn template **Blank**
   - **Space hardware**: **CPU basic · 2 vCPU · 16 GB · Free**
   - **Visibility**: `Public` (hoặc `Private` nếu bạn muốn gọi kèm HF Token)

### Bước 2: Tải thư mục `hf_ai_service/` lên Space
Upload (hoặc `git push`) toàn bộ 4 tệp trong thư mục `hf_ai_service/` vào **thư mục gốc (root)** của Space repository:
- `app.py`
- `Dockerfile`
- `requirements.txt`
- `README.md`

### Bước 3: Cấu hình Secret & Variables trên Space
Vào **Space -> Settings -> Variables and secrets**:
- Thêm **Secret** (khuyến nghị mạnh để bảo vệ endpoint `/rerank` và `/ner`):
  - `HF_SPACE_API_TOKEN`: một chuỗi ngẫu nhiên dài (ví dụ tạo bằng `openssl rand -hex 32`).
- Thêm **Variables** (tùy chọn — bỏ qua sẽ dùng mặc định):
  - `RERANKER_MODEL`: `AITeamVN/Vietnamese_Reranker`
  - `NER_MODEL`: `NlpHUST/ner-vietnamese-electra-base`
  - `PRELOAD_MODELS`: `false` (đặt `true` nếu muốn tải sẵn model khi container khởi động)

### Bước 4: Kiểm tra Space sau khi build
Chờ trạng thái Space chuyển sang **Running**, sau đó kiểm tra endpoint `/health`:

```bash
curl https://<ten-user>-<ten-space>.hf.space/health
```

Kết quả mong đợi:
```json
{
  "status": "ok",
  "reranker_model": "AITeamVN/Vietnamese_Reranker",
  "ner_model": "NlpHUST/ner-vietnamese-electra-base",
  "reranker_loaded": false,
  "ner_loaded": false
}
```

Kiểm thử nhanh `/rerank` và `/ner` (thay `<TOKEN>` bằng `HF_SPACE_API_TOKEN`):
```bash
curl -X POST https://<ten-user>-<ten-space>.hf.space/rerank \
  -H "Authorization: Bearer <TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"query":"Mức phạt vi phạm hợp đồng thương mại tối đa","documents":["Điều 301: Mức phạt không quá 8%.","Điều 1: Phạm vi điều chỉnh."]}'

curl -X POST https://<ten-user>-<ten-space>.hf.space/ner \
  -H "Authorization: Bearer <TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"text":"Ông Nguyễn Văn Minh đại diện Công ty TNHH An Phát tại Hà Nội.","min_score":0.75}'
```

### Bước 5: Kết nối SecureDoc AI trên Render
Vào **Render Dashboard -> Service SecureDoc AI -> Environment**, thêm 4 biến sau rồi **Save Changes**:

```env
HF_AI_SERVICE_URL=https://<ten-user>-<ten-space>.hf.space
HF_AI_SERVICE_TOKEN=<trùng với HF_SPACE_API_TOKEN>
HF_RERANKER_ENABLED=true
HF_PII_NER_ENABLED=true
```

> **Lưu ý về Cold Start & Fallback:** Khi gọi lần đầu sau khi Space ngủ đông, model sẽ tự tải trong vài giây; nếu Space đang khởi động lại hoặc quá timeout, SecureDoc AI sẽ tự động fallback mượt mà về Hybrid BM25 + Vector RRF và Regex PII Vault nội bộ mà không làm gián đoạn người dùng.
