# Danh mục Văn bản Quy phạm Pháp luật Trung ương đã Kiểm duyệt (Cổng Quốc gia Bộ Tư pháp — `vbpl.vn`)

Toàn bộ kho luật trong `data/laws/` được nạp **duy nhất và trực tiếp** từ **Cơ sở dữ liệu quốc gia về văn bản pháp luật Trung ương của Bộ Tư pháp** (`https://vbpl.vn` & cổng API biên tập `https://vbpl-bientap-gateway.moj.gov.vn/api/qtdc/public/doc/{id}`) thông qua script tái lập `scripts/build_legal_corpus.py`.

## Quy tắc Kiểm định Bắt buộc (Hard Governance Gates)
1. **Cơ quan ban hành Trung ương:** Chỉ nhận văn bản của **Quốc hội** và **Chính phủ** (không dùng nguồn cộng đồng hay trang thứ ba).
2. **Đã hoàn tất kiểm duyệt Bộ Tư pháp:** Bắt buộc `reviewed == True` (`reviewStatus` thuộc `RV_DONE` hoặc `FPT_RV_DONE`). Tự động từ chối mọi bản ghi chưa duyệt xong (`OP_INPR` / `INITIAL`).
3. **Còn hiệu lực thi hành:** Tự động loại bỏ mọi văn bản có trạng thái `Hết hiệu lực toàn bộ` hoặc `Ngưng hiệu lực`.

## 1. Các văn bản Trung ương đã kiểm duyệt được nạp vào `data/laws/`

| VBPL ID | Số hiệu | Tên văn bản | Cơ quan | Kiểm duyệt Bộ Tư pháp | Tình trạng hiệu lực | Tệp đích |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| `95942` | `91/2015/QH13` | Bộ luật Dân sự 2015 | Quốc hội | `True` (`RV_DONE`) | Còn hiệu lực | `vietnam_civil_code_2015.json` |
| `26117` | `36/2005/QH11` | Luật Thương mại 2005 *(các chương hợp đồng & chế tài đang áp dụng)* | Quốc hội | `True` (`RV_DONE`) | Hết hiệu lực một phần | `vietnam_commercial_law_2005.json` |
| `139264` | `45/2019/QH14` | Bộ luật Lao động 2019 | Quốc hội | `True` (`RV_DONE`) | Hết hiệu lực một phần | `vietnam_labor_code_2019.json` |
| `142881` | `59/2020/QH14` | Luật Doanh nghiệp 2020 | Quốc hội | `True` (`RV_DONE`) | Hết hiệu lực một phần | `vietnam_enterprise_law.json` |
| `179095` | `76/2025/QH15` | Luật sửa đổi, bổ sung một số điều của Luật Doanh nghiệp 2025 | Quốc hội | `True` (`RV_DONE`) | Còn hiệu lực | `vietnam_enterprise_law.json` |
| `179252` | `91/2025/QH15` | Luật Bảo vệ dữ liệu cá nhân 2025 | Quốc hội | `True` (`FPT_RV_DONE`) | Còn hiệu lực | `vietnam_personal_data_law.json` |
| `187276` | `356/2025/NĐ-CP` | Nghị định quy định chi tiết Luật Bảo vệ dữ liệu cá nhân | Chính phủ | `True` (`FPT_RV_DONE`) | Còn hiệu lực | `vietnam_personal_data_law.json` |
| `16748` | `50/2005/QH11` | Luật Sở hữu trí tuệ 2005 | Quốc hội | `True` (`RV_DONE`) | Hết hiệu lực một phần | `vietnam_ip_law.json` |
| `187492` | `131/2025/QH15` | Luật sửa đổi, bổ sung một số điều của Luật Sở hữu trí tuệ 2025 | Quốc hội | `True` (`RV_DONE`) | Còn hiệu lực | `vietnam_ip_law.json` |

## 2. Các văn bản đã bị loại trừ qua rà soát hiệu lực & kiểm duyệt

| VBPL ID | Số hiệu | Lý do loại trừ chính thức trên cổng Bộ Tư pháp |
| :---: | :--- | :--- |
| `161106` | `13/2023/NĐ-CP` | **`Hết hiệu lực toàn bộ`** (đã được thay thế bởi Luật Bảo vệ dữ liệu cá nhân `91/2025/QH15` và Nghị định `356/2025/NĐ-CP`). |
| `157722` | `07/2022/QH15` | Bản ghi trên cổng đang ở trạng thái **`reviewed = False` (`OP_INPR` — đang xử lý biên tập)**, chưa đóng dấu `RV_DONE`. |
| — | Nguồn `wikisource.org` | Loại bỏ 100% vì là kho cộng đồng, không phải cơ sở dữ liệu pháp luật chính thống của cơ quan Trung ương Nhà nước. |
