import io
import os
import base64
import logging
import httpx
from pypdf import PdfReader
from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

logger = logging.getLogger("securedoc.ingestion")

_IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

_OCR_PROMPT = (
    "Bạn là hệ thống OCR pháp lý chuyên nghiệp. Hãy trích xuất TOÀN BỘ văn bản tiếng Việt "
    "(bao gồm số điều, khoản, bảng biểu Markdown, số tiền, ngày tháng và thông tin các bên) từ tài liệu hợp đồng "
    "hoặc hình ảnh chụp/scan này một cách chính xác tuyệt đối, giữ nguyên cấu trúc các Điều/Khoản. "
    "Chỉ trả về nội dung văn bản đã trích xuất, không thêm lời bình luận."
)


def is_mistral_ocr_enabled() -> bool:
    key = os.getenv("MISTRAL_API_KEY", "").strip()
    return bool(key) and not key.lower().startswith(("your_", "replace_", "changeme"))


def _ocr_with_mistral(file_bytes: bytes, mime_type: str) -> str | None:
    """OCR đám mây độ chính xác cao cho PDF scan/bảng phức tạp qua Mistral OCR API (0MB RAM phụ thuộc)."""
    if not is_mistral_ocr_enabled():
        return None
    api_key = os.getenv("MISTRAL_API_KEY", "").strip()
    b64 = base64.b64encode(file_bytes).decode("ascii")
    data_uri = f"data:{mime_type};base64,{b64}"
    doc_payload = (
        {"type": "document_url", "document_url": data_uri}
        if mime_type == "application/pdf"
        else {"type": "image_url", "image_url": data_uri}
    )
    payload = {
        "model": os.getenv("MISTRAL_OCR_MODEL", "mistral-ocr-latest"),
        "document": doc_payload,
    }
    try:
        with httpx.Client(timeout=httpx.Timeout(90.0, connect=15.0)) as client:
            resp = client.post(
                "https://api.mistral.ai/v1/ocr",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        pages = data.get("pages") or []
        extracted = "\n\n".join(
            f"--- Trang {p.get('index', idx) + 1} ---\n{(p.get('markdown') or '').strip()}"
            for idx, p in enumerate(pages)
            if (p.get("markdown") or "").strip()
        ).strip()
        if extracted:
            logger.info("✅ Mistral OCR trích xuất thành công %d ký tự (%d trang).", len(extracted), len(pages))
            return extracted
    except Exception as exc:
        logger.warning("Mistral OCR không khả dụng (%s), chuyển sang Gemini Vision OCR...", exc)
    return None


def _ocr_with_gemini_vision(file_bytes: bytes, mime_type: str) -> str:
    """Sử dụng Gemini Multimodal Vision để đọc chữ từ ảnh chụp hợp đồng hoặc PDF scan dấu đỏ."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Tài liệu dạng ảnh/PDF scan cần cấu hình GEMINI_API_KEY (hoặc MISTRAL_API_KEY) để chạy OCR tự động.")

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        part = types.Part.from_bytes(data=file_bytes, mime_type=mime_type)
        for model_name in ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=[part, _OCR_PROMPT],
                )
                text = (getattr(resp, "text", None) or "").strip()
                if text:
                    logger.info(f"✅ OCR Gemini Vision ({model_name}) trích xuất thành công {len(text)} ký tự.")
                    return text
            except Exception as model_err:
                logger.warning(f"OCR model {model_name} lỗi ({model_err}), thử model dự phòng...")
        raise ValueError("Gemini Vision OCR không thể đọc được chữ từ tài liệu này.")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Lỗi khi chạy OCR tài liệu scan/ảnh: {e}")


def _run_document_ocr(file_bytes: bytes, mime_type: str) -> str:
    """Ưu tiên Mistral OCR (nếu có MISTRAL_API_KEY) để giữ cấu trúc bảng biểu, dự phòng tự động bằng Gemini Vision."""
    mistral_text = _ocr_with_mistral(file_bytes, mime_type)
    if mistral_text:
        return mistral_text
    return _ocr_with_gemini_vision(file_bytes, mime_type)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Đọc file PDF (tự động chuyển sang Mistral OCR / Gemini Vision OCR nếu là PDF scan hoặc thiếu lớp chữ)."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as e:
        raise ValueError(f"Tệp PDF bị hỏng hoặc không đúng định dạng: {e}")

    if reader.is_encrypted:
        raise ValueError("Tệp PDF đang được bảo vệ bằng mật khẩu. Vui lòng gỡ mật khẩu trước khi tải lên.")

    full_text = ""
    raw_chars = 0
    page_count = max(1, len(reader.pages))
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            raw_chars += len(text)
            full_text += f"\n--- Trang {i+1} ---\n" + text

    # Nếu PDF scan toàn phần hoặc bán phần (trung bình < 25 ký tự/trang trên PDF nhiều trang) -> tự động OCR
    is_scanned = raw_chars < 30 or (page_count >= 2 and (raw_chars / page_count) < 25)
    if is_scanned:
        logger.info("🔍 Phát hiện PDF dạng scan/ảnh (%d ký tự / %d trang), tự động kích hoạt OCR...", raw_chars, page_count)
        return _run_document_ocr(file_bytes, "application/pdf")

    return full_text


def _format_docx_table_markdown(table: Table) -> str:
    """Chuyển bảng Word sang Markdown table sạch, khử lặp ô gộp ngang (merged cells) để AI hiểu chuẩn cột/giá trị."""
    rows_out: list[list[str]] = []
    for row in table.rows:
        cells: list[str] = []
        last_tc = None
        for cell in row.cells:
            if cell._tc is last_tc:
                continue
            last_tc = cell._tc
            val = " ".join(p.text.strip() for p in cell.paragraphs if p.text.strip())
            cells.append(val.replace("|", "\\|"))
        if any(cells):
            rows_out.append(cells)

    if not rows_out:
        return ""

    col_count = max(len(r) for r in rows_out)
    normalized = [r + [""] * (col_count - len(r)) for r in rows_out]
    lines = ["| " + " | ".join(normalized[0]) + " |"]
    if len(normalized) > 1:
        lines.append("| " + " | ".join(["---"] * col_count) + " |")
        for r in normalized[1:]:
            lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Đọc file Word (.docx) giữ ĐÚNG THỨ TỰ gốc giữa đoạn văn và bảng biểu Markdown."""
    try:
        doc = Document(io.BytesIO(file_bytes))
    except Exception as e:
        raise ValueError(f"Tệp Word (.docx) bị hỏng hoặc không đúng định dạng: {e}")

    blocks: list[str] = []
    body = doc.element.body
    if body is not None:
        for child in body.iterchildren():
            if isinstance(child, CT_P):
                txt = Paragraph(child, doc).text.strip()
                if txt:
                    blocks.append(txt)
            elif isinstance(child, CT_Tbl):
                tbl_md = _format_docx_table_markdown(Table(child, doc))
                if tbl_md:
                    blocks.append(tbl_md)
    else:
        for para in doc.paragraphs:
            if para.text.strip():
                blocks.append(para.text.strip())
        for table in doc.tables:
            tbl_md = _format_docx_table_markdown(table)
            if tbl_md:
                blocks.append(tbl_md)

    return "\n\n".join(blocks)


def extract_text(file_obj) -> str:
    """Hàm thông minh: Tự nhận diện đuôi file để đọc PDF, DOCX, TXT, CSV, MD và Ảnh OCR (PNG/JPG/WEBP)."""
    file_bytes = file_obj.read()
    if len(file_bytes) < 20:
        raise ValueError("File này bị rỗng hoặc dung lượng quá nhỏ!")

    file_name = (getattr(file_obj, "name", None) or "").lower()
    if file_name.endswith(".pdf"):
        text = extract_text_from_pdf(file_bytes)
    elif file_name.endswith(".docx"):
        text = extract_text_from_docx(file_bytes)
    elif file_name.endswith((".txt", ".csv", ".md")):
        # Hỗ trợ cả UTF-8-SIG (BOM) và UTF-16 từ Excel Windows
        if file_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
            text = file_bytes.decode("utf-16", errors="ignore")
        else:
            text = file_bytes.decode("utf-8-sig", errors="ignore")
    else:
        matched_mime = next((mime for ext, mime in _IMAGE_MIME_TYPES.items() if file_name.endswith(ext)), None)
        if matched_mime:
            text = _run_document_ocr(file_bytes, matched_mime)
        else:
            raise ValueError("Hệ thống hỗ trợ định dạng .pdf, .docx, .txt, .csv, .md và ảnh hợp đồng (.png, .jpg, .jpeg, .webp)")

    if not text.strip():
        raise ValueError("Không tìm thấy nội dung chữ trong tài liệu này!")

    return text
