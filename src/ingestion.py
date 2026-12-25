import io
import os
import base64
import hashlib
import logging
import threading
from collections import OrderedDict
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

# Bộ đệm SHA-256 cho kết quả trích xuất & OCR (tải lại cùng 1 ảnh/PDF/DOCX phản hồi <1ms, không gọi lại OCR)
_EXTRACT_CACHE: "OrderedDict[str, str]" = OrderedDict()
_EXTRACT_CACHE_LOCK = threading.Lock()
_EXTRACT_CACHE_MAX = 128

_OCR_MAX_IMAGE_EDGE = 1600
_OCR_FAST_MODELS = ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash")
_OCR_CLIENT_CACHE: dict[str, object] = {}


def _get_ocr_gemini_client(api_key: str):
    """Client Gemini keep-alive riêng cho OCR với timeout 12s để tránh treo 28-60s khi 1 shard Google bị nghẽn."""
    cached = _OCR_CLIENT_CACHE.get(api_key)
    if cached is not None:
        return cached
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=12000))
    _OCR_CLIENT_CACHE[api_key] = client
    return client

_OCR_PROMPT = (
    "Trích xuất TOÀN BỘ văn bản tiếng Việt trong ảnh/tài liệu này chính xác nguyên văn "
    "(giữ nguyên số Điều/Khoản, bảng biểu dạng Markdown, số tiền, ngày tháng và tên các bên). "
    "Chỉ trả về văn bản trích xuất, không bình luận."
)


def is_mistral_ocr_enabled() -> bool:
    key = os.getenv("MISTRAL_API_KEY", "").strip()
    return bool(key) and not key.lower().startswith(("your_", "replace_", "changeme"))


def _optimize_image_for_ocr(file_bytes: bytes, mime_type: str) -> tuple[bytes, str]:
    """
    Tối ưu ảnh chụp/scan độ phân giải cao trước khi gửi OCR:
    - Tự xoay đúng chiều theo EXIF (ảnh chụp điện thoại).
    - Thu gọn cạnh dài nhất về <= 1600px (giữ sắc nét chữ tiếng Việt) và nén JPEG 86% nếu nhẹ hơn bản gốc.
    Giảm dung lượng truyền tải 5-20 lần và cắt mạnh thời gian OCR Vision.
    """
    if mime_type == "application/pdf":
        return file_bytes, mime_type
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return file_bytes, mime_type

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            w, h = img.size
            needs_resize = max(w, h) > _OCR_MAX_IMAGE_EDGE
            if not needs_resize and len(file_bytes) <= 260_000:
                return file_bytes, mime_type

            if needs_resize:
                scale = _OCR_MAX_IMAGE_EDGE / float(max(w, h))
                new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                img = img.resize(new_size, Image.Resampling.LANCZOS)

            if img.mode in ("RGBA", "LA", "P"):
                bg = Image.new("RGB", img.size, (255, 255, 255))
                alpha_img = img.convert("RGBA")
                bg.paste(alpha_img, mask=alpha_img.split()[-1])
                img = bg
            elif img.mode != "RGB":
                img = img.convert("RGB")

            out = io.BytesIO()
            img.save(out, format="JPEG", quality=86, optimize=True)
            compressed = out.getvalue()
            if needs_resize or len(compressed) < len(file_bytes):
                return compressed, "image/jpeg"
    except Exception as exc:
        logger.debug("Bỏ qua nén ảnh trước OCR (%s), dùng ảnh gốc.", exc)
    return file_bytes, mime_type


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
        with httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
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
    """Sử dụng Gemini Vision tốc độ cao (thinking_level='minimal', keep-alive pool) để OCR ảnh/PDF scan trong ~1-2s."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Tài liệu dạng ảnh/PDF scan cần cấu hình GEMINI_API_KEY (hoặc MISTRAL_API_KEY) để chạy OCR tự động.")

    try:
        from google.genai import types
        from src.llm.gemini_provider import _build_gen_config, _is_thinking_config_error

        client = _get_ocr_gemini_client(api_key)
        part = types.Part.from_bytes(data=file_bytes, mime_type=mime_type)
        for model_name in _OCR_FAST_MODELS:
            try:
                cfg = _build_gen_config(model_candidate=model_name, json_mode=False)
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=[part, _OCR_PROMPT],
                        config=cfg,
                    )
                except Exception as cfg_err:
                    if _is_thinking_config_error(cfg_err):
                        resp = client.models.generate_content(
                            model=model_name,
                            contents=[part, _OCR_PROMPT],
                        )
                    else:
                        raise
                text = (getattr(resp, "text", None) or "").strip()
                if text:
                    logger.info("✅ OCR Gemini Vision (%s) trích xuất thành công %d ký tự.", model_name, len(text))
                    return text
            except Exception as model_err:
                logger.warning("OCR model %s lỗi (%s), thử model dự phòng...", model_name, model_err)
        raise ValueError("Gemini Vision OCR không thể đọc được chữ từ tài liệu này.")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Lỗi khi chạy OCR tài liệu scan/ảnh: {e}")


def _run_document_ocr(file_bytes: bytes, mime_type: str) -> str:
    """Nén tối ưu ảnh trước khi gửi OCR; ưu tiên Mistral OCR (nếu có key), dự phòng tức thì bằng Gemini Vision nhanh."""
    opt_bytes, opt_mime = _optimize_image_for_ocr(file_bytes, mime_type)
    mistral_text = _ocr_with_mistral(opt_bytes, opt_mime)
    if mistral_text:
        return mistral_text
    return _ocr_with_gemini_vision(opt_bytes, opt_mime)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Đọc file PDF nhanh (tự động chuyển sang Mistral OCR / Gemini Vision OCR nếu là PDF scan hoặc thiếu lớp chữ)."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as e:
        raise ValueError(f"Tệp PDF bị hỏng hoặc không đúng định dạng: {e}")

    if reader.is_encrypted:
        raise ValueError("Tệp PDF đang được bảo vệ bằng mật khẩu. Vui lòng gỡ mật khẩu trước khi tải lên.")

    parts: list[str] = []
    raw_chars = 0
    page_count = max(1, len(reader.pages))
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            raw_chars += len(text)
            parts.append(f"\n--- Trang {i + 1} ---\n{text}")

    # Nếu PDF scan toàn phần hoặc bán phần (trung bình < 25 ký tự/trang trên PDF nhiều trang) -> tự động OCR
    is_scanned = raw_chars < 30 or (page_count >= 2 and (raw_chars / page_count) < 25)
    if is_scanned:
        logger.info("🔍 Phát hiện PDF dạng scan/ảnh (%d ký tự / %d trang), tự động kích hoạt OCR...", raw_chars, page_count)
        return _run_document_ocr(file_bytes, "application/pdf")

    return "".join(parts)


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
    """Đọc file Word (.docx) giữ ĐÚNG THỨ TỰ gốc giữa đoạn văn và bảng biểu Markdown (tối ưu duyệt XML trực tiếp)."""
    try:
        doc = Document(io.BytesIO(file_bytes))
    except Exception as e:
        raise ValueError(f"Tệp Word (.docx) bị hỏng hoặc không đúng định dạng: {e}")

    blocks: list[str] = []
    body = doc.element.body
    if body is not None:
        for child in body.iterchildren():
            if isinstance(child, CT_P):
                txt = "".join(child.itertext()).strip()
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
    """Hàm thông minh kèm SHA-256 Extraction/OCR Cache: đọc nhanh PDF, DOCX, TXT, CSV, MD và Ảnh OCR (PNG/JPG/WEBP)."""
    file_bytes = file_obj.read()
    if len(file_bytes) < 20:
        raise ValueError("File này bị rỗng hoặc dung lượng quá nhỏ!")

    file_name = (getattr(file_obj, "name", None) or "").lower()
    ext = os.path.splitext(file_name)[1]
    cache_key = f"{ext}:{hashlib.sha256(file_bytes).hexdigest()}"
    with _EXTRACT_CACHE_LOCK:
        cached_text = _EXTRACT_CACHE.get(cache_key)
        if cached_text is not None:
            _EXTRACT_CACHE.move_to_end(cache_key)
            return cached_text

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
        matched_mime = next((mime for e, mime in _IMAGE_MIME_TYPES.items() if file_name.endswith(e)), None)
        if matched_mime:
            text = _run_document_ocr(file_bytes, matched_mime)
        else:
            raise ValueError("Hệ thống hỗ trợ định dạng .pdf, .docx, .txt, .csv, .md và ảnh hợp đồng (.png, .jpg, .jpeg, .webp)")

    if not text.strip():
        raise ValueError("Không tìm thấy nội dung chữ trong tài liệu này!")

    with _EXTRACT_CACHE_LOCK:
        _EXTRACT_CACHE[cache_key] = text
        while len(_EXTRACT_CACHE) > _EXTRACT_CACHE_MAX:
            _EXTRACT_CACHE.popitem(last=False)

    return text
