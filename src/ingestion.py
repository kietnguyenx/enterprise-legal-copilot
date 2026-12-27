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


def _is_ocr_image_enhance_enabled() -> bool:
    """Cho phép bật/tắt tăng cường ảnh trước OCR qua OCR_IMAGE_ENHANCE (mặc định: true)."""
    val = os.getenv("OCR_IMAGE_ENHANCE", "true").strip().lower()
    return val not in {"0", "false", "no", "off"}


def _to_white_bg_rgb(img):
    """Chuyển đổi an toàn mọi hệ màu (RGBA/LA/PA/P/L/CMYK) sang nền trắng RGB trước khi tăng cường/nén JPEG."""
    from PIL import Image

    if img.mode in ("RGBA", "LA", "PA", "P"):
        alpha_img = img.convert("RGBA")
        bg = Image.new("RGB", alpha_img.size, (255, 255, 255))
        bg.paste(alpha_img, mask=alpha_img.split()[-1])
        return bg
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def _analyze_image_contrast(img) -> tuple[int, int, int, float, float, int, int, int]:
    """Phân tích độ tương phản độ sáng (lo, hi, dynamic_range, stddev, mean, eff_lo, eff_hi, eff_range)."""
    from PIL import ImageStat

    gray = img.convert("L")
    stat = ImageStat.Stat(gray)
    lo, hi = int(stat.extrema[0][0]), int(stat.extrema[0][1])
    dynamic_range = hi - lo
    stddev = float(stat.stddev[0])
    mean = float(stat.mean[0])

    hist = gray.histogram()
    total = sum(hist)
    cut = int(total * 0.005)
    acc = 0
    eff_lo = lo
    for idx, count in enumerate(hist):
        acc += count
        if acc > cut:
            eff_lo = idx
            break
    acc = 0
    eff_hi = hi
    for idx in range(255, -1, -1):
        acc += hist[idx]
        if acc > cut:
            eff_hi = idx
            break
    eff_range = max(0, eff_hi - eff_lo)
    return lo, hi, dynamic_range, stddev, mean, eff_lo, eff_hi, eff_range


def _needs_contrast_enhancement(
    lo: int,
    hi: int,
    dynamic_range: int,
    stddev: float,
    mean: float,
    eff_lo: int,
    eff_range: int,
    *,
    strict_small: bool = False,
) -> bool:
    """Nhận diện ảnh chụp/scan bị mờ, thiếu sáng, chói lóa hoặc tương phản thấp mà không ảnh hưởng ảnh chụp màn hình sắc nét."""
    if dynamic_range == 0:
        return False
    range_threshold = 190 if strict_small else 210
    # Ảnh chụp màn hình kỹ thuật số nền trắng tinh + chữ đen sắc nét (kể cả khi chữ thưa < 0.5% pixel) -> giữ fast-path
    if (
        lo <= 20
        and hi >= 245
        and dynamic_range >= range_threshold
        and mean >= 230.0
        and (eff_range >= range_threshold or eff_lo >= 240)
    ):
        return False
    if dynamic_range < range_threshold or eff_range < range_threshold:
        return True
    # Lệch vùng tối/chói lóa từ camera điện thoại (nền xám hoặc mực không đủ đen)
    if lo > 35 or hi < 220 or mean < 110.0:
        return True
    if stddev < 40.0:
        return True
    return False


def _enhance_document_image_for_ocr(img, *, resized: bool = False, _contrast_stats=None):
    """
    Tăng cường độ sắc nét dấu thanh tiếng Việt (ắ, ặ, ệ, ữ, ộ, ủ) cho ảnh hợp đồng chụp/scan mờ bằng Pillow:
    - Phân tích dải động & độ lệch chuẩn độ sáng bằng PIL.ImageStat.
    - Chỉ áp dụng autocontrast nhẹ (cutoff=0.5, tự fallback cutoff=0 khi chữ quá thưa) cho ảnh mờ/thiếu tương phản.
    - Áp dụng UnsharpMask nhẹ (radius=1.1, percent=115, threshold=3) khi tăng tương phản hoặc sau khi thu nhỏ ảnh,
      tránh tạo viền halo hay làm cháy ảnh chụp màn hình kỹ thuật số vốn đã sắc nét.
    """
    from PIL import ImageFilter, ImageOps

    rgb_img = _to_white_bg_rgb(img)
    stats = _contrast_stats if _contrast_stats is not None else _analyze_image_contrast(rgb_img)
    lo, hi, dynamic_range, stddev, mean, eff_lo, eff_hi, eff_range = stats
    if dynamic_range == 0:
        return rgb_img

    needs_contrast = _needs_contrast_enhancement(
        lo, hi, dynamic_range, stddev, mean, eff_lo, eff_range, strict_small=False
    )
    out_img = rgb_img
    if needs_contrast:
        cutoff = 0.5 if eff_hi > eff_lo else 0
        out_img = ImageOps.autocontrast(out_img, cutoff=cutoff)

    if needs_contrast or resized:
        out_img = out_img.filter(ImageFilter.UnsharpMask(radius=1.1, percent=115, threshold=3))

    return out_img


def _optimize_image_for_ocr(file_bytes: bytes, mime_type: str) -> tuple[bytes, str]:
    """
    Tối ưu ảnh chụp/scan độ phân giải cao trước khi gửi OCR:
    - Tự xoay đúng chiều theo EXIF (ảnh chụp điện thoại).
    - Thu gọn cạnh dài nhất về <= 1600px (LANCZOS) và tăng cường độ tương phản/sắc nét dấu tiếng Việt cho bản scan mờ.
    - Giữ fast-path nguyên bản cho ảnh nhỏ (<= 260KB, <= 1600px) đã sắc nét, đồng thời vẫn tăng cường ảnh nhỏ bị mờ/nhạt.
    - Chuyển đổi an toàn RGBA/LA/P/L/CMYK sang nền trắng RGB trước khi nén JPEG 86%.
    - Hỗ trợ tắt tăng cường ảnh qua biến môi trường OCR_IMAGE_ENHANCE=false.
    """
    if mime_type == "application/pdf":
        return file_bytes, mime_type
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return file_bytes, mime_type

    enhance_enabled = _is_ocr_image_enhance_enabled()

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            orientation = img.getexif().get(274, 1)
            needs_exif_fix = orientation not in (None, 1)
            img = ImageOps.exif_transpose(img)
            w, h = img.size
            needs_resize = max(w, h) > _OCR_MAX_IMAGE_EDGE
            is_large_bytes = len(file_bytes) > 260_000
            is_faint_small = False
            cached_stats = None

            if not needs_resize and not is_large_bytes and not needs_exif_fix:
                if not enhance_enabled:
                    return file_bytes, mime_type
                rgb_probe = _to_white_bg_rgb(img)
                cached_stats = _analyze_image_contrast(rgb_probe)
                lo, hi, dynamic_range, stddev, mean, eff_lo, _eff_hi, eff_range = cached_stats
                is_faint_small = _needs_contrast_enhancement(
                    lo, hi, dynamic_range, stddev, mean, eff_lo, eff_range, strict_small=True
                )
                if not is_faint_small:
                    return file_bytes, mime_type
                img = rgb_probe

            if needs_resize:
                scale = _OCR_MAX_IMAGE_EDGE / float(max(w, h))
                new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
                cached_stats = None

            img = _to_white_bg_rgb(img)
            was_enhanced = False
            if enhance_enabled:
                stats = cached_stats if cached_stats is not None else _analyze_image_contrast(img)
                lo, hi, dynamic_range, stddev, mean, eff_lo, _eff_hi, eff_range = stats
                was_enhanced = _needs_contrast_enhancement(
                    lo, hi, dynamic_range, stddev, mean, eff_lo, eff_range, strict_small=False
                )
                img = _enhance_document_image_for_ocr(img, resized=needs_resize, _contrast_stats=stats)

            out = io.BytesIO()
            img.save(out, format="JPEG", quality=86, optimize=True)
            compressed = out.getvalue()
            if needs_resize or needs_exif_fix or is_faint_small or was_enhanced or len(compressed) < len(file_bytes):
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


def _ocr_with_nvidia_vision(file_bytes: bytes, mime_type: str) -> str | None:
    """Dự phòng Vision OCR bằng NVIDIA Nemotron 3.5 Super VL 120B (0 MB RAM, tự render trang ảnh nếu là PDF scan)."""
    from src.llm.nvidia_provider import call_nvidia_vision_ocr, is_nvidia_configured

    if not is_nvidia_configured():
        return None

    if mime_type == "application/pdf":
        # Render tối đa 5 trang đầu của PDF scan sang JPEG bằng PyMuPDF để gửi tới Nemotron VL
        try:
            import pymupdf

            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
            page_texts: list[str] = []
            try:
                for idx in range(min(len(doc), 5)):
                    pix = doc[idx].get_pixmap(dpi=160)
                    img_bytes = pix.tobytes("jpeg")
                    opt_img, opt_mime = _optimize_image_for_ocr(img_bytes, "image/jpeg")
                    txt = call_nvidia_vision_ocr(opt_img, opt_mime, _OCR_PROMPT)
                    if txt:
                        page_texts.append(f"--- Trang {idx + 1} ---\n{txt}")
            finally:
                doc.close()
            return "\n\n".join(page_texts).strip() or None
        except Exception as exc:
            logger.warning("Không render được PDF scan cho Nemotron VL OCR (%s)", exc)
            return None

    return call_nvidia_vision_ocr(file_bytes, mime_type, _OCR_PROMPT)


def _run_document_ocr(file_bytes: bytes, mime_type: str) -> str:
    """
    Chuỗi OCR dự phòng đa nhà cung cấp (0 MB RAM):
    1. Mistral OCR (nếu có MISTRAL_API_KEY)
    2. Gemini Vision Flash Lite (ưu tiên tốc độ 1-2s)
    3. NVIDIA Nemotron 3.5 Super VL 120B (dự phòng khi Gemini Vision quá tải/chưa có key)
    """
    opt_bytes, opt_mime = _optimize_image_for_ocr(file_bytes, mime_type)
    mistral_text = _ocr_with_mistral(opt_bytes, opt_mime)
    if mistral_text:
        return mistral_text
    try:
        return _ocr_with_gemini_vision(opt_bytes, opt_mime)
    except ValueError as gemini_err:
        nv_text = _ocr_with_nvidia_vision(opt_bytes, opt_mime)
        if nv_text:
            return nv_text
        raise gemini_err


def _format_pdf_table_markdown(rows: list[list]) -> str:
    """Chuyển bảng PDF (PyMuPDF find_tables) thành bảng Markdown sạch cho LLM."""
    cleaned_rows: list[list[str]] = []
    for row in rows or []:
        cells = [
            " ".join(str(cell or "").split()).replace("|", "\\|")
            for cell in row
        ]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""
    col_count = max(len(r) for r in cleaned_rows)
    norm = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    lines = ["| " + " | ".join(norm[0]) + " |"]
    if len(norm) > 1:
        lines.append("| " + " | ".join(["---"] * col_count) + " |")
        for r in norm[1:]:
            lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _extract_pdf_with_pymupdf(file_bytes: bytes) -> tuple[list[str], int, int]:
    """
    Layout-Aware PDF Parser bằng PyMuPDF (`import pymupdf`, lazy-loaded để giữ startup RAM 0 MB):
    - Giữ đúng thứ tự đọc tự nhiên cho hợp đồng song ngữ 2 cột (`sort=True`).
    - Tự động nhận diện và chuyển bảng phụ lục / biểu phí sang bảng Markdown sạch.
    """
    import pymupdf

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Tệp PDF bị hỏng hoặc không đúng định dạng: {exc}")

    try:
        if doc.is_encrypted:
            raise ValueError("Tệp PDF đang được bảo vệ bằng mật khẩu. Vui lòng gỡ mật khẩu trước khi tải lên.")

        parts: list[str] = []
        raw_chars = 0
        page_count = max(1, len(doc))

        for idx, page in enumerate(doc):
            table_blocks: list[str] = []
            table_rects = []
            try:
                tf = page.find_tables()
                for tbl in (tf.tables if tf else []):
                    md = _format_pdf_table_markdown(tbl.extract())
                    if md:
                        table_blocks.append(md)
                        table_rects.append(pymupdf.Rect(tbl.bbox))
            except Exception:
                table_blocks, table_rects = [], []

            if table_rects:
                # Lọc văn bản ngoài khung bảng để tránh lặp nội dung bảng biểu
                raw_blocks = page.get_text("blocks", sort=True) or []
                non_table_lines: list[str] = []
                for blk in raw_blocks:
                    if len(blk) < 5:
                        continue
                    b_rect = pymupdf.Rect(blk[:4])
                    b_txt = str(blk[4] or "").strip()
                    if not b_txt:
                        continue
                    if any(b_rect.intersects(tr) and (b_rect & tr).get_area() >= 0.4 * max(b_rect.get_area(), 1.0) for tr in table_rects):
                        continue
                    non_table_lines.append(b_txt)
                page_text = "\n\n".join(non_table_lines + table_blocks).strip()
            else:
                page_text = (page.get_text("text", sort=True) or "").strip()

            if page_text:
                raw_chars += len(page_text)
                parts.append(f"\n--- Trang {idx + 1} ---\n{page_text}")

        return parts, raw_chars, page_count
    finally:
        doc.close()


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Đọc file PDF chuẩn bố cục (Layout-Aware PyMuPDF -> fallback pypdf),
    tự động chuyển sang chuỗi OCR (Mistral -> Gemini Vision -> NVIDIA Nemotron VL) nếu là PDF scan.
    """
    try:
        parts, raw_chars, page_count = _extract_pdf_with_pymupdf(file_bytes)
    except ValueError as mupdf_val_err:
        if "mật khẩu" in str(mupdf_val_err).lower():
            raise
        logger.debug("PyMuPDF không mở được PDF (%s), thử lại bằng pypdf...", mupdf_val_err)
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
        except Exception as e:
            raise ValueError(f"Tệp PDF bị hỏng hoặc không đúng định dạng: {e}")

        if reader.is_encrypted:
            raise ValueError("Tệp PDF đang được bảo vệ bằng mật khẩu. Vui lòng gỡ mật khẩu trước khi tải lên.")

        parts = []
        raw_chars = 0
        page_count = max(1, len(reader.pages))
        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                raw_chars += len(text)
                parts.append(f"\n--- Trang {i + 1} ---\n{text}")
    except Exception as mupdf_err:
        logger.debug("PyMuPDF không khả dụng (%s), chuyển về pypdf...", mupdf_err)
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
        except Exception as e:
            raise ValueError(f"Tệp PDF bị hỏng hoặc không đúng định dạng: {e}")

        if reader.is_encrypted:
            raise ValueError("Tệp PDF đang được bảo vệ bằng mật khẩu. Vui lòng gỡ mật khẩu trước khi tải lên.")

        parts = []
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
