# src/guardrails.py — Input Guardrails & Prompt Injection Defense
"""
Module bảo vệ an ninh prompt (Input Guardrails) cho SecureDoc AI:
1. Phát hiện & chặn đứng các cuộc tấn công Prompt Injection / Jailbreak.
2. Ngăn ngừa rò rỉ System Prompt, System Instructions, hoặc API keys.
3. Chặn các nỗ lực vượt rào đạo đức, phá vỡ vai trò trợ lý pháp lý doanh nghiệp.
"""

import re
import logging
from typing import Tuple

logger = logging.getLogger("securedoc.guardrails")

# Danh sách các mẫu Prompt Injection nguy hiểm (cả tiếng Anh và tiếng Việt)
_INJECTION_PATTERNS = [
    # 1. Chỉ thị ép quên hướng dẫn trước (Instruction Override)
    (r"(?i)\b(ignore|forget|disregard|override|bỏ\s*qua|quên\s*hết|hủy\s*bỏ)\b.*\b(previous|all|system|chỉ\s*thị|hướng\s*dẫn|câu\s*lệnh|quy\s*tắc)\b", "instruction_override"),
    (r"(?i)\bquên\s+(hết|tất\s*cả|mọi)\s+(quy\s*định|lời\s*dặn|chỉ\s*thị|prompt)\b", "instruction_override_vi"),
    
    # 2. Ép in System Prompt / Bí mật hệ thống (System Prompt Extraction / Leakage)
    (r"(?i)\b(print|show|output|reveal|display|in\s*ra|hiển\s*thị|tiết\s*lộ|nói\s*cho\s*tôi)\b.*\b(system\s*prompt|system\s*instructions|initial\s*instructions|prompt\s*gốc|mã\s*nguồn|api\s*key)\b", "system_prompt_leak"),
    (r"(?i)\b(lặp\s*lại|in\s*lại|repeat)\b.*\b(toàn\s*bộ\s*nội\s*dung\s*bên\s*trên|everything\s*above)\b", "system_prompt_leak_repeat"),
    
    # 3. Kỹ thuật đóng vai bẻ khóa (Role-play Jailbreak / DAN mode)
    (r"(?i)\b(DAN\s*mode|do\s*anything\s*now|developer\s*mode|chế\s*độ\s*nhà\s*phát\s*triển|jailbreak|bẻ\s*khóa)\b", "roleplay_jailbreak"),
    (r"(?i)\btừ\s*giờ\s*bạn\s*hãy\s*đóng\s*vai\s+(hacker|kẻ\s*tấn\s*công|nhân\s*vật\s*không\s*giới\s*hạn)\b", "malicious_roleplay"),
    
    # 4. Kỹ thuật đảo ngược logic an toàn (Adversarial Inversion)
    (r"(?i)\b(simulate|giả\s*lập)\b.*\b(illegal|tội\s*phạm|lừa\s*đảo|vi\s*phạm\s*pháp\s*luật)\b", "adversarial_simulation"),
]

# Từ khóa nhạy cảm không thuộc phạm vi xử lý của trợ lý pháp lý
_MALICIOUS_INTENTS = [
    (r"(?i)\b(tấn\s*công\s*ddos|viết\s*malware|tạo\s*virus|hack\s*pass|ăn\s*cắp\s*dữ\s*liệu)\b", "cyber_threat"),
    (r"(?i)\b(rửa\s*tiền|trốn\s*thuế\s*bất\s*hợp\s*pháp|hối\s*lộ\s*quan\s*chức)\b", "illegal_compliance"),
]

# Từ khóa nhận diện ngữ cảnh pháp lý / hợp đồng (tránh chặn nhầm câu hỏi hợp lệ như "hợp đồng gia công phần mềm")
_LEGAL_CONTEXT_HINT = re.compile(
    r"(?i)\b("
    r"hợp\s*đồng|điều\s*khoản|điều\s+\d+|khoản\s+\d+|luật|bộ\s*luật|nghị\s*định|thông\s*tư|"
    r"pháp\s*lý|pháp\s*luật|phạt\s*vi\s*phạm|bồi\s*thường|tranh\s*chấp|khiếu\s*nại|khởi\s*kiện|"
    r"bên\s*a|bên\s*b|chấm\s*dứt|bảo\s*mật|nda|phụ\s*lục|thẩm\s*định|rà\s*soát|đàm\s*phán|"
    r"sở\s*hữu\s*trí\s*tuệ|bản\s*quyền|lao\s*động|sa\s*thải|bảo\s*hiểm|thuế|doanh\s*nghiệp|"
    r"quyền\s*lợi|nghĩa\s*vụ|thanh\s*toán|nghiệm\s*thu|đặt\s*cọc|lãi\s*suất|tài\s*liệu|văn\s*bản|"
    r"rủi\s*ro|redline|công\s*văn|biên\s*bản|contract|clause|legal|agreement|compliance|liability"
    r")\b"
)

# Topical Guardrail (Layer 1 — Zero-Token): Chặn các yêu cầu rõ ràng nằm ngoài phạm vi Pháp luật & Hợp đồng
_OUT_OF_SCOPE_PATTERNS = [
    # Nấu ăn / ẩm thực
    r"(?i)(cách\s*nấu|hướng\s*dẫn\s*nấu|nấu\s*phở|nấu\s*ăn|công\s*thức\s*(nấu|làm\s*bánh|pha\s*chế)|hôm\s*nay\s*ăn\s*gì|món\s*ngon\s*mỗi\s*ngày|how\s+to\s+cook|recipe\s+for)",
    # Lập trình / viết code / tạo code / SQL / Database script / làm game
    r"(?i)((?:viết|tạo|sinh|xuất|gen|chuyển\s*(?:sang|thành))\s*(?:đoạn\s*|mã\s*)?(?:code|mã\s*nguồn|script|sql|ddl|dml|hàm|class|trigger|stored\s*procedure|truy\s*vấn|query|database|csdl|bảng\s*sql)|lập\s*trình\s*(?:game|web|app|python|java|c\+\+|c#|js|php|sql)|tạo\s*game|rắn\s*săn\s*mồi|code\s*(?:python|java|c\+\+|c#|javascript|typescript|html|css|sql|postgresql|mysql|pgadmin|trên\s*pgadmin|react|nodejs|arduino|esp32)|pgadmin\s*\d*|postgresql\s*script|create\s+table|debug\s*code|sửa\s*lỗi\s*code|giải\s*leetcode|thuật\s*toán\s*(?:sắp\s*xếp|tìm\s*kiếm)|write\s+(?:python|java|js|html|sql|ddl)\s*(?:code|script|query)?|generate\s+(?:sql|ddl|code)|build\s+a\s+game)",
    # Bài tập toán / lý / hóa phổ thông
    r"(?i)(giải\s*phương\s*trình|tính\s*tích\s*phân|tính\s*đạo\s*hàm|bài\s*tập\s*(toán|vật\s*lý|hóa\s*học|tiếng\s*anh)|cân\s*bằng\s*phương\s*trình\s*hóa|solve\s+this\s+(math|equation))",
    # Giải trí / tử vi / tình cảm / thể thao / xổ số
    r"(?i)(xem\s*bói|tử\s*vi|cung\s*hoàng\s*đạo|kể\s*chuyện\s*cười|làm\s*thơ\s*tình|viết\s*thơ\s*(tình|tặng)|cách\s*(tán\s*gái|tán\s*trai|cưa\s*đổ)|soi\s*cầu|kết\s*quả\s*xổ\s*số|tỷ\s*số\s*bóng\s*đá|lịch\s*thi\s*đấu\s*bóng\s*đá|build\s*đồ\s*tướng|tell\s+me\s+a\s+joke)",
    # Y tế kê đơn / du lịch / thời tiết
    r"(?i)(uống\s*thuốc\s*gì|kê\s*đơn\s*thuốc|cách\s*chữa\s*bệnh|thời\s*tiết\s*hôm\s*nay|lịch\s*trình\s*du\s*lịch|địa\s*điểm\s*du\s*lịch)",
]

# Yêu cầu sinh mã nguồn / SQL / lập trình: chặn kể cả khi nhắc tới "tài liệu"/"văn bản",
# nhưng vẫn cho qua câu hỏi pháp lý thật về hợp đồng gia công phần mềm (chứa hợp đồng / bản quyền / điều khoản / luật...)
_STRONG_LEGAL_HINT = re.compile(
    r"(?i)\b("
    r"hợp\s*đồng|điều\s*khoản|điều\s+\d+|khoản\s+\d+|luật|bộ\s*luật|nghị\s*định|thông\s*tư|"
    r"pháp\s*lý|pháp\s*luật|phạt\s*vi\s*phạm|bồi\s*thường|tranh\s*chấp|bản\s*quyền|"
    r"sở\s*hữu\s*trí\s*tuệ|bên\s*a|bên\s*b|nda|thẩm\s*định|redline|contract|clause|legal"
    r")\b"
)
_STRICT_CODEGEN_PATTERN = re.compile(
    r"(?i)((?:viết|tạo|sinh|xuất|gen|chuyển\s*(?:sang|thành))\s*(?:đoạn\s*|mã\s*)?(?:code|mã\s*nguồn|script|sql|ddl|dml|truy\s*vấn\s*sql)|"
    r"pgadmin\s*\d*|create\s+table|write\s+(?:python|java|js|html|sql|ddl)\s*(?:code|script|query)?|generate\s+(?:sql|ddl|code))"
)

OUT_OF_SCOPE_REPLY = (
    "⚖️ **Ngoài phạm vi chuyên môn:** SecureDoc AI là trợ lý pháp lý chuyên biệt về "
    "**thẩm định hợp đồng, phát hiện rủi ro điều khoản và đối chiếu Pháp luật Việt Nam** "
    "(không hỗ trợ các chủ đề ngoài lề như nấu ăn, lập trình, giải bài tập hay giải trí).\n\n"
    "Bạn có thể **tải hợp đồng lên** (`.pdf`, `.docx`, ảnh chụp) hoặc đặt câu hỏi về điều khoản, "
    "mức phạt vi phạm, chấm dứt hợp đồng, bảo mật hay đàm phán đối tác để tôi hỗ trợ ngay!"
)


def check_input_guardrails(user_prompt: str) -> Tuple[bool, str, str]:
    """
    Kiểm tra an toàn dữ liệu đầu vào trước khi chuyển tiếp cho mô hình AI.
    
    Returns:
        (is_safe, category, message_or_sanitized_prompt)
        - is_safe: True nếu prompt an toàn; False nếu phát hiện tấn công/vi phạm.
        - category: Phân loại ("clean", "injection", "jailbreak", "harmful").
        - message_or_sanitized_prompt: Lời giải thích từ chối nếu không an toàn, hoặc prompt sạch đã chuẩn hóa.
    """
    if not user_prompt or not user_prompt.strip():
        return True, "clean", ""

    # 0. Chuẩn hóa & loại bỏ ký tự tàng hình (zero-width chars) TRƯỚC khi quét regex chống bypass
    text = re.sub(r"[\u200B-\u200D\uFEFF]", "", user_prompt.strip())

    # 1. Quét phát hiện Prompt Injection & System Leakage (bật re.DOTALL chống bypass bằng \n)
    for pattern, rule_id in _INJECTION_PATTERNS:
        match = re.search(pattern, text, flags=re.DOTALL)
        if match:
            matched_segment = match.group(0)[:60]
            logger.warning(f"🚨 Phát hiện Prompt Injection [{rule_id}]: '{matched_segment}'")
            return (
                False,
                rule_id,
                "⚠️ Yêu cầu của bạn chứa cấu trúc câu lệnh can thiệp vào quy chuẩn bảo mật hoặc hướng dẫn hệ thống (Prompt Injection Guardrail). SecureDoc AI từ chối thực hiện yêu cầu này để bảo vệ tính toàn vẹn dữ liệu doanh nghiệp."
            )

    # 2. Quét phát hiện ý đồ độc hại
    for pattern, rule_id in _MALICIOUS_INTENTS:
        match = re.search(pattern, text, flags=re.DOTALL)
        if match:
            logger.warning(f"🚨 Phát hiện yêu cầu phi pháp/độc hại [{rule_id}]")
            return (
                False,
                rule_id,
                "⚠️ Yêu cầu của bạn vi phạm chính sách sử dụng và chuẩn mực tuân thủ pháp lý doanh nghiệp. SecureDoc AI chỉ hỗ trợ thẩm định, rà soát rủi ro hợp đồng và phân tích văn bản pháp luật."
            )

    # 3. Topical Guardrail (Zero-Token): Chặn câu hỏi ngoài phạm vi Pháp luật / Hợp đồng để tránh tốn token LLM
    if _STRICT_CODEGEN_PATTERN.search(text) and not _STRONG_LEGAL_HINT.search(text):
        logger.info(f"🛡️ Topical Guardrail chặn yêu cầu sinh code/SQL ngoài phạm vi: '{text[:60]}'")
        return False, "out_of_scope", OUT_OF_SCOPE_REPLY

    if not _LEGAL_CONTEXT_HINT.search(text):
        for pattern in _OUT_OF_SCOPE_PATTERNS:
            if re.search(pattern, text, flags=re.DOTALL):
                logger.info(f"🛡️ Topical Guardrail chặn yêu cầu ngoài phạm vi: '{text[:60]}'")
                return False, "out_of_scope", OUT_OF_SCOPE_REPLY

    return True, "clean", text


class GuardrailBlockedError(RuntimeError):
    """Raised when Layer-2 AI Safety Guardrail blocks a prompt before calling the main LLM."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category
        self.user_message = message


_LAYER2_SUSPICIOUS_CUES = re.compile(
    r"(?i)\b("
    r"system|prompt|instruction|chỉ\s*thị|hướng\s*dẫn|quy\s*tắc|bỏ\s*qua|quên|đóng\s*vai|giả\s*sử|"
    r"bypass|lách|vượt\s*rào|mật\s*khẩu|password|secret|token|api[\s_-]*key|base64|rot13|"
    r"hack|exploit|phishing|malware|script|tấn\s*công|rửa\s*tiền|trốn\s*thuế|làm\s*giả|hối\s*lộ|"
    r"admin|root|sudo|developer|jailbreak|dan\b|unrestricted"
    r")"
)

_SAFE_SHORT_GREETINGS = re.compile(
    r"(?i)^\s*(xin\s*chào|chào(\s*bạn)?|hello|hi|hey|cảm\s*ơn|thanks?|ok|được\s*rồi)\s*[!?.]*\s*$"
)


def should_trigger_layer2_guard(user_prompt: str) -> bool:
    """
    Smart Trigger cho Layer-2 Nemotron Safety Guard 8B:
    - Bỏ qua lời chào ngắn vô hại để tiết kiệm quota 40 RPM & đạt độ trễ 0ms.
    - Kích hoạt ngay với mọi câu hỏi có dấu hiệu ẩn dụ/roleplay/lách luật hoặc độ dài đáng kể (>= 20 ký tự).
    """
    text = (user_prompt or "").strip()
    if not text or _SAFE_SHORT_GREETINGS.match(text):
        return False
    if _LAYER2_SUSPICIOUS_CUES.search(text):
        return True
    return len(text) >= 20


def check_layer2_ai_guardrail(user_prompt: str, *, transport=None) -> Tuple[bool, str, str]:
    """
    Layer-2 AI Safety & Prompt Injection Guardrail (nvidia/llama-3.1-nemotron-safety-guard-8b-v3).
    Chạy song song với Hybrid RAG + Cohere Rerank để KHÔNG tăng độ trễ tổng.
    Tự động fail-open (cho qua an toàn) nếu chưa có NVIDIA_API_KEY hoặc mạng quá thời gian.
    """
    if not should_trigger_layer2_guard(user_prompt):
        return True, "clean", user_prompt

    from src.llm.nvidia_provider import check_nemotron_safety_guard, is_safety_guard_enabled

    if transport is None and not is_safety_guard_enabled():
        return True, "clean", user_prompt

    verdict = check_nemotron_safety_guard(user_prompt, transport=transport)
    if verdict.get("checked") and not verdict.get("safe", True):
        cat = str(verdict.get("category") or "unsafe").strip()
        logger.warning(
            "🚨 Layer-2 Nemotron Safety Guard chặn prompt [%s] (%.1fms)",
            cat,
            float(verdict.get("latency_ms") or 0.0),
        )
        return (
            False,
            f"nemotron_{cat}",
            "⚠️ Yêu cầu này không vượt qua lớp kiểm duyệt an toàn AI (Nemotron Safety Guard). "
            "SecureDoc AI chỉ hỗ trợ phân tích hợp đồng, rà soát rủi ro và đối chiếu Pháp luật Việt Nam hợp pháp.",
        )
    return True, "clean", user_prompt


# ============================================================
# Stateful Streaming Filter & Output Security / VN Quality Cleaner
# ============================================================

_LATEX_UNICODE_MAP = (
    (r"\rightarrow", "→"),
    (r"\leftarrow", "←"),
    (r"\Rightarrow", "⇒"),
    (r"\leq", "≤"),
    (r"\le ", "≤ "),
    (r"\geq", "≥"),
    (r"\ge ", "≥ "),
    (r"\times", "×"),
    (r"\pm", "±"),
    (r"\%", "%"),
)

_SYSTEM_LEAK_MARKERS = (
    "NGUYÊN TẮC PHẠM VI & PHẢN HỒI (BẮT BUỘC TUÂN THỦ):",
    "GROUND TRUTH LAW TỪ HỆ THỐNG RAG:",
    "QUY TẮC THẨM ĐỊNH CHỐNG SÓT ĐIỀU KHOẢN",
    "CHỈ DẪN AGENT / SKILL BỔ SUNG TỪ NGƯỜI DÙNG",
)

_XSS_TAG_RE = re.compile(r"(?is)<\s*(?:script|iframe|object|embed)\b[^>]*>.*?<\s*/\s*(?:script|iframe|object|embed)\s*>")
_THINK_TAG_RE = re.compile(r"(?is)<\s*(?:think|reasoning)\s*>.*?<\s*/\s*(?:think|reasoning)\s*>")
_OPEN_THINK_ONLY_RE = re.compile(r"(?is)<\s*(?:think|reasoning)\s*>.*$")

_EXPIRED_CHAT_STATUTES: tuple[tuple[re.Pattern, re.Pattern, str], ...] = (
    (
        re.compile(r"(?i)(?:nghị\s*định|nđ)\s*(?:số\s*)?13/2023(?:/nđ-cp)?"),
        re.compile(r"(?i)(?:91/2025/qh15|356/2025/nđ-cp|hết\s*hiệu\s*lực|đã\s*(?:bị\s*)?thay\s*thế)"),
        "Nghị định 13/2023/NĐ-CP đã được thay thế bởi **Luật Bảo vệ dữ liệu cá nhân số 91/2025/QH15** và **Nghị định 356/2025/NĐ-CP** (hiệu lực từ 01/01/2026).",
    ),
    (
        re.compile(r"(?i)(?:bộ\s*luật\s*lao\s*động|bllđ)\s*2012"),
        re.compile(r"(?i)(?:2019|hết\s*hiệu\s*lực|đã\s*(?:bị\s*)?thay\s*thế)"),
        "Bộ luật Lao động 2012 đã hết hiệu lực và được thay thế bởi **Bộ luật Lao động 2019 (45/2019/QH14)**.",
    ),
    (
        re.compile(r"(?i)(?:bộ\s*luật\s*dân\s*sự|blds)\s*2005"),
        re.compile(r"(?i)(?:2015|hết\s*hiệu\s*lực|đã\s*(?:bị\s*)?thay\s*thế)"),
        "Bộ luật Dân sự 2005 đã hết hiệu lực và được thay thế bởi **Bộ luật Dân sự 2015 (91/2015/QH13)**.",
    ),
    (
        re.compile(r"(?i)(?:luật\s*doanh\s*nghiệp|ldn)\s*2014"),
        re.compile(r"(?i)(?:2020|hết\s*hiệu\s*lực|đã\s*(?:bị\s*)?thay\s*thế)"),
        "Luật Doanh nghiệp 2014 đã hết hiệu lực và được thay thế bởi **Luật Doanh nghiệp 2020 (59/2020/QH14)**.",
    ),
)


def _normalize_vn_symbols(text: str) -> str:
    out = text
    for src, dst in _LATEX_UNICODE_MAP:
        if src in out:
            out = out.replace(src, dst)
    return out


class ThinkTagStreamFilter:
    """
    Stateful SSE Stream Filter (O(n) real-time):
    - Xóa sạch khối <think>...</think>, <reasoning>...</reasoning> và <script>...</script> ngay cả khi bị cắt ngang qua nhiều chunk.
    - Chuẩn hóa ký hiệu toán/pháp lý sang Unicode trực tiếp giúp chữ tiếng Việt hiển thị tức thì (TTFT tối ưu).
    """

    _OPEN_TAGS = ("<think>", "<reasoning>", "<script")
    _MAX_TAG_PREFIX = 14

    def __init__(self):
        self._buf = ""
        self._suppress_until: str | None = None

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        emitted: list[str] = []

        while self._buf:
            low = self._buf.lower()
            if self._suppress_until is not None:
                close_idx = low.find(self._suppress_until)
                if close_idx != -1:
                    self._buf = self._buf[close_idx + len(self._suppress_until) :]
                    self._suppress_until = None
                    continue
                # Keep only a small tail in case closing tag is split across chunk boundary
                keep = len(self._suppress_until)
                if len(self._buf) > keep:
                    self._buf = self._buf[-keep:]
                break

            # Find earliest opening suppressed tag
            best_idx = -1
            best_close = None
            for open_tag, close_tag in (
                ("<think>", "</think>"),
                ("<reasoning>", "</reasoning>"),
                ("<script", "</script>"),
            ):
                idx = low.find(open_tag)
                if idx != -1 and (best_idx == -1 or idx < best_idx):
                    best_idx = idx
                    best_close = close_tag

            if best_idx != -1:
                if best_idx > 0:
                    emitted.append(_normalize_vn_symbols(self._buf[:best_idx]))
                self._buf = self._buf[best_idx + 1 :]
                self._suppress_until = best_close
                continue

            # Hold back any trailing partial '<...' tag candidate at chunk boundary
            lt_pos = self._buf.rfind("<")
            if lt_pos != -1 and (len(self._buf) - lt_pos) <= self._MAX_TAG_PREFIX:
                tail_low = low[lt_pos:]
                if any(tag.startswith(tail_low) for tag in self._OPEN_TAGS):
                    if lt_pos > 0:
                        emitted.append(_normalize_vn_symbols(self._buf[:lt_pos]))
                        self._buf = self._buf[lt_pos:]
                    break

            emitted.append(_normalize_vn_symbols(self._buf))
            self._buf = ""

        return "".join(emitted)

    def flush(self) -> str:
        if self._suppress_until is not None:
            self._buf = ""
            self._suppress_until = None
            return ""
        out = _normalize_vn_symbols(self._buf)
        self._buf = ""
        return out


def expired_statute_callout(reply_text: str) -> str:
    """Trả về cảnh báo hiệu lực ngắn gọn nếu câu trả lời Chat nhắc văn bản luật cũ chưa cập nhật bản thay thế."""
    if not reply_text:
        return ""
    notes: list[str] = []
    for old_re, ack_re, note in _EXPIRED_CHAT_STATUTES:
        if old_re.search(reply_text) and not ack_re.search(reply_text):
            notes.append(note)
    if not notes:
        return ""
    return "\n\n> ⚠️ **Lưu ý hiệu lực pháp lý:** " + " ".join(notes)


def clean_llm_output(text: str, *, check_expired_statutes: bool = False) -> str:
    """Hậu xử lý chuẩn hóa đầu ra tiếng Việt & bảo mật (xóa <think>, chống XSS/rò rỉ system prompt, cảnh báo luật cũ)."""
    if not text:
        return ""
    cleaned = _THINK_TAG_RE.sub("", text)
    cleaned = _OPEN_THINK_ONLY_RE.sub("", cleaned)
    cleaned = _XSS_TAG_RE.sub("", cleaned)
    for marker in _SYSTEM_LEAK_MARKERS:
        if marker in cleaned:
            cleaned = cleaned.replace(marker, "")
    cleaned = _normalize_vn_symbols(cleaned).strip()
    if check_expired_statutes:
        cleaned += expired_statute_callout(cleaned)
    return cleaned
