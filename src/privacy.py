# src/privacy.py — Smart PII Token Vault v2 for SecureDoc AI (Vietnamese Legal Privacy)
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Iterable

# ============================================================
# Core Numeric / Structured Patterns (v1 — 100% backward-compatible)
# ============================================================
_PHONE_RE = re.compile(r"(?<!\d)(?:0|\+84[\s\.-]?)[35789]\d(?:[\s\.-]?\d){7}(?!\d)")
_EMAIL_RE = re.compile(r"[\w\.-]+@[\w\.-]+\.\w+")
_ID_RE = re.compile(r"(?i)(?<!\d)(?:\d{9}|\d{12})(?!\d)(?!\s*(?:vnđ|vnd|đồng|usd|eur|đ\b))")
_BANK_RE = re.compile(r"(?i)(?<!\d)\d{10,16}(?!\d)(?!\s*(?:vnđ|vnd|đồng|usd|eur|đ\b))")

_LEGACY_PATTERNS = [
    ("phone", "PHONE", _PHONE_RE),
    ("email", "EMAIL", _EMAIL_RE),
    ("id", "ID", _ID_RE),
    ("bank", "BANK", _BANK_RE),
]

# Placeholder protection: never re-match or nest existing vault tokens (v2.5: 10 entity categories)
_TOKEN_RE = re.compile(r"\[(?:TAX|PASSPORT|DOB|PHONE|EMAIL|ID|BANK|ORG|PERSON|ADDR)_\d+\]")

# ============================================================
# v2.5 Patterns: Passport ([PASSPORT_NN]) & Date of Birth ([DOB_NN])
# Anchored strictly so contract dates & statutory codes are NEVER mistagged.
# ============================================================
_PASSPORT_RE = re.compile(
    rf"(?i)(?<![A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ0-9_])"
    r"(?:Số\s+hộ\s+chiếu|Hộ\s+chiếu|Passport(?:\s+No\.?|\s+Number)?|HC\s+số)"
    r"(?:\s+số)?\s*(?:[:\-–—]\s*|\s+)"
    r"(?P<val>(?<![A-Z0-9])[A-Z]{1,2}\d{7,8}(?![A-Z0-9]))"
)

_DOB_RE = re.compile(
    rf"(?i)(?<![A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ0-9_])"
    r"(?:Sinh\s+ngày|Ngày\s+sinh|Ngày\s+tháng\s+năm\s+sinh|Date\s+of\s+birth|D\.?O\.?B\.?)"
    r"\s*(?:[:\-–—]\s*|\s+)"
    r"(?P<val>(?:\d{1,2}[\/\.\-]\d{1,2}[\/\.\-](?:19|20)\d{2}|ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+(?:19|20)\d{2}))"
)

# ============================================================
# Vietnamese Character Classes
# ============================================================
_VN_UPPER = "A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ"
_VN_LOWER = "a-zàáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ"
_VN_ALPHA = _VN_UPPER + _VN_LOWER
_VN_TITLE_WORD_RE = re.compile(rf"^[{_VN_UPPER}][{_VN_LOWER}]+$")
_VN_ALLCAPS_WORD_RE = re.compile(rf"^[{_VN_UPPER}]{{2,}}$")

# ============================================================
# v2 Pattern 1: Vietnamese Enterprise Tax Code (Mã số thuế — [TAX_NN])
# Anchored strictly by contextual labels; runs BEFORE phone/id/bank.
# ============================================================
_TAX_RE = re.compile(
    rf"(?i)(?<![{_VN_ALPHA}0-9_])"
    r"(?:Mã\s+số\s+thuế(?:\s+doanh\s+nghiệp)?|Mã\s+số\s+doanh\s+nghiệp|Mã\s+số\s+DN|"
    r"M\.?\s*S\.?\s*T\.?|MSDN|Tax\s*Code|Tax\s*ID)"
    r"(?:\s+số)?\s*(?:[:\-–—]\s*|\s+)"
    r"(?P<val>(?<!\d)\d{10}(?:\s*-\s*\d{3})?(?!\d))"
    r"(?!\s*(?:vnđ|vnd|đồng|usd|eur|đ\b))"
)

# ============================================================
# v2 Pattern 2: Vietnamese Physical Addresses ([ADDR_NN])
# Anchored by explicit address labels; preserves label itself.
# ============================================================
_ADDR_LABEL_ALT = (
    r"Địa\s+chỉ\s+trụ\s+sở\s+chính|Địa\s+chỉ\s+trụ\s+sở|Địa\s+chỉ\s+thường\s+trú|"
    r"Địa\s+chỉ\s+liên\s+hệ|Địa\s+chỉ\s+giao\s+dịch|Địa\s+chỉ\s+đăng\s+ký|"
    r"Nơi\s+đăng\s+ký\s+hộ\s+khẩu\s+thường\s+trú|Hộ\s+khẩu\s+thường\s+trú|"
    r"Chỗ\s+ở\s+hiện\s+nay|Chỗ\s+ở\s+hiện\s+tại|Nơi\s+cư\s+trú|"
    r"Trụ\s+sở\s+chính|Trụ\s+sở\s+giao\s+dịch|Trụ\s+sở|Địa\s+chỉ"
)

# Case A: Label followed by ":" (captures value after colon)
# Case B: Label (+ optional "tại") + space + explicit house/street/unit starter
_ADDR_STARTER_RE = re.compile(
    rf"(?i)(?<![{_VN_ALPHA}])(?:{_ADDR_LABEL_ALT})"
    r"(?:"
    r"\s*:\s*"
    r"|"
    r"(?:\s+tại)?\s+(?=(?:Số\s+\d|Lô\s+[A-Z0-9]|Tầng\s+\d|Tòa\s+nhà|Phòng\s+\d|"
    r"Khu\s+(?:công\s+nghiệp|đô\s+thị|phố|dân\s+cư)|KCN\s+|KĐT\s+|"
    r"Thôn\s+|Ấp\s+|Tổ\s+\d|Đường\s+|Phố\s+|\d+[A-Za-z]?(?:/\d+[A-Za-z]?)*\s+))"
    r")"
)

_ADDR_STOP_FIELD_RE = re.compile(
    rf"(?i)"
    r"(?:[\s,;|\-–—]+|^)"
    r"(?:"
    r"Mã\s+số\s+thuế|Mã\s+số\s+doanh\s+nghiệp|Mã\s+số\s+DN|"
    r"Điện\s+thoại|Số\s+điện\s+thoại|Thư\s+điện\s+tử|"
    r"Người\s+đại\s+diện|Đại\s+diện(?:\s+theo\s+pháp\s+luật|\s+bởi|\s+Bên\s+[AB])?|"
    r"Do\s+ông|Do\s+bà|Chức\s+vụ|"
    r"Số\s+tài\s+khoản|Tài\s+khoản(?:\s+ngân\s+hàng)?|"
    r"Giấy\s+CNĐKDN|Giấy\s+chứng\s+nhận|Giấy\s+phép|"
    r"Sau\s+đây\s+gọi|Gọi\s+tắt|"
    r"(?:MST|MSDN|SĐT|ĐT|STK|Tel|Phone|Hotline|Email|E-mail|Fax|Website|Web|CCCD|CMND)\s*(?::|(?=\s+\[)|(?=\s+\d)|(?=\s+[\w\.-]+@))"
    r")"
)

_ADDR_ABBREV_BEFORE_DOT = {
    "tp", "tt", "tx", "kp", "p", "q", "h", "x", "đ", "t", "số", "no", "st", "str", "bldg",
}
_ADDR_DOT_SENTENCE_RE = re.compile(rf"\.\s+(?=[{_VN_UPPER}])")

_ADDR_UNIT_HINT_RE = re.compile(
    r"(?i)(?:\b(?:số|đường|phố|phường|xã|thị\s+trấn|quận|huyện|thị\s+xã|thành\s+phố|"
    r"tp\.|tỉnh|tầng|tòa\s+nhà|cao\s+ốc|chung\s+cư|khu\s+công\s+nghiệp|kcn|kđt|"
    r"khu\s+đô\s+thị|khu\s+phố|thôn|ấp|tổ|ngõ|ngách|hẻm|lô|cụm\s+công\s+nghiệp|"
    r"hà\s+nội|hồ\s+chí\s+minh|đà\s+nẵng|hải\s+phòng|cần\s+thơ|bình\s+dương|đồng\s+nai)\b|,|\d)"
)

_ADDR_PLACEHOLDER_BLACKLIST = {
    "như trên",
    "như đã nêu trên",
    "theo phụ lục",
    "theo phụ lục đính kèm",
    "chưa cập nhật",
    "không có",
    "n/a",
    "việt nam",
}

# ============================================================
# v2 Pattern 3: Vietnamese Enterprise / Organization Names ([ORG_NN])
# Never masks state, judicial, or statutory bodies.
# ============================================================
_ORG_PREFIX_RE = re.compile(
    rf"(?i)(?<![{_VN_ALPHA}])"
    r"(?:"
    r"(?:Chi\s+nhánh|Văn\s+phòng\s+đại\s+diện)\s+Công\s+ty"
    r"(?:\s+(?:TNHH(?:\s+MTV|\s+Một\s+thành\s+viên|\s+Hai\s+thành\s+viên)?|"
    r"Trách\s+nhiệm\s+hữu\s+hạn(?:\s+Một\s+thành\s+viên|\s+MTV)?|"
    r"Cổ\s+phần|CP|Hợp\s+danh|Liên\s+doanh))?"
    r"|"
    r"Tổng\s+Công\s+ty(?:\s+(?:Cổ\s+phần|CP|TNHH(?:\s+MTV)?))?"
    r"|"
    r"Công\s+ty\s+(?:"
    r"TNHH(?:\s+MTV|\s+Một\s+thành\s+viên|\s+Hai\s+thành\s+viên)?|"
    r"Trách\s+nhiệm\s+hữu\s+hạn(?:\s+Một\s+thành\s+viên|\s+Hai\s+thành\s+viên|\s+MTV)?|"
    r"Cổ\s+phần|CP|Hợp\s+danh|Liên\s+doanh"
    r")"
    r"|"
    r"Doanh\s+nghiệp\s+tư\s+nhân|DNTN"
    r"|"
    r"Tập\s+đoàn"
    r"|"
    r"Quỹ\s+đầu\s+tư"
    r"|"
    r"Ngân\s+hàng\s+(?:TMCP|Thương\s+mại\s+Cổ\s+phần|TNHH(?:\s+MTV|\s+Một\s+thành\s+viên)?)"
    r")"
    rf"(?![{_VN_ALPHA}])"
)

_ORG_LEGAL_STOP_RE = re.compile(
    rf"(?i)(?:^|[\s\-–—])(?:"
    r"sau\s+đây|gọi\s+tắt|gọi\s+là|trụ\s+sở|địa\s+chỉ|"
    r"mã\s+số\s+thuế|mã\s+số\s+doanh\s+nghiệp|mã\s+số\s+dn|"
    r"đại\s+diện|do\s+ông|do\s+bà|điện\s+thoại|số\s+tài\s+khoản|"
    r"giấy\s+cnđkdn|giấy\s+phép|theo\s+hợp\s+đồng|theo\s+quy\s+định|"
    r"bên\s+[abc]\b|mst\b|msdn\b|sđt\b|email\b|fax\b|stk\b|cccd\b|cmnd\b"
    r")"
)

_ORG_HARD_DELIM_RE = re.compile(r"[,;:()\[\]\r\n\"'“”|]|(?<!\bTP)(?<!\bTT)(?<!\bTX)(?<!\bQ)(?<!\bP)\.(?:\s|$)")

# Lowercase 2nd-syllable Vietnamese business descriptors allowed after a Title-Cased word inside a company name
_ORG_LOWER_DESCRIPTORS = {
    "nghệ", "dựng", "mại", "vụ", "tư", "triển", "xuất", "nhập", "khẩu", "thông",
    "thuật", "tải", "pháp", "vấn", "tế", "thương", "sản", "chính", "hàng", "hiểm",
    "lịch", "dục", "phẩm", "lượng", "trường", "tầng", "khí", "tử", "mềm", "cáo",
    "hợp", "số", "vệ", "lực", "viên", "tin", "động", "hóa", "liệu", "bị", "máy",
    "móc", "nông", "lâm", "ngư", "dược", "tâm", "nam", "bắc", "đông", "tây",
    "trung", "quốc", "hội", "trình", "nhà", "đất", "ốc", "phố", "xanh", "mới",
    "sạch", "nhanh", "toàn", "cầu", "việt", "nghiệp", "đội", "bạc", "đá", "quý",
    "hữu", "hạn", "nhiệm", "phần", "danh", "doanh", "nhân", "sở", "cứu", "trí",
    "tuệ", "sinh", "học", "khoa", "công", "đầu", "phát", "xây", "dịch", "giải",
    "viễn", "bưu", "vận", "ngoại", "nội", "thất", "may", "mặc", "dệt", "da",
    "giày", "gỗ", "giấy", "nhựa", "thép", "xi", "măng", "khoáng", "dầu", "xăng",
    "điện", "nước", "truyền", "hình", "sách", "in", "ấn", "bao", "bì", "logistics",
    "tổng", "thoát", "chiếu", "sáng", "đô", "thị", "hạ", "cảng",
    "biển", "không", "đường", "sắt", "bộ", "thủy", "lợi", "chế", "biến",
    "lắp", "ráp", "thiết", "kế", "thi", "giám", "sát", "kiểm", "định",
    "chứng", "khoán", "quỹ", "tín", "dụng", "trực", "tuyến", "nhánh", "phòng",
    "vực", "dầu", "xăng", "khu", "cụm",
}

_ORG_CONNECTORS = {"và", "&", "-", "–", "—"}

# Verb / clause-starter bigrams that ALWAYS end a company name even if the first word overlaps a descriptor
_ORG_CLAUSE_STOP_BIGRAMS = {
    "thông báo", "giao hàng", "giao dịch", "bảo đảm", "bảo mật", "bảo hành",
    "phát hành", "thanh toán", "cung cấp", "chấm dứt", "đơn phương", "đồng ý",
    "cam kết", "thuê mặt", "thuê văn", "thuê nhà", "mua hàng", "chuyển giao",
    "chuyển nhượng", "sử dụng", "thực hiện", "vi phạm", "yêu cầu", "đề nghị",
    "xác nhận", "bàn giao", "hoàn trả", "tiến hành", "chịu trách", "có trách",
    "có quyền", "phải trả", "được quyền", "không được", "sẽ chịu", "cấp phép",
    "hợp đồng", "hợp tác", "ký kết", "phát sinh", "nộp phạt", "bồi thường",
}

# Words that clearly end a company name and begin a legal clause / verb phrase
_ORG_CLAUSE_VERBS = {
    "có", "là", "phải", "được", "không", "sẽ", "đã", "đang", "bị", "do", "cho",
    "với", "về", "từ", "theo", "khi", "nếu", "trở", "lên", "cam", "kết", "đồng",
    "ý", "chịu", "thanh", "cung", "ký", "bán", "thực", "hiện", "vi", "phạm",
    "nhận", "trả", "yêu", "bảo", "chấm", "dứt", "đơn", "phương", "tại", "trong",
    "ngoài", "trên", "dưới", "giữa", "của", "cũng", "hoặc", "hay", "nhưng",
    "mà", "nên", "vì", "bởi", "nhằm", "để", "nộp", "gửi", "lập", "bàn", "thông",
    "báo", "xác", "đề", "nghị", "hủy", "tạm", "ngừng", "đình", "chỉ", "chuyển",
    "nhượng", "ủy", "quyền", "sử", "tiến", "hành", "duy", "trì", "đảm",
}

# Protected state, judicial, arbitration, regulatory & statutory bodies — NEVER mask
_STATE_OR_LEGAL_BODY_RE = re.compile(
    r"(?i)(?:"
    r"tòa\s+án|toà\s+án|tand\b|bộ\s+tư\s+pháp|bộ\s+công\s+an|bộ\s+tài\s+chính|"
    r"bộ\s+công\s+thương|bộ\s+lao\s+động|bộ\s+kế\s+hoạch|bộ\s+xây\s+dựng|"
    r"bộ\s+thông\s+tin|bộ\s+khoa\s+học|bộ\s+tài\s+nguyên|bộ\s+y\s+tế|bộ\s+giáo\s+dục|"
    r"bộ\s+ngoại\s+giao|bộ\s+quốc\s+phòng|bộ\s+nội\s+vụ|bộ\s+nông\s+nghiệp|"
    r"trung\s+tâm\s+trọng\s+tài|\bviac\b|trọng\s+tài\s+(?:thương\s+mại|quốc\s+tế)|"
    r"chính\s+phủ|quốc\s+hội|ủy\s+ban\s+nhân\s+dân|uỷ\s+ban\s+nhân\s+dân|\bubnd\b|"
    r"hội\s+đồng\s+nhân\s+dân|\bhđnd\b|viện\s+kiểm\s+sát|\bvksnd\b|"
    r"sở\s+kế\s+hoạch|sở\s+tư\s+pháp|sở\s+tài\s+chính|sở\s+công\s+thương|sở\s+lao\s+động|"
    r"cục\s+thuế|chi\s+cục\s+thuế|tổng\s+cục\s+thuế|hải\s+quan|kho\s+bạc\s+nhà\s+nước|"
    r"ngân\s+hàng\s+nhà\s+nước|bảo\s+hiểm\s+xã\s+hội\s+việt\s+nam|"
    r"cộng\s+hòa\s+xã\s+hội\s+chủ\s+nghĩa\s+việt\s+nam|"
    r"\bbộ\s+luật\b|\bluật\s+(?:thương\s+mại|dân\s+sự|lao\s+động|doanh\s+nghiệp|đầu\s+tư|"
    r"sở\s+hữu\s+trí\s+tuệ|bảo\s+vệ\s+dữ\s+liệu|đất\s+đai|nhà\s+ở|kinh\s+doanh|đấu\s+thầu|thuế)\b|"
    r"\bnghị\s+định\b|\bthông\s+tư\b|\bpháp\s+lệnh\b"
    r")"
)

_GENERIC_ORG_TAILS = {
    "", "a", "b", "c", "x", "y", "z", "một thành viên", "mtv",
    "hai thành viên", "trở lên", "hai thành viên trở lên",
}

# ============================================================
# v2 Pattern 4: Vietnamese Full Personal Names ([PERSON_NN])
# Anchored strictly by role / honorific labels; strong anti-FP guards.
# ============================================================
_PERSON_ROLE_ANCHOR_ALT = (
    r"Người\s+đại\s+diện\s+theo\s+pháp\s+luật|"
    r"Người\s+đại\s+diện\s+theo\s+ủy\s+quyền|"
    r"Đại\s+diện\s+theo\s+pháp\s+luật|"
    r"Đại\s+diện\s+theo\s+ủy\s+quyền|"
    r"Người\s+đại\s+diện|"
    r"Đại\s+diện\s+bởi|"
    r"Đại\s+diện(?:\s+Bên\s+[AB])?(?=\s*:)|"
    r"Người\s+lao\s+động|"
    r"Chủ\s+tài\s+khoản|"
    r"Bên\s+nhận\s+ủy\s+quyền|"
    r"Kỹ\s+sư(?:\s+phụ\s+trách)?|"
    r"Luật\s+sư(?:\s+đại\s+diện)?|"
    r"Kế\s+toán\s+trưởng|"
    r"Giám\s+đốc\s+dự\s+án|"
    r"Người\s+phụ\s+trách|"
    r"Ký\s+tên|"
    r"Họ\s+và\s+tên|"
    r"Họ\s+tên"
)

_PERSON_ANCHOR_RE = re.compile(
    rf"(?i)(?<![{_VN_ALPHA}])"
    r"(?:"
    rf"(?P<role>{_PERSON_ROLE_ANCHOR_ALT})"
    r"(?:[ \t]*[:\-–—][ \t]*|[ \t]+)"
    r"(?:(?:Ông/Bà|Ông|Bà)[ \t]*[:.]?[ \t]+)?"
    r"|"
    r"(?:Ông/Bà|Ông|Bà)(?:[ \t]*[:.][ \t]*|[ \t]+)"
    r")"
)

# Signature block newline variant: "Ký tên:\nNguyễn Văn Minh"
_PERSON_SIGN_NL_RE = re.compile(
    rf"(?i)(?<![{_VN_ALPHA}])Ký\s+tên[ \t]*:?[ \t]*\r?\n[ \t]*(?:(?:Ông|Bà)[ \t]+)?"
)

# Common Vietnamese surnames (for validating ALL-CAPS personal names safely)
_VN_SURNAMES_UPPER = {
    "NGUYỄN", "TRẦN", "LÊ", "PHẠM", "HOÀNG", "HUỲNH", "PHAN", "VŨ", "VÕ",
    "ĐẶNG", "BÙI", "ĐỖ", "HỒ", "NGÔ", "DƯƠNG", "LÝ", "ĐÀO", "ĐOÀN", "VƯƠNG",
    "TRỊNH", "ĐINH", "LÂM", "PHÙNG", "MAI", "TÔ", "TRƯƠNG", "CHÂU", "TẠ",
    "CAO", "LƯƠNG", "LƯU", "THÁI", "HÀ", "TĂNG", "NGHIÊM", "QUÁCH", "KHUẤT",
    "KHỔNG", "TÔN", "MẠC", "CHU", "LA", "DOÃN", "NÔNG", "LỤC", "TRIỆU",
    "NGUYEN", "TRAN", "LE", "PHAM", "HOANG", "HUYNH", "PHAN", "VU", "VO",
    "DANG", "BUI", "DO", "HO", "NGO", "DUONG", "LY", "DAO", "DOAN", "VUONG",
    "TRINH", "DINH", "LAM", "PHUNG", "TRUONG", "CHAU", "LUONG", "LUU", "THAI",
}

# Geographic/administrative prefixes and fixed toponyms that contain "Bà"/"Ông" (NOT personal honorifics)
_GEO_BEFORE_HONORIFIC_RE = re.compile(
    rf"(?i)(?<![{_VN_ALPHA}])(?:"
    r"tỉnh|thành\s+phố|tp\.?|quận|q\.|huyện|h\.|phường|p\.|xã|x\.|"
    r"thị\s+xã|tx\.?|thị\s+trấn|tt\.?|đường|phố|ngõ|hẻm|ngách|"
    r"cầu|chợ|công\s+viên|bệnh\s+viện|trường|chùa|đền|miếu|núi|sông|hồ|hai"
    r")[ \t]+$"
)

_TOPONYM_WITH_HONORIFIC_RE = re.compile(
    rf"(?i)^(?:bà[ \t]+(?:rịa|triệu|điểm|hom|quẹo|nà|huyện[ \t]+thanh[ \t]+quan)|"
    r"ông[ \t]+(?:ích[ \t]+khiêm|tạ|lãnh))"
    rf"(?![{_VN_ALPHA}])"
)

# Field labels / role titles / geographic terms that MUST stop a person-name scan if encountered mid-line
_PERSON_STOP_BIGRAMS = {
    "chức vụ", "chức danh", "sinh ngày", "ngày sinh", "quốc tịch", "địa chỉ",
    "trụ sở", "điện thoại", "ngân hàng", "tài khoản", "mã số", "giới tính",
    "nơi sinh", "dân tộc", "hộ khẩu", "thường trú", "chỗ ở", "nơi cư",
    "cấp ngày", "nơi cấp", "hiệu lực", "vị trí", "phòng ban", "bộ phận",
    "công ty", "giấy tờ", "hộ chiếu", "giám đốc", "tổng giám", "phó giám",
    "phó tổng", "chủ tịch", "phó chủ", "trưởng phòng", "phó phòng", "kế toán",
    "luật sư", "thành viên", "đại diện", "bên a", "bên b", "bên c",
    "bên mua", "bên bán", "bên thuê", "bên giao", "bên nhận", "tập đoàn",
    "chi nhánh", "doanh nghiệp", "tòa án", "toà án", "việt nam", "hà nội",
    "đà nẵng", "hải phòng", "cần thơ", "hồ chí", "sài gòn", "phụ lục",
    "hợp đồng", "điều khoản", "chữ ký", "ký tên", "họ tên", "chủ tài",
    "người đại", "người lao", "số tài", "số điện", "thư điện", "cộng hòa",
    "độc lập", "bộ luật", "trung tâm", "trọng tài", "chính phủ", "quốc hội",
    "bộ tư", "bộ công", "sở kế", "ủy ban", "viện kiểm",
    "thành phố", "thị xã", "thị trấn", "rịa vũng", "vũng tàu", "bà rịa",
    "bà trưng", "bà triệu", "bà điểm", "ích khiêm", "hoàn kiếm", "ba đình",
    "đống đa", "cầu giấy", "tân bình", "bình thạnh", "thủ đức", "khu vực",
}

_PERSON_STOP_UNIGRAMS = {
    "sđt", "cccd", "cmnd", "mst", "msdn", "stk", "email", "fax", "tel",
    "phone", "điều", "khoản", "mục", "chương", "bên", "tp", "ubnd", "viac",
    "ông", "bà", "và", "hoặc", "của", "với", "tại", "theo", "bởi", "cùng",
    "nhưng", "nếu", "không", "được", "phải", "này", "đó",
    "quận", "huyện", "tỉnh", "phường", "xã", "đường", "phố", "rịa",
}

_PERSON_FORBIDDEN_EXACT = {
    "bên a", "bên b", "bên c", "bên mua", "bên bán", "bên thuê", "bên cho thuê",
    "bên giao", "bên nhận", "các bên", "hai bên", "giám đốc", "tổng giám đốc",
    "phó giám đốc", "phó tổng giám đốc", "chủ tịch", "phó chủ tịch",
    "trưởng phòng", "phó phòng", "kế toán trưởng", "người đại diện",
    "đại diện pháp luật", "người lao động", "người sử dụng lao động",
    "công ty", "tập đoàn", "doanh nghiệp", "chi nhánh", "ngân hàng",
    "việt nam", "hà nội", "hồ chí minh", "tp.hcm", "tp hcm", "đà nẵng",
    "hải phòng", "cần thơ", "bình dương", "đồng nai", "sài gòn",
    "sđt", "cccd", "cmnd", "mst", "msdn", "stk", "email",
    "tòa án", "toà án", "trọng tài", "chính phủ", "quốc hội",
    "bộ tư pháp", "bộ công an", "sở kế hoạch", "cộng hòa", "độc lập",
    "hợp đồng", "phụ lục", "điều khoản", "bộ luật", "luật thương mại",
    "luật dân sự", "luật lao động", "luật doanh nghiệp", "nghị định",
    "thông tư", "pháp luật", "theo pháp luật", "theo ủy quyền", "kính gửi",
    "chức vụ", "địa chỉ", "trụ sở", "ký tên", "họ tên", "họ và tên",
    "chủ tài khoản", "ghi rõ", "đóng dấu", "đại diện", "đại diện bên a",
    "đại diện bên b",
}

# Bare country/city/province names that NER LOC/ADDR/ORG must NOT mask
_BARE_GEO_NAMES = {
    "việt nam", "hà nội", "tp.hcm", "tp. hcm", "tp hcm", "hồ chí minh",
    "tp. hồ chí minh", "thành phố hồ chí minh", "thành phố hà nội",
    "đà nẵng", "hải phòng", "cần thơ", "bình dương", "đồng nai", "huế",
    "nha trang", "vũng tàu", "long an", "bắc ninh", "quảng ninh", "sài gòn",
    "bà rịa vũng tàu", "bà rịa - vũng tàu", "bà rịa", "ha noi", "ho chi minh",
    "viet nam", "da nang", "hai phong", "can tho",
}


# ============================================================
# Internal Span & Token Helpers
# ============================================================

def _find_token_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def _overlaps_any(start: int, end: int, spans: Iterable[tuple[int, int]]) -> bool:
    for s, e in spans:
        if start < e and end > s:
            return True
    return False


def _apply_span_replacements(
    text: str,
    spans: list[tuple[int, int, str]],
    prefix: str,
    vault: dict[str, str],
    counters: dict[str, int],
    seen_values: dict[str, str],
) -> tuple[str, int]:
    """
    Safely replace non-overlapping (start, end, val) spans with deduplicated tokens,
    skipping any span overlapping existing vault placeholders.
    Returns (updated_text, replaced_occurrence_count).
    """
    if not spans:
        return text, 0

    existing_tokens = _find_token_spans(text)

    # Filter out invalid spans, spans overlapping existing tokens, or spans containing tokens
    clean_spans: list[tuple[int, int, str]] = []
    for start, end, val in sorted(spans, key=lambda item: (item[0], -(item[1] - item[0]))):
        if start < 0 or end <= start or not val:
            continue
        if _TOKEN_RE.search(val):
            continue
        if _overlaps_any(start, end, existing_tokens):
            continue
        if clean_spans and start < clean_spans[-1][1]:
            continue
        clean_spans.append((start, end, val))

    if not clean_spans:
        return text, 0

    # Assign tokens strictly in order of first appearance
    resolved: list[tuple[int, int, str]] = []
    for start, end, val in clean_spans:
        token = seen_values.get(val)
        if token is None:
            counters[prefix] = counters.get(prefix, 0) + 1
            token = f"[{prefix}_{counters[prefix]:02d}]"
            seen_values[val] = token
            vault[token] = val
        resolved.append((start, end, token))

    # Rebuild string in O(N) without cross-contaminating neighboring text
    parts: list[str] = []
    cursor = 0
    for start, end, token in resolved:
        parts.append(text[cursor:start])
        parts.append(token)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts), len(resolved)


# ============================================================
# Entity Extraction Helpers
# ============================================================

def _extract_tax_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for m in _TAX_RE.finditer(text):
        s, e = m.span("val")
        val = text[s:e]
        spans.append((s, e, val))
    return spans


def _is_valid_address(val: str) -> bool:
    cleaned = val.strip()
    if len(cleaned) < 6:
        return False
    low = cleaned.lower()
    if low in _ADDR_PLACEHOLDER_BLACKLIST:
        return False
    if re.fullmatch(r"[\._\-\s/]+", cleaned):
        return False
    if _STATE_OR_LEGAL_BODY_RE.fullmatch(cleaned):
        return False
    return bool(_ADDR_UNIT_HINT_RE.search(cleaned))


def _extract_addr_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for m in _ADDR_STARTER_RE.finditer(text):
        val_start = m.end()
        nl_idx = text.find("\n", val_start)
        cr_idx = text.find("\r", val_start)
        line_end = len(text)
        if nl_idx != -1:
            line_end = min(line_end, nl_idx)
        if cr_idx != -1:
            line_end = min(line_end, cr_idx)

        candidate_slice = text[val_start:line_end]
        if not candidate_slice:
            continue

        cut = len(candidate_slice)

        # Stop before any existing vault token
        tok_m = _TOKEN_RE.search(candidate_slice)
        if tok_m:
            cut = min(cut, tok_m.start())

        # Stop before next field label (MST, SĐT, Email, Fax, Đại diện, STK, ...)
        field_m = _ADDR_STOP_FIELD_RE.search(candidate_slice[:cut])
        if field_m:
            cut = min(cut, field_m.start())

        # Stop before a new sentence following an inline address (preserving P., Q., TP., tp., ...)
        sub = candidate_slice[:cut]
        for sent_m in _ADDR_DOT_SENTENCE_RE.finditer(sub):
            before = sub[: sent_m.start()]
            prev_tok_m = re.search(rf"[{_VN_ALPHA}]+$", before)
            if prev_tok_m and prev_tok_m.group(0).lower() in _ADDR_ABBREV_BEFORE_DOT:
                continue
            cut = min(cut, sent_m.start())
            break

        raw_val = candidate_slice[:cut]
        trimmed = raw_val.rstrip(" \t,;.-–—|/")
        if not trimmed:
            continue

        val_end = val_start + len(trimmed)
        if _is_valid_address(trimmed):
            spans.append((val_start, val_end, trimmed))
    return spans


def _is_org_cap_token(tok: str) -> bool:
    """True for Title-Cased, ALL-CAPS, or mixed-case brand/alphanumeric words (e.g. 'Minh', 'ABC', 'Shopee', 'A&B', '365')."""
    if not tok:
        return False
    if tok[0].isupper():
        return True
    if any(ch.isupper() for ch in tok):
        return True
    if re.fullmatch(r"\d+[A-Za-zÀ-ỹ]*", tok):
        return True
    return False


def _extract_org_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for m in _ORG_PREFIX_RE.finditer(text):
        org_start = m.start()
        prefix_end = m.end()

        # Bound scan to the current line / hard delimiter / existing token / legal stop marker
        window = text[prefix_end : min(len(text), prefix_end + 180)]
        cut = len(window)

        delim_m = _ORG_HARD_DELIM_RE.search(window)
        if delim_m:
            cut = min(cut, delim_m.start())

        tok_m = _TOKEN_RE.search(window[:cut])
        if tok_m:
            cut = min(cut, tok_m.start())

        legal_m = _ORG_LEGAL_STOP_RE.search(window[:cut])
        if legal_m:
            cut = min(cut, legal_m.start())

        bounded = window[:cut]
        if not bounded or not bounded[0].isspace():
            continue

        # Walk tokens left-to-right (max 14 tokens, linear time)
        token_matches = list(re.finditer(r"\S+", bounded))
        if not token_matches:
            continue

        last_valid_end = 0
        has_capitalized_name_word = False
        consecutive_lower_desc = 0
        saw_cap_before = False
        prev_was_allcaps = False

        for idx, tm in enumerate(token_matches[:14]):
            word = tm.group(0)
            word_low = word.lower()

            # Stop before a second organization connected by "và" / "&" / "-"
            if word_low in _ORG_CONNECTORS:
                rest_after = bounded[tm.end() :].lstrip()
                if not rest_after:
                    break
                if _ORG_PREFIX_RE.match(rest_after) or re.match(r"(?i)^bên\s+[abc]\b", rest_after):
                    break
                consecutive_lower_desc = 0
                prev_was_allcaps = False
                continue

            if _is_org_cap_token(word):
                # Stop if a capitalized legal clause starter begins a new phrase after at least 1 name word
                if idx > 0 and word_low in {"điều", "khoản", "chương", "mục", "phụ", "bên"}:
                    break
                has_capitalized_name_word = True
                saw_cap_before = True
                prev_was_allcaps = bool(_VN_ALLCAPS_WORD_RE.match(word))
                consecutive_lower_desc = 0
                last_valid_end = tm.end()
                continue

            # Lowercase word — stop immediately on verb/clause bigrams (e.g. "thông báo", "giao hàng")
            next_word_low = token_matches[idx + 1].group(0).lower() if idx + 1 < len(token_matches) else ""
            if next_word_low and f"{word_low} {next_word_low}" in _ORG_CLAUSE_STOP_BIGRAMS:
                break

            if word_low in _ORG_CLAUSE_VERBS and word_low not in _ORG_LOWER_DESCRIPTORS:
                break

            if word_low in _ORG_LOWER_DESCRIPTORS:
                # Special case: "số <digits>" inside company names (e.g. "Xây dựng số 1")
                if word_low == "số" and next_word_low and re.fullmatch(r"\d+[a-z]*", next_word_low):
                    consecutive_lower_desc = 0
                    prev_was_allcaps = False
                    last_valid_end = tm.end()
                    continue
                # Lowercase 2nd-syllable Vietnamese descriptors follow Title-Cased words, not ALL-CAPS acronyms
                if saw_cap_before and not prev_was_allcaps and consecutive_lower_desc < 2:
                    consecutive_lower_desc += 1
                    last_valid_end = tm.end()
                    continue
                # Allow leading lowercase descriptors ONLY if followed later by a capitalized proper name
                if not saw_cap_before and consecutive_lower_desc < 3:
                    consecutive_lower_desc += 1
                    continue
            break

        if not has_capitalized_name_word or last_valid_end <= 0:
            continue

        raw_tail = bounded[:last_valid_end].rstrip(" \t-–—&")
        if not raw_tail:
            continue

        full_end = prefix_end + len(raw_tail)
        candidate = text[org_start:full_end].strip()
        tail_clean = raw_tail.strip().lower()

        if tail_clean in _GENERIC_ORG_TAILS:
            continue
        if len(tail_clean) <= 1:
            continue
        if _STATE_OR_LEGAL_BODY_RE.search(candidate):
            continue

        spans.append((org_start, org_start + len(candidate), candidate))
    return spans


def _is_valid_person_name(name: str, *, allow_allcaps: bool = True) -> bool:
    cleaned = name.strip()
    if not cleaned or _TOKEN_RE.search(cleaned):
        return False
    if any(ch.isdigit() for ch in cleaned):
        return False

    words = cleaned.split(" ")
    if not (2 <= len(words) <= 5):
        return False

    low = cleaned.lower()
    if low in _PERSON_FORBIDDEN_EXACT:
        return False
    if _STATE_OR_LEGAL_BODY_RE.search(cleaned):
        return False

    # Reject if any forbidden bigram or prefix appears
    if words[0].lower() in _PERSON_STOP_UNIGRAMS:
        return False
    for i in range(len(words) - 1):
        if f"{words[i].lower()} {words[i + 1].lower()}" in _PERSON_STOP_BIGRAMS:
            return False

    all_title = all(_VN_TITLE_WORD_RE.match(w) for w in words)
    if all_title:
        return True

    # Support Vietnamese placeholder full names like "Nguyễn Văn A" (>=2 Title-Case words + 1 uppercase letter)
    if (
        len(words) >= 3
        and all(_VN_TITLE_WORD_RE.match(w) for w in words[:-1])
        and re.fullmatch(rf"[{_VN_UPPER}]", words[-1])
    ):
        return True

    if allow_allcaps and all(_VN_ALLCAPS_WORD_RE.match(w) for w in words):
        # Require a known Vietnamese surname to avoid masking ALL-CAPS headings like "GIÁM ĐỐC"
        if words[0] in _VN_SURNAMES_UPPER:
            return True

    return False


def _scan_person_candidate(text: str, start_pos: int) -> tuple[int, int, str] | None:
    """Scan 2..5 single-space-separated Vietnamese name words starting at start_pos."""
    if start_pos >= len(text):
        return None
    window = text[start_pos : min(len(text), start_pos + 80)]
    if not window or window[0] in " \t\r\n[":
        return None

    # Split strictly on single spaces; stop at double-space, tab, newline, or punctuation
    word_matches: list[tuple[int, int, str]] = []
    pos = 0
    while len(word_matches) < 5 and pos < len(window):
        wm = re.match(rf"[{_VN_ALPHA}]+", window[pos:])
        if not wm:
            break
        w_start = pos
        w_end = pos + wm.end()
        word = wm.group(0)

        # Peek at immediate char after word: if '.' (like TP.HCM) or ':' (field label), reject this word
        after_ch = window[w_end : w_end + 1]
        if after_ch in (":", "."):
            # Allow trailing sentence period ONLY if word is valid name word & not followed by another word without space
            if after_ch == ":" or (w_end + 1 < len(window) and window[w_end + 1].isalpha()):
                break

        # Must be Title-Case, ALL-CAPS, or single-letter trailing initial after >=2 Title-Case words (e.g. "Nguyễn Văn A")
        is_trailing_initial = (
            len(word_matches) >= 2
            and not _VN_ALLCAPS_WORD_RE.match(word_matches[0][2])
            and bool(re.fullmatch(rf"[{_VN_UPPER}]", word))
        )
        if not (_VN_TITLE_WORD_RE.match(word) or _VN_ALLCAPS_WORD_RE.match(word) or is_trailing_initial):
            break
        if word_matches and not is_trailing_initial:
            first_is_allcaps = bool(_VN_ALLCAPS_WORD_RE.match(word_matches[0][2]))
            cur_is_allcaps = bool(_VN_ALLCAPS_WORD_RE.match(word))
            if first_is_allcaps != cur_is_allcaps:
                break

        # Stop before unigram field/legal keywords
        w_low = word.lower()
        if w_low in _PERSON_STOP_UNIGRAMS:
            break

        # Stop before 2-word field labels or job titles (e.g. "Chức vụ", "Sinh ngày", "Giám đốc", "Việt Nam")
        next_word_m = re.match(rf" ([{_VN_ALPHA}]+)", window[w_end:])
        if next_word_m:
            bigram = f"{w_low} {next_word_m.group(1).lower()}"
            if bigram in _PERSON_STOP_BIGRAMS:
                break

        word_matches.append((w_start, w_end, word))

        # Only advance across a SINGLE ASCII space (multiple spaces/tab/newline end the name)
        if window[w_end : w_end + 1] == " " and window[w_end + 1 : w_end + 2] != " ":
            pos = w_end + 1
        else:
            break

    if len(word_matches) < 2:
        return None

    # Trim longest valid prefix of 2..5 words
    for count in range(len(word_matches), 1, -1):
        end_rel = word_matches[count - 1][1]
        cand = window[:end_rel]
        if _is_valid_person_name(cand):
            return (start_pos, start_pos + end_rel, cand)
    return None


def _extract_person_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    seen_starts: set[int] = set()

    for pattern in (_PERSON_ANCHOR_RE, _PERSON_SIGN_NL_RE):
        for m in pattern.finditer(text):
            # Guard standalone "Ông"/"Bà" against Vietnamese toponyms & admin/court phrases
            # (e.g. "tỉnh Bà Rịa Vũng Tàu", "quận Hai Bà Trưng", "Đường Bà Triệu", "Ông Ích Khiêm")
            has_role = bool(m.groupdict().get("role")) if pattern is _PERSON_ANCHOR_RE else True
            if not has_role:
                before_slice = text[max(0, m.start() - 32) : m.start()]
                if _GEO_BEFORE_HONORIFIC_RE.search(before_slice):
                    continue
                if _TOPONYM_WITH_HONORIFIC_RE.match(text[m.start() : m.start() + 40]):
                    continue

            cand_start = m.end()
            if cand_start in seen_starts:
                continue
            found = _scan_person_candidate(text, cand_start)
            if found is not None:
                seen_starts.add(found[0])
                spans.append(found)

    # Propagate exact occurrences of already-verified personal names within the same document
    # (e.g., header has "Ông Nguyễn Văn Minh", later signature line has bare "Nguyễn Văn Minh")
    if spans:
        verified_names = sorted({val for _, _, val in spans}, key=len, reverse=True)
        existing_spans = [(s, e) for s, e, _ in spans]
        for name in verified_names:
            pat = re.compile(rf"(?<![{_VN_ALPHA}]){re.escape(name)}(?![{_VN_ALPHA}])")
            for pm in pat.finditer(text):
                if not _overlaps_any(pm.start(), pm.end(), existing_spans):
                    spans.append((pm.start(), pm.end(), name))
                    existing_spans.append((pm.start(), pm.end()))

    return spans


# ============================================================
# Public Smart PII Token Vault API
# ============================================================

def _extract_passport_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for m in _PASSPORT_RE.finditer(text):
        val = m.group("val").strip()
        s, e = m.start("val"), m.end("val")
        if val and not _TOKEN_RE.search(val):
            spans.append((s, e, val))
    return spans


def _extract_dob_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for m in _DOB_RE.finditer(text):
        val = m.group("val").strip()
        s, e = m.start("val"), m.end("val")
        if val and not _TOKEN_RE.search(val):
            spans.append((s, e, val))
    return spans


# ============================================================
# Optional Pass 4: Local PhoBERT Legal PII NER (ONNX INT8, 0 MB VRAM)
# Zero-overhead when PII_NER_ONNX_DIR is unset (safe for 512MB Render Free Tier).
# When configured locally, catches unanchored Vietnamese PERSON/ORG/ADDR entities
# while preserving all anti-false-positive court/statute/token guards.
# ============================================================
_ONNX_NER_STATE: dict[str, object] = {"loaded_path": None, "tok": None, "ort": None, "id2label": None, "failed": False}
_NER_ALLOWED_LABELS = {"PERSON", "ORG", "ADDR"}


class _FastTokAdapter:
    """Lightweight wrapper around Rust `tokenizers` (v0.x & v1.0+) matching AutoTokenizer word-encode interface (zero torch/transformers)."""

    def __init__(self, tok_json_path: Path):
        from tokenizers import Tokenizer as _FastTok

        ft = _FastTok.from_file(str(tok_json_path))
        self._tok = ft.compile() if hasattr(ft, "compile") else ft
        self.cls_token_id = self._pick_id(("[CLS]", "<s>"), 2)
        self.sep_token_id = self._pick_id(("[SEP]", "</s>"), 3)
        self.unk_token_id = self._pick_id(("[UNK]", "<unk>"), 1)

    def _pick_id(self, cands: tuple[str, ...], default: int) -> int:
        for c in cands:
            tid = self._tok.token_to_id(c)
            if tid is not None:
                return int(tid)
        return default

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)


def _get_onnx_pii_ner():
    model_dir = os.getenv("PII_NER_ONNX_DIR", "").strip()
    if not model_dir:
        return None
    if _ONNX_NER_STATE["loaded_path"] == model_dir:
        return None if _ONNX_NER_STATE["failed"] else (_ONNX_NER_STATE["tok"], _ONNX_NER_STATE["ort"], _ONNX_NER_STATE["id2label"])
    _ONNX_NER_STATE["loaded_path"] = model_dir
    _ONNX_NER_STATE["failed"] = False
    try:
        import json as _json
        import onnxruntime as ort

        local_p = Path(model_dir)
        onnx_file = "model_quantized.onnx"
        tok_json_path = Path()
        if local_p.is_dir():
            for cand in ("model_quantized.onnx", "model.onnx"):
                if (local_p / cand).exists():
                    onnx_file = cand
                    break
            onnx_path = local_p / onnx_file
            cfg_path = local_p / "config.json"
            if (local_p / "tokenizer.json").is_file():
                tok_json_path = local_p / "tokenizer.json"
        else:
            from huggingface_hub import hf_hub_download
            onnx_path = Path(hf_hub_download(model_dir, onnx_file))
            cfg_path = Path(hf_hub_download(model_dir, "config.json"))
            try:
                tok_json_path = Path(hf_hub_download(model_dir, "tokenizer.json"))
            except Exception:
                tok_json_path = Path()

        tok = None
        if tok_json_path.is_file():
            try:
                tok = _FastTokAdapter(tok_json_path)
            except Exception:
                tok = None
        if tok is None:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model_dir)

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        cfg_data = _json.loads(cfg_path.read_text(encoding="utf-8"))
        id2label = {int(k): str(v) for k, v in (cfg_data.get("id2label") or {}).items()}
        _ONNX_NER_STATE.update({"tok": tok, "ort": sess, "id2label": id2label})
        return tok, sess, id2label
    except Exception as e:
        logging.warning("Không tải được Legal PII NER ONNX (%s); dùng PII Vault Regex v2.5.", e)
        _ONNX_NER_STATE["failed"] = True
        return None


# Contract/document headings & structural lines that NER ORG/PERSON/ADDR must NEVER mask
_DOC_HEADING_LINE_RE = re.compile(
    r"(?i)^\s*(?:"
    r"cộng\s+hòa\s+xã\s+hội|cong\s+hoa\s+xa\s+hoi|"
    r"độc\s+lập\s*[-–—]\s*tự\s+do|doc\s+lap\s*[-–—]\s*tu\s+do|"
    r"hợp\s+đồng|hop\s+dong|phụ\s+lục|phu\s+luc|biên\s+bản|bien\s+ban|"
    r"thỏa\s+thuận|thoả\s+thuận|thoa\s+thuan|cam\s+kết|cam\s+ket|"
    r"giấy\s+ủy\s+quyền|giay\s+uy\s+quyen|quy\s+chế|quy\s+che|nội\s+quy|noi\s+quy|"
    r"chương\s+[ivxlcdm0-9]+|điều\s+\d+|dieu\s+\d+"
    r")\b"
)

_NER_ORG_FORBIDDEN_RE = re.compile(
    r"(?i)(?:^|\b)(?:"
    r"hợp\s+đồng|hop\s+dong|phụ\s+lục|phu\s+luc|biên\s+bản|bien\s+ban|"
    r"điều\s+khoản|dieu\s+khoan|bên\s+[abc]\b|ben\s+[abc]\b|"
    r"giá\s+trị\s+hợp\s+đồng|phạt\s+vi\s+phạm|bồi\s+thường\s+thiệt\s+hại|"
    r"mọi\s+tranh\s+chấp|quyền\s+và\s+nghĩa\s+vụ|"
    r"tax\s+code|tax\s+id|bank\s+account|mã\s+số\s+thuế|số\s+điện\s+thoại|địa\s+chỉ"
    r")"
)

_NER_GEO_START_RE = re.compile(
    r"(?i)^\s*(?:đường|duong|phố|pho|quận|quan|huyện|huyen|tỉnh|tinh|thành\s+phố|thanh\s+pho|phường|phuong|xã|xa|bà\s+rịa)\b"
)

_NER_ADDR_SPECIFIC_RE = re.compile(
    r"(?i)(?:\b(?:số|so|lô|lo|tầng|tang|tòa\s+nhà|toa\s+nha|phòng|phong|kcn|kđt|kdt|"
    r"khu\s+công\s+nghiệp|khu\s+đô\s+thị|thôn|thon|ấp|ap|tổ|to|ngõ|ngo|hẻm|hem)\s+[a-z0-9]|\b\d+[a-z]?(?:/\d+[a-z]?)+\b|\b\d{1,4}\s+[a-zà-ỹ])"
)

_NER_ADDR_LABEL_BEFORE_RE = re.compile(
    r"(?i)(?:địa\s+chỉ|dia\s+chi|trụ\s+sở|tru\s+so|chỗ\s+ở|cho\s+o|nơi\s+cư\s+trú|noi\s+cu\s+tru|hộ\s+khẩu|ho\s+khau)\s*[:\-–—]?\s*$"
)


def _extract_onnx_ner_spans(text: str) -> list[tuple[int, int, str, str]]:
    """Extract extra unanchored (start, end, val, label) spans via local ELECTRA/PhoBERT ONNX INT8 CPU (zero optimum, zero torch)."""
    out: list[tuple[int, int, str, str]] = []
    bundle = _get_onnx_pii_ner()
    if bundle is None or not text:
        return out
    tok, sess, id2label = bundle
    try:
        import numpy as np
    except Exception:
        return out
    input_names = {inp.name for inp in sess.get_inputs()}

    def _run_window(window_words: list[tuple[int, int, int, str]], input_ids: list[int], is_heading_line: bool) -> None:
        if not window_words:
            return
        ids_full = [tok.cls_token_id, *input_ids, tok.sep_token_id]
        arr_ids = np.array([ids_full], dtype=np.int64)
        arr_mask = np.ones_like(arr_ids, dtype=np.int64)
        feed = {"input_ids": arr_ids}
        if "attention_mask" in input_names:
            feed["attention_mask"] = arr_mask
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.zeros_like(arr_ids, dtype=np.int64)
        logits = sess.run(None, feed)[0][0]
        preds = np.argmax(logits, axis=-1)

        cur_label: str | None = None
        cur_start = cur_end = -1
        trim_chars = ".,;:()\"' \t"

        def _flush():
            nonlocal cur_label, cur_start, cur_end
            if cur_label in _NER_ALLOWED_LABELS and cur_end > cur_start:
                raw = text[cur_start:cur_end]
                lstrip_n = len(raw) - len(raw.lstrip(trim_chars))
                rstrip_n = len(raw) - len(raw.rstrip(trim_chars))
                t_start = cur_start + lstrip_n
                t_end = cur_end - rstrip_n
                val = text[t_start:t_end] if t_end > t_start else ""
                if (
                    len(val) >= 4
                    and not _TOKEN_RE.search(val)
                    and not _STATE_OR_LEGAL_BODY_RE.search(val)
                ):
                    if cur_label == "PERSON":
                        if not is_heading_line and _is_valid_person_name(val):
                            out.append((t_start, t_end, val, "PERSON"))
                    elif cur_label == "ADDR":
                        before_ctx = text[max(0, t_start - 36) : t_start]
                        has_addr_anchor = bool(_NER_ADDR_LABEL_BEFORE_RE.search(before_ctx))
                        has_specific_loc = bool(_NER_ADDR_SPECIFIC_RE.search(val))
                        if (
                            not is_heading_line
                            and val.lower() not in _BARE_GEO_NAMES
                            and _is_valid_address(val)
                            and (has_addr_anchor or has_specific_loc)
                        ):
                            out.append((t_start, t_end, val, "ADDR"))
                    elif cur_label == "ORG":
                        after_ch = text[t_end : t_end + 2].lstrip(" \t")
                        is_field_label = after_ch.startswith(":")
                        if (
                            not is_heading_line
                            and not is_field_label
                            and val.lower() not in _BARE_GEO_NAMES
                            and not _NER_GEO_START_RE.match(val)
                            and not _NER_ORG_FORBIDDEN_RE.search(val)
                        ):
                            out.append((t_start, t_end, val, "ORG"))
            cur_label = None
            cur_start = cur_end = -1

        for pos_idx, cs, ce, wtxt in window_words:
            # +1 accounts for prepended [CLS] token
            tag = id2label.get(int(preds[pos_idx + 1]), "O")
            if tag == "O" or _TOKEN_RE.search(wtxt):
                _flush()
            elif tag.startswith("B-"):
                _flush()
                cur_label = tag[2:]
                cur_start, cur_end = cs, ce
            elif tag.startswith("I-") and cur_label == tag[2:]:
                cur_end = ce
            else:
                _flush()
        _flush()

    # Process line-by-line with 480-subword windowing so long contract paragraphs are never truncated
    offset = 0
    for line in text.splitlines(keepends=True):
        is_heading_line = bool(_DOC_HEADING_LINE_RE.match(line))
        words = list(re.finditer(r"\S+", line))
        if len(words) < 2:
            offset += len(line)
            continue
        buf_ids: list[int] = []
        buf_words: list[tuple[int, int, int, str]] = []
        for wm in words:
            wtxt = wm.group(0)
            if _TOKEN_RE.search(wtxt):
                sub = tok.encode("X", add_special_tokens=False) or [tok.unk_token_id]
            else:
                sub = tok.encode(wtxt, add_special_tokens=False)
            if not sub:
                continue
            if len(sub) > 480:
                sub = sub[:480]
            if buf_ids and len(buf_ids) + len(sub) > 480:
                _run_window(buf_words, buf_ids, is_heading_line)
                buf_ids = []
                buf_words = []
            buf_words.append((len(buf_ids), offset + wm.start(), offset + wm.end(), wtxt))
            buf_ids.extend(sub)
        if buf_words:
            _run_window(buf_words, buf_ids, is_heading_line)
        offset += len(line)
    return out


def _apply_typed_span_replacements(
    text: str,
    spans: list[tuple[int, int, str, str]],
    vault: dict[str, str],
    counters: dict[str, int],
    seen_by_cat: dict[str, dict[str, str]],
) -> tuple[str, dict[str, int]]:
    """
    Apply mixed-label (start, end, val, prefix) spans in a single O(N) pass so replacing one
    entity type never invalidates character offsets of other entity types.
    """
    added: dict[str, int] = {}
    if not spans:
        return text, added

    existing_tokens = _find_token_spans(text)
    clean_spans: list[tuple[int, int, str, str]] = []
    for start, end, val, prefix in sorted(spans, key=lambda item: (item[0], -(item[1] - item[0]))):
        if start < 0 or end <= start or not val or text[start:end] != val:
            continue
        if _TOKEN_RE.search(val):
            continue
        if _overlaps_any(start, end, existing_tokens):
            continue
        if clean_spans and start < clean_spans[-1][1]:
            continue
        clean_spans.append((start, end, val, prefix))

    if not clean_spans:
        return text, added

    parts: list[str] = []
    cursor = 0
    for start, end, val, prefix in clean_spans:
        cat_key = prefix.lower()
        seen_values = seen_by_cat.setdefault(cat_key, {})
        token = seen_values.get(val)
        if token is None:
            counters[prefix] = counters.get(prefix, 0) + 1
            token = f"[{prefix}_{counters[prefix]:02d}]"
            seen_values[val] = token
            vault[token] = val
        parts.append(text[cursor:start])
        parts.append(token)
        cursor = end
        added[cat_key] = added.get(cat_key, 0) + 1
    parts.append(text[cursor:])
    return "".join(parts), added


def redact_pii_vault(
    text: str,
    *,
    enable_entity_pii: bool = True,
) -> tuple[str, dict[str, int], dict[str, str]]:
    """
    Smart PII Token Vault v2.5 (Vietnamese Legal Privacy — 100% Local RAM, 10 Categories):
    Gán token định danh duy nhất (VD: [TAX_01], [PASSPORT_01], [DOB_01], [PHONE_01], [EMAIL_01],
    [ID_01], [BANK_01], [ADDR_01], [ORG_01], [PERSON_01]) trước khi gọi Cloud LLM.
    Trả về: (văn_bản_đã_che, thống_kê_số_lượng, kho_token_giải_mã)
    """
    if not text:
        base_counts = {"phone": 0, "email": 0, "id": 0, "bank": 0}
        if enable_entity_pii:
            base_counts.update({"tax": 0, "passport": 0, "dob": 0, "org": 0, "person": 0, "addr": 0})
        return text or "", base_counts, {}

    counts: dict[str, int] = {}
    vault: dict[str, str] = {}
    counters: dict[str, int] = {}
    # Seed counters above any pre-existing vault tokens in input text so new tokens never collide
    for existing_tok in _TOKEN_RE.finditer(text):
        inner = existing_tok.group(0)[1:-1]
        pfx, _, num_str = inner.rpartition("_")
        if pfx and num_str.isdigit():
            counters[pfx] = max(counters.get(pfx, 0), int(num_str))
    seen_by_cat: dict[str, dict[str, str]] = {
        cat: {} for cat in ("tax", "passport", "dob", "phone", "email", "id", "bank", "addr", "org", "person")
    }

    # Pass 1: Anchored Enterprise Tax Code (MST/MSDN), Passport & DOB BEFORE phone/id/bank
    if enable_entity_pii:
        tax_spans = _extract_tax_spans(text)
        text, n_tax = _apply_span_replacements(
            text, tax_spans, "TAX", vault, counters, seen_by_cat["tax"]
        )
        counts["tax"] = n_tax

        passport_spans = _extract_passport_spans(text)
        text, n_passport = _apply_span_replacements(
            text, passport_spans, "PASSPORT", vault, counters, seen_by_cat["passport"]
        )
        counts["passport"] = n_passport

        dob_spans = _extract_dob_spans(text)
        text, n_dob = _apply_span_replacements(
            text, dob_spans, "DOB", vault, counters, seen_by_cat["dob"]
        )
        counts["dob"] = n_dob

    # Pass 2: Existing numeric & contact patterns (phone, email, id, bank)
    for cat_key, prefix, pattern in _LEGACY_PATTERNS:
        spans = [(m.start(), m.end(), m.group(0)) for m in pattern.finditer(text)]
        text, n_rep = _apply_span_replacements(
            text, spans, prefix, vault, counters, seen_by_cat[cat_key]
        )
        counts[cat_key] = n_rep

    # Pass 3: Structured Vietnamese entity PII (ADDR -> ORG -> PERSON)
    if enable_entity_pii:
        addr_spans = _extract_addr_spans(text)
        text, n_addr = _apply_span_replacements(
            text, addr_spans, "ADDR", vault, counters, seen_by_cat["addr"]
        )
        counts["addr"] = n_addr

        org_spans = _extract_org_spans(text)
        text, n_org = _apply_span_replacements(
            text, org_spans, "ORG", vault, counters, seen_by_cat["org"]
        )
        counts["org"] = n_org

        person_spans = _extract_person_spans(text)
        text, n_person = _apply_span_replacements(
            text, person_spans, "PERSON", vault, counters, seen_by_cat["person"]
        )
        counts["person"] = n_person

        # Pass 4 (Optional Local On-Premise): ELECTRA/PhoBERT Legal PII NER ONNX INT8 (0 MB VRAM)
        if os.getenv("PII_NER_ONNX_DIR", "").strip():
            ner_spans = _extract_onnx_ner_spans(text)
            if ner_spans:
                text, added_counts = _apply_typed_span_replacements(
                    text, ner_spans, vault, counters, seen_by_cat
                )
                for cat_key, n_extra in added_counts.items():
                    counts[cat_key] = counts.get(cat_key, 0) + n_extra

    return text, counts, vault


def restore_pii(text: str, vault: dict[str, str]) -> str:
    """Khôi phục nguyên vẹn 100% thông tin thực tế từ Token Vault (hỗ trợ đa tầng & sắp xếp dài trước)."""
    if not text or not vault:
        return text

    keys = sorted((k for k in vault.keys() if k), key=len, reverse=True)
    if not keys:
        return text

    token_re = re.compile("|".join(re.escape(k) for k in keys))
    has_nested = any(token_re.search(str(v)) for v in vault.values())
    max_passes = 5 if has_nested else 1

    restored = text
    for _ in range(max_passes):
        updated = token_re.sub(lambda m: vault[m.group(0)], restored)
        if updated == restored:
            break
        restored = updated
    return restored


# Backward-compatible alias used by session staging fallback
restore_pii_from_vault = restore_pii


def redact_pii_report(text: str, *, enable_entity_pii: bool = True) -> tuple[str, dict[str, int]]:
    """Tương thích ngược: Che giấu thông tin và trả về (văn_bản, thống_kê)."""
    cleaned, counts, _ = redact_pii_vault(text, enable_entity_pii=enable_entity_pii)
    return cleaned, counts


def redact_pii(text: str, *, enable_entity_pii: bool = True) -> str:
    """Tương thích ngược đơn giản: Chỉ trả về văn bản đã che giấu."""
    return redact_pii_vault(text, enable_entity_pii=enable_entity_pii)[0]
