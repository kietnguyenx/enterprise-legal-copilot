"""Deterministic, explainable checks for common internal contract inconsistencies."""
import re
import unicodedata

_AMOUNT_DIGITS = re.compile(r"(?i)(\d{1,3}(?:[., ]\d{3})+|\d{6,})\s*(?:đồng|vnđ|vnd)?")
_AMOUNT_WORDS = re.compile(
    r"(?i)\b((?:(?:không|một|mot|hai|ba|bốn|bon|tư|tu|năm|nam|lăm|lam|sáu|sau|bảy|bay|tám|tam|chín|chin|mốt|mười|muoi|mươi|trăm|tram|nghìn|nghin|ngàn|ngan|triệu|trieu|tỷ|ty|lẻ|le|linh)\s+){1,20})(?:đồng|vnđ|vnd)\b"
)
_PERIOD = re.compile(r"(?i)(\d+)\s*(ngày làm việc|ngày|tháng|năm)")
_REF = re.compile(r"(?i)(?:khoản|điểm)\s+(\d+[a-z]?)\s+điều\s+(\d+[a-z]?)")
_NUM_WORDS = {
    "không": 0, "một": 1, "mot": 1, "hai": 2, "ba": 3, "bốn": 4, "bon": 4,
    "tư": 4, "tu": 4, "năm": 5, "nam": 5, "lăm": 5, "lam": 5,
    "sáu": 6, "sau": 6, "bảy": 7, "bay": 7, "tám": 8, "tam": 8,
    "chín": 9, "chin": 9,
}
_SCALE_WORDS = {
    "nghìn": 1_000, "nghin": 1_000, "ngàn": 1_000, "ngan": 1_000,
    "triệu": 1_000_000, "trieu": 1_000_000, "tỷ": 1_000_000_000, "ty": 1_000_000_000,
}


def _parse_under_1000(tokens: list[str]) -> int | None:
    tokens = [t for t in tokens if t not in {"lẻ", "le", "linh"}]
    if not tokens:
        return 0
    total = 0
    hundred_positions = [i for i, t in enumerate(tokens) if t in {"trăm", "tram"}]
    if hundred_positions:
        if len(hundred_positions) != 1:
            return None
        marker = hundred_positions[0]
        prefix = tokens[:marker]
        if len(prefix) > 1 or (prefix and prefix[0] not in _NUM_WORDS):
            return None
        hundreds = _NUM_WORDS[prefix[0]] if prefix else 1
        if hundreds == 0:
            return None
        total += hundreds * 100
        tokens = tokens[marker + 1:]
    if not tokens:
        return total
    if len(tokens) == 1 and tokens[0] in _NUM_WORDS:
        return total + _NUM_WORDS[tokens[0]]
    if tokens[0] in {"mười", "muoi"}:
        total += 10
        tokens = tokens[1:]
    elif len(tokens) >= 2 and tokens[0] in _NUM_WORDS and tokens[1] in {"mươi", "muoi"}:
        total += _NUM_WORDS[tokens[0]] * 10
        tokens = tokens[2:]
    else:
        return None
    if not tokens:
        return total
    if len(tokens) == 1 and tokens[0] in _NUM_WORDS:
        return total + _NUM_WORDS[tokens[0]]
    if len(tokens) == 1 and tokens[0] == "mốt":
        return total + 1
    return None


def _parse_vietnamese_integer(phrase: str) -> int | None:
    """Parse common Vietnamese cardinal-number groups through billions; return None on ambiguity."""
    normalized = unicodedata.normalize("NFC", phrase.lower())
    tokens = re.findall(r"[\w]+", normalized)
    if not tokens:
        return None
    # Handle colloquial "mốt" only in the final unit position.
    tokens = ["một" if token == "mốt" else token for token in tokens]
    scale_positions = [(i, _SCALE_WORDS[token]) for i, token in enumerate(tokens) if token in _SCALE_WORDS]
    if scale_positions:
        idx, scale = max(scale_positions, key=lambda pair: pair[1])
        left = _parse_vietnamese_integer(" ".join(tokens[:idx])) if idx else 1
        right = _parse_vietnamese_integer(" ".join(tokens[idx + 1:])) if idx + 1 < len(tokens) else 0
        if left is None or right is None:
            return None
        return left * scale + right
    return _parse_under_1000(tokens)


def _num_value(value: str) -> int | None:
    raw = re.sub(r"[., ]", "", value)
    return int(raw) if raw.isdigit() else None


def _section_map(text: str) -> list[tuple[str, str]]:
    headers = list(re.finditer(r"(?im)^\s*(Điều\s+\d+(?:\.\d+)?)[^\n]*", text))
    if not headers:
        return [("Tài liệu", text)]
    return [(m.group(1), text[m.start():headers[i + 1].start() if i + 1 < len(headers) else len(text)]) for i, m in enumerate(headers)]


def _amount_mismatches(sections: list[tuple[str, str]]) -> list[dict]:
    findings = []
    for ref, body in sections:
        # Compare number and number-in-words only within one sentence/line, avoiding unrelated payment amounts.
        for line in re.split(r"[\n;]+", body):
            if not re.search(r"(?i)bằng chữ|bằng lời|giá trị hợp đồng|số tiền|\([^)]*đồng", line):
                continue
            numeric = [(m.start(), _num_value(m.group(1)), m.group(0)) for m in _AMOUNT_DIGITS.finditer(line)]
            written = [(m.start(), _parse_vietnamese_integer(m.group(1)), m.group(1).strip() + " đồng") for m in _AMOUNT_WORDS.finditer(line)]
            for _, num_value, num_text in numeric:
                if num_value is None:
                    continue
                for _, word_value, word_text in written:
                    if word_value is not None and num_value != word_value:
                        findings.append({
                            "type": "amount_mismatch", "severity": "high", "references": [ref],
                            "evidence": [num_text, word_text],
                            "message": "Số tiền ghi bằng số khác với cách ghi bằng chữ; cần xác minh bản gốc và sửa thống nhất.",
                        })
                        break
    return findings


def detect_internal_contradictions(text: str) -> list[dict]:
    """Return candidate findings; flag for human verification, not legal conclusions."""
    sections = _section_map(text or "")
    findings = _amount_mismatches(sections)
    deadline_hits = []
    for ref, body in sections:
        if re.search(r"(?i)thanh toán|payment|trả tiền", body):
            for m in _PERIOD.finditer(body):
                deadline_hits.append((ref, m.group(1), m.group(2), m.group(0)))
    if len({(n, unit.lower()) for _, n, unit, _ in deadline_hits}) > 1 and len({r for r, *_ in deadline_hits}) > 1:
        findings.append({"type": "deadline_mismatch", "severity": "medium",
                         "references": list(dict.fromkeys(h[0] for h in deadline_hits)),
                         "evidence": [h[3] for h in deadline_hits],
                         "message": "Các điều khoản về thanh toán có thời hạn khác nhau; xác minh điểm bắt đầu và trường hợp áp dụng."})
    forums = []
    forum_names = (
        "VIAC", "Trung tâm Trọng tài Quốc tế Việt Nam", "trọng tài thương mại",
        "Tòa án nhân dân TP.HCM", "Tòa án nhân dân Thành phố Hồ Chí Minh",
        "Tòa án nhân dân TP. Hà Nội", "Tòa án nhân dân Thành phố Hà Nội", "Tòa án có thẩm quyền",
    )
    for ref, body in sections:
        for name in forum_names:
            if name.casefold() in body.casefold():
                forums.append((ref, name))
    if len({name.casefold() for _, name in forums}) > 1:
        findings.append({"type": "dispute_forum_mismatch", "severity": "high",
                         "references": list(dict.fromkeys(r for r, _ in forums)),
                         "evidence": list(dict.fromkeys(n for _, n in forums)),
                         "message": "Văn bản nhắc nhiều cơ quan/cơ chế giải quyết tranh chấp; cần xác định điều khoản ưu tiên."})
    article_paragraphs = {}
    for ref, body in sections:
        m = re.search(r"(?i)điều\s+(\d+)", ref)
        if m:
            article_paragraphs[m.group(1)] = max([int(x) for x in re.findall(r"(?im)^\s*(\d+)\s*[.)]\s", body)] or [1])
    for m in _REF.finditer(text or ""):
        para, article = int(re.sub(r"\D", "", m.group(1)) or 0), m.group(2)
        max_para = article_paragraphs.get(article)
        if max_para is None or para > max_para:
            findings.append({"type": "ghost_reference", "severity": "medium", "references": [f"Điều {article}"],
                             "evidence": m.group(0), "message": "Tham chiếu khoản/điểm có thể không tồn tại trong điều được dẫn chiếu."})
    seen = set()
    out = []
    for item in findings:
        key = (item["type"], tuple(item.get("references", [])), str(item.get("evidence")))
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out
