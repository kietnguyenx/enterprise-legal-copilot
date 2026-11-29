"""Contract version comparison with transparent semantic heuristics (not a legal opinion)."""
from difflib import SequenceMatcher
import re

RISK_TERMS = {
    "payment": ("thanh toán", "trả tiền", "đặt cọc", "payment"),
    "penalty": ("phạt", "phạt vi phạm", "penalty"),
    "termination": ("chấm dứt", "đơn phương", "termination", "hủy bỏ"),
    "liability": ("trách nhiệm", "bồi thường", "giới hạn trách nhiệm", "liability"),
    "warranty": ("bảo hành", "warranty"),
    "dispute": ("trọng tài", "tòa án", "viac", "tranh chấp"),
}


def _topics(text: str) -> list[str]:
    s = text.lower()
    return [topic for topic, terms in RISK_TERMS.items() if any(term in s for term in terms)]


def compare_contract_texts(original: str, revised: str) -> dict:
    a = [x.strip() for x in re.split(r"\n+|(?<=[.;])\s+", original) if x.strip()]
    b = [x.strip() for x in re.split(r"\n+|(?<=[.;])\s+", revised) if x.strip()]
    matcher = SequenceMatcher(a=a, b=b, autojunk=False)
    changes = []
    risk_delta = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        old, new = " ".join(a[i1:i2]), " ".join(b[j1:j2])
        topics = list(dict.fromkeys(_topics(old) + _topics(new)))
        category = "substantive" if topics or re.search(r"\d|%|ngày|tháng|năm", old + new, re.I) else "formatting"
        points = {"payment": 2, "penalty": 2, "termination": 2, "liability": 2, "warranty": 1, "dispute": 1}
        # Direction is intentionally conservative: additions/deletions are not automatically beneficial.
        old_topics, new_topics = _topics(old), _topics(new)
        delta = sum(points[t] for t in new_topics if t not in old_topics) - sum(points[t] for t in old_topics if t not in new_topics)
        if tag == "replace" and "penalty" in topics:
            old_pct = [float(x) for x in re.findall(r"(\d+(?:[.,]\d+)?)\s*%", old)]
            new_pct = [float(x) for x in re.findall(r"(\d+(?:[.,]\d+)?)\s*%", new)]
            if old_pct and new_pct and max(old_pct) != max(new_pct):
                delta = 1 if max(new_pct) > max(old_pct) else -1
        if tag == "delete": delta = -sum(points[t] for t in old_topics)
        risk_delta += delta
        changes.append({"change": tag, "classification": category, "topics": topics,
                        "original": old, "revised": new,
                        "risk_delta": delta,
                        "note": "Cần người rà soát xác nhận ý nghĩa pháp lý; điểm chỉ là heuristic."})
    return {"changes": changes, "change_count": len(changes), "substantive_count": sum(c["classification"] == "substantive" for c in changes),
            "risk_delta": risk_delta, "risk_direction": "increased" if risk_delta > 0 else ("decreased" if risk_delta < 0 else "indeterminate"),
            "method": "paragraph/sentence diff plus keyword heuristic; not a legal conclusion"}
