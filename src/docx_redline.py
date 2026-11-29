"""Create editable DOCX files with native Word tracked changes and comments."""
from __future__ import annotations

import io
import zipfile
from datetime import datetime, timezone
from typing import Iterable

from docx import Document
from docx.oxml.ns import qn
from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"
XML = "http://www.w3.org/XML/1998/namespace"
DEFAULT_COMMENT = "Đề xuất chỉnh sửa từ SecureDoc AI"
AUTHOR = "SecureDoc AI"


def _paragraphs(container):
    yield from container.paragraphs
    for table in container.tables:
        for row in table.rows:
            for cell in row.cells:
                yield from _paragraphs(cell)


def _text_element(parent, tag: str, text: str):
    element = etree.SubElement(parent, qn(tag))
    element.text = text
    if text[:1].isspace() or text[-1:].isspace():
        element.set(f"{{{XML}}}space", "preserve")
    return element


def _append_plain_run(paragraph, text: str):
    if not text:
        return
    run = etree.SubElement(paragraph, qn("w:r"))
    _text_element(run, "w:t", text)


def _normalize_changes(original, revised, comment: str) -> list[dict]:
    if isinstance(original, str):
        items = [{"original": original, "revised": revised, "comment": comment}]
    elif isinstance(original, list):
        if revised is not None:
            raise ValueError("Với batch redline, truyền danh sách change và không truyền revised riêng")
        items = original
    else:
        raise ValueError("Redline cần một cặp câu gốc/đề xuất hoặc danh sách changes")
    normalized = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Mỗi change phải là object có original và revised")
        old = str(item.get("original") or "")
        new = str(item.get("revised") or "")
        if not old or not new:
            raise ValueError("Mỗi redline cần đủ câu gốc và câu đề xuất")
        normalized.append({"original": old, "revised": new, "comment": str(item.get("comment") or comment)})
    if not normalized:
        raise ValueError("Danh sách redline trống")
    return normalized


def _max_comment_id(docx_bytes: bytes) -> int:
    try:
        with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as archive:
            data = archive.read("word/comments.xml")
        root = etree.fromstring(data)
        ids = [int(node.get(f"{{{W}}}id")) for node in root.findall(f"{{{W}}}comment") if node.get(f"{{{W}}}id", "").isdigit()]
        return max(ids, default=-1)
    except (KeyError, zipfile.BadZipFile, etree.XMLSyntaxError):
        return -1


def _append_revision(paragraph, change: dict, revision_id: int, comment_id: int, timestamp: str):
    start = etree.SubElement(paragraph, qn("w:commentRangeStart"))
    start.set(qn("w:id"), str(comment_id))

    deleted = etree.SubElement(paragraph, qn("w:del"))
    for attr, value in (("id", revision_id), ("author", AUTHOR), ("date", timestamp)):
        deleted.set(qn(f"w:{attr}"), str(value))
    drun = etree.SubElement(deleted, qn("w:r"))
    drpr = etree.SubElement(drun, qn("w:rPr"))
    color = etree.SubElement(drpr, qn("w:color")); color.set(qn("w:val"), "FF0000")
    etree.SubElement(drpr, qn("w:strike"))
    _text_element(drun, "w:delText", change["original"])

    inserted = etree.SubElement(paragraph, qn("w:ins"))
    for attr, value in (("id", revision_id + 1), ("author", AUTHOR), ("date", timestamp)):
        inserted.set(qn(f"w:{attr}"), str(value))
    irun = etree.SubElement(inserted, qn("w:r"))
    irpr = etree.SubElement(irun, qn("w:rPr"))
    color = etree.SubElement(irpr, qn("w:color")); color.set(qn("w:val"), "0000FF")
    underline = etree.SubElement(irpr, qn("w:u")); underline.set(qn("w:val"), "single")
    _text_element(irun, "w:t", change["revised"])

    end = etree.SubElement(paragraph, qn("w:commentRangeEnd"))
    end.set(qn("w:id"), str(comment_id))
    ref_run = etree.SubElement(paragraph, qn("w:r"))
    ref = etree.SubElement(ref_run, qn("w:commentReference"))
    ref.set(qn("w:id"), str(comment_id))


def make_tracked_redline(
    docx_bytes: bytes,
    original: str | list[dict],
    revised: str | None = None,
    comment: str = DEFAULT_COMMENT,
) -> bytes:
    """Apply one or many exact text replacements, leaving each as an independent Word revision."""
    changes = _normalize_changes(original, revised, comment)
    doc = Document(io.BytesIO(docx_bytes))
    paragraphs = list(_paragraphs(doc))
    paragraph_texts = {id(paragraph._p): paragraph.text for paragraph in paragraphs}
    # Plan every match before mutating the document, so a missing/overlapping change fails atomically.
    plan: dict[int, tuple[object, list[tuple[int, int, dict]]]] = {}
    for change in changes:
        found = False
        for paragraph in paragraphs:
            key = id(paragraph._p)
            text = paragraph.text
            occupied = plan.get(key, (paragraph, []))[1]
            cursor = 0
            while True:
                position = text.find(change["original"], cursor)
                if position < 0:
                    break
                end = position + len(change["original"])
                if all(end <= start or position >= stop for start, stop, _ in occupied):
                    if key not in plan:
                        plan[key] = (paragraph, [])
                    plan[key][1].append((position, end, change))
                    found = True
                    break
                cursor = position + 1
            if found:
                break
        if not found:
            raise ValueError(f"Không tìm thấy câu gốc hoặc redline bị chồng lấn: {change['original'][:120]!r}; không thay đổi tệp")

    next_comment_id = _max_comment_id(docx_bytes) + 1
    comment_entries = []
    revision_id = 1
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    for _, (paragraph, replacements) in enumerate(plan.values()):
        p = paragraph._p
        ppr = p.pPr
        for child in list(p):
            if child is not ppr:
                p.remove(child)
        original_text = paragraph_texts[id(p)]
        cursor = 0
        for start, end, change in sorted(replacements, key=lambda entry: entry[0]):
            _append_plain_run(p, original_text[cursor:start])
            _append_revision(p, change, revision_id, next_comment_id, now)
            comment_entries.append((next_comment_id, change["comment"]))
            revision_id += 2
            next_comment_id += 1
            cursor = end
        _append_plain_run(p, original_text[cursor:])
    raw = io.BytesIO(); doc.save(raw)
    comments_original = None
    try:
        with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as original_zip:
            comments_original = original_zip.read("word/comments.xml")
    except (KeyError, zipfile.BadZipFile):
        pass
    comments_root = etree.fromstring(comments_original) if comments_original else etree.Element(f"{{{W}}}comments", nsmap={"w": W})
    for comment_id, text in comment_entries:
        node = etree.SubElement(comments_root, f"{{{W}}}comment")
        node.set(f"{{{W}}}id", str(comment_id)); node.set(f"{{{W}}}author", AUTHOR); node.set(f"{{{W}}}date", now)
        para = etree.SubElement(node, f"{{{W}}}p"); run = etree.SubElement(para, f"{{{W}}}r"); _text_element(run, "w:t", text)

    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw.getvalue()), "r") as source, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target:
        for item in source.infolist():
            name = item.filename
            if name == "word/comments.xml":
                continue
            data = source.read(name)
            if name == "[Content_Types].xml":
                root = etree.fromstring(data)
                if not root.xpath("//*[local-name()='Override' and @PartName='/word/comments.xml']"):
                    entry = etree.SubElement(root, f"{{{CT}}}Override")
                    entry.set("PartName", "/word/comments.xml")
                    entry.set("ContentType", "application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml")
                data = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
            elif name == "word/_rels/document.xml.rels":
                root = etree.fromstring(data)
                if not root.xpath("//*[local-name()='Relationship' and contains(@Type,'/comments')]"):
                    ids = [int(value[3:]) for value in root.xpath("//@Id") if value.startswith("rId") and value[3:].isdigit()]
                    rel = etree.SubElement(root, f"{{{REL}}}Relationship")
                    rel.set("Id", f"rId{max(ids, default=0) + 1}")
                    rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments")
                    rel.set("Target", "comments.xml")
                data = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
            target.writestr(item, data)
        target.writestr("word/comments.xml", etree.tostring(comments_root, xml_declaration=True, encoding="UTF-8", standalone=True))
    return out.getvalue()
