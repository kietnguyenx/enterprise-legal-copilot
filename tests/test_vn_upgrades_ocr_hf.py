"""Unit tests for Pillow OCR document image enhancement and Hugging Face Spaces AI microservice."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageStat

import src.ingestion as ing

REPO_ROOT = Path(__file__).resolve().parent.parent
HF_SERVICE_DIR = REPO_ROOT / "hf_ai_service"


def _load_hf_app_module():
    spec = importlib.util.spec_from_file_location("hf_ai_service_app", HF_SERVICE_DIR / "app.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _encode_image(img: Image.Image, fmt: str = "PNG", **save_kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def _luma_stats(img_bytes: bytes) -> tuple[int, int, int, float]:
    with Image.open(io.BytesIO(img_bytes)) as opened:
        stat = ImageStat.Stat(opened.convert("L"))
        lo, hi = int(stat.extrema[0][0]), int(stat.extrema[0][1])
        return lo, hi, hi - lo, float(stat.stddev[0])


# ============================================================
# PART A: Pillow OCR Document Image Enhancement (src/ingestion.py)
# ============================================================


def test_faint_low_contrast_small_scan_is_enhanced_and_contrast_increases(monkeypatch):
    monkeypatch.delenv("OCR_IMAGE_ENHANCE", raising=False)

    # Synthetic faint Vietnamese contract scan: washed-out gray paper (205) & faint ink (140)
    faint = Image.new("RGB", (640, 420), (205, 205, 205))
    draw = ImageDraw.Draw(faint)
    for y in range(24, 380, 32):
        draw.rectangle([28, y, 600, y + 10], fill=(140, 140, 140))
    raw_png = _encode_image(faint, "PNG")
    assert len(raw_png) <= 260_000

    _, _, range_before, std_before = _luma_stats(raw_png)
    assert range_before < 100

    opt_bytes, opt_mime = ing._optimize_image_for_ocr(raw_png, "image/png")
    assert opt_mime == "image/jpeg"
    assert opt_bytes != raw_png

    _, _, range_after, std_after = _luma_stats(opt_bytes)
    assert range_after > range_before + 100
    assert range_after >= 220
    assert std_after > std_before * 2.0


def test_faint_sparse_clause_crop_still_increases_contrast(monkeypatch):
    monkeypatch.delenv("OCR_IMAGE_ENHANCE", raising=False)

    # Faint cropped clause with sparse text (< 0.5% ink pixels) -> cutoff=0 fallback activates
    faint_sparse = Image.new("RGB", (600, 300), (200, 200, 200))
    draw = ImageDraw.Draw(faint_sparse)
    draw.text((24, 40), "Dieu 5: Phat vi pham 8% gia tri hop dong", fill=(132, 132, 132))
    raw_png = _encode_image(faint_sparse, "PNG")

    _, _, range_before, std_before = _luma_stats(raw_png)
    opt_bytes, opt_mime = ing._optimize_image_for_ocr(raw_png, "image/png")
    assert opt_mime == "image/jpeg"

    _, _, range_after, std_after = _luma_stats(opt_bytes)
    assert range_after > range_before + 100
    assert std_after > std_before


def test_clean_high_contrast_small_images_preserve_fast_path(monkeypatch):
    monkeypatch.delenv("OCR_IMAGE_ENHANCE", raising=False)

    # 1. Clean high-contrast bars (black ink on pure white)
    clean_bars = Image.new("RGB", (600, 400), (255, 255, 255))
    draw = ImageDraw.Draw(clean_bars)
    for y in range(20, 360, 30):
        draw.rectangle([20, y, 560, y + 8], fill=(0, 0, 0))
    raw_bars = _encode_image(clean_bars, "PNG")
    opt_bytes, opt_mime = ing._optimize_image_for_ocr(raw_bars, "image/png")
    assert opt_bytes == raw_bars
    assert opt_mime == "image/png"

    # 2. Clean digital screenshot with thin crisp black text on pure white
    clean_text = Image.new("RGB", (600, 400), (255, 255, 255))
    draw2 = ImageDraw.Draw(clean_text)
    for y in range(20, 300, 25):
        draw2.text((20, y), "Dieu 1: Hop dong cung cap dich vu phan mem.", fill=(0, 0, 0))
    raw_text = _encode_image(clean_text, "PNG")
    opt_bytes2, opt_mime2 = ing._optimize_image_for_ocr(raw_text, "image/png")
    assert opt_bytes2 == raw_text
    assert opt_mime2 == "image/png"

    # 3. Clean ultra-sparse digital screenshot (< 0.5% ink pixels: 800x600 pure white + 2 lines of black text)
    clean_sparse = Image.new("RGB", (800, 600), (255, 255, 255))
    draw3 = ImageDraw.Draw(clean_sparse)
    draw3.text((24, 30), "Dieu 1: Gia tri hop dong 100.000.000 VND.", fill=(0, 0, 0))
    draw3.text((24, 60), "Dieu 2: Phat vi pham khong qua 8%.", fill=(0, 0, 0))
    raw_sparse = _encode_image(clean_sparse, "PNG")
    opt_bytes3, opt_mime3 = ing._optimize_image_for_ocr(raw_sparse, "image/png")
    assert opt_bytes3 == raw_sparse
    assert opt_mime3 == "image/png"


def test_faint_scan_with_stray_noise_pixels_still_enhances(monkeypatch):
    monkeypatch.delenv("OCR_IMAGE_ENHANCE", raising=False)

    faint = Image.new("RGB", (600, 400), (205, 205, 205))
    draw = ImageDraw.Draw(faint)
    for y in range(20, 360, 30):
        draw.rectangle([20, y, 560, y + 8], fill=(135, 135, 135))
    # Single stray black & white pixels widen raw extrema to (0, 255) while page remains washed-out
    faint.putpixel((0, 0), (0, 0, 0))
    faint.putpixel((1, 0), (255, 255, 255))
    raw_png = _encode_image(faint, "PNG")

    _, _, _, std_before = _luma_stats(raw_png)
    opt_bytes, opt_mime = ing._optimize_image_for_ocr(raw_png, "image/png")
    assert opt_mime == "image/jpeg"
    _, _, _, std_after = _luma_stats(opt_bytes)
    assert std_after > std_before * 2.0


def test_large_rgba_image_is_resized_to_1600px_with_white_background(monkeypatch):
    monkeypatch.delenv("OCR_IMAGE_ENHANCE", raising=False)

    rgba = Image.new("RGBA", (2400, 1800), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    draw.rectangle([200, 200, 2200, 400], fill=(30, 30, 30, 255))
    raw_png = _encode_image(rgba, "PNG")

    opt_bytes, opt_mime = ing._optimize_image_for_ocr(raw_png, "image/png")
    assert opt_mime == "image/jpeg"

    with Image.open(io.BytesIO(opt_bytes)) as opt_img:
        assert opt_img.mode == "RGB"
        assert opt_img.size == (1600, 1200)
        # Transparent corner MUST be composited onto white, not black
        corner_r, corner_g, corner_b = opt_img.getpixel((5, 5))
        assert corner_r >= 245 and corner_g >= 245 and corner_b >= 245


@pytest.mark.parametrize(
    ("mode", "fmt", "mime"),
    [
        ("LA", "PNG", "image/png"),
        ("P", "PNG", "image/png"),
        ("L", "PNG", "image/png"),
        ("CMYK", "JPEG", "image/jpeg"),
    ],
)
def test_non_rgb_image_modes_convert_safely_to_jpeg(monkeypatch, mode, fmt, mime):
    monkeypatch.delenv("OCR_IMAGE_ENHANCE", raising=False)

    # Use faint mid-tone pixels so small images exercise the enhancement + RGB JPEG save pipeline
    if mode == "LA":
        img = Image.new("LA", (320, 240), (190, 255))
        ImageDraw.Draw(img).rectangle([20, 40, 300, 80], fill=(130, 255))
    elif mode == "P":
        rgb = Image.new("RGB", (320, 240), (195, 195, 195))
        ImageDraw.Draw(rgb).rectangle([20, 40, 300, 80], fill=(135, 135, 135))
        img = rgb.convert("P")
    elif mode == "L":
        img = Image.new("L", (320, 240), 195)
        ImageDraw.Draw(img).rectangle([20, 40, 300, 80], fill=135)
    else:  # CMYK
        img = Image.new("CMYK", (320, 240), (20, 20, 20, 20))
        ImageDraw.Draw(img).rectangle([20, 40, 300, 80], fill=(50, 50, 50, 80))

    raw_bytes = _encode_image(img, fmt)
    opt_bytes, opt_mime = ing._optimize_image_for_ocr(raw_bytes, mime)
    assert opt_mime == "image/jpeg"
    with Image.open(io.BytesIO(opt_bytes)) as opt_img:
        assert opt_img.mode == "RGB"
        assert opt_img.size == (320, 240)


def test_exif_rotated_small_image_is_physically_transposed(monkeypatch):
    monkeypatch.delenv("OCR_IMAGE_ENHANCE", raising=False)

    # 400x200 landscape buffer tagged with EXIF Orientation=6 (90° CW -> 200x400 portrait)
    rotated = Image.new("RGB", (400, 200), (255, 255, 255))
    ImageDraw.Draw(rotated).rectangle([10, 10, 390, 60], fill=(0, 0, 0))
    exif = rotated.getexif()
    exif[274] = 6
    raw_jpg = _encode_image(rotated, "JPEG", exif=exif.tobytes())

    opt_bytes, opt_mime = ing._optimize_image_for_ocr(raw_jpg, "image/jpeg")
    assert opt_mime == "image/jpeg"
    with Image.open(io.BytesIO(opt_bytes)) as opt_img:
        assert opt_img.size == (200, 400)
        assert opt_img.getexif().get(274) in (None, 1)


def test_pdf_passthrough_and_corrupted_image_graceful_fallback():
    pdf_bytes = b"%PDF-1.4\n%fake-pdf-content-for-passthrough-test\n%%EOF"
    out_bytes, out_mime = ing._optimize_image_for_ocr(pdf_bytes, "application/pdf")
    assert out_bytes == pdf_bytes
    assert out_mime == "application/pdf"

    corrupted = b"not-a-valid-image-payload-1234567890"
    fb_bytes, fb_mime = ing._optimize_image_for_ocr(corrupted, "image/png")
    assert fb_bytes == corrupted
    assert fb_mime == "image/png"


def test_ocr_image_enhance_env_escape_hatch_disables_enhancement(monkeypatch):
    monkeypatch.setenv("OCR_IMAGE_ENHANCE", "false")

    # 1. Small faint image stays untouched when OCR_IMAGE_ENHANCE=false
    faint = Image.new("RGB", (500, 300), (200, 200, 200))
    ImageDraw.Draw(faint).rectangle([20, 40, 480, 90], fill=(140, 140, 140))
    raw_png = _encode_image(faint, "PNG")
    opt_bytes, opt_mime = ing._optimize_image_for_ocr(raw_png, "image/png")
    assert opt_bytes == raw_png
    assert opt_mime == "image/png"

    # 2. Oversized faint image still downscales <=1600px, without autocontrast stretching
    big_faint = Image.new("RGB", (2400, 1200), (200, 200, 200))
    ImageDraw.Draw(big_faint).rectangle([100, 200, 2300, 400], fill=(140, 140, 140))
    raw_big = _encode_image(big_faint, "PNG")
    opt_big, opt_big_mime = ing._optimize_image_for_ocr(raw_big, "image/png")
    assert opt_big_mime == "image/jpeg"
    with Image.open(io.BytesIO(opt_big)) as opt_img:
        assert opt_img.size == (1600, 800)
    _, _, range_after, _ = _luma_stats(opt_big)
    assert range_after < 100


# ============================================================
# PART B: Hugging Face Spaces AI Microservice (hf_ai_service/)
# ============================================================


@pytest.fixture()
def hf_module(monkeypatch):
    mod = _load_hf_app_module()
    monkeypatch.delenv("HF_SPACE_API_TOKEN", raising=False)
    monkeypatch.delenv("RERANKER_MODEL", raising=False)
    monkeypatch.delenv("NER_MODEL", raising=False)
    monkeypatch.delenv("PRELOAD_MODELS", raising=False)
    mod._reranker = None
    mod._ner_pipeline = None
    mod._loaded_reranker_model = None
    mod._loaded_ner_model = None
    return mod


def test_hf_health_reports_models_and_lazy_load_state(hf_module):
    client = TestClient(hf_module.app)
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body == {
        "status": "ok",
        "reranker_model": "AITeamVN/Vietnamese_Reranker",
        "ner_model": "NlpHUST/ner-vietnamese-electra-base",
        "reranker_loaded": False,
        "ner_loaded": False,
    }


def test_hf_rerank_aligns_scores_1_to_1_and_validates_limits(hf_module, monkeypatch):
    class _FakeReranker:
        def __init__(self):
            self.seen_pairs = []

        def predict(self, pairs):
            self.seen_pairs = list(pairs)
            # Scores intentionally unsorted to verify 1-to-1 alignment with input documents
            return [0.15, 0.94, 0.62]

    fake = _FakeReranker()
    monkeypatch.setattr(hf_module, "_load_reranker", lambda model_name: fake)

    client = TestClient(hf_module.app)
    docs = [
        "Điều 1: Phạm vi điều chỉnh của Luật Thương mại.",
        "Điều 301: Mức phạt vi phạm tối đa 8% giá trị phần nghĩa vụ bị vi phạm.",
        "Điều 302: Bồi thường thiệt hại thực tế trực tiếp.",
    ]
    res = client.post(
        "/rerank",
        json={"query": "Mức phạt vi phạm tối đa", "documents": docs, "top_n": 2},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["model"] == "AITeamVN/Vietnamese_Reranker"
    # scores MUST stay aligned 1-to-1 with input document order even when top_n=2
    assert body["scores"] == [0.15, 0.94, 0.62]
    assert body["ranked_indices"] == [1, 2]
    assert len(fake.seen_pairs) == 3

    # Health now reports reranker_loaded=True while ner_loaded remains False
    health = client.get("/health").json()
    assert health["reranker_loaded"] is True
    assert health["ner_loaded"] is False

    # Empty documents returns empty arrays gracefully
    empty_res = client.post("/rerank", json={"query": "Điều 301", "documents": []})
    assert empty_res.status_code == 200
    assert empty_res.json()["scores"] == []
    assert empty_res.json()["ranked_indices"] == []

    # Input limits: > 50 documents rejected with 422, blank query rejected with 422
    too_many = client.post("/rerank", json={"query": "phạt vi phạm", "documents": ["doc"] * 51})
    assert too_many.status_code == 422
    blank_q = client.post("/rerank", json={"query": "   ", "documents": ["doc"]})
    assert blank_q.status_code == 422


def test_hf_ner_normalizes_entities_filters_min_score_and_validates_limits(hf_module, monkeypatch):
    sample_text = "Ông Nguyễn Văn Minh đại diện Công ty TNHH An Phát tại Hà Nội ký hợp đồng VN."

    def _fake_ner_pipe(chunk: str):
        p_start = chunk.index("Nguyễn Văn Minh")
        o_start = chunk.index("Công ty TNHH An Phát")
        l_start = chunk.index("Hà Nội")
        m_start = chunk.index("VN")
        return [
            {"entity_group": "PERSON", "word": "Nguyễn Văn Minh", "start": p_start, "end": p_start + len("Nguyễn Văn Minh"), "score": 0.985},
            {"entity_group": "ORGANIZATION", "word": "Công ty TNHH An Phát", "start": o_start, "end": o_start + len("Công ty TNHH An Phát"), "score": 0.912},
            {"entity_group": "B-LOCATION", "word": "Hà Nội", "start": l_start, "end": l_start + len("Hà Nội"), "score": 0.801},
            {"entity_group": "MISCELLANEOUS", "word": "VN", "start": m_start, "end": m_start + 2, "score": 0.52},
        ]

    monkeypatch.setattr(hf_module, "_load_ner_pipeline", lambda model_name: _fake_ner_pipe)
    client = TestClient(hf_module.app)

    # Default min_score=0.75 drops the 0.52 MISC span
    res = client.post("/ner", json={"text": sample_text})
    assert res.status_code == 200
    body = res.json()
    assert body["model"] == "NlpHUST/ner-vietnamese-electra-base"
    assert len(body["entities"]) == 3
    assert [e["entity"] for e in body["entities"]] == ["PERSON", "ORG", "LOC"]
    for ent in body["entities"]:
        assert sample_text[ent["start"] : ent["end"]] == ent["text"]
        assert ent["score"] >= 0.75

    # Lower min_score=0.50 includes MISC
    res_low = client.post("/ner", json={"text": sample_text, "min_score": 0.50})
    assert res_low.status_code == 200
    assert [e["entity"] for e in res_low.json()["entities"]] == ["PERSON", "ORG", "LOC", "MISC"]

    # Health reflects ner_loaded=True
    assert client.get("/health").json()["ner_loaded"] is True

    # Input limit: > 20,000 chars rejected with 422
    oversized = client.post("/ner", json={"text": "A" * 20_001})
    assert oversized.status_code == 422


def test_hf_ner_long_text_chunking_preserves_exact_offsets(hf_module, monkeypatch):
    filler = "Điều khoản thanh toán và nghĩa vụ bàn giao hàng hóa đúng tiến độ. " * 25  # > 1200 chars
    long_text = filler + "Ông Trần Quốc Bảo ký thay Công ty Cổ phần Minh Tâm."

    def _chunk_ner(chunk: str):
        out = []
        for target, label in (("Trần Quốc Bảo", "PERSON"), ("Công ty Cổ phần Minh Tâm", "ORG")):
            idx = chunk.find(target)
            if idx != -1:
                out.append({"entity_group": label, "word": target, "start": idx, "end": idx + len(target), "score": 0.93})
        return out

    monkeypatch.setattr(hf_module, "_load_ner_pipeline", lambda _m: _chunk_ner)
    client = TestClient(hf_module.app)
    res = client.post("/ner", json={"text": long_text})
    assert res.status_code == 200
    ents = res.json()["entities"]
    assert len(ents) == 2
    for ent in ents:
        assert long_text[ent["start"] : ent["end"]] == ent["text"]


def test_hf_ner_accepts_numpy_integral_offsets_and_locates_missing_offsets_safely(hf_module, monkeypatch):
    import numpy as np

    sample_text = "Đại diện: Ông Nguyễn Văn Minh và Công ty TNHH An Phát ký kết với Nguyễn Văn Minh."
    first_idx = sample_text.index("Nguyễn Văn Minh")
    org_idx = sample_text.index("Công ty TNHH An Phát")
    second_idx = sample_text.rindex("Nguyễn Văn Minh")

    def _mixed_offset_ner(_chunk: str):
        return [
            # numpy.int64 offsets from real HF transformers pipelines
            {
                "entity_group": "PERSON",
                "word": "Nguyễn Văn Minh",
                "start": np.int64(first_idx),
                "end": np.int64(first_idx + len("Nguyễn Văn Minh")),
                "score": np.float32(0.97),
            },
            # Slow tokenizer missing offsets (start=None, end=None) -> located accurately in chunk
            {
                "entity_group": "ORGANIZATION",
                "word": "Công ty TNHH An Phát",
                "start": None,
                "end": None,
                "score": 0.92,
            },
            # Second occurrence after cursor -> located at second_idx, not first_idx
            {
                "entity_group": "PER",
                "word": "Nguyễn Văn Minh",
                "start": None,
                "end": None,
                "score": 0.90,
            },
            # Unmatched subword/hallucinated text with missing offsets -> skipped cleanly (never offset 0)
            {
                "entity_group": "ORG",
                "word": "KhongTonTaiTrongVanBan",
                "start": None,
                "end": None,
                "score": 0.99,
            },
        ]

    monkeypatch.setattr(hf_module, "_load_ner_pipeline", lambda _m: _mixed_offset_ner)
    client = TestClient(hf_module.app)
    res = client.post("/ner", json={"text": sample_text})
    assert res.status_code == 200
    ents = res.json()["entities"]
    assert len(ents) == 3
    assert [(e["entity"], e["start"], e["end"], e["text"]) for e in ents] == [
        ("PERSON", first_idx, first_idx + len("Nguyễn Văn Minh"), "Nguyễn Văn Minh"),
        ("ORG", org_idx, org_idx + len("Công ty TNHH An Phát"), "Công ty TNHH An Phát"),
        ("PERSON", second_idx, second_idx + len("Nguyễn Văn Minh"), "Nguyễn Văn Minh"),
    ]
    for ent in ents:
        assert sample_text[ent["start"] : ent["end"]] == ent["text"]


def test_hf_bearer_auth_enforced_when_token_set_and_health_stays_public(hf_module, monkeypatch):
    monkeypatch.setenv("HF_SPACE_API_TOKEN", "super-secret-hf-token-123")
    monkeypatch.setattr(
        hf_module,
        "_load_reranker",
        lambda _m: type("R", (), {"predict": lambda self, pairs: [0.88 for _ in pairs]})(),
    )
    monkeypatch.setattr(
        hf_module,
        "_load_ner_pipeline",
        lambda _m: (lambda text: [{"entity_group": "PER", "word": "Minh", "start": 0, "end": 4, "score": 0.95}]),
    )

    client = TestClient(hf_module.app)

    # /health MUST stay public even when HF_SPACE_API_TOKEN is set
    assert client.get("/health").status_code == 200

    # Missing or bad Bearer tokens -> 401 on both /rerank and /ner
    for path, payload in (
        ("/rerank", {"query": "Điều 301", "documents": ["Điều 301 phạt 8%"]}),
        ("/ner", {"text": "Minh ký hợp đồng"}),
    ):
        assert client.post(path, json=payload).status_code == 401
        assert client.post(path, json=payload, headers={"Authorization": "Bearer wrong-token"}).status_code == 401
        assert client.post(path, json=payload, headers={"Authorization": "Basic dXNlcjpwYXNz"}).status_code == 401

        ok = client.post(
            path,
            json=payload,
            headers={"Authorization": "Bearer super-secret-hf-token-123"},
        )
        assert ok.status_code == 200


def test_hf_packaging_dockerfile_readme_and_env_example():
    readme = (HF_SERVICE_DIR / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("---\n")
    frontmatter = readme.split("---\n", 2)[1]
    assert "title: SecureDoc AI Vietnamese NLP Service" in frontmatter
    assert "sdk: docker" in frontmatter
    assert "app_port: 7860" in frontmatter
    assert "pinned: false" in frontmatter
    assert "HF_SPACE_API_TOKEN" in readme
    assert "HF_AI_SERVICE_URL" in readme
    assert "HF_AI_SERVICE_TOKEN" in readme
    assert "HF_RERANKER_ENABLED=true" in readme
    assert "HF_PII_NER_ENABLED=true" in readme

    dockerfile = (HF_SERVICE_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "python:3.11-slim" in dockerfile
    assert "useradd -m -u 1000 user" in dockerfile
    assert "USER user" in dockerfile
    assert "HF_HOME=/tmp/huggingface" in dockerfile
    assert "EXPOSE 7860" in dockerfile
    assert '"uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"' in dockerfile

    reqs = (HF_SERVICE_DIR / "requirements.txt").read_text(encoding="utf-8")
    for pkg in ("fastapi", "uvicorn[standard]", "pydantic>=2.0", "sentence-transformers>=3.0", "transformers>=4.44", "torch", "accelerate", "sentencepiece"):
        assert pkg in reqs

    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for var in ("HF_AI_SERVICE_URL", "HF_AI_SERVICE_TOKEN", "HF_RERANKER_ENABLED", "HF_PII_NER_ENABLED", "OCR_IMAGE_ENHANCE"):
        assert var in env_example
