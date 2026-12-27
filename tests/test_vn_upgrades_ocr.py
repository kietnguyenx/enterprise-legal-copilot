"""Unit tests for Pillow OCR document image enhancement (src/ingestion.py)."""

from __future__ import annotations

import io

import pytest
from PIL import Image, ImageDraw, ImageStat

import src.ingestion as ing


def _encode_image(img: Image.Image, fmt: str = "PNG", **save_kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def _luma_stats(img_bytes: bytes) -> tuple[int, int, int, float]:
    with Image.open(io.BytesIO(img_bytes)) as opened:
        stat = ImageStat.Stat(opened.convert("L"))
        lo, hi = int(stat.extrema[0][0]), int(stat.extrema[0][1])
        return lo, hi, hi - lo, float(stat.stddev[0])


def test_faint_low_contrast_small_scan_is_enhanced_and_contrast_increases(monkeypatch):
    monkeypatch.delenv("OCR_IMAGE_ENHANCE", raising=False)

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

    clean_bars = Image.new("RGB", (600, 400), (255, 255, 255))
    draw = ImageDraw.Draw(clean_bars)
    for y in range(20, 360, 30):
        draw.rectangle([20, y, 560, y + 8], fill=(0, 0, 0))
    raw_bars = _encode_image(clean_bars, "PNG")
    opt_bytes, opt_mime = ing._optimize_image_for_ocr(raw_bars, "image/png")
    assert opt_bytes == raw_bars
    assert opt_mime == "image/png"

    clean_text = Image.new("RGB", (600, 400), (255, 255, 255))
    draw2 = ImageDraw.Draw(clean_text)
    for y in range(20, 300, 25):
        draw2.text((20, y), "Dieu 1: Hop dong cung cap dich vu phan mem.", fill=(0, 0, 0))
    raw_text = _encode_image(clean_text, "PNG")
    opt_bytes2, opt_mime2 = ing._optimize_image_for_ocr(raw_text, "image/png")
    assert opt_bytes2 == raw_text
    assert opt_mime2 == "image/png"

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
    else:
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

    faint = Image.new("RGB", (500, 300), (200, 200, 200))
    ImageDraw.Draw(faint).rectangle([20, 40, 480, 90], fill=(140, 140, 140))
    raw_png = _encode_image(faint, "PNG")
    opt_bytes, opt_mime = ing._optimize_image_for_ocr(raw_png, "image/png")
    assert opt_bytes == raw_png
    assert opt_mime == "image/png"

    big_faint = Image.new("RGB", (2400, 1200), (200, 200, 200))
    ImageDraw.Draw(big_faint).rectangle([100, 200, 2300, 400], fill=(140, 140, 140))
    raw_big = _encode_image(big_faint, "PNG")
    opt_big, opt_big_mime = ing._optimize_image_for_ocr(raw_big, "image/png")
    assert opt_big_mime == "image/jpeg"
    with Image.open(io.BytesIO(opt_big)) as opt_img:
        assert opt_img.size == (1600, 800)
    _, _, range_after, _ = _luma_stats(opt_big)
    assert range_after < 100
