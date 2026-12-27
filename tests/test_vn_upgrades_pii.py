"""Unit & regression tests for Smart PII Token Vault v2 (Vietnamese Legal Privacy)."""
from __future__ import annotations

import asyncio
import time

import httpx
import pytest

from src.privacy import redact_pii, redact_pii_report, redact_pii_vault, restore_pii


# ============================================================
# 1. Vietnamese Enterprise Tax Code ([TAX_NN])
# ============================================================

def test_tax_code_masks_10_digit_and_branch_across_labels_before_phone_and_bank():
    text = (
        "MST: 0312345678\n"
        "Mã số thuế: 0312345678-001\n"
        "MSDN: 0109876543\n"
        "Mã số doanh nghiệp: 0312345678\n"
        "Tax Code: 0401122334-002\n"
        "Tax ID: 0105566778\n"
        "SĐT: 0381234567\n"
        "STK: 19034567890123\n"
        "Giá trị hợp đồng: 1000000000 VND (cọc 500000000 đồng)."
    )
    redacted, counts, vault = redact_pii_vault(text)

    # 0312345678 starts with 03 (Viettel mobile prefix) — MUST be TAX, never PHONE or BANK
    assert "MST: [TAX_01]" in redacted
    assert "Mã số thuế: [TAX_02]" in redacted
    assert "MSDN: [TAX_03]" in redacted
    # Deduplicated 0312345678 reuses [TAX_01]
    assert "Mã số doanh nghiệp: [TAX_01]" in redacted
    assert "Tax Code: [TAX_04]" in redacted
    assert "Tax ID: [TAX_05]" in redacted
    assert "[PHONE_01]-001" not in redacted
    assert "0312345678" not in redacted
    assert "0312345678-001" not in redacted

    # Phone, bank, and money stay classified accurately
    assert "SĐT: [PHONE_01]" in redacted
    assert "STK: [BANK_01]" in redacted
    assert "1000000000 VND" in redacted
    assert "500000000 đồng" in redacted

    assert counts["tax"] == 6
    assert counts["phone"] == 1
    assert counts["bank"] == 1
    assert vault["[TAX_01]"] == "0312345678"
    assert vault["[TAX_02]"] == "0312345678-001"
    assert restore_pii(redacted, vault) == text


# ============================================================
# 2. Vietnamese Organization / Enterprise Names ([ORG_NN])
# ============================================================

def test_org_masks_all_enterprise_forms_and_stops_cleanly():
    text = (
        "Bên A: Công ty TNHH Công nghệ Số Minh Anh, sau đây gọi tắt là Bên A.\n"
        "Bên B: Công ty Cổ phần Đầu tư và Phát triển Hòa Phát (trụ sở tại Hà Nội).\n"
        "Đối tác: Công ty CP Phần mềm FPT thông báo lịch bàn giao.\n"
        "Đơn vị: Doanh nghiệp tư nhân Hoàng Gia địa chỉ: Số 12 Lê Lợi, Quận 1, TP.HCM.\n"
        "Chi nhánh: Chi nhánh Công ty TNHH MTV Viễn thông Quốc tế - MST: 0312345678-001.\n"
        "Chủ đầu tư: Tập đoàn Công nghiệp - Viễn thông Quân đội do ông Nguyễn Văn Minh làm đại diện.\n"
        "Mở tại: Ngân hàng TMCP Kỹ thương Việt Nam (Techcombank).\n"
        "Ký giữa Công ty Cổ phần Công nghệ ABC và Công ty TNHH Giải pháp XYZ."
    )
    redacted, counts, vault = redact_pii_vault(text)

    expected_orgs = [
        "Công ty TNHH Công nghệ Số Minh Anh",
        "Công ty Cổ phần Đầu tư và Phát triển Hòa Phát",
        "Công ty CP Phần mềm FPT",
        "Doanh nghiệp tư nhân Hoàng Gia",
        "Chi nhánh Công ty TNHH MTV Viễn thông Quốc tế",
        "Tập đoàn Công nghiệp - Viễn thông Quân đội",
        "Ngân hàng TMCP Kỹ thương Việt Nam",
        "Công ty Cổ phần Công nghệ ABC",
        "Công ty TNHH Giải pháp XYZ",
    ]
    for org in expected_orgs:
        assert org not in redacted, f"Expected ORG to be masked: {org}"
        assert org in vault.values(), f"Expected exact ORG in vault: {org}"

    # Delimiters, legal markers, verbs, and conjunctions stay intact
    assert ", sau đây gọi tắt là Bên A." in redacted
    assert "(trụ sở tại Hà Nội)." in redacted
    assert "thông báo lịch bàn giao." in redacted
    assert "(Techcombank)." in redacted
    assert " và " in redacted
    assert counts["org"] == len(expected_orgs)
    assert restore_pii(redacted, vault) == text


def test_org_never_masks_state_judicial_statutory_bodies_or_generic_legal_prose():
    text = (
        "Mọi tranh chấp được giải quyết tại Tòa án nhân dân TP. Hồ Chí Minh hoặc "
        "Trung tâm Trọng tài Quốc tế Việt Nam (VIAC) theo quy định của Bộ luật Dân sự 2015, "
        "Luật Thương mại 2005, văn bản của Chính phủ, Quốc hội, Bộ Tư pháp, Bộ Công an, "
        "Sở Kế hoạch và Đầu tư và Ngân hàng Nhà nước Việt Nam.\n"
        "Công ty TNHH một thành viên là doanh nghiệp do một tổ chức hoặc một cá nhân làm chủ sở hữu.\n"
        "Tập đoàn kinh tế không có tư cách pháp nhân theo Luật Doanh nghiệp."
    )
    redacted, counts, vault = redact_pii_vault(text)

    for protected in (
        "Tòa án nhân dân TP. Hồ Chí Minh",
        "Trung tâm Trọng tài Quốc tế Việt Nam",
        "Bộ luật Dân sự 2015",
        "Luật Thương mại 2005",
        "Chính phủ",
        "Quốc hội",
        "Bộ Tư pháp",
        "Bộ Công an",
        "Sở Kế hoạch và Đầu tư",
        "Ngân hàng Nhà nước Việt Nam",
        "Công ty TNHH một thành viên là doanh nghiệp",
        "Tập đoàn kinh tế không có tư cách pháp nhân",
    ):
        assert protected in redacted, f"Protected body/prose must not be masked: {protected}"

    assert counts["org"] == 0
    assert vault == {}


# ============================================================
# 3. Vietnamese Personal Names ([PERSON_NN]) & Anti-FP Guards
# ============================================================

def test_person_masks_anchored_names_preserves_titles_and_deduplicates():
    text = (
        "Đại diện theo pháp luật: Ông Nguyễn Văn Minh   Chức vụ: Tổng Giám đốc\n"
        "Người đại diện: Bà Trần Thị Lan Anh - Giám đốc\n"
        "Đại diện bởi: Ông Lê Hoàng Nam\n"
        "Người lao động: Nguyễn Thị Ngọc Lan Anh Sinh ngày: 15/08/1995\n"
        "Chủ tài khoản: NGUYỄN VĂN MINH\n"
        "Bên nhận ủy quyền: Phạm Minh Tuấn\n"
        "Họ và tên: Đỗ Thu Hà\n"
        "Ký tên:\n"
        "Nguyễn Văn Minh\n"
        "Xác nhận lại: Ông Nguyễn Văn Minh và Bà Trần Thị Lan Anh."
    )
    redacted, counts, vault = redact_pii_vault(text)

    assert "Đại diện theo pháp luật: Ông [PERSON_01]   Chức vụ: Tổng Giám đốc" in redacted
    assert "Người đại diện: Bà [PERSON_02] - Giám đốc" in redacted
    assert "Đại diện bởi: Ông [PERSON_03]" in redacted
    assert "Người lao động: [PERSON_04] Sinh ngày: 15/08/1995" in redacted
    assert "Chủ tài khoản: [PERSON_05]" in redacted
    assert "Bên nhận ủy quyền: [PERSON_06]" in redacted
    assert "Họ và tên: [PERSON_07]" in redacted
    # Repeated Nguyễn Văn Minh (signature + confirmation) reuses [PERSON_01]
    assert "Ký tên:\n[PERSON_01]" in redacted
    assert "Xác nhận lại: Ông [PERSON_01] và Bà [PERSON_02]." in redacted

    # Titles and labels must remain untouched
    assert "Tổng Giám đốc" in redacted
    assert "Giám đốc" in redacted
    assert "Sinh ngày" in redacted
    assert vault["[PERSON_01]"] == "Nguyễn Văn Minh"
    assert vault["[PERSON_02]"] == "Trần Thị Lan Anh"
    assert vault["[PERSON_04]"] == "Nguyễn Thị Ngọc Lan Anh"
    assert vault["[PERSON_05]"] == "NGUYỄN VĂN MINH"
    assert counts["person"] == 10
    assert restore_pii(redacted, vault) == text


def test_person_anti_false_positive_guards():
    text = (
        "Đại diện Bên A: SĐT +84912345678.\n"
        "Người đại diện: Tổng Giám đốc.\n"
        "Người đại diện: Giám đốc.\n"
        "Đại diện bởi: Bên A và Bên B.\n"
        "Họ và tên: Việt Nam.\n"
        "Ký tên: Hà Nội.\n"
        "Chủ tài khoản: TP.HCM.\n"
        "Người lao động có quyền đơn phương chấm dứt hợp đồng theo Bộ luật Lao động.\n"
        "Không Gian Làm Việc và Công Ty đối tác."
    )
    redacted, counts, vault = redact_pii_vault(text)

    assert counts["person"] == 0
    assert counts["phone"] == 1
    assert "Đại diện Bên A: SĐT [PHONE_01]." in redacted
    for keep in (
        "Tổng Giám đốc",
        "Giám đốc",
        "Bên A",
        "Bên B",
        "Việt Nam",
        "Hà Nội",
        "TP.HCM",
        "Không Gian Làm Việc",
    ):
        assert keep in redacted
    assert restore_pii(redacted, vault) == text


def test_person_never_masks_geographic_court_or_street_names_containing_ba_or_ong():
    text = (
        "Tòa án nhân dân tỉnh Bà Rịa Vũng Tàu giải quyết tranh chấp.\n"
        "Tòa án nhân dân quận Hai Bà Trưng Thành Phố Hà Nội.\n"
        "Đường Bà Triệu Quận Hoàn Kiếm.\n"
        "Bà Rịa Vũng Tàu là tỉnh ven biển.\n"
        "Đường Ông Ích Khiêm, Quận 11, TP.HCM.\n"
        "Công ty TNHH một thành viên Xăng dầu Khu vực II ký kết với Bà Trần Thị Lan Anh."
    )
    redacted, counts, vault = redact_pii_vault(text)

    for intact in (
        "Tòa án nhân dân tỉnh Bà Rịa Vũng Tàu giải quyết tranh chấp.",
        "Tòa án nhân dân quận Hai Bà Trưng Thành Phố Hà Nội.",
        "Đường Bà Triệu Quận Hoàn Kiếm.",
        "Bà Rịa Vũng Tàu là tỉnh ven biển.",
        "Đường Ông Ích Khiêm, Quận 11, TP.HCM.",
    ):
        assert intact in redacted, f"Geographic/court phrase must not be masked: {intact}"

    assert counts["person"] == 1
    assert counts["org"] == 1
    assert vault["[ORG_01]"] == "Công ty TNHH một thành viên Xăng dầu Khu vực II"
    assert vault["[PERSON_01]"] == "Trần Thị Lan Anh"
    assert restore_pii(redacted, vault) == text


# ============================================================
# 4. Vietnamese Physical Addresses ([ADDR_NN])
# ============================================================

def test_address_masks_explicit_labels_preserves_labels_and_stops_at_fields():
    text = (
        "Địa chỉ: Số 123 Nguyễn Huệ, Phường Bến Nghé, Quận 1, TP. Hồ Chí Minh\n"
        "Trụ sở chính: Tầng 8, Tòa nhà Sunwah, 115 Nguyễn Huệ, Q. 1, TP.HCM; MST: 0312345678; SĐT: 0912345678\n"
        "Địa chỉ trụ sở: Lô A1, KĐT Mỹ Đình, Nam Từ Liêm, Hà Nội - Email: hr@acme.vn - Fax: 02438889999\n"
        "Địa chỉ thường trú: 45/2B Trần Hưng Đạo, Hoàn Kiếm, Hà Nội. Hợp đồng có hiệu lực ngay.\n"
        "Hộ khẩu thường trú: Thôn 3, Xã Hòa Lạc, Huyện Thạch Thất, Hà Nội\n"
        "Chỗ ở hiện nay: Phòng 502, Chung cư Vinhomes, Quận Bình Thạnh, TP.HCM\n"
        "Nơi cư trú: 88 Láng Hạ, Đống Đa, Hà Nội, Đại diện: Ông Nguyễn Văn Minh\n"
        "Trụ sở tại Số 99 Hai Bà Trưng, Quận 1, TP.HCM\n"
        "Địa chỉ: như trên.\n"
        "Địa chỉ của Bên A sẽ được thông báo bằng văn bản."
    )
    redacted, counts, vault = redact_pii_vault(text)

    assert "Địa chỉ: [ADDR_01]\n" in redacted
    assert "Trụ sở chính: [ADDR_02]; MST: [TAX_01]; SĐT: [PHONE_01]\n" in redacted
    assert "Địa chỉ trụ sở: [ADDR_03] - Email: [EMAIL_01] - Fax:" in redacted
    assert "Địa chỉ thường trú: [ADDR_04]. Hợp đồng có hiệu lực ngay.\n" in redacted
    assert "Hộ khẩu thường trú: [ADDR_05]\n" in redacted
    assert "Chỗ ở hiện nay: [ADDR_06]\n" in redacted
    assert "Nơi cư trú: [ADDR_07], Đại diện: Ông [PERSON_01]\n" in redacted
    assert "Trụ sở tại [ADDR_08]\n" in redacted

    # Non-addresses untouched
    assert "Địa chỉ: như trên." in redacted
    assert "Địa chỉ của Bên A sẽ được thông báo bằng văn bản." in redacted
    assert "123 Nguyễn Huệ" not in redacted
    assert "KĐT Mỹ Đình" not in redacted
    assert counts["addr"] == 8
    assert restore_pii(redacted, vault) == text


# ============================================================
# 5. Full Realistic Vietnamese Contract Round-Trip & Legacy Mode
# ============================================================

def test_full_vietnamese_contract_no_nested_tokens_and_lossless_roundtrip():
    contract = (
        "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM\n"
        "Độc lập - Tự do - Hạnh phúc\n\n"
        "HỢP ĐỒNG CUNG ỨNG DỊCH VỤ PHẦN MỀM\n"
        "BÊN A: CÔNG TY CỔ PHẦN CÔNG NGHỆ SỐ MINH ANH\n"
        "Địa chỉ trụ sở chính: Tầng 12, Tòa nhà Bitexco, Số 2 Hải Triều, Phường Bến Nghé, Quận 1, TP. Hồ Chí Minh\n"
        "Mã số thuế: 0312345678-001\n"
        "Điện thoại: 0912.345.678    Email: phapche@minhanh.vn\n"
        "Số tài khoản: 19034567890123 tại Ngân hàng TMCP Kỹ thương Việt Nam (Techcombank)\n"
        "Đại diện theo pháp luật: Ông Nguyễn Văn Minh   Chức vụ: Tổng Giám đốc\n"
        "CCCD số: 079203004512\n\n"
        "BÊN B: Công ty TNHH Giải pháp Phần mềm Ánh Dương\n"
        "Địa chỉ: Số 45 Trần Hưng Đạo, Hoàn Kiếm, Hà Nội; MST: 0108765432; SĐT: +84988123456\n"
        "Người đại diện: Bà Trần Thị Lan Anh - Giám đốc\n"
        "Email: contact@anhduong.vn\n"
        "Chủ tài khoản: Trần Thị Lan Anh, STK: 0071001234567 tại Ngân hàng TMCP Ngoại thương Việt Nam.\n\n"
        "Điều 1. Giá trị hợp đồng: 1000000000 VND (cọc 500000000 đồng).\n"
        "Điều 2. Tranh chấp giữa Công ty TNHH Giải pháp Phần mềm Ánh Dương và CÔNG TY CỔ PHẦN CÔNG NGHỆ SỐ MINH ANH "
        "do Trung tâm Trọng tài Quốc tế Việt Nam (VIAC) hoặc Tòa án nhân dân TP. Hồ Chí Minh giải quyết "
        "theo Điều 301 Luật Thương mại 2005 và Bộ luật Dân sự 2015.\n"
        "Đại diện Bên A: Ông Nguyễn Văn Minh\n"
        "Ký tên: Trần Thị Lan Anh"
    )
    redacted, counts, vault = redact_pii_vault(contract)

    # Every v2 category detected
    for key in ("tax", "phone", "email", "id", "bank", "addr", "org", "person"):
        assert counts[key] >= 1, f"Expected count >= 1 for {key}, got {counts}"

    # Zero nested tokens or corrupted placeholders
    assert "[[" not in redacted
    assert "]]" not in redacted
    for val in vault.values():
        assert "[TAX_" not in val
        assert "[PHONE_" not in val
        assert "[EMAIL_" not in val
        assert "[ID_" not in val
        assert "[BANK_" not in val
        assert "[ORG_" not in val
        assert "[PERSON_" not in val
        assert "[ADDR_" not in val

    # Monetary amounts & judicial/statutory terms preserved
    assert "1000000000 VND" in redacted
    assert "500000000 đồng" in redacted
    assert "Trung tâm Trọng tài Quốc tế Việt Nam (VIAC)" in redacted
    assert "Tòa án nhân dân TP. Hồ Chí Minh" in redacted
    assert "Điều 301 Luật Thương mại 2005" in redacted
    assert "Bộ luật Dân sự 2015" in redacted

    # 100% lossless byte-for-byte restoration
    assert restore_pii(redacted, vault) == contract


def test_enable_entity_pii_false_preserves_legacy_v1_behavior():
    text = (
        "Bên A: Công ty TNHH Minh Anh, Địa chỉ: 123 Lê Lợi, Q.1, TP.HCM, "
        "Ông Nguyễn Văn Minh, SĐT 0912345678, Email a@b.vn, CCCD 079203004512."
    )
    redacted, counts, vault = redact_pii_vault(text, enable_entity_pii=False)

    assert "Công ty TNHH Minh Anh" in redacted
    assert "Nguyễn Văn Minh" in redacted
    assert "123 Lê Lợi" in redacted
    assert "[PHONE_01]" in redacted
    assert "[EMAIL_01]" in redacted
    assert "[ID_01]" in redacted
    assert set(counts.keys()) == {"phone", "email", "id", "bank"}
    assert restore_pii(redacted, vault) == text

    # Wrapper helpers stay backward-compatible
    rep_text, rep_counts = redact_pii_report(text, enable_entity_pii=False)
    assert rep_text == redacted and rep_counts == counts
    assert redact_pii(text, enable_entity_pii=False) == redacted


def test_restore_pii_handles_non_padded_and_nested_vaults_safely():
    # Longest-token-first prevents [PERSON_1] from corrupting [PERSON_10]
    vault = {"[PERSON_1]": "Nguyễn Văn An", "[PERSON_10]": "Trần Thị Bình"}
    assert restore_pii("[PERSON_10] và [PERSON_1]", vault) == "Trần Thị Bình và Nguyễn Văn An"

    # Defensive multi-pass handles caller-supplied nested vaults without looping forever
    nested_vault = {"[ADDR_01]": "Tòa nhà [ORG_01], Hà Nội", "[ORG_01]": "Công ty ABC"}
    assert restore_pii("Địa chỉ: [ADDR_01]", nested_vault) == "Địa chỉ: Tòa nhà Công ty ABC, Hà Nội"


def test_preexisting_placeholders_protected_and_counters_avoid_collision():
    text = (
        "Bên A: [ORG_01], MST: [TAX_01], Đại diện: Ông [PERSON_01], "
        "SĐT cũ: [PHONE_01], SĐT mới: 0988123456, "
        "Địa chỉ: Số 12 Lê Lợi, p. Bến Nghé, q. 1, tp. Hồ Chí Minh. Hiệu lực ngay.\n"
        "Ông Nguyễn Văn Minh Và Bà Trần Thị Lan, cùng Ông Nguyễn Văn A mở tài khoản tại "
        "Ngân hàng TMCP Ngoại thương Việt Nam - Chi nhánh TP.HCM."
    )
    redacted, counts, vault = redact_pii_vault(text)

    # Pre-existing tokens preserved untouched and new phone takes [PHONE_02]
    assert "[ORG_01]" in redacted
    assert "[TAX_01]" in redacted
    assert "[PERSON_01]" in redacted
    assert "SĐT cũ: [PHONE_01], SĐT mới: [PHONE_02]" in redacted
    assert "[[" not in redacted

    # Lowercase p. / q. / tp. preserved inside address; sentence after period stays outside
    assert "Địa chỉ: [ADDR_01]. Hiệu lực ngay." in redacted
    assert vault["[ADDR_01]"] == "Số 12 Lê Lợi, p. Bến Nghé, q. 1, tp. Hồ Chí Minh"

    # Title-Cased conjunction "Và" not swallowed; "Nguyễn Văn A" masked cleanly; bank branch TP.HCM intact
    assert "Ông [PERSON_02] Và Bà [PERSON_03], cùng Ông [PERSON_04]" in redacted
    assert vault["[PERSON_02]"] == "Nguyễn Văn Minh"
    assert vault["[PERSON_03]"] == "Trần Thị Lan"
    assert vault["[PERSON_04]"] == "Nguyễn Văn A"
    assert vault["[ORG_02]"] == "Ngân hàng TMCP Ngoại thương Việt Nam - Chi nhánh TP.HCM"
    assert restore_pii(redacted, vault) == text


# ============================================================
# 6. Database Hydration Counts (src/database.py)
# ============================================================

def test_db_load_sessions_hydrates_all_v2_pii_counts():
    from src.database import db_delete_sessions, db_load_sessions, db_save_session, init_db

    sid = "test_v2_pii_hydration_counts"
    payload = {
        "id": sid,
        "owner_id": "local_pii_test_owner",
        "title": "Kiểm thử PII v2 DB hydration",
        "file_name": "contract_v2.docx",
        "file_size": "18 KB",
        "doc_context": "Hợp đồng đã che PII v2",
        "audit": None,
        "pii_vault": {
            "[PHONE_01]": "0912345678",
            "[EMAIL_01]": "a@company.vn",
            "[ID_01]": "079203004512",
            "[BANK_01]": "19034567890123",
            "[TAX_01]": "0312345678",
            "[TAX_02]": "0312345678-001",
            "[PERSON_01]": "Nguyễn Văn Minh",
            "[PERSON_02]": "Trần Thị Lan Anh",
            "[ORG_01]": "Công ty TNHH Minh Anh",
            "[ADDR_01]": "123 Lê Lợi, Q.1, TP.HCM",
        },
        "messages": [],
        "updated": time.time(),
    }

    async def _run():
        await init_db()
        assert await db_save_session(payload) is True
        try:
            loaded = await db_load_sessions(limit=500)
            assert sid in loaded
            assert loaded[sid]["pii"] == {
                "phone": 1,
                "email": 1,
                "id": 1,
                "bank": 1,
                "tax": 2,
                "person": 2,
                "org": 1,
                "addr": 1,
            }
        finally:
            await db_delete_sessions([sid])

    asyncio.run(_run())


# ============================================================
# 7. Optional Remote HF Spaces Vietnamese NER Hook
# ============================================================

def test_remote_ner_is_zero_network_when_disabled(monkeypatch):
    monkeypatch.delenv("HF_PII_NER_ENABLED", raising=False)
    monkeypatch.setenv("HF_AI_SERVICE_URL", "https://fake-hf-space.example.com")

    def _boom(*args, **kwargs):
        raise AssertionError("httpx must not be called when HF_PII_NER_ENABLED is disabled")

    monkeypatch.setattr(httpx, "Client", _boom)
    redacted, counts, vault = redact_pii_vault("Liên hệ 0912345678 với Minh Quân.")
    assert "[PHONE_01]" in redacted
    assert "Minh Quân" in redacted
    assert counts["phone"] == 1


def test_remote_ner_catches_unanchored_entities_respects_guards_and_bearer_auth(monkeypatch):
    monkeypatch.setenv("HF_PII_NER_ENABLED", "true")
    monkeypatch.setenv("HF_AI_SERVICE_URL", "https://my-space.hf.space/")
    monkeypatch.setenv("HF_AI_SERVICE_TOKEN", "hf_secret_token_123")

    captured_requests: list[dict] = []

    class _FakeResp:
        def __init__(self, data: dict):
            self._data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self._data

    class _FakeClient:
        def __init__(self, timeout=None, **kwargs):
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, headers=None):
            captured_requests.append({"url": url, "json": json, "headers": headers, "timeout": self.timeout})
            txt = json["text"]
            entities = []
            for label, phrase, score in [
                ("PERSON", "Phạm Gia Huy", 0.96),
                ("ORG", "Vingroup Tech", 0.92),
                ("LOC", "Số 77 Điện Biên Phủ, Quận Bình Thạnh, TP.HCM", 0.91),
                # Must be ignored by anti-FP guards even if remote NER flags them
                ("ORG", "Tòa án nhân dân TP. Hồ Chí Minh", 0.99),
                ("LOC", "Hà Nội", 0.95),
                ("PERSON", "Thấp Điểm", 0.40),
            ]:
                idx = txt.find(phrase)
                if idx != -1:
                    entities.append({
                        "entity": label,
                        "text": phrase,
                        "start": idx,
                        "end": idx + len(phrase),
                        "score": score,
                    })
            # Malformed bool offsets must be ignored safely
            entities.append({"entity": "PERSON", "text": "Phạm", "start": False, "end": True, "score": 0.99})
            return _FakeResp({"model": "NlpHUST/ner-vietnamese-electra-base", "entities": entities})

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    raw = (
        "Phạm Gia Huy bàn giao hệ thống cho Vingroup Tech tại "
        "Số 77 Điện Biên Phủ, Quận Bình Thạnh, TP.HCM. "
        "Thấp Điểm làm việc ở Hà Nội. "
        "Tranh chấp gửi Tòa án nhân dân TP. Hồ Chí Minh. SĐT 0912345678."
    )
    redacted, counts, vault = redact_pii_vault(raw)

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req["url"] == "https://my-space.hf.space/ner"
    assert req["headers"]["Authorization"] == "Bearer hf_secret_token_123"
    assert req["timeout"] == pytest.approx(2.5)
    assert req["json"]["min_score"] == pytest.approx(0.75)

    # Unanchored entities caught by remote NER
    assert "Phạm Gia Huy" not in redacted
    assert "Vingroup Tech" not in redacted
    assert "Số 77 Điện Biên Phủ" not in redacted
    assert "[PERSON_01]" in redacted
    assert "[ORG_01]" in redacted
    assert "[ADDR_01]" in redacted
    assert "[PHONE_01]" in redacted

    # Protected & low-score entities untouched
    assert "Tòa án nhân dân TP. Hồ Chí Minh" in redacted
    assert "Hà Nội" in redacted
    assert "Thấp Điểm" in redacted
    assert counts["person"] == 1
    assert counts["org"] == 1
    assert counts["addr"] == 1
    assert restore_pii(redacted, vault) == raw


def test_remote_ner_timeout_and_http_error_fall_back_silently(monkeypatch):
    monkeypatch.setenv("HF_PII_NER_ENABLED", "true")
    monkeypatch.setenv("HF_AI_SERVICE_URL", "https://slow-space.hf.space")

    class _TimeoutClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            raise httpx.ReadTimeout("timed out after 2.5s")

    monkeypatch.setattr(httpx, "Client", _TimeoutClient)

    raw = "MST: 0312345678. Ông Nguyễn Văn Minh, SĐT 0912345678."
    redacted, counts, vault = redact_pii_vault(raw)
    assert "[TAX_01]" in redacted
    assert "[PERSON_01]" in redacted
    assert "[PHONE_01]" in redacted
    assert restore_pii(redacted, vault) == raw

    # HTTP 500 error also falls back silently without raising
    class _ErrorResp:
        def raise_for_status(self):
            req = httpx.Request("POST", "https://slow-space.hf.space/ner")
            resp = httpx.Response(500, request=req)
            raise httpx.HTTPStatusError("server error", request=req, response=resp)

    class _ErrorClient(_TimeoutClient):
        def post(self, *args, **kwargs):
            return _ErrorResp()

    monkeypatch.setattr(httpx, "Client", _ErrorClient)
    redacted2, _, vault2 = redact_pii_vault(raw)
    assert redacted2 == redacted
    assert restore_pii(redacted2, vault2) == raw
