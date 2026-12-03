"""Unit tests for Dhanam OCR extractors, validators and exporters."""

import io
import re
import zipfile

import cv2

import pytest

from backend import extractors as ex
from backend.exporters import to_docx, to_pdf, to_xlsx

VALID_AADHAAR = "499112345677"  # Verhoeff-valid test number
VALID_AADHAAR_2 = "234567890124"
INVALID_AADHAAR = "499112345678"  # last digit flipped


# --------------------------------------------------------------------------- #
# Verhoeff / Aadhaar
# --------------------------------------------------------------------------- #

class TestVerhoeff:
    def test_known_vector(self):
        assert ex.verhoeff_validate("2363")
        assert ex.verhoeff_checksum("236") == 3

    def test_valid_and_invalid(self):
        assert ex.is_valid_aadhaar(VALID_AADHAAR)
        assert ex.is_valid_aadhaar("4991 1234 5677")
        assert not ex.is_valid_aadhaar(INVALID_AADHAAR)

    def test_rejects_leading_zero_or_one_and_bad_length(self):
        for bad in ("012345678901", "123456789012", "49911234567", "4991123456770"):
            assert not ex.is_valid_aadhaar(bad)

    def test_every_single_digit_error_detected(self):
        for pos in range(12):
            for d in "0123456789":
                if d == VALID_AADHAAR[pos]:
                    continue
                mutated = VALID_AADHAAR[:pos] + d + VALID_AADHAAR[pos + 1:]
                assert not ex.verhoeff_validate(mutated), mutated

    def test_adjacent_transposition_detected(self):
        s = VALID_AADHAAR
        for i in range(11):
            if s[i] != s[i + 1]:
                t = s[:i] + s[i + 1] + s[i] + s[i + 2:]
                assert not ex.verhoeff_validate(t)


class TestMasking:
    def test_mask_formats(self):
        assert ex.mask_aadhaar("4991 1234 5677") == "XXXX-XXXX-5677"
        assert ex.mask_aadhaar(VALID_AADHAAR) == "XXXX-XXXX-5677"
        assert ex.mask_aadhaar("XXXX XXXX 5677") == "XXXX-XXXX-5677"
        assert ex.mask_aadhaar(None) is None

    def test_mask_in_text_only_masks_valid_numbers(self):
        txt = f"Aadhaar {VALID_AADHAAR[:4]} {VALID_AADHAAR[4:8]} {VALID_AADHAAR[8:]} and random 4991 1234 5678"
        out = ex.mask_aadhaar_in_text(txt)
        assert "XXXX-XXXX-5677" in out
        assert "4991 1234 5678" in out  # invalid checksum, left alone
        assert "4991 1234 5677" not in out


# --------------------------------------------------------------------------- #
# Aadhaar extraction
# --------------------------------------------------------------------------- #

AADHAAR_FRONT = [
    "GOVERNMENT OF INDIA",
    "Rahul Kumar Sharma",
    "DOB: 15/08/1990",
    "MALE",
    "4991 1234 5677",
    "VID : 9134 5678 9012 3456",
    "Mera Aadhaar, Meri Pehchaan",
]
AADHAAR_BACK = [
    "Unique Identification Authority of India",
    "Address:",
    "S/O: Suresh Kumar Sharma, House No 12,",
    "MG Road, Indiranagar,",
    "Bengaluru, Karnataka - 560038",
    "4991 1234 5677",
    "help@uidai.gov.in www.uidai.gov.in",
]


class TestAadhaar:
    def test_front_and_back_masked(self):
        r = ex.extract(AADHAAR_FRONT + AADHAAR_BACK, "aadhaar", mask=True)
        f = r.fields
        assert set(f) == {"name", "dob", "gender", "aadhaar_number", "address", "pin_code", "phone_number"}
        assert (f["dob"], f["gender"]) == ("15/08/1990", "Male")
        assert f["pin_code"] == "560038"
        assert f["name"] == "Rahul Kumar Sharma"
        assert f["aadhaar_number"] == "XXXX-XXXX-5677"
        assert f["address"].startswith("S/O: Suresh Kumar Sharma")
        assert f["address"].endswith("560038")
        assert "uidai" not in f["address"].lower()
        assert any(v.label == "Verhoeff Validated" and v.ok for v in r.validations)

    def test_always_masked_even_when_toggle_off(self):
        r = ex.extract(AADHAAR_FRONT, "aadhaar", mask=False)  # UIDAI: last 4 digits only
        assert r.fields["aadhaar_number"] == "XXXX-XXXX-5677"

    def test_vid_and_invalid_numbers_never_captured(self):
        lines = ["Government of India", "Priya Singh", "DOB: 01/01/1985", "FEMALE",
                 "4991 1234 5678", "VID : 9134 5678 9012 3456"]
        r = ex.extract(lines, "aadhaar")
        assert r.fields["aadhaar_number"] is None
        assert any("Verhoeff" in w for w in r.warnings)

    def test_ocr_confused_digits_repaired(self):
        lines = ["Government of India", "Anita Rao", "DOB: 02/02/1992", "4991 l234 S677"]
        r = ex.extract(lines, "aadhaar", mask=False)
        assert r.fields["aadhaar_number"] == "XXXX-XXXX-5677"  # Verhoeff passed after repair

    def test_eaadhaar_letter_with_phone(self):
        lines = [
            "Unique Identification Authority of India",
            "Enrolment No.: 1234/56789/01234",
            "To",
            "Meena Iyer",
            "W/O: Ravi Iyer",
            "12, Lake View Apartments, Anna Nagar",
            "Chennai, Tamil Nadu 600040",
            "Mobile: 9876543210",
            "Your Aadhaar No. :",
            "2345 6789 0124",
        ]
        r = ex.extract(lines, "aadhaar", mask=True)
        assert r.fields["name"] == "Meena Iyer"
        assert r.fields["phone_number"] == "9876543210"
        assert r.fields["aadhaar_number"] == "XXXX-XXXX-0124"
        assert r.fields["address"].endswith("600040")

    def test_ocr_confused_pin_and_mobile_stop(self):
        # Real RapidOCR output: PIN '600017' read as '6oo017', mobile line right after.
        lines = ["Unique Identification Authority of India", "Address:",
                 "W/O Ramesh Iyer, 12 Gandhi Street,", "T Nagar, Chennai, Tamil Nadu - 6oo017",
                 "Mobile: 9876543210", "help@uidai.gov.in www.uidai.gov.in"]
        f = ex.extract(lines, "aadhaar").fields
        assert f["address"].endswith("600017")
        assert "Mobile" not in f["address"]
        assert f["phone_number"] == "9876543210"

    def test_fix_pin_ocr_leaves_words_alone(self):
        assert ex.fix_pin_ocr("Chennai 6OO 017") == "Chennai 600 017"
        assert ex.fix_pin_ocr("Iyer lane DOOIOl") == "Iyer lane DOOIOl"  # <3 real digits
        assert ex.fix_pin_ocr("PIN 560034") == "PIN 560034"


# --------------------------------------------------------------------------- #
# PAN
# --------------------------------------------------------------------------- #

class TestPAN:
    def test_format_validation(self):
        assert ex.is_valid_pan("ABCPE1234F")
        assert not ex.is_valid_pan("ABCDE1234F")  # 4th char 'D' is not a holder type
        assert not ex.is_valid_pan("ABCP1234F")
        assert not ex.is_valid_pan("abcpe1234f")

    def test_new_layout(self):
        lines = [
            "INCOME TAX DEPARTMENT GOVT. OF INDIA",
            "Permanent Account Number Card",
            "ABCPE1234F",
            "Name",
            "RAHUL KUMAR SHARMA",
            "Father's Name",
            "SURESH KUMAR SHARMA",
            "Date of Birth",
            "15/08/1990",
            "Signature",
        ]
        r = ex.extract(lines, "pan")
        assert r.fields == {"pan_number": "ABCPE1234F", "name": "RAHUL KUMAR SHARMA",
                            "father_name": "SURESH KUMAR SHARMA", "dob": "15/08/1990"}
        assert any(v.label == "PAN Format Valid" for v in r.validations)

    def test_legacy_layout_and_ocr_repair(self):
        lines = [
            "INCOME TAX DEPARTMENT",
            "GOVT. OF INDIA",
            "AMIT VERMA",
            "RAJESH VERMA",
            "01-01-1980",
            "Permanent Account Number",
            "ABCP5I234F",  # 'I' misread for '1'
        ]
        r = ex.extract(lines, "pan")
        assert r.fields["pan_number"] == "ABCPS1234F"
        assert r.fields["name"] == "AMIT VERMA"
        assert r.fields["father_name"] == "RAJESH VERMA"
        assert r.fields["dob"] == "01/01/1980"

    def test_inline_labels(self):
        lines = ["INCOME TAX DEPARTMENT", "Name: PRIYA NAIR", "Father's Name: K NAIR",
                 "Date of Birth: 05/06/1995", "PAN: AAKPN6789Q"]
        r = ex.extract(lines, "pan")
        assert r.fields["name"] == "PRIYA NAIR"
        assert r.fields["father_name"] == "K NAIR"
        assert r.fields["pan_number"] == "AAKPN6789Q"

    def test_pan_in_merged_ocr_string(self):
        pan, _ = ex.find_pattern(["INC0METAXDEPARTMENTABCPE1234F"], ex.PAN_RE, 10, "LLLLLDDDDL", ex.is_valid_pan)
        assert pan == "ABCPE1234F"


# --------------------------------------------------------------------------- #
# Voter ID
# --------------------------------------------------------------------------- #

class TestVoter:
    def test_epic_format(self):
        assert ex.is_valid_epic("ABC1234567")
        assert not ex.is_valid_epic("AB12345678")

    def test_front_back(self):
        lines = [
            "ELECTION COMMISSION OF INDIA",
            "IDENTITY CARD",
            "XYZ1234567",
            "Elector's Name : Lakshmi Devi",
            "Husband's Name : Ramesh Kumar",
            "Gender : Female",
            "Date of Birth : 10/10/1975",
            "Address : H No 4-5-6, Gandhi Nagar,",
            "Hyderabad, Telangana 500080",
            "Electoral Registration Officer",
        ]
        r = ex.extract(lines, "voter")
        assert set(r.fields) == {"epic_number", "name", "father_or_husband_name", "address"}
        assert r.fields["epic_number"] == "XYZ1234567"
        assert r.fields["name"] == "Lakshmi Devi"
        assert r.fields["father_or_husband_name"] == "Ramesh Kumar"
        assert r.fields["address"] == "H No 4-5-6, Gandhi Nagar, Hyderabad, Telangana 500080"

    def test_epic_ocr_repair(self):
        r = ex.extract(["ELECTION COMMISSION OF INDIA", "XYZ12345O7"], "voter")
        assert r.fields["epic_number"] == "XYZ1234507"


# --------------------------------------------------------------------------- #
# Financial
# --------------------------------------------------------------------------- #

class TestFinance:
    def test_inr_formatting(self):
        assert ex.format_inr(1250000) == "₹12,50,000.00"
        assert ex.format_inr("Rs. 12,50,000/-") == "₹12,50,000.00"
        assert ex.format_inr(999) == "₹999.00"
        assert ex.format_inr(123456789.5) == "₹12,34,56,789.50"
        assert ex.format_inr(None) is None

    def test_gstin_checksum(self):
        assert ex.is_valid_gstin("27AAPFU0939F1ZV")
        assert not ex.is_valid_gstin("27AAPFU0939F1ZW")

    def test_ifsc(self):
        assert ex.is_valid_ifsc("HDFC0001234")
        assert not ex.is_valid_ifsc("HDFC1001234")

    def test_bank_statement(self):
        lines = [
            "HDFC BANK",
            "Statement of Account",
            "Account Name : SHREE GANESH TRADERS",
            "Account No : 50100123456789",
            "IFSC : HDFC0001234",
            "Statement Period From : 01/04/2024 To : 31/03/2025",
            "Opening Balance 1,20,000.00",
            "Date Narration Withdrawal Deposit Balance",
            "05/04/2024 NEFT 10,000.00 1,30,000.00",
            "Closing Balance 4,56,789.10",
        ]
        r = ex.extract(lines, "financial")
        f = r.fields
        assert f["document_subtype"] == "Bank Statement"
        assert f["account_or_entity_name"] == "SHREE GANESH TRADERS"
        assert f["account_number"] == "50100123456789"
        assert f["ifsc_code"] == "HDFC0001234"
        assert f["sanction_or_total_amount"] == "₹4,56,789.10"
        assert f["statement_or_doc_date"] == "01/04/2024 to 31/03/2025"

    def test_sanction_letter(self):
        lines = [
            "Dhanam Finance and Investment Pvt. Ltd.",
            "SANCTION LETTER",
            "Date: 12-Nov-2025",
            "Dear Mr. Arjun Mehta,",
            "We are pleased to sanction the loan as below.",
            "Sanctioned Loan Amount : Rs. 12,50,000/-",
            "Rate of Interest : 14.5% p.a.",
            "Tenure : 36 months",
            "PAN: ABCPM4321K",
        ]
        r = ex.extract(lines, "financial")
        f = r.fields
        assert f["document_subtype"] == "Sanction Letter"
        assert f["account_or_entity_name"] == "Arjun Mehta"
        assert f["sanction_or_total_amount"] == "₹12,50,000.00"
        assert f["statement_or_doc_date"] == "12/11/2025"
        assert f["pan_number"] == "ABCPM4321K"

    def test_invoice_with_gstin_derives_pan(self):
        lines = [
            "TAX INVOICE",
            "Sundaram Enterprises Pvt Ltd",
            "GSTIN: 27AAPFU0939F1ZV",
            "Invoice No: INV-2025-118   Invoice Date: 03/09/2025",
            "Bill To: Kaveri Agro Foods LLP",
            "HSN 1006 Qty 10",
            "Sub Total 1,00,000.00",
            "IGST 18% 18,000.00",
            "Grand Total ₹1,18,000.00",
        ]
        r = ex.extract(lines, "financial")
        f = r.fields
        assert f["document_subtype"] == "Invoice"
        assert f["gstin"] == "27AAPFU0939F1ZV"
        assert f["pan_number"] == "AAPFU0939F"
        assert f["sanction_or_total_amount"] == "₹1,18,000.00"
        assert f["statement_or_doc_date"] == "03/09/2025"
        assert f["account_or_entity_name"] == "Kaveri Agro Foods LLP"
        assert any(v.label == "GSTIN Checksum Valid" for v in r.validations)


# --------------------------------------------------------------------------- #
# Auto-detect & schema filtering
# --------------------------------------------------------------------------- #

class TestAutoDetect:
    @pytest.mark.parametrize("lines,expected", [
        (["INCOME TAX DEPARTMENT", "Permanent Account Number", "ABCPE1234F"], "pan"),
        (AADHAAR_FRONT, "aadhaar"),
        (["ELECTION COMMISSION OF INDIA", "Elector's Name: X Y", "ABC1234567"], "voter"),
        (["Statement of Account", "IFSC HDFC0001234", "Closing Balance 100.00"], "bank_statement"),
        (["SANCTION LETTER", "Loan Amount: Rs. 5,00,000", "Rate of Interest 12%", "GSTIN 29ABCDE1234F1Z5"],
         "financial"),
    ])
    def test_detect(self, lines, expected):
        r = ex.extract(lines, "auto")
        assert r.doc_type == expected
        assert r.auto_detected

    def test_only_schema_fields_returned(self):
        r = ex.extract(AADHAAR_FRONT, "pan")
        assert set(r.fields) == set(ex.PANFields.model_fields)


# --------------------------------------------------------------------------- #
# Exports
# --------------------------------------------------------------------------- #

FIN_FIELDS = {
    "document_subtype": "Sanction Letter", "account_or_entity_name": "Arjun Mehta", "account_number": None,
    "ifsc_code": "HDFC0001234", "gstin": "27AAPFU0939F1ZV", "pan_number": "AAPFU0939F",
    "sanction_or_total_amount": "₹12,50,000.00", "statement_or_doc_date": "12/11/2025",
}
VALS = [{"field": "gstin", "label": "GSTIN Checksum Valid", "ok": True}]


class TestExports:
    def test_xlsx(self):
        from openpyxl import load_workbook

        data = to_xlsx("financial", FIN_FIELDS, VALS, "letter.pdf")
        wb = load_workbook(io.BytesIO(data))
        ws = wb["Extraction Summary"]
        values = {ws.cell(r, 1).value: ws.cell(r, 2) for r in range(1, ws.max_row + 1)}
        amt = values["Sanction / Total Amount"]
        assert amt.value == 1250000.0
        assert "₹" in amt.number_format
        assert values["GSTIN"].value == "27AAPFU0939F1ZV"
        assert ws.column_dimensions["B"].width > 12
        assert wb["Record"].cell(1, 1).value == "Document Subtype"

    def test_pdf(self):
        data = to_pdf("financial", FIN_FIELDS, VALS, "letter.pdf")
        assert data.startswith(b"%PDF")
        import pymupdf

        with pymupdf.open(stream=data, filetype="pdf") as d:
            text = d[0].get_text()
        assert "Dhanam OCR" in text and "27AAPFU0939F1ZV" in text
        assert "12,50,000.00" in text

    def test_docx(self):
        data = to_docx("aadhaar", {"name": "Rahul", "aadhaar_number": "XXXX-XXXX-5677",
                                   "address": "Bengaluru 560038", "phone_number": None}, [], None)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            xml = z.read("word/document.xml").decode()
        assert "XXXX-XXXX-5677" in xml and "Aadhaar Number" in xml


# --------------------------------------------------------------------------- #
# API (no OCR needed: digital-text PDF + exports)
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from backend.main import app

    return TestClient(app)


def _digital_pdf(lines):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=11)
        y += 18
    data = doc.tobytes()
    doc.close()
    return data


class TestAPI:
    def test_extract_digital_pdf_aadhaar_masked(self, client):
        pdf = _digital_pdf(AADHAAR_FRONT + AADHAAR_BACK)
        r = client.post("/api/extract", files={"file": ("a.pdf", pdf, "application/pdf")},
                        data={"doc_type": "auto", "mask_aadhaar": "true"})
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["doc_type"] == "aadhaar"
        assert j["fields"]["aadhaar_number"] == "XXXX-XXXX-5677"
        assert "4991 1234 5677" not in j["raw_text"]
        assert j["pages"][0]["source"] == "digital-text"

    def test_rejects_bad_type(self, client):
        r = client.post("/api/extract", files={"file": ("x.txt", b"hello", "text/plain")})
        assert r.status_code == 415

    def test_export_masks_even_if_operator_unmasks(self, client):
        r = client.post("/api/export/docx", json={
            "doc_type": "aadhaar", "mask_aadhaar": True,
            "fields": {"name": "Rahul", "aadhaar_number": "4991 1234 5677", "evil": "x"}})
        assert r.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            xml = z.read("word/document.xml").decode()
        assert "4991 1234 5677" not in xml and "XXXX-XXXX-5677" in xml and "evil" not in xml

    @pytest.mark.parametrize("fmt,magic", [("xlsx", b"PK"), ("pdf", b"%PDF"), ("docx", b"PK")])
    def test_export_formats(self, client, fmt, magic):
        r = client.post(f"/api/export/{fmt}", json={"doc_type": "financial", "fields": FIN_FIELDS,
                                                    "validations": VALS})
        assert r.status_code == 200
        assert r.content.startswith(magic)
        assert "attachment" in r.headers["content-disposition"]


# --------------------------------------------------------------------------- #
# GENERAL text mode (book pages, letters, notices, receipts, any photo)
# --------------------------------------------------------------------------- #

from backend.exporters import to_txt  # noqa: E402
from backend import layout_reconstructor as lr  # noqa: E402
from backend.ocr_engine import exact_page_preprocess, group_lines  # noqa: E402


def _quad(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


BOOK_PAGE = [
    "Chapter 3 The River",
    "The village woke slowly as the mist lifted from the river and the first boats",
    "pushed out toward the far bank where the market would soon begin.",
    "Nobody remembered when the old bridge had last carried a cart across.",
]


class TestGeneralLineGrouping:
    def test_same_row_boxes_merge_left_to_right(self):
        boxes = [  # RapidOCR order is not guaranteed: give it scrambled
            (_quad(300, 102, 420, 122), "world,", 0.9),
            (_quad(40, 100, 160, 120), "Hello", 0.9),
            (_quad(40, 140, 260, 160), "second line", 0.9),
            (_quad(170, 101, 290, 121), "brave new", 0.9),
        ]
        lines = group_lines(boxes)
        assert [l.text for l in lines] == ["Hello brave new world,", "second line"]

    def test_half_line_height_tolerance(self):
        # 8 px offset on 20 px boxes (< 0.5 h) -> same line; 14 px (> 0.5 h) -> new line
        same = group_lines([(_quad(0, 0, 50, 20), "a", 1), (_quad(60, 8, 110, 28), "b", 1)])
        diff = group_lines([(_quad(0, 0, 50, 20), "a", 1), (_quad(60, 14, 110, 34), "b", 1)])
        assert [l.text for l in same] == ["a b"]
        assert [l.text for l in diff] == ["a", "b"]


class TestGeneralExtractor:
    def test_full_text_preserved_and_counted(self):
        r = ex.extract(BOOK_PAGE, "general")
        assert r.document_type == "GENERAL" and r.doc_type == "general"
        assert r.fields == {}
        assert r.plain_text == "\n".join(BOOK_PAGE) == r.extracted_text  # lines kept exactly
        assert r.exact_markdown == "\n".join(BOOK_PAGE)
        assert r.line_count == r.stats["lines"] == 4
        assert r.word_count == r.stats["words"] == len(" ".join(BOOK_PAGE).split())
        assert r.blocks[0]["type"] == "paragraph" and r.stats["layout_type"] == "Single Column"

    def test_does_not_filter_label_or_noise_words(self):
        lines = ["Government of India", "Name: Signature", "Date of Birth"]
        r = ex.extract(lines, "GENERAL")  # case-insensitive mode name
        assert r.plain_text == "Government of India\nName: Signature\nDate of Birth"

    def test_clean_fragment(self):
        assert lr.clean_fragment("Hello ,  world !\u200b") == "Hello, world!"
        assert lr.clean_fragment("Next  ( para )") == "Next (para)"

    def test_aadhaar_masked_in_general_text(self):
        r = ex.extract(["My Aadhaar is 4991 1234 5677 ok"], "general", mask=True)
        assert "XXXX-XXXX-5677" in r.extracted_text and "4991 1234 5677" not in r.extracted_text
        r2 = ex.extract(["My Aadhaar is 4991 1234 5677 ok"], "general", mask=False)
        assert "4991 1234 5677" in r2.extracted_text

    @pytest.mark.parametrize("lines", [
        BOOK_PAGE,
        ["SHOP RECEIPT", "Tea 2 x 15.00", "Total 30.00", "Thank you, visit again"],
        ["Dear Ravi,", "Hope you are well. See you on Sunday.", "Regards, Anu"],
    ])
    def test_auto_detect_routes_unstructured_to_general(self, lines):
        r = ex.extract(lines, "auto")
        assert r.doc_type == "general" and r.auto_detected and r.extracted_text


class TestGeneralPreprocess:
    def test_small_photo_upscaled_and_shadow_flattened(self):
        import numpy as np

        # 600x400 page with a strong left-to-right shadow gradient
        img = np.dstack([np.tile(np.linspace(90, 230, 600, dtype=np.uint8), (400, 1))] * 3)
        out, info, T = exact_page_preprocess(img)
        assert max(out.shape[:2]) >= 1200 and out.shape[2] == 3
        assert info["shadow_removed"] and info["unsharp"] and info["upscaled"] >= 2
        assert out[:, :, 0].std() < 10  # gradient gone: background is flat
        assert T.shape == (3, 3)

    def test_large_photo_not_upscaled_without_text(self):
        import numpy as np

        out, info, _ = exact_page_preprocess(np.full((1500, 2000, 3), 200, np.uint8))
        assert "upscaled" not in info and out.shape[:2] == (1500, 2000)


GEN_TEXT = ("Chapter 3 The River\n\n"
            "The village woke slowly as the mist lifted from the river.\n\n"
            "To,\nThe Branch Manager,\nState Bank of India")


class TestGeneralExports:
    def test_txt_is_exact_text(self):
        assert to_txt("general", {"extracted_text": GEN_TEXT}, []).decode() == GEN_TEXT + "\n"

    def test_txt_kyc_listing(self):
        out = to_txt("pan", {"pan_number": "ABCPE1234F", "name": "Ravi"}, []).decode()
        assert "PAN Number: ABCPE1234F" in out and "Date of Birth: —" in out

    def test_docx_paragraphs_and_line_breaks(self):
        from docx import Document

        d = Document(io.BytesIO(to_docx("general", {"extracted_text": GEN_TEXT, "line_count": 5}, [])))
        texts = [p.text for p in d.paragraphs]
        assert "Extracted Text" in texts
        assert "The village woke slowly as the mist lifted from the river." in texts
        assert "To,\nThe Branch Manager,\nState Bank of India" in texts  # breaks preserved
        assert "General Text" in "\n".join(c.text for t in d.tables for r in t.rows for c in r.cells)

    def test_pdf_long_text_flows_across_pages(self):
        import pymupdf

        long_text = "\n\n".join(f"Paragraph {i}: " + "lorem ipsum dolor sit amet " * 30 for i in range(40))
        data = to_pdf("general", {"extracted_text": long_text}, [])
        with pymupdf.open(stream=data, filetype="pdf") as d:
            assert d.page_count > 3
            all_text = "".join(p.get_text() for p in d)
        assert "Paragraph 0:" in all_text and "Paragraph 39:" in all_text and "Extracted Text" in all_text

    def test_pdf_general_text(self):
        import pymupdf

        with pymupdf.open(stream=to_pdf("general", {"extracted_text": GEN_TEXT}, []), filetype="pdf") as d:
            text = d[0].get_text()
        assert "Chapter 3 The River" in text and "The Branch Manager," in text

    def test_xlsx_rows_and_formula_guard(self):
        from openpyxl import load_workbook

        data = to_xlsx("general", {"extracted_text": GEN_TEXT + "\n\n=SUM(A1:A9)"}, [])
        ws = load_workbook(io.BytesIO(data))["Extraction Summary"]
        col_b = [ws.cell(r, 2).value for r in range(1, ws.max_row + 1)]
        assert "To,\nThe Branch Manager,\nState Bank of India" in col_b
        cell = next(ws.cell(r, 2) for r in range(1, ws.max_row + 1) if ws.cell(r, 2).value == "=SUM(A1:A9)")
        assert cell.data_type == "s"  # literal text, never a live formula

    def test_control_chars_do_not_break_docx(self):
        to_docx("general", {"extracted_text": "bad\x07char\x0b here"}, [])
        to_docx("pan", {"name": "Ravi\x00"}, [])


class TestGeneralAPI:
    def test_extract_general_digital_pdf(self, client):
        pdf = _digital_pdf(["Notice to all residents", "The water supply will be off on Monday.",
                            "Please store water in advance."])
        r = client.post("/api/extract", files={"file": ("n.pdf", pdf, "application/pdf")},
                        data={"doc_type": "general"})
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["document_type"] == "GENERAL" and j["doc_type"] == "general"
        assert "The water supply will be off on Monday." in j["extracted_text"]
        assert j["line_count"] == 3 and j["word_count"] == 17
        assert j["fields"] == {}

    def test_auto_detect_general_via_api(self, client):
        pdf = _digital_pdf(["My dear friend,", "It has been a long time since we spoke about the old days."])
        j = client.post("/api/extract", files={"file": ("l.pdf", pdf, "application/pdf")},
                        data={"doc_type": "auto"}).json()
        assert j["document_type"] == "GENERAL" and j["auto_detected"]

    def test_kyc_response_has_no_general_keys(self, client):
        pdf = _digital_pdf(AADHAAR_FRONT + AADHAAR_BACK)
        j = client.post("/api/extract", files={"file": ("a.pdf", pdf, "application/pdf")},
                        data={"doc_type": "aadhaar"}).json()
        assert "extracted_text" not in j and "document_type" not in j

    def test_bad_doc_type(self, client):
        pdf = _digital_pdf(["hello world this is long enough to be digital text ok"])
        r = client.post("/api/extract", files={"file": ("a.pdf", pdf, "application/pdf")}, data={"doc_type": "xyz"})
        assert r.status_code == 422

    @pytest.mark.parametrize("fmt,magic", [("xlsx", b"PK"), ("pdf", b"%PDF"), ("docx", b"PK"), ("txt", b"Chapter")])
    def test_export_general_all_formats(self, client, fmt, magic):
        r = client.post(f"/api/export/{fmt}", json={"doc_type": "GENERAL", "extracted_text": GEN_TEXT})
        assert r.status_code == 200, r.text
        assert r.content.startswith(magic)
        assert f".{fmt}" in r.headers["content-disposition"]

    def test_export_general_masks_aadhaar(self, client):
        r = client.post("/api/export/txt", json={"doc_type": "general", "mask_aadhaar": True,
                                                 "extracted_text": "UID 4991 1234 5677"})
        assert r.text.strip() == "UID XXXX-XXXX-5677"


class TestGeneralRefinements:
    def test_space_after_comma_restored_but_numbers_untouched(self):
        assert lr.clean_fragment("far bank,where costs 1,000 rupees;then") == \
            "far bank, where costs 1,000 rupees; then"

    def test_auto_general_photo_reocr_with_general_pipeline(self, client):
        """Real OCR: an image auto-routed to GENERAL is re-read with the photo pipeline."""
        from PIL import Image, ImageDraw, ImageFont

        im = Image.new("RGB", (900, 300), (245, 245, 240))
        d = ImageDraw.Draw(im)
        font = ImageFont.load_default(size=28)
        d.text((40, 60), "Please bring your umbrella tomorrow.", font=font, fill=(20, 20, 20))
        d.text((40, 140), "The weather office expects heavy rain.", font=font, fill=(20, 20, 20))
        buf = io.BytesIO()
        im.save(buf, "PNG")
        j = client.post("/api/extract", files={"file": ("note.png", buf.getvalue(), "image/png")},
                        data={"doc_type": "auto"}).json()
        assert j["document_type"] == "GENERAL" and j["auto_detected"]
        assert j["preprocessing"][0].get("mode") == "general"  # second pass used the photo pipeline
        assert "umbrella" in j["extracted_text"].lower() and j["word_count"] >= 10


# --------------------------------------------------------------------------- #
# No LLM / Ollama dependency: fully local RapidOCR engine
# --------------------------------------------------------------------------- #

class TestNoLLM:
    def test_health_reports_local_engine_only(self, client):
        h = client.get("/api/health").json()
        assert h["engine"] == "RapidOCR (Local CPU)"
        assert "llm" not in h

    def test_extract_has_no_llm_switch(self):
        import inspect

        assert "use_llm" not in inspect.signature(ex.extract).parameters
        assert not any(hasattr(ex, n) for n in ("ollama_status", "llm_fill_missing", "OLLAMA_URL", "OLLAMA_MODEL"))

    def test_extraction_makes_no_network_calls(self, monkeypatch):
        import socket

        def blocked(*a, **k):
            raise AssertionError("extraction tried to open a network connection")

        monkeypatch.setattr(socket.socket, "connect", blocked)
        monkeypatch.setattr(socket, "create_connection", blocked)
        # fields deliberately missing: this is exactly when the old code called Ollama
        r = ex.extract(["INCOME TAX DEPARTMENT", "ABCPE1234F"], "pan")
        assert r.fields["pan_number"] == "ABCPE1234F" and r.fields["name"] is None
        assert "LLM" not in r.method

    def test_legacy_use_llm_form_field_is_ignored(self, client):
        pdf = _digital_pdf(AADHAAR_FRONT + AADHAAR_BACK)
        r = client.post("/api/extract", files={"file": ("a.pdf", pdf, "application/pdf")},
                        data={"doc_type": "aadhaar", "use_llm": "true"})
        assert r.status_code == 200 and r.json()["fields"]["aadhaar_number"] == "XXXX-XXXX-5677"

    def test_ui_has_engine_badge_and_no_llm_controls(self):
        from pathlib import Path

        html = (Path(__file__).resolve().parent.parent / "frontend" / "index.html").read_text()
        assert "Engine: RapidOCR (Local CPU)" in html
        assert not re.search(r"ollama|qwen|pill-llm|opt-llm|use_llm|LLM", html, re.I)


# --------------------------------------------------------------------------- #
# Specimen PAN card (ABCDE1234F, "APPLICANT NAME") - real-world regressions
# --------------------------------------------------------------------------- #

SPECIMEN_PAN = ["INCOME TAX DEPARTMENT GOVT. OF INDIA", "Permanent Account Number Card", "ABCDE1234F",
                "/Name", "APPLICANT NAME", "fqachTaTu/Father'sName", "APPLICANT'S FATHER NAME", "ignalure",
                "Date of Birth", "01/06/1995 T&R/Signature"]


class TestSpecimenPAN:
    def test_format_valid_pan_kept_with_holder_type_warning(self):
        r = ex.extract(SPECIMEN_PAN, "pan")
        assert r.fields == {"pan_number": "ABCDE1234F", "name": "APPLICANT NAME",
                            "father_name": "APPLICANT'S FATHER NAME", "dob": "01/06/1995"}
        labels = {v.label: v.ok for v in r.validations}
        assert labels["PAN Format Valid"] is True
        assert labels["PAN Holder Type 'D' Unusual"] is False
        assert any("holder type" in w for w in r.warnings)

    def test_holder_valid_pan_preferred_and_not_flagged(self):
        r = ex.extract(["INCOME TAX DEPARTMENT", "ABCPE1234F", "RAVI KUMAR"], "pan")
        assert r.fields["pan_number"] == "ABCPE1234F"
        assert [v.label for v in r.validations] == ["PAN Format Valid"]

    def test_noise_never_becomes_a_pan_without_exact_match(self):
        # 'ABCDE12B4F' would need O/0-style repair AND has a bad holder type -> rejected
        assert ex.extract(["INCOME TAX DEPARTMENT", "ABCDE12B4F"], "pan").fields["pan_number"] is None

    @pytest.mark.parametrize("value,ok", [
        ("APPLICANT NAME", True), ("APPLICANT'S FATHER NAME", True), ("RAVI KUMAR", True),
        ("Father's Name", False), ("Date of Birth", False), ("Permanent Account Number Card", False),
        ("Elector's Name", False), ("Name", False)])
    def test_label_only_lines_rejected_values_with_label_words_kept(self, value, ok):
        assert ex.is_name_like(value) is ok


class TestRespace:
    """Word spaces dropped by the recogniser are restored from pixel gaps."""

    @staticmethod
    def _line_img(groups, gap_letter=4, gap_word=18, w_letter=14, h=30):
        import numpy as np

        img = np.full((h + 20, 40 + sum(len(g) for g in groups) * (w_letter + gap_letter) + gap_word * len(groups), 3),
                      255, np.uint8)
        x, chars, boxes = 20, [], []
        for gi, g in enumerate(groups):
            for ch in g:
                img[10:10 + h, x:x + w_letter] = 0  # a solid "glyph"
                chars.append(ch)
                boxes.append([[x, 10], [x + w_letter, 10], [x + w_letter, 10 + h], [x, 10 + h]])
                x += w_letter + gap_letter
            x += gap_word - gap_letter
        quad = [[10, 5], [x + 10, 5], [x + 10, h + 15], [10, h + 15]]
        return img, quad, chars, boxes

    def test_inserts_spaces_at_real_word_gaps(self):
        from backend.ocr_engine import respace_line

        img, quad, chars, boxes = self._line_img(["APPLICANT", "NAME"])
        assert respace_line(img, quad, "APPLICANTNAME", boxes, chars) == "APPLICANT NAME"

    def test_tight_word_without_gaps_untouched(self):
        from backend.ocr_engine import respace_line

        img, quad, chars, boxes = self._line_img(["ABCDE1234F"])
        assert respace_line(img, quad, "ABCDE1234F", boxes, chars) == "ABCDE1234F"

    def test_letters_never_changed_on_mismatch(self):
        from backend.ocr_engine import respace_line

        img, quad, chars, boxes = self._line_img(["APPLICANT", "NAME"])
        # recogniser chars disagree with text -> leave the line exactly as read
        assert respace_line(img, quad, "APPLICANTNAMF", boxes, chars) == "APPLICANTNAMF"

    def test_short_lines_skipped(self):
        from backend.ocr_engine import respace_line

        img, quad, chars, boxes = self._line_img(["AB", "CD"])
        assert respace_line(img, quad, "ABCD", boxes, chars) == "ABCD"



# --------------------------------------------------------------------------- #
# Aadhaar PIN code (bilingual cards, OCR confusions, PINs outside the block)
# --------------------------------------------------------------------------- #

class TestAadhaarPIN:
    def test_side_by_side_bilingual_address_keeps_english_and_pin(self):
        lines = ["भारत सरकार Government of India",
                 "पता: S/O रमेश, 12 गांधी स्ट्रीट Address: S/O Ramesh, 12 Gandhi Street,",
                 "टी नगर, चेन्नई T Nagar, Chennai,", "तमिलनाडु - 600017 Tamil Nadu - 600017", "2345 6789 0124"]
        f = ex.extract(lines, "aadhaar").fields
        assert f["address"] == "S/O Ramesh, 12 Gandhi Street, T Nagar, Chennai, Tamil Nadu - 600017"
        assert f["pin_code"] == "600017"

    def test_regional_only_line_does_not_end_the_address(self):
        lines = ["Address:", "S/O Ramesh, 12 Gandhi Street,", "चेन्नई", "T Nagar, Chennai, Tamil Nadu", "600017",
                 "1947 help@uidai.gov.in"]
        f = ex.extract(lines, "aadhaar").fields
        assert f["address"].endswith("Tamil Nadu, 600017") and f["pin_code"] == "600017"

    def test_pin_containing_1947_is_not_a_helpline_stop_word(self):
        f = ex.extract(["Address: 5 MG Road, Pune,", "Maharashtra - 411947"], "aadhaar").fields
        assert f["pin_code"] == "411947" and f["address"].endswith("411947")

    def test_ocr_confused_pin_repaired(self):
        f = ex.extract(["Address: 5 MG Road,", "Bengaluru, Karnataka 56OO38"], "aadhaar").fields
        assert f["pin_code"] == "560038" and f["address"].endswith("560038")

    def test_labelled_pin_outside_block_appended_to_address(self):
        lines = ["Address: 5 MG Road, Bengaluru", "Karnataka", "VID: 9123 4567 8901 2345", "PIN Code: 560038"]
        f = ex.extract(lines, "aadhaar").fields
        assert f["pin_code"] == "560038" and f["address"] == "5 MG Road, Bengaluru, Karnataka, 560038"

    def test_aadhaar_vid_and_phone_never_mistaken_for_pin(self):
        lines = ["Priya Lakshmi", "DOB: 01/02/1990", "2345 6789 0124", "VID: 9123 4567 8901 2345", "Mobile: 9876543210"]
        r = ex.extract(lines, "aadhaar")
        assert r.fields["pin_code"] is None and r.fields["address"] is None

    def test_pin_validation_badge(self):
        r = ex.extract(AADHAAR_FRONT + AADHAAR_BACK, "aadhaar")
        assert {"field": "pin_code", "label": "PIN Code Found", "ok": True} in [v.model_dump() for v in r.validations]

    @pytest.mark.parametrize("run,expected", [
        ("600017 Tamil Nadu - 600017", "Tamil Nadu - 600017"), ("45 45, MG Road,", "45, MG Road,"),
        ("2 MG Road, Sector 2", "2 MG Road, Sector 2"), ("12 Gandhi Street", "12 Gandhi Street"),
        ("560038 Bengaluru", "560038 Bengaluru")])
    def test_regional_echo_removal_is_conservative(self, run, expected):
        assert ex._drop_regional_echo(run) == expected

    def test_pin_code_in_exports(self):
        from docx import Document

        d = Document(io.BytesIO(to_docx("aadhaar", {"name": "Rahul", "aadhaar_number": "XXXX-XXXX-5677",
                                                    "address": "Bengaluru 560038", "pin_code": "560038"}, [])))
        cells = [c.text for t in d.tables for r in t.rows for c in r.cells]
        assert "PIN Code" in cells and "560038" in cells

    def test_regional_ocr_junk_before_relation_marker_trimmed(self):
        # RapidOCR can't read Devanagari: the Hindi half comes out as Latin junk ('3,12', ':Eh')
        lines = ["Unique Identification Authority of India", ":Eh Address:", "3,12 S/O Ramesh Iyer, 12 Gandhi Street,",
                 "T Nagar, Chennai,", "-600017 Tamil Nadu - 600017", "2345 6789 0124"]
        f = ex.extract(lines, "aadhaar").fields
        assert f["address"] == "S/O Ramesh Iyer, 12 Gandhi Street, T Nagar, Chennai, Tamil Nadu - 600017"
        assert f["pin_code"] == "600017"


# --------------------------------------------------------------------------- #
# Driving Licence
# --------------------------------------------------------------------------- #

DL_GRID = ["Indian Union Driving Licence", "Issued by Government of Tamil Nadu", "TN01 20110012345",
           "Name : RAVI KUMAR", "Son/Daughter/Wife of : RAMESH KUMAR", "Date of Birth : 15-08-1990",
           "Blood Group : B+", "Issue Date   Validity (NT)   Validity (TR)", "02-05-2020   01-05-2040   ---",
           "Licensing Authority RTO Chennai"]
DL_INLINE = ["TRANSPORT DEPARTMENT GOVT OF MAHARASHTRA", "DRIVING LICENCE", "DL No: MH12 20090012345",
             "DOI: 12/03/2009", "Valid Till: 11/03/2029", "Name: PRIYA SHARMA", "S/D/W of: SURESH SHARMA",
             "DOB: 01/02/1987", "BG: O+ve"]


class TestDrivingLicence:
    def test_new_grid_card_all_fields(self):
        r = ex.extract(DL_GRID, "dl")
        assert r.fields == {"dl_number": "TN01 20110012345", "name": "RAVI KUMAR", "relation_name": "RAMESH KUMAR",
                            "dob": "15/08/1990", "blood_group": "B+", "address": None, "pin_code": None,
                            "date_of_issue": "02/05/2020", "valid_till": "01/05/2040"}
        assert {v.label: v.ok for v in r.validations} == {"DL Format Valid": True, "Licence Valid": True}

    def test_old_inline_card_all_fields(self):
        f = ex.extract(DL_INLINE, "dl").fields
        assert f == {"dl_number": "MH12 20090012345", "name": "PRIYA SHARMA", "relation_name": "SURESH SHARMA",
                     "dob": "01/02/1987", "blood_group": "O+", "address": None, "pin_code": None,
                     "date_of_issue": "12/03/2009", "valid_till": "11/03/2029"}

    def test_unlabelled_card_ocr_repair_and_date_order(self):
        r = ex.extract(["DRIVING LICENCE", "KAO5 2O150001234", "ANIL VERMA", "S/O MOHAN VERMA",
                        "05/06/1985", "10/07/2015", "09/07/2035", "AB Positive"], "dl")
        assert r.fields == {"dl_number": "KA05 20150001234", "name": "ANIL VERMA", "relation_name": "MOHAN VERMA",
                            "dob": "05/06/1985", "blood_group": "AB+", "address": None, "pin_code": None,
                            "date_of_issue": "10/07/2015", "valid_till": "09/07/2035"}
        assert any("reconstructed" in w for w in r.warnings)

    def test_validity_nt_preferred_over_tr(self):
        f = ex.extract(["Driving Licence", "TN01 20110012345", "Validity (TR) 01-05-2025",
                        "Validity (NT) 01-05-2040"], "dl").fields
        assert f["valid_till"] == "01/05/2040"

    def test_expired_licence_flagged(self):
        r = ex.extract(["Driving Licence", "DL No. DL-0420050149646", "Name: OLD HOLDER", "Valid Till: 01/01/2020"], "dl")
        assert r.fields["dl_number"] == "DL04 20050149646"
        assert {"field": "valid_till", "label": "Licence Expired", "ok": False} in [v.model_dump() for v in r.validations]

    @pytest.mark.parametrize("dl,ok", [("TN01 20110012345", True), ("TN0120110012345", True), ("DL-0420110149646", True),
                                       ("XX01 20110012345", False), ("TN01 18990012345", False), ("TN01 2011001234", False)])
    def test_dl_number_validation(self, dl, ok):
        assert ex.is_valid_dl(dl) is ok

    def test_non_standard_dl_kept_and_flagged(self):
        r = ex.extract(["Driving Licence", "Licence No: 4512/R/2002", "Name: OLD CARD HOLDER"], "dl")
        assert r.fields["dl_number"] == "4512/R/2002"
        assert any("standard" in w for w in r.warnings)
        assert {"DL No. Not Found / Non-standard": False}.items() <= {v.label: v.ok for v in r.validations}.items()

    @pytest.mark.parametrize("text,bg", [("Blood Group: B+", "B+"), ("Blood Group : 0+ve", "O+"), ("BG: AB-", "AB-"),
                                         ("B.G. : A (+)", "A+"), ("O Negative", "O-"), ("Plan B - phase 2", None),
                                         ("Grade A+student", None), ("B+ and O+", None)])
    def test_blood_group(self, text, bg):
        assert ex.find_blood_group([text]) == bg

    def test_auto_detect_dl(self):
        for lines in (DL_GRID, DL_INLINE):
            r = ex.extract(lines, "auto")
            assert r.doc_type == "dl" and r.auto_detected

    def test_dl_exports(self, client):
        f = ex.extract(DL_GRID, "dl").fields
        for fmt in ("xlsx", "pdf", "docx", "txt"):
            r = client.post(f"/api/export/{fmt}", json={"doc_type": "dl", "fields": f})
            assert r.status_code == 200, (fmt, r.text)
        txt = client.post("/api/export/txt", json={"doc_type": "dl", "fields": f}).text
        assert "DL No.: TN01 20110012345" in txt and "Blood Group: B+" in txt and "Son / Daughter / Wife of: RAMESH KUMAR" in txt
        assert "Valid Till: 01/05/2040" in txt


class TestDrivingLicenceAddress:
    def test_front_and_back_address_with_pin(self):
        lines = DL_GRID + ["Address :", "No 12, Gandhi Street,", "T Nagar, Chennai,", "Tamil Nadu - 600017"]
        r = ex.extract(lines, "dl")
        assert r.fields["address"] == "No 12, Gandhi Street, T Nagar, Chennai, Tamil Nadu - 600017"
        assert r.fields["pin_code"] == "600017"
        assert r.fields["relation_name"] == "RAMESH KUMAR"  # relation stays its own field
        assert "PIN Code Found" in [v.label for v in r.validations]

    def test_add_label_and_pin_on_own_line(self):
        lines = ["DRIVING LICENCE", "DL No: MH12 20090012345", "Name: PRIYA SHARMA", "S/D/W of: SURESH SHARMA",
                 "Add: Flat 4, Lake View Apts,", "Kothrud, Pune", "411038", "DOB: 01/02/1987", "BG: O+ve"]
        f = ex.extract(lines, "dl").fields
        assert f["address"] == "Flat 4, Lake View Apts, Kothrud, Pune, 411038" and f["pin_code"] == "411038"
        assert f["dob"] == "01/02/1987" and f["blood_group"] == "O+"

    def test_address_without_pin_stops_at_next_dl_label(self):
        lines = ["Driving Licence", "KA05 20150001234", "Name: ANIL VERMA", "S/O MOHAN VERMA",
                 "Address: 5 MG Road, Bengaluru", "Blood Group: A+", "Validity (NT) 01-05-2040"]
        r = ex.extract(lines, "dl")
        assert r.fields["address"] == "5 MG Road, Bengaluru" and r.fields["pin_code"] is None
        assert "PIN Code Missing" in [v.label for v in r.validations]

    def test_unlabelled_address_excludes_name_and_relation_lines(self):
        lines = ["DRIVING LICENCE", "KAO5 2O150001234", "ANIL VERMA", "S/O MOHAN VERMA",
                 "5 MG Road, Indiranagar", "Bengaluru 560038", "05/06/1985", "10/07/2015", "09/07/2035"]
        f = ex.extract(lines, "dl").fields
        assert f["address"] == "5 MG Road, Indiranagar, Bengaluru 560038" and f["pin_code"] == "560038"
        assert f["name"] == "ANIL VERMA" and f["relation_name"] == "MOHAN VERMA"

    def test_relation_line_never_becomes_the_address(self):
        f = ex.extract(["Driving Licence", "TN01 20110012345", "Name: RAVI", "S/O RAMESH KUMAR", "Blood Group: B+"],
                       "dl").fields
        assert f["address"] is None and f["relation_name"] == "RAMESH KUMAR"

    def test_dl_number_and_dates_never_taken_as_pin(self):
        # 'TN01 201100 12345'-style spacing and dates must not produce a PIN
        f = ex.extract(["Driving Licence", "DL No: TN01 2011 0012345", "Name: RAVI KUMAR",
                        "Date of Birth: 15-08-1990", "Validity (NT) 01-05-2040"], "dl").fields
        assert f["pin_code"] is None and f["address"] is None

    def test_bilingual_dl_address(self):
        lines = ["Driving Licence", "TN01 20110012345", "Name: RAVI KUMAR",
                 "पता: 12 गांधी स्ट्रीट Address: 12 Gandhi Street,", "टी नगर, चेन्नई T Nagar, Chennai,",
                 "तमिलनाडु - 600017 Tamil Nadu - 600017"]
        f = ex.extract(lines, "dl").fields
        assert f["address"] == "12 Gandhi Street, T Nagar, Chennai, Tamil Nadu - 600017" and f["pin_code"] == "600017"

    def test_aadhaar_still_starts_address_at_relation_marker(self):
        f = ex.extract(["Unique Identification Authority of India", "S/O Ramesh, 12 Gandhi Street,",
                        "Chennai, Tamil Nadu - 600017"], "aadhaar").fields
        assert f["address"].startswith("S/O Ramesh") and f["pin_code"] == "600017"

    def test_dl_export_includes_address_and_pin(self, client):
        f = ex.extract(DL_GRID + ["Address :", "No 12, Gandhi Street,", "Chennai - 600017"], "dl").fields
        txt = client.post("/api/export/txt", json={"doc_type": "dl", "fields": f}).text
        assert "Address: No 12, Gandhi Street, Chennai - 600017" in txt and "PIN Code: 600017" in txt


class TestDrivingLicenceRealWorldOCR:
    """Same OCR damage as a real Tamil Nadu card (anonymised values)."""

    FRONT = ["UNIoN oF u.DIA Driving Licence (Tamil Nadu)", "DL.No T N33Z20180001234 NT", "Date ValidTill",
             "07-12-2018 06-12-2038", "Date of Birth Blood Group", "09-05-1996 04", "Name", "RAJESH M",
             "Son/DaugnterNifeof", "MURUGAN P"]
    BACK = ["TN33Z20180001234", "BadgeDatt", "LMV.", "26-02-2022 Badge No.", "MCWG", "07-12-2018",
            "Address", "DOOR NO 7 GANDHI NAGAR", "PALLADAM (M)", "Palladam,Tlruppur,TN 41664",
            "ignatureOf Issuinq Authorit", "TN3S(PALLADAMUO"]

    def test_all_fields(self):
        r = ex.extract(self.FRONT + self.BACK, "auto")
        assert r.doc_type == "dl"
        f = r.fields
        assert f["dl_number"] == "TN33Z 20180001234"  # RTO code with letter suffix
        assert f["name"] == "RAJESH M"
        assert f["relation_name"] == "MURUGAN P"  # garbled 'Son/Daughter/Wife of' label
        assert f["dob"] == "09/05/1996"
        assert f["blood_group"] == "O+"  # '+' read as '4'
        assert f["date_of_issue"] == "07/12/2018"  # 'Date of Issue' read as bare 'Date'
        assert f["valid_till"] == "06/12/2038"
        assert f["address"] == "DOOR NO 7 GANDHI NAGAR, PALLADAM (M), Palladam, Tlruppur, TN 41664"  # stops at signature
        assert f["pin_code"] is None
        assert any("PIN looks incomplete" in w for w in r.warnings)
        assert any("read as 'O4'" in w for w in r.warnings)

    def test_rto_letter_suffix_formats(self):
        assert ex.is_valid_dl("TN78Z20170005135") and ex.is_valid_dl("TN01W 20190001234")
        assert ex.format_dl("TN78Z20170005135") == "TN78Z 20170005135"
        assert not ex.is_valid_dl("TN78ZZ20170005135")  # only one letter allowed

    def test_valid_till_before_issue_is_swapped(self):
        r = ex.extract(["Driving Licence", "TN01 20110012345", "Date of Issue 05-11-2037", "Valid Till 06-11-2017"], "dl")
        assert r.fields["date_of_issue"] == "06/11/2017" and r.fields["valid_till"] == "05/11/2037"
        assert any("swapped" in w for w in r.warnings)

    def test_four_only_means_plus_under_blood_group_label(self):
        assert ex.find_blood_group(["Date of Birth Blood Group", "08-04-1997 04"]) == "O+"
        assert ex.find_blood_group(["Blood Group", "B4"]) == "B+"
        assert ex.find_blood_group(["Room 04 and B4 block"]) is None  # no label -> never guessed


# --------------------------------------------------------------------------- #
# Bank cheque (CTS-2010)
# --------------------------------------------------------------------------- #

from backend.ocr_engine import find_micr_band, parse_micr_band, whiten_background  # noqa: E402

# Bank-specific OCR-style lines; '   ' (3 spaces) separates columns on one row, as cheque-mode OCR does.
SBI_CHEQUE = ["STATE BANK OF INDIA   VALID FOR THREE MONTHS FROM THE DATE OF ISSUE",
              "ANNA NAGAR (Branch Code: 01234)   D D M M Y Y Y Y",
              "12, 2nd Avenue, Anna Nagar, Chennai - 600040   Prefix: 004512",
              "IFS Code: SBIN0001234   VALID UPTO 10 LACS", "Pay   or Bearer", "Rupees   ₹",
              "SB A/c No. 30123456789   CANCELLED", "Payable at par at all branches of SBI   RAVI KUMAR SHARMA",
              "Please sign above", '"004512" 600002012: 012345" 10']
UNION_NRE_CHEQUE = ["UNION BANK OF INDIA   VALID FOR 3 MONTHS", "T NAGAR BRANCH, CHENNAI   12062025",
                    "IFSC: UBIN0531234", "Pay  ARUN KUMAR   or Bearer", "Rupees Five Lakh Only   ₹ 5,00,000/-",
                    "NRE SAVINGS A/c No 520101234567890", "PRIYA RAMAN", "Please sign above",
                    "⑈112233⑈ 600026012⑆ 345678⑈ 11"]
INDIAN_BANK_CHEQUE = ["A/C PAYEE   INDIAN BANK", "MYLAPORE BRANCH", "IFS Code IDIB000M123",
                      "Pay  SRI VINAYAKA TRADERS   or Bearer",
                      "Rupees Twelve Thousand Five Hundred Only   ₹ 12,500.00", "A/c No. 6 0 1 2 3 4 5 6 7 8",
                      "For KARTHIK ENTERPRISES", "Authorised Signatory", "445566 600019002 998877 29"]


class TestCheque:
    def test_schema_exact_fields(self):
        r = ex.extract(SBI_CHEQUE, "cheque")
        assert list(r.fields) == ["document_type", "bank_name", "branch_and_ifsc", "account_number", "account_type",
                                  "account_holder_name", "cheque_number", "micr_code", "cheque_date", "payee_name",
                                  "amount_digits", "amount_words", "amount_verified", "crossing_status",
                                  "signature_detected"]

    def test_sbi_cancelled_cheque_ignores_prefix_and_10_lacs(self):
        r = ex.extract(SBI_CHEQUE, "cheque", hints={"signature_detected": False})
        assert r.fields == {
            "document_type": "CHEQUE", "bank_name": "State Bank of India",
            "branch_and_ifsc": "ANNA NAGAR, IFSC: SBIN0001234", "account_number": "30123456789",
            "account_type": "SB", "account_holder_name": "RAVI KUMAR SHARMA", "cheque_number": "004512",
            "micr_code": "600002012", "cheque_date": "", "payee_name": "", "amount_digits": "", "amount_words": "",
            "amount_verified": "", "crossing_status": "Cancelled", "signature_detected": "No"}
        assert {v.label: v.ok for v in r.validations} == {"IFSC Format Valid": True, "MICR Band Parsed": True,
                                                          "MICR Bank Code 002 ✓": True, "A/c No. Found": True}

    def test_union_bank_nre_filled_cheque(self):
        f = ex.extract(UNION_NRE_CHEQUE, "cheque", hints={"signature_detected": True}).fields
        assert f["bank_name"] == "Union Bank of India" and f["account_type"] == "NRE"
        assert f["branch_and_ifsc"] == "T NAGAR BRANCH, CHENNAI, IFSC: UBIN0531234"
        assert f["account_number"] == "520101234567890"  # contains MICR base-no '345678' - still the account
        assert f["amount_digits"] == "₹5,00,000.00" and f["amount_words"] == "Five Lakh Only"
        assert f["payee_name"] == "ARUN KUMAR" and f["cheque_date"] == "12/06/2025"
        assert f["account_holder_name"] == "PRIYA RAMAN"
        assert (f["cheque_number"], f["micr_code"]) == ("112233", "600026012")
        assert f["crossing_status"] == "Bearer / Order" and f["signature_detected"] == "Yes"

    def test_indian_bank_ac_payee_boxed_account(self):
        f = ex.extract(INDIAN_BANK_CHEQUE, "cheque").fields
        assert f["bank_name"] == "Indian Bank" and f["branch_and_ifsc"] == "MYLAPORE BRANCH, IFSC: IDIB000M123"
        assert f["account_number"] == "6012345678"  # one digit per box
        assert f["crossing_status"] == "A/c Payee" and f["account_type"] == "Regular"
        assert f["account_holder_name"] == "KARTHIK ENTERPRISES"
        assert f["amount_digits"] == "₹12,500.00" and f["amount_words"] == "Twelve Thousand Five Hundred Only"

    def test_sbi_traps_never_become_account_or_amount(self):
        trap = ["STATE BANK OF INDIA", "IFS Code: SBIN0001234", "Prefix: 004512345",
                "NOT OVER RS. 10,00,000   VALID UPTO 10 LACS", "Please sign above", '"004512" 600002012: 012345" 10']
        f = ex.extract(trap, "cheque").fields
        assert f["account_number"] is None and f["amount_digits"] == ""

    @pytest.mark.parametrize("text,kind", [("NRE SAVINGS A/c No", "NRE"), ("N.R.E. A/c", "NRE"), ("SB A/c No.", "SB"),
                                           ("S.B. Account", "SB"), ("Savings Bank A/c", "SB"),
                                           ("STATE BANK OF INDIA SBIN0001234", "Regular"), ("CA A/c No", "Regular")])
    def test_account_type(self, text, kind):
        assert ex._account_type([text]) == kind

    def test_crossing_status_priority(self):
        both = INDIAN_BANK_CHEQUE[:-1] + ["CANCELLED", INDIAN_BANK_CHEQUE[-1]]
        assert ex.extract(both, "cheque").fields["crossing_status"] == "Cancelled"
        assert ex.extract(UNION_NRE_CHEQUE, "cheque").fields["crossing_status"] == "Bearer / Order"

    @pytest.mark.parametrize("band,cheque,micr", [
        ('"123456" 600002012: 012345" 31', "123456", "600002012"), ("1123456l1 1600002012: 0123451 31", "123456", "600002012"),
        ("123456600002012", "123456", "600002012"), ("II 123456 II 600O02O12 :", "123456", "600002012"),
        ("⑈004512⑈ 600240002⑆ 123456⑈ 29", "004512", "600240002"), ("600002012", None, "600002012")])
    def test_micr_band_parsing(self, band, cheque, micr):
        p = parse_micr_band(band)
        assert (p["cheque_number"], p["micr_code"]) == (cheque, micr)

    def test_micr_band_full_groups_and_bottom_most_line(self):
        p, idx = find_micr_band(["A/c No 30123456789", "Please sign above", '"123456" 600002012: 012345" 31'])
        assert idx == 2 and p == {"cheque_number": "123456", "micr_code": "600002012",
                                  "base_number": "012345", "transaction_code": "31"}
        assert parse_micr_band("Pay Rupees") is None

    def test_stacked_cheques_split_at_each_micr_band(self):
        from backend.ocr_engine import split_lines_by_micr

        groups = split_lines_by_micr(SBI_CHEQUE + UNION_NRE_CHEQUE + INDIAN_BANK_CHEQUE)
        assert [len(g) for g in groups] == [len(SBI_CHEQUE), len(UNION_NRE_CHEQUE), len(INDIAN_BANK_CHEQUE)]
        banks = [ex.extract(g, "cheque").fields["bank_name"] for g in groups]
        assert banks == ["State Bank of India", "Union Bank of India", "Indian Bank"]
        assert split_lines_by_micr(SBI_CHEQUE) == [SBI_CHEQUE]

    @pytest.mark.parametrize("ifsc_line,ifsc", [("IFS Code: SBIN0001234", "SBIN0001234"), ("IFSC SBINO001234", "SBIN0001234"),
                                               ("IFSC: SBIN 0001234", "SBIN0001234"), ("IFSC: HDFC0ABC123", "HDFC0ABC123")])
    def test_ifsc_variants(self, ifsc_line, ifsc):
        assert ex.find_ifsc(["STATE BANK OF INDIA", ifsc_line]) == ifsc

    def test_bank_from_ifsc_and_mismatch_warning(self):
        r = ex.extract(["##@ LOGO", "IFSC: ICIC0001234", "A/c No 123456789012", "123456 400229012 012345 10"], "cheque")
        assert r.fields["bank_name"] == "ICICI Bank"
        r2 = ex.extract(["HDFC BANK", "IFSC: ICIC0001234", "123456 400229012 012345 10"], "cheque")
        assert any("does not match IFSC" in w for w in r2.warnings)

    def test_fuzzy_bank_name_and_longest_match(self):
        assert ex.find_bank_name(["STATE BAMK OF INDIA"])[0] == "State Bank of India"
        assert ex.find_bank_name(["UNION BANK OF INDIA"])[0] == "Union Bank of India"  # not 'Bank of India'
        assert ex.find_bank_name(["Indian Overseas Bank"])[0] == "Indian Overseas Bank"  # not 'Indian Bank'
        assert ex.find_bank_name(["RAVI KUMAR SHARMA"])[0] is None

    def test_auto_detect_cheque_but_not_without_bank(self):
        for lines in (SBI_CHEQUE, UNION_NRE_CHEQUE, INDIAN_BANK_CHEQUE):
            assert ex.extract(lines, "auto").doc_type == "cheque"
        assert ex.extract(["Pay   or Bearer", "Rupees", "Please sign above", "VALID FOR THREE MONTHS"], "auto").doc_type != "cheque"
        stmt = ["HDFC BANK", "Statement of Account", "IFSC HDFC0000123", "Opening Balance 1,000.00",
                "Closing Balance 25,000.00", "Account No 50100123456789"]
        assert ex.extract(stmt, "auto").doc_type == "bank_statement"

    def test_single_and_multi_cheque_exports(self, client):
        f1 = ex.extract(UNION_NRE_CHEQUE, "cheque").fields
        f2 = ex.extract(INDIAN_BANK_CHEQUE, "cheque").fields
        for fmt in ("xlsx", "pdf", "docx", "txt"):
            assert client.post(f"/api/export/{fmt}", json={"doc_type": "CHEQUE", "fields": f1}).status_code == 200
            assert client.post(f"/api/export/{fmt}", json={"doc_type": "cheque", "fields": f1,
                                                           "items": [f1, f2]}).status_code == 200
        txt = client.post("/api/export/txt", json={"doc_type": "cheque", "fields": f1, "items": [f1, f2]}).text
        assert "=== Cheque 1 of 2 ===" in txt and "=== Cheque 2 of 2 ===" in txt and "IDIB000M123" in txt
        from openpyxl import load_workbook

        x = client.post("/api/export/xlsx", json={"doc_type": "cheque", "fields": f1, "items": [f1, f2]}).content
        wb = load_workbook(io.BytesIO(x))
        rec = wb["Records"]
        assert rec.max_row == 3 and rec["A1"].value == "Document Type"
        amt_col = [c.value for c in rec[1]].index("Amount (₹)") + 1
        assert rec.cell(2, amt_col).value == 500000.0  # numeric INR cell
        summary = wb["Extraction Summary"]
        assert any(c.value == "Cheque 2 of 2" for row in summary.iter_rows() for c in row)
        from docx import Document

        d = Document(io.BytesIO(client.post("/api/export/docx", json={"doc_type": "cheque", "fields": f1,
                                                                       "items": [f1, f2]}).content))
        assert [p.text for p in d.paragraphs if p.text.startswith("Cheque ")] == ["Cheque 1 of 2", "Cheque 2 of 2"]

    def test_api_items_for_digital_pdf_cheque(self, client):
        pdf = _digital_pdf(["STATE BANK OF INDIA", "IFS Code: SBIN0001234", "A/c No. 30123456789",
                            "Please sign above", "123456 600002012 012345 31"])
        j = client.post("/api/extract", files={"file": ("c.pdf", pdf, "application/pdf")}, data={"doc_type": "CHEQUE"}).json()
        assert j["doc_type"] == "cheque" and j["fields"]["micr_code"] == "600002012"
        assert len(j["items"]) == 1 and j["items"][0]["fields"] == j["fields"]


class TestChequeImage:
    def test_whiten_background_clears_security_tint_keeps_ink(self):
        import numpy as np

        img = np.full((100, 300), 225, np.uint8)  # light security tint
        img[40:60, 50:250] = 30  # ink
        out = whiten_background(img, 215)
        assert out[10, 10] == 255 and out[50, 100] < 40

    def test_diagonal_pass_reads_slanted_cancelled(self):
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        from backend.ocr_engine import find_diagonal_text

        im = Image.new("RGB", (1400, 600), "white")
        stamp = Image.new("RGBA", (900, 140), (0, 0, 0, 0))
        ImageDraw.Draw(stamp).text((20, 10), "CANCELLED", font=ImageFont.load_default(size=104), fill=(20, 30, 140, 255))
        stamp = stamp.rotate(35, expand=True)
        im.paste(stamp, (250, 0), stamp)
        arr = np.asarray(im)[:, :, ::-1].copy()
        assert "CANCEL" in (find_diagonal_text(arr) or "").upper()
        blank = np.full((600, 1400, 3), 255, np.uint8)
        assert find_diagonal_text(blank) is None  # nothing slanted -> nothing invented


class TestChequeMultiAndOrientation:
    @staticmethod
    def _desk_with_leaves(n):
        import numpy as np

        desk = np.full((1100, 2400, 3), (70, 95, 120), np.uint8)
        xs = [(60, 1170), (1230, 2340)][:n]
        for x0, x1 in xs:  # cheque-shaped light rectangles (~2.2:1)
            pts = np.array([[x0, 300], [x1, 280], [x1 + 10, 800], [x0 - 5, 810]], np.int32)
            cv2.fillConvexPoly(desk, pts, (236, 243, 250))
        return desk

    def test_two_leaves_on_desk_found_and_ordered(self):
        from backend.ocr_engine import find_cheque_quads, split_cheque_leaves

        quads = find_cheque_quads(self._desk_with_leaves(2))
        assert len(quads) == 2 and quads[0][:, 0].mean() < quads[1][:, 0].mean()  # left to right
        leaves = split_cheque_leaves(self._desk_with_leaves(2))
        assert len(leaves) == 2 and all(l.shape[1] > 2 * l.shape[0] * 0.9 for l in leaves)  # landscape leaves
        assert len(split_cheque_leaves(self._desk_with_leaves(1))) == 1  # single leaf: untouched image

    def test_signature_ink_detected_only_when_signed(self):
        import numpy as np

        from backend.ocr_engine import signature_ink

        gray = np.full((700, 1600), 255, np.uint8)
        anchor = (1180, 590, 1400, 615)
        printed = [([[1130, 540], [1400, 540], [1400, 570], [1130, 570]], "RAVI KUMAR SHARMA", 0.99)]
        cv2.putText(gray, "RAVI KUMAR SHARMA", (1130, 565), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 30, 2)
        assert signature_ink(gray, anchor, printed) == 0.0  # printed name alone is not a signature
        pts = np.array([[1160 + i * 9, 470 + int(28 * np.sin(i / 2.2))] for i in range(30)], np.int32)
        cv2.polylines(gray, [pts], False, 20, 5)
        assert signature_ink(gray, anchor, printed) > 0.004

    def test_reorientation_decision(self):
        from backend.ocr_engine import needs_reorientation

        tall = [([[100, 100], [130, 100], [130, 600], [100, 600]], "STATEBANKOFINDIA", 0.9)]
        wide = [([[100, 100], [600, 100], [600, 130], [100, 130]], "STATE BANK OF INDIA", 0.9)]
        assert needs_reorientation(tall, (1600, 730)) == [90, 270]
        assert needs_reorientation(wide, (730, 1600)) == []
        upside = wide + [([[100, 10], [700, 10], [700, 40], [100, 40]], "123456 600002012 012345 31", 0.9)] + \
            [([[100, 300 + 60 * i], [600, 300 + 60 * i], [600, 330 + 60 * i], [100, 330 + 60 * i]], f"line {i}", 0.9)
             for i in range(3)]
        assert needs_reorientation(upside, (730, 1600)) == [180]  # MICR band on top

    def test_account_length_check_and_payee_underline(self):
        bad = [l.replace("30123456789", "3012345678") for l in SBI_CHEQUE]
        assert any("11 digits" in w for w in ex.extract(bad, "cheque").warnings)
        assert not any("digits" in w for w in ex.extract(SBI_CHEQUE, "cheque").warnings)
        assert ex._payee(["Pay  _ARUN KUMAR   or Bearer"]) == "ARUN KUMAR"

    def test_sideways_cheque_photo_auto_rotated_end_to_end(self):
        """Real OCR: a cheque photographed in portrait is turned upright before parsing."""
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        from backend.ocr_engine import process_document

        im = Image.new("RGB", (1600, 730), (240, 245, 250))
        d = ImageDraw.Draw(im)
        font, big = ImageFont.load_default(size=28), ImageFont.load_default(size=40)
        d.text((60, 40), "STATE BANK OF INDIA", font=big, fill=(20, 40, 110))
        d.text((60, 110), "ANNA NAGAR BRANCH", font=font, fill=(20, 20, 30))
        d.text((60, 150), "IFS Code: SBIN0001234", font=font, fill=(20, 20, 30))
        d.text((60, 400), "SB A/c No. 30123456789", font=font, fill=(20, 20, 30))
        d.text((1180, 590), "Please sign above", font=font, fill=(20, 20, 30))
        d.text((330, 650), "004512   600002012   012345   10", font=big, fill=(20, 20, 30))
        arr = cv2.rotate(np.asarray(im)[:, :, ::-1].copy(), cv2.ROTATE_90_COUNTERCLOCKWISE)
        ok, buf = cv2.imencode(".png", arr)
        doc = process_document(buf.tobytes(), "c.png", mode="cheque")
        assert doc.preprocess[0]["auto_rotated"] in (90, 270)
        item = doc.pages[0].cheque_items[0]
        f = ex.extract(item["lines"], "cheque", hints=item["hints"]).fields
        assert f["micr_code"] == "600002012" and f["cheque_number"] == "004512"
        assert f["branch_and_ifsc"].endswith("SBIN0001234") and f["account_number"] == "30123456789"

    def test_upside_down_detected_from_printed_order(self):
        from backend.ocr_engine import _layout_inverted

        # what OCR returns for an upside-down leaf: lines flipped individually, order reversed
        flipped = ["29 9 988771 6 00019002 1 11 445566", "Please sign above", "KARTHIK ENTERPRISES", "CTS-2010",
                   "6012345678   A/c No.", "Rupees", "or Bearer   Pay", "IFS Code: IDIB000M123", "INDIAN BANK"]
        assert _layout_inverted(flipped) is True
        assert _layout_inverted(list(reversed(flipped))) is False
        assert _layout_inverted(["STATE BANK OF INDIA", "Pay"]) is None  # not enough evidence


# --------------------------------------------------------------------------- #
# Zone-based cheque reading (regressions from a real Union Bank UBIN0904864 cheque;
# holder name / account number anonymised, OCR readings reproduced as returned)
# --------------------------------------------------------------------------- #

UBIN_LINES = ["Union Bank 0   3VALDFOR3MONTHSFROMTHEDATEOFSSUE", "ofIndia", "KRISHNAGIRI-635109   DATE   b",
              "IFS Code:UBIN0904864", "D D M M   Y", "PAY   1JK92", "RORBEARER", "RUPEES Thve lakk", "天",
              "A/c No. 048622010009999   ChequeNo.   72054561", "29/07/2025   732400010226840",
              "12-07-2025 h2h hhhhh lell  Lh2D2lt   ANITHA MURUGAN", "PAYABLEATPARATALLOURBRANCHESININDIA   PLEASESIGN ABOVETHISLINE",
              "0 5 4 56 1= 6 3 50 26 40 3: 0486 20 3 1"]
UBIN_ZONES = {
    "bank_branch": ["Union Bank", "-635109", "ofIndia   HOSUR-BYEPASSROAD BRANCH,   llg", "KRISHNAGIRI-635109   DAT",
                    "IFS Code:UBIN0904864", "Lnvestment ahd moouy"],
    "account": ["VcNo.   048622010009999   Cheque No.   72054561", "732400010226840"],
    "payee_amount": ["hanam mestmnt ahd Finanee Hivae limded", "Thve.t lakhs only"],
    "date_rows": {"reads": ["1b06926", "lb026", "1b01926", "1b061026", "1b0b１92６", "1b 0.1.26"], "first": "", "glyphs": 8},
    "amount_rows": {"reads": ["N880", "㎡:8", "N8o 00"], "first": "", "glyphs": 4, "aspect": 7.1},
    "micr": ["10 5 4 5 6 11 6 3 50 2 6 40 318 0 48 6 20 3 1", "P0 5 L 5 6 1 6 3 50 2 5 L.0 31: 0 L.8 6. 2011: 3 1"],
    "holder": ["gmoy", "ANITHA MURUGAN", "PLEASE SIGN ABOVE THIS LINE"],
    "crossing": ["n", "Dhanan"], "crossing_lines": True,
}


class TestChequeZones:
    def test_ubin0904864_all_fields(self):
        r = ex.extract(UBIN_LINES, "cheque", hints={"signature_detected": True, "zones": UBIN_ZONES})
        assert r.fields == {
            "document_type": "CHEQUE", "bank_name": "Union Bank of India",
            "branch_and_ifsc": "HOSUR-BYEPASSROAD BRANCH, KRISHNAGIRI-635109, IFSC: UBIN0904864",
            "account_number": "048622010009999", "account_type": "Regular", "account_holder_name": "ANITHA MURUGAN",
            "cheque_number": "054561", "micr_code": "635026403", "cheque_date": "16/06/2026",
            "payee_name": "Dhanam Investment and Finance Private Limited", "amount_digits": "₹3,00,000.00",
            "amount_words": "Three Lakh Only", "amount_verified": "Mismatch — Check Manually",
            "crossing_status": "A/c Payee", "signature_detected": "Yes"}
        ok = {v.label for v in r.validations if v.ok}
        assert {"MICR Bank Code 026 ✓", "Cheque No. Matches Box"} <= ok
        # the rupee box was unreadable: digits taken from the words are NOT a verified match
        assert "Amount Words Match Digits" not in ok

    def test_printer_header_date_ignored_for_ddmmyyyy_box(self):
        # zone read of the boxes wins over the printer imprint '29/07/2025 Manipal Payment ...'
        r = ex.extract(UBIN_LINES, "cheque", hints={"zones": UBIN_ZONES})
        assert r.fields["cheque_date"] == "16/06/2026"
        # text-only input: the imprint line is skipped and the boxed digits are used
        lines = ["29/07/2025 Manipal Payment & Identity Solutions Ltd - KA / CTS-2010",
                 "UNION BANK OF INDIA   DATE   1 6 0 6 2 0 2 6", "D D M M Y Y Y Y", "IFS Code: UBIN0904864",
                 "0 5 4 56 1= 6 3 50 26 40 3: 0486 20 3 1"]
        assert ex.extract(lines, "cheque").fields["cheque_date"] == "16/06/2026"
        # zone mode with unreadable boxes: blank - never the printer's date
        z = dict(UBIN_ZONES, date_rows={"reads": ["lb026"], "first": "", "glyphs": 8})
        assert ex.extract(UBIN_LINES, "cheque", hints={"zones": z}).fields["cheque_date"] == ""

    def test_micr_digits_parse_cleanly(self):
        texts = UBIN_ZONES["micr"]
        assert ex.decode_micr(texts, "Union Bank of India", "054561") == (
            {"cheque_number": "054561", "micr_code": "635026403"}, ["bank_code", "cheque_box"])
        # no box: E-13B layout (one symbol each side of the cheque no.) still picks the right split
        assert ex.decode_micr(texts, "Union Bank of India", None)[0] == {"cheque_number": "054561", "micr_code": "635026403"}
        # the Otsu reading misreads 6->5: rejected by the bank-code check in favour of the grayscale one
        assert ex.decode_micr(texts[::-1], "Union Bank of India", None)[0]["micr_code"] == "635026403"

    def test_spaced_rupee_digits(self):
        assert ex.spaced_amount("3 00 000") == "₹3,00,000.00"
        assert ex.spaced_amount("₹ 50,00,000/-") == "₹50,00,000.00"
        assert ex.spaced_amount("12 500.50") == "₹12,500.50"

    def test_handwritten_date_vote(self):
        assert ex._date_from_digits(UBIN_ZONES["date_rows"]["reads"]) == "16/06/2026"
        assert ex._date_from_digits(["1b 0.1.26"]) is None  # 6-digit read would give month 01 - rejected

    @pytest.mark.parametrize("words,lead,amount", [
        ("Thve.t lakhs only", "3", 300000), ("Thve.t lakhs only", None, 300000),
        ("Thvet lakhs only", "7", 300000),  # a single-glyph read never vetoes an unambiguous word
        ("Firty lakhs only", None, None), ("Firty lakhs only", "4", 4000000), ("Firty lakhs only", "5", 5000000),  # tie
        ("Twe lakhs only", "1", None),  # two / ten / twelve / twenty: still ambiguous -> refuse
        ("FIFTY LAKHS ONLY", None, 5000000), ("Twenty Five Thousand Only", None, 25000), ("zzqx only", None, None)])
    def test_amount_from_words(self, words, lead, amount):
        assert ex.amount_from_words(words, lead) == amount

    def test_indian_words(self):
        assert ex.indian_words(300000) == "Three Lakh"
        assert ex.indian_words(1250550) == "Twelve Lakh Fifty Thousand Five Hundred Fifty"
        assert ex.indian_words(25000000) == "Two Crore Fifty Lakh"

    def test_known_payee_matching_never_confuses_entities(self):
        z = dict(UBIN_ZONES, payee_amount=["DHANAM CORPORATE SERVICES PVT. LTD.", "FIFTY LAKHS ONLY"])
        f = ex.extract(UBIN_LINES, "cheque", hints={"zones": z}).fields
        assert f["payee_name"] == "Dhanam Corporate Services Private Limited"
        z2 = dict(UBIN_ZONES, payee_amount=["Ravi Kumar Traders", "Five Thousand Only"])
        assert ex.extract(UBIN_LINES, "cheque", hints={"zones": z2}).fields["payee_name"] == "Ravi Kumar Traders"


class TestChequeImageZones:
    def test_blue_ink_map_keeps_pen_drops_pink_and_black(self):
        import numpy as np

        from backend.ocr_engine import blue_ink_map

        img = np.full((100, 300, 3), (225, 205, 245), np.uint8)  # pink security tint (BGR)
        cv2.line(img, (10, 30), (290, 30), (40, 40, 40), 3)  # black printed line / micro-print
        cv2.line(img, (10, 70), (290, 70), (170, 60, 30), 3)  # blue ballpoint stroke
        ink = blue_ink_map(img, clahe=False)
        assert ink[70, 150] > 150 and ink[30, 150] == 0 and ink[5, 5] == 0

    def test_crossing_lines_geometry(self):
        import numpy as np

        from backend.ocr_engine import crossing_lines

        zone = np.full((500, 800, 3), (240, 230, 250), np.uint8)
        assert not crossing_lines(zone)
        cv2.line(zone, (100, 420), (500, 60), (170, 60, 30), 4)  # two parallel blue transverse lines
        cv2.line(zone, (160, 460), (560, 100), (170, 60, 30), 4)
        assert crossing_lines(zone)

    def test_portrait_photo_turned_counter_clockwise(self):
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        from backend.ocr_engine import upright_cheque

        im = Image.new("RGB", (1600, 730), (240, 245, 250))
        d = ImageDraw.Draw(im)
        font = ImageFont.load_default(size=30)
        d.text((60, 40), "UNION BANK OF INDIA", font=font, fill=(20, 40, 110))
        d.text((60, 220), "PAY", font=font, fill=(20, 20, 30))
        d.text((60, 300), "RUPEES", font=font, fill=(20, 20, 30))
        d.text((1100, 600), "PLEASE SIGN ABOVE THIS LINE", font=font, fill=(20, 20, 30))
        d.text((330, 660), "054561   635026403   048620   31", font=font, fill=(20, 20, 30))
        land = np.asarray(im)[:, :, ::-1].copy()
        portrait = cv2.rotate(land, cv2.ROTATE_90_CLOCKWISE)  # how the phone photo arrives
        up, raw, f, small, applied = upright_cheque(portrait)
        assert applied == 270 and up.shape[1] > up.shape[0]  # 90 deg counter-clockwise -> horizontal


# --------------------------------------------------------------------------- #
# Handwriting: pen-ink isolation, TrOCR routing, payee snapping, amount verification
# (TrOCR line reads reproduced from real cheques)
# --------------------------------------------------------------------------- #

class TestPenInk:
    @staticmethod
    def _crop(pen_bgr=(170, 60, 30)):
        import numpy as np

        img = np.full((160, 900, 3), (225, 205, 245), np.uint8)  # pink CTS-2010 tint (BGR)
        cv2.line(img, (0, 120), (899, 120), (90, 90, 90), 2)  # printed ruled baseline (full width)
        for i in range(10):  # handwriting-like strokes sitting on the baseline
            x = 60 + i * 80
            cv2.ellipse(img, (x, 95), (22, 20), 0, 0, 360, pen_bgr, 4)
            cv2.line(img, (x + 22, 70), (x + 22, 116), pen_bgr, 4)
        return img

    def test_blue_pen_kept_pink_and_ruled_line_removed(self):
        from backend.ocr_engine import extract_pen_ink

        out = extract_pen_ink(self._crop())
        assert out.ndim == 2 and set(np.unique(out)) <= {0, 255}  # pure black on pure white
        assert out[95, 60 - 22] == 0 or out[95, 60 + 22] == 0  # strokes kept
        assert out[5, 5] == 255  # pink background -> white
        assert (out[120, 300:330] == 255).all()  # ruled baseline between letters removed

    def test_black_pen_handled(self):
        from backend.ocr_engine import extract_pen_ink

        out = extract_pen_ink(self._crop(pen_bgr=(30, 30, 30)))
        assert (out == 0).sum() > 500 and out[5, 5] == 255

    def test_printed_label_boxes_painted_out(self):
        from backend.ocr_engine import extract_pen_ink

        crop = self._crop()
        box = [[40, 60], [120, 60], [120, 130], [40, 130]]
        out = extract_pen_ink(crop, printed_boxes=[box])
        assert (out[60:130, 40:120] == 255).all()

    def test_handwriting_lines_split_touching_lines(self):
        from backend.ocr_engine import handwriting_lines

        ink = np.full((200, 900), 255, np.uint8)
        for i in range(8):  # line 1
            cv2.putText(ink, "Dhanam", (20 + i * 0, 60), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.6, 0, 3)
        cv2.putText(ink, "Three lakhs only", (20, 140), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.6, 0, 3)
        lines = handwriting_lines(ink)
        assert len(lines) == 2 and all(l.shape[0] < 120 for l in lines)


import numpy as np  # noqa: E402


class TestPayeeSnapping:
    @pytest.mark.parametrize("read,expected", [
        ("Dhanem Investment and Finance Private limited", "Dhanam Investment and Finance Private Limited"),
        ("Dhassam Investment and Finance Private limited", "Dhanam Investment and Finance Private Limited"),
        ("Dhamann Investment and Finance Private limited area since it or once",  # junk after 'limited'
         "Dhanam Investment and Finance Private Limited"),
        ("DHANAM CORPORATE SERVICES PVT. LTD.", "Dhanam Corporate Services Private Limited"),
        ("Dhamann Corporate Service of Pvt Ltd ,", "Dhanam Corporate Services Private Limited"),
        ("Dhanam Private Limited", None),  # equally close to both entities: never guessed
        ("Dhanam Finance Ltd", None),
        ("P JEYALAKSHMI", None), ("Ravi Kumar Traders", None)])
    def test_snap(self, read, expected):
        assert ex.snap_payee([read])[0] == expected

    def test_truncated_line_joined_with_fragment(self):
        assert ex.snap_payee(["Dhanam Corporate Services P", "Dhanam Corporate Services P Cruices PVT.TD ."])[0] == \
            "Dhanam Corporate Services Private Limited"


class TestAmountVerification:
    @pytest.mark.parametrize("text,cands", [
        ("3 00 000", [300000]), ("3,00,000/-", [300000]), ("₹ 12,500.50", [12500]), ("50,000,000 -", [50000000]),
        ("3441.000, S. 300,000", [300000]), ("5.500.00", []), ("1 2 12 Minatron", [])])  # malformed runs rejected whole
    def test_amount_candidates(self, text, cands):
        assert ex.amount_candidates(text) == cands

    @pytest.mark.parametrize("words,n", [("Three lakhs only", 300000), ("tifty lakhs on", 5000000),
                                         ("Four Lakh Thirty Two Thousand Three Hundred Only", 432300),
                                         ("One Crore Twenty Five Lakhs Only", 12500000),
                                         ("Seven Lakhs Fifty Thousand Rupees only", 750000)])
    def test_indian_words_to_digits(self, words, n):
        assert ex.amount_from_words(ex._clean_words(words)) == n

    @staticmethod
    def _extract(hw):
        z = dict(UBIN_ZONES, hw=hw)
        return ex.extract(UBIN_LINES, "cheque", hints={"signature_detected": True, "zones": z})

    def test_trocr_words_and_digits_match(self):
        r = self._extract({"lines": ["Dhanem Investment and Finance Private limited", "Three lakhs only"],
                           "amount": "3,00,000/-"})
        f = r.fields
        assert f["payee_name"] == "Dhanam Investment and Finance Private Limited"
        assert (f["amount_digits"], f["amount_words"], f["amount_verified"]) == ("₹3,00,000.00", "Three lakhs only", "Matched")
        assert "Amount Words Match Digits" in [v.label for v in r.validations]

    def test_trocr_digits_contradict_words(self):
        f = self._extract({"lines": ["Dhanam Corporate Services P", "tifty lakhs on"], "amount": "50,000,000 -"}).fields
        assert f["payee_name"] == "Dhanam Corporate Services Private Limited"
        assert f["amount_verified"] == "Mismatch — Check Manually"

    def test_trocr_unreadable_box_uses_words_but_flags(self):
        r = self._extract({"lines": ["Dhassam Investment and Finance Private limited", "manee . It rate limited",
                                     "Three lakhs only"], "amount": "5.500.00"})
        assert (r.fields["amount_digits"], r.fields["amount_verified"]) == ("₹3,00,000.00", "Mismatch — Check Manually")
        assert any("taken from the words" in w for w in r.warnings)

    def test_unknown_payee_keeps_raw_trocr_text(self):
        f = self._extract({"lines": ["P JEYALAKSHMI or Bearer", "Four Lakh Thirty Two Thousand Three Hundred Only"],
                           "amount": "4,32,300/-"}).fields
        assert f["payee_name"] == "P JEYALAKSHMI" and f["amount_verified"] == "Matched"

    def test_blank_cheque_has_no_verification(self):
        f = self._extract({"lines": [], "amount": ""}).fields
        assert f["amount_verified"] in ("", "Mismatch — Check Manually")


@pytest.mark.skipif(not __import__("backend.handwriting_ocr", fromlist=["x"]).available(),
                    reason="TrOCR weights not installed (./run.sh --setup)")
class TestTrOCRModel:
    def test_reads_a_line(self):
        from PIL import Image, ImageDraw, ImageFont

        from backend.handwriting_ocr import read_handwritten_line

        im = Image.new("L", (900, 110), 255)
        ImageDraw.Draw(im).text((20, 20), "Three lakhs only", font=ImageFont.load_default(size=56), fill=0)
        text = read_handwritten_line(np.asarray(im))
        assert ex.amount_from_words(ex._clean_words(text)) == 300000, text


# --------------------------------------------------------------------------- #
# Dynamic label-anchored cheque regions (synthetic, anonymised layouts)
# --------------------------------------------------------------------------- #
def _q(x0, y0, x1, y1, t, c=0.95):
    return ([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], t, c)


# Printed labels as RapidOCR reports them, in a 2400 x 1100 upright leaf. Numbers are dummies.
SBI_LAYOUT = [
    _q(40, 5, 520, 30, "Printed on 01/01/2025 10:15"),  # printer header in the top margin
    _q(150, 60, 800, 100, "State Bank of India"),
    _q(820, 60, 1400, 90, "(12345)-SAMPLE BRANCH"),
    _q(820, 120, 1400, 150, "IFS Code : SBIN0012345"),
    _q(1700, 40, 2300, 65, "VALID FOR 3 MONTHS"),
    _q(1720, 165, 2300, 190, "D D M M Y Y Y Y"),
    _q(90, 230, 165, 265, "PAY"),
    _q(1900, 230, 2310, 265, "OR BEARER"),
    _q(50, 320, 270, 355, "रुपये RUPEES"),
    _q(1640, 415, 1690, 465, "₹"),
    _q(50, 520, 165, 550, "A/c No."),
    _q(200, 512, 520, 556, "11112222333"),
    _q(200, 600, 520, 630, "Prefix : 0000000001"),
    _q(1750, 760, 2250, 795, "SAMPLE HOLDER NAME"),
    _q(1800, 810, 2200, 840, "Please sign above"),
    _q(400, 950, 1900, 1000, "123456 600002000 000000 31"),
]
UNION_LAYOUT = [
    _q(100, 50, 700, 95, "Union Bank of India"),
    _q(800, 60, 1500, 90, "SAMPLE BRANCH"),
    _q(800, 110, 1400, 140, "IFS Code : UBIN0912345"),
    _q(1620, 130, 1700, 160, "DATE"),
    _q(1740, 175, 2300, 200, "D D M M Y Y Y Y"),
    _q(70, 240, 140, 272, "PAY"),
    _q(1950, 245, 2320, 275, "OR BEARER"),
    _q(70, 330, 260, 362, "RUPEES"),
    _q(1700, 430, 1745, 475, "天"),  # the rupee sign as RapidOCR reads it on Union leaves
    _q(70, 540, 175, 570, "A/c No."),
    _q(230, 535, 650, 575, "000011112222333"),
    _q(800, 540, 960, 568, "Cheque No."),
    _q(980, 535, 1180, 572, "123456"),
    _q(1800, 820, 2250, 850, "PLEASE SIGN ABOVE THIS LINE"),
    _q(350, 960, 1900, 1010, "123456 625026000 111111 31"),
]
INDIAN_LAYOUT = [
    _q(100, 50, 600, 95, "Indian Bank"),
    _q(800, 60, 1400, 90, "SAMPLE BRANCH, ERODE"),
    _q(800, 115, 1400, 145, "IFS Code : IDIB000S123"),
    _q(1640, 40, 2300, 62, "VALID FOR THREE MONTHS ONLY"),
    _q(1750, 165, 2300, 190, "D D M M Y Y Y Y"),
    _q(1900, 235, 2310, 262, "OR BEARER"),  # PAY merged into the handwriting read
    _q(60, 228, 1300, 270, "PAY Sample Payee Private Limited"),
    _q(60, 330, 280, 362, "RUPEES"),  # rupee sign not read at all
    _q(60, 540, 150, 568, "SB"),
    _q(180, 540, 290, 568, "A/c No."),
    _q(320, 532, 700, 574, "123456789"),
    _q(1800, 820, 2200, 848, "Please sign above"),
    _q(350, 960, 1900, 1010, "130461 638019002 835572 31"),
]


def _inside(r, x, y):
    return r[0] <= x <= r[2] and r[1] <= y <= r[3]


class TestChequeAnchorRegions:
    W, H = 2400, 1100

    @pytest.mark.parametrize("layout", [SBI_LAYOUT, UNION_LAYOUT, INDIAN_LAYOUT], ids=["sbi", "union", "indian"])
    def test_every_bank_layout_gives_all_regions(self, layout):
        (inst,) = ex.cheque_regions(layout, self.W, self.H)
        R = inst["regions"]
        assert {"payee", "words1", "words2", "amount", "date", "account", "branch", "micr", "holder"} <= set(R)
        assert _inside(R["payee"], 900, 250)  # handwriting right of PAY
        assert _inside(R["words1"], 900, 340)  # right of RUPEES
        assert _inside(R["words2"], 600, 430)  # the second words line, left of the rupee box
        assert _inside(R["amount"], 1950, 450)  # rupee box
        assert _inside(R["account"], 400, 552)
        assert _inside(R["micr"], 1000, 985)
        assert _inside(R["holder"], 2000, 780)

    def test_payee_region_stops_before_or_bearer(self):
        (inst,) = ex.cheque_regions(SBI_LAYOUT, self.W, self.H)
        assert inst["regions"]["payee"][0] >= 165 and inst["regions"]["payee"][2] <= 1900

    def test_amount_box_right_of_rupee_sign(self):
        (inst,) = ex.cheque_regions(UNION_LAYOUT, self.W, self.H)
        assert inst["anchors"]["rupee_sign"].text == "天"
        assert inst["regions"]["amount"][0] >= 1745
        assert inst["regions"]["words2"][2] <= 1700  # words never run into the rupee box

    def test_date_region_above_guide_not_printer_margin(self):
        (inst,) = ex.cheque_regions(SBI_LAYOUT, self.W, self.H)
        d = inst["regions"]["date"]
        assert _inside(d, 2000, 130)  # the handwritten boxes above 'D D M M Y Y Y Y'
        assert not _inside(d, 300, 18)  # the printer's header date in the top margin
        assert d[3] <= 175

    def test_date_region_from_date_label(self):
        layout = [b for b in UNION_LAYOUT if "D D M M" not in b[1]]
        (inst,) = ex.cheque_regions(layout, self.W, self.H)
        assert _inside(inst["regions"]["date"], 2000, 150)

    def test_merged_pay_label_still_anchors_payee(self):
        (inst,) = ex.cheque_regions(INDIAN_LAYOUT, self.W, self.H)
        assert inst["anchors"]["pay"].x1 < 200  # the label part of 'PAY Sample Payee ...'
        assert _inside(inst["regions"]["payee"], 900, 250)

    def test_missing_rupee_sign_falls_back_to_right_box(self):
        (inst,) = ex.cheque_regions(INDIAN_LAYOUT, self.W, self.H)
        assert "rupee_sign" not in inst["anchors"] and _inside(inst["regions"]["amount"], 1950, 450)

    def test_ifsc_in_branch_region(self):
        for layout, code in ((SBI_LAYOUT, "SBIN0012345"), (UNION_LAYOUT, "UBIN0912345"), (INDIAN_LAYOUT, "IDIB000S123")):
            (inst,) = ex.cheque_regions(layout, self.W, self.H)
            ifs = next(b for b in layout if code in b[1])[0]
            assert _inside(inst["regions"]["branch"], ifs[0][0] + 5, ifs[0][1] + 5)
            assert ex.find_ifsc([code]) == code

    def test_cheque_no_box_region(self):
        (inst,) = ex.cheque_regions(UNION_LAYOUT, self.W, self.H)
        assert _inside(inst["regions"]["chqbox"], 1080, 552)

    def test_scale_and_desk_margin_invariant(self):
        """A smaller cheque further from the camera, off-centre on a desk: same regions."""
        s, dx, dy = 0.55, 700, 450
        moved = [([[x * s + dx, y * s + dy] for x, y in q], t, c) for q, t, c in SBI_LAYOUT]
        moved += [_q(30, 30, 400, 70, "KEYBOARD"), _q(3000, 1500, 3300, 1540, "notebook 2025")]  # desk clutter
        (a,) = ex.cheque_regions(SBI_LAYOUT, self.W, self.H)
        (b,) = ex.cheque_regions(moved, 3600, 2000)
        for k in ("payee", "words1", "words2", "amount", "date", "account"):
            exp = [a["regions"][k][0] * s + dx, a["regions"][k][1] * s + dy,
                   a["regions"][k][2] * s + dx, a["regions"][k][3] * s + dy]
            assert b["regions"][k] == pytest.approx(exp, abs=0.06 * 2400 * s), k
        assert b["leaf"][0] > 400 and b["leaf"][1] > 300  # desk trimmed off
        assert b["regions"]["micr"][0] >= b["leaf"][0] and _inside(b["regions"]["micr"], 1000 * s + dx, 985 * s + dy)

    def test_two_stacked_cheques_give_two_instances(self):
        lower = [([[x, y + 1150] for x, y in q], t, c) for q, t, c in UNION_LAYOUT]
        insts = ex.cheque_regions(SBI_LAYOUT + lower, 2400, 2300)
        assert len(insts) == 2
        assert insts[0]["band"][1] <= insts[1]["band"][0] + 1
        assert _inside(insts[1]["regions"]["payee"], 900, 1150 + 255)
        assert not _inside(insts[0]["regions"]["micr"], 1000, 1150 + 985)

    def test_no_labels_no_regions(self):
        assert ex.cheque_regions([_q(10, 10, 300, 50, "hello world")], 1000, 500) == []


class TestAnchoredWordsJoin:
    def _extract(self, hw_):
        hw_ = dict(hw_, anchored=True)
        return ex.extract(["Union Bank of India", "IFS Code : UBIN0912345"], "cheque", True, 1.0, None,
                          {"zones": {"hw": hw_}})

    def test_two_rupees_lines_are_one_amount(self):
        f = self._extract({"lines": ["P SAMPLE NAME", "Four Lakh Thirty Two Thousand", "Three Hundred Only"],
                           "words": "Four Lakh Thirty Two Thousand Three Hundred Only", "amount": "4,32,300/-"}).fields
        assert f["amount_words"] == "Four Lakh Thirty Two Thousand Three Hundred Only"
        assert f["amount_digits"] == "₹4,32,300.00" and f["amount_verified"] == "Matched"

    def test_words_line_is_not_glued_to_payee(self):
        f = self._extract({"lines": ["Dhanam Corporate Services Pvt Ltd", "Fifty lakhs only", ""],
                           "words": "Fifty lakhs only", "amount": "50,00,000/-"}).fields
        assert f["payee_name"] == "Dhanam Corporate Services Private Limited"
        assert f["amount_verified"] == "Matched"

    def test_extra_zero_in_box_defers_to_words(self):
        f = self._extract({"lines": ["Dhanam Corporate Services Pvt Ltd", "Fifty lakhs only", ""],
                           "words": "Fifty lakhs only", "amount": "50,000,000"}).fields
        assert f["amount_digits"] == "₹50,00,000.00" and f["amount_verified"] == "Mismatch — Check Manually"


class TestTrOCRWordsRescue:
    @pytest.mark.parametrize("text,n", [
        ("Five Rakhs under", 500000),  # cursive 'only' read as 'under'
        ("FOUR LAKE THIRRY TWO THORSAN AND THREL HONDRFD", 432300),  # 'hondrfd' = hundred
        ("IFTV LAKHS ON", 5000000),
        ("Seven dates truly thousand times only", None),  # garbage stays unparsed, never guessed
    ])
    def test_words(self, text, n):
        assert ex.amount_from_words(ex._clean_words(text)) == n

    @pytest.mark.parametrize("read,expected", [
        ("Dhanam Corporate Service . Dist. in", "Dhanam Corporate Services Private Limited"),
        ("Dhamann Corporate Service of", "Dhanam Corporate Services Private Limited"),
        ("Aldham corporate reviles 1/R. in", None),
        ("Dhanam Private Limited", None),  # ambiguous between the two entities
    ])
    def test_payee_head_snap(self, read, expected):
        assert ex.snap_payee([read])[0] == expected


# --------------------------------------------------------------------------- #
# Loan-file documents (synthetic, anonymised OCR lines)
# --------------------------------------------------------------------------- #
from backend import doc_extractors as dx  # noqa: E402


def _mrz_line2(num, dob, sex, exp):
    body = f"{num}{dx.mrz_check(num)}IND{dob}{dx.mrz_check(dob)}{sex}{exp}{dx.mrz_check(exp)}"
    return body + "<" * (44 - len(body) - 2) + "00"


PASSPORT_FRONT = [
    "REPUBLIC OF INDIA", "Type P  Country Code IND  Passport No. Z1234567",
    "Surname", "KUMAR", "Given Name(s)", "RAVI", "Nationality INDIAN  Sex M  Date of Birth 05/04/1988",
    "Place of Birth CHENNAI, TAMIL NADU", "Date of Issue 10/01/2020", "Date of Expiry 09/01/2030",
    "P<INDKUMAR<<RAVI<<<<<<<<<<<<<<<<<<<<<<<<<<<<", _mrz_line2("Z1234567<", "880405", "M", "300109"),
]
PASSPORT_BACK = ["Name of Father / Legal Guardian", "SAMPLE KUMAR", "Address:", "12 SAMPLE STREET, ANNA NAGAR",
                 "CHENNAI PIN:600040, TAMIL NADU, INDIA", "File No. MA1234567890123"]


class TestPassport:
    def test_front_and_back(self):
        r = ex.extract(PASSPORT_FRONT + PASSPORT_BACK, "passport")
        f = r.fields
        assert f["passport_number"] == "Z1234567" and f["name"] == "RAVI KUMAR"
        assert (f["dob"], f["gender"], f["date_of_expiry"]) == ("05/04/1988", "Male", "09/01/2030")
        assert f["date_of_issue"] == "10/01/2020"
        assert "ANNA NAGAR" in f["address"] and f["pin_code"] == "600040"
        assert any(v.label == "MRZ Check Digits Valid" for v in r.validations)

    def test_bad_mrz_check_digit_flagged(self):
        lines = PASSPORT_FRONT[:-1] + [PASSPORT_FRONT[-1][:9] + "0" + PASSPORT_FRONT[-1][10:]]
        if dx.mrz_check("Z1234567<") == 0:
            lines[-1] = PASSPORT_FRONT[-1][:9] + "1" + PASSPORT_FRONT[-1][10:]
        r = ex.extract(lines, "passport")
        assert any(not v.ok and "MRZ" in v.label for v in r.validations)

    def test_auto_detect(self):
        assert ex.extract(PASSPORT_FRONT, "auto").doc_type == "passport"


STATEMENT = [
    "STATE BANK OF INDIA", "Account Statement", "Account Name : MR SAMPLE KUMAR",
    "Account Number : 00000012345678901", "IFS Code : SBIN0001234",
    "Statement Period : 01/01/2026 to 31/03/2026", "Opening Balance 10,000.00",
    "05/01/2026  NEFT-SAMPLE CORP-SALARY JAN   50,000.00   60,000.00",
    "10/01/2026  ATM WDL   5,000.00   55,000.00",
    "05/02/2026  NEFT-SAMPLE CORP-SALARY FEB   50,000.00   1,05,000.00",
    "20/02/2026  UPI-RENT   15,000.00   90,000.00",
    "05/03/2026  NEFT-SAMPLE CORP-SALARY MAR   52,000.00   1,42,000.00",
    "Closing Balance 1,42,000.00",
]


class TestBankStatement:
    def test_fields(self):
        r = ex.extract(STATEMENT, "bank_statement")
        f = r.fields
        assert f["account_holder_name"] == "SAMPLE KUMAR" and f["account_number"] == "00000012345678901"
        assert f["ifsc_code"] == "SBIN0001234" and f["bank_name"] == "State Bank of India"
        assert f["statement_period"] == "01/01/2026 to 31/03/2026"
        assert (f["opening_balance"], f["closing_balance"]) == ("₹10,000.00", "₹1,42,000.00")
        assert f["average_balance"] == "₹90,400.00"  # mean of the 5 running balances
        assert f["salary_credits"] == "3 credits, total ₹1,52,000.00; latest ₹52,000.00 on 05/03/2026"

    def test_auto_detect(self):
        assert ex.extract(STATEMENT, "auto").doc_type == "bank_statement"


SALARY_SLIP = [
    "SAMPLE TECHNOLOGIES PRIVATE LIMITED", "Payslip for the month of March 2026",
    "Employee Name : PRIYA SAMPLE   Employee ID : E1024", "Designation : Analyst",
    "Basic 30,000.00   PF 1,800.00", "HRA 12,000.00   Professional Tax 200.00",
    "Gross Earnings 50,000.00   Total Deductions 2,000.00", "Net Pay 48,000.00",
]


class TestSalarySlip:
    def test_fields(self):
        r = ex.extract(SALARY_SLIP, "salary_slip")
        f = r.fields
        assert f["employer_name"] == "SAMPLE TECHNOLOGIES PRIVATE LIMITED"
        assert (f["employee_name"], f["pay_month"]) == ("PRIYA SAMPLE", "March 2026")
        assert (f["gross_salary"], f["total_deductions"], f["net_salary"]) == ("₹50,000.00", "₹2,000.00", "₹48,000.00")
        assert any(v.ok and v.label == "Gross − Deductions = Net" for v in r.validations)

    def test_inconsistent_totals_flagged(self):
        lines = SALARY_SLIP[:-1] + ["Net Pay 58,000.00"]
        assert any(not v.ok for v in ex.extract(lines, "salary_slip").validations)

    def test_auto_detect(self):
        assert ex.extract(SALARY_SLIP, "auto").doc_type == "salary_slip"


def _recent(days):
    from datetime import date, timedelta
    return (date.today() - timedelta(days=days)).strftime("%d/%m/%Y")


def _bill(days):
    return ["TAMIL NADU POWER DISTRIBUTION CORPORATION - ELECTRICITY BILL", "Consumer Name : SAMPLE RAJAN",
            "Consumer No : 01-234-567-890", "Address : 4 SAMPLE STREET, GANDHI NAGAR", "ERODE 638001",
            f"Bill Date : {_recent(days)}", f"Due Date : {_recent(days - 15)}", "Units Consumed 240 kWh",
            "Amount Payable Rs. 1,450.00"]


class TestUtilityBill:
    def test_recent_bill(self):
        r = ex.extract(_bill(20), "utility_bill")
        f = r.fields
        assert (f["bill_type"], f["name"], f["bill_date"]) == ("Electricity", "SAMPLE RAJAN", _recent(20))
        assert "GANDHI NAGAR" in f["address"] and f["pin_code"] == "638001"
        assert f["consumer_number"] == "01-234-567-890"
        assert any(v.ok and "Within" in v.label for v in r.validations)

    def test_old_bill_flagged(self):
        r = ex.extract(_bill(200), "utility_bill")
        assert any(not v.ok and "Not Recent" in v.label for v in r.validations)

    def test_auto_detect(self):
        assert ex.extract(_bill(20), "auto").doc_type == "utility_bill"


PROPERTY_TAX = ["CORPORATION OF SAMPLE CITY", "PROPERTY TAX RECEIPT", "Assessment No : 079/012/04567",
                "Owner Name : SAMPLE DEVI", "Property Address : 9 SAMPLE ROAD, WARD 12", "COIMBATORE 641002",
                "Year : 2025-26 Second Half", "Amount Paid : Rs. 3,250.00"]


class TestPropertyTax:
    def test_fields(self):
        f = ex.extract(PROPERTY_TAX, "property_tax").fields
        assert (f["owner_name"], f["assessment_number"]) == ("SAMPLE DEVI", "079/012/04567")
        assert "SAMPLE ROAD" in f["property_address"]
        assert f["tax_year"].startswith("2025-26") and f["amount_paid"] == "₹3,250.00"

    def test_auto_detect(self):
        assert ex.extract(PROPERTY_TAX, "auto").doc_type == "property_tax"


FORM16 = ["FORM NO. 16", "[See rule 31(1)(a)]", "PART A",
          "Certificate under Section 203 of the Income-tax Act, 1961 for tax deducted at source on salary",
          "Name and address of the Employer   Name and address of the Employee",
          "SAMPLE SOFTWARE PRIVATE LIMITED   ARUN SAMPLE",
          "PAN of the Deductor   TAN of the Deductor   PAN of the Employee",
          "AABCS1234C   CHES12345A   ABCPS1234K", "Assessment Year 2025-26",
          "Gross Salary 9,60,000.00", "Gross total income 9,10,000.00"]


class TestForm16:
    def test_fields(self):
        r = ex.extract(FORM16, "form16")
        f = r.fields
        assert f["employer_name"] == "SAMPLE SOFTWARE PRIVATE LIMITED" and f["employee_name"] == "ARUN SAMPLE"
        assert (f["employer_tan"], f["employee_pan"]) == ("CHES12345A", "ABCPS1234K")  # not the company's PAN
        assert (f["assessment_year"], f["gross_income"]) == ("2025-26", "₹9,10,000.00")

    def test_auto_detect(self):
        assert ex.extract(FORM16, "auto").doc_type == "form16"


ITR = ["INDIAN INCOME TAX RETURN ACKNOWLEDGEMENT", "ITR-V", "Assessment Year 2025-26",
       "PAN ABCPS1234K", "Name SAMPLE KUMAR", "Total Income 8,45,600", "Net tax payable 42,560",
       "Acknowledgement Number : 123456789012345", "e-Filed on 28/07/2025"]


class TestITRAck:
    def test_fields(self):
        r = ex.extract(ITR, "itr_ack")
        f = r.fields
        assert (f["pan_number"], f["name"], f["assessment_year"]) == ("ABCPS1234K", "SAMPLE KUMAR", "2025-26")
        assert (f["total_income"], f["acknowledgement_number"]) == ("₹8,45,600.00", "123456789012345")
        assert f["filing_date"] == "28/07/2025"

    def test_auto_detect(self):
        assert ex.extract(ITR, "auto").doc_type == "itr_ack"


def _gstin():
    import string
    chars = string.digits + string.ascii_uppercase
    base = "33ABCPS1234K1Z"
    total = 0
    for i, c in enumerate(base):
        v = chars.index(c) * (2 if i % 2 else 1)
        total += v // 36 + v % 36
    return base + chars[(36 - total % 36) % 36]


GST = ["Government of India", "Form GST REG-06", "Registration Certificate", f"Registration Number : {_gstin()}",
       "1. Legal Name : SAMPLE KUMAR", "2. Trade Name, if any : SAMPLE TRADERS",
       "3. Constitution of Business : Proprietorship",
       "4. Address of Principal Place of Business : 21, SAMPLE BAZAAR, ERODE,", "Tamil Nadu, 638001",
       "5. Date of Liability : 01/07/2017"]


class TestGSTCert:
    def test_fields(self):
        r = ex.extract(GST, "gst_cert")
        f = r.fields
        assert ex.is_valid_gstin(_gstin()) and f["gstin"] == _gstin()
        assert (f["legal_name"], f["trade_name"]) == ("SAMPLE KUMAR", "SAMPLE TRADERS")
        assert "SAMPLE BAZAAR" in f["address"] and f["pin_code"] == "638001"
        assert any(v.ok and "GSTIN" in v.label for v in r.validations)

    def test_auto_detect(self):
        assert ex.extract(GST, "auto").doc_type == "gst_cert"


INC = ["GOVERNMENT OF INDIA", "MINISTRY OF CORPORATE AFFAIRS", "Central Registration Centre",
       "Certificate of Incorporation",
       "[Pursuant to sub-section (2) of section 7 and sub-section (1) of section 8 of the Companies Act, 2013]",
       "I hereby certify that SAMPLE FINANCE PRIVATE LIMITED is incorporated on this Fifteenth day of March",
       "Two thousand twenty one under the Companies Act, 2013 (18 of 2013) and that the company is limited by shares.",
       "The Corporate Identity Number of the company is U65999TZ2021PTC012345."]


class TestIncorporation:
    def test_fields(self):
        r = ex.extract(INC, "incorporation")
        f = r.fields
        assert (f["cin"], f["company_name"]) == ("U65999TZ2021PTC012345", "SAMPLE FINANCE PRIVATE LIMITED")
        assert f["date_of_incorporation"] == "15/03/2021"
        assert all(v.ok for v in r.validations)

    def test_numeric_date(self):
        lines = INC[:5] + ["I hereby certify that SAMPLE LLP is incorporated", "Date of Incorporation: 02/08/2019",
                           "CIN U65999TZ2019PTC012345"]
        assert ex.extract(lines, "incorporation").fields["date_of_incorporation"] == "02/08/2019"

    def test_auto_detect(self):
        assert ex.extract(INC, "auto").doc_type == "incorporation"


class TestNoOCRDocuments:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient

        from backend.main import app
        with TestClient(app) as c:
            yield c

    def test_signature_kept_as_image_without_ocr(self, client, monkeypatch):
        import backend.main as m

        monkeypatch.setattr(m, "process_document", lambda *a, **k: (_ for _ in ()).throw(AssertionError("OCR ran")))
        ok, png = cv2.imencode(".png", np.full((120, 300, 3), 255, np.uint8))
        r = client.post("/api/extract", data={"doc_type": "signature"},
                        files={"file": ("sign.png", png.tobytes(), "image/png")})
        assert r.status_code == 200
        j = r.json()
        assert j["doc_type"] == "signature" and j["fields"]["image_size"] == "300 x 120 px"
        assert "no OCR" in j["fields"]["review_status"] and j["raw_text"] == ""

    def test_legal_document_pdf(self, client):
        import pymupdf

        doc = pymupdf.open()
        for _ in range(3):
            doc.new_page()
        r = client.post("/api/extract", data={"doc_type": "rent_agreement"},
                        files={"file": ("rent.pdf", doc.tobytes(), "application/pdf")})
        f = r.json()["fields"]
        assert (f["document_type"], f["pages"], f["file_type"]) == ("Rent Agreement", "3", "PDF")

    def test_export_file_only_record(self, client):
        r = client.post("/api/export/xlsx", json={"doc_type": "moa", "fields": {"document_type": "MOA",
                                                                                 "file_name": "moa.pdf"}})
        assert r.status_code == 200


class TestNewTypesExport:
    @pytest.mark.parametrize("doc,lines", [("passport", PASSPORT_FRONT), ("bank_statement", STATEMENT),
                                           ("salary_slip", SALARY_SLIP), ("form16", FORM16)])
    def test_exports(self, doc, lines):
        f = ex.extract(lines, doc).fields
        for fn in (to_xlsx, to_pdf, to_docx):
            assert fn(doc, f, [], "x.jpg")


class TestRealOCRShapes:
    """Line shapes RapidOCR actually produces: column gaps collapsed, 'o' for zero."""

    def test_salary_slip_collapsed_columns(self):
        lines = ["SAMPLE TECHNOLOGIES PRIVATE LIMITED", "Payslip for the month of March 2026",
                 "Employee Name : PRIYA SAMPLE Employee ID : E1024", "Basic 30,000.00 PF 1,800.00",
                 "Gross Earnings 50,000.00 Total Deductions 2,0oo.00", "Net Pay 48,000.00"]
        r = ex.extract(lines, "salary_slip")
        f = r.fields
        assert f["employee_name"] == "PRIYA SAMPLE"
        assert (f["gross_salary"], f["total_deductions"], f["net_salary"]) == ("₹50,000.00", "₹2,000.00", "₹48,000.00")
        assert all(v.ok for v in r.validations)

    def test_labels_inside_names_are_not_cut(self):
        assert dx._cut(": SAMPLE NAME KUMAR") == "SAMPLE NAME KUMAR"  # 'NAME' without a colon is part of it
