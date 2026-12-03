"""Exact page layout reconstruction (GENERAL mode): columns, tables, spacing,
headings, perspective correction, overlays and native table exports."""

import io
import re
import zipfile

import cv2
import numpy as np
import pytest

from backend import layout_reconstructor as lr
from backend.exporters import to_docx, to_pdf, to_txt, to_xlsx
from backend.ocr_engine import exact_page_preprocess, find_page_quad, project_to_source

CW = 12  # synthetic character width (px)
H = 24  # synthetic text height (px)


def box(x0, y, text, h=H, cw=CW):
    """OCR-style box: (quad, text, conf) with width proportional to text length."""
    x1 = x0 + cw * len(text)
    return ([[x0, y], [x1, y], [x1, y + h], [x0, y + h]], text, 0.95)


LEFT = ["The municipal water supply to", "Ward 12 will be suspended on", "Monday from nine to five for",
        "pipeline maintenance work and", "residents should store water."]
RIGHT = ["Tankers will be available near", "the Gandhi Park entrance and", "the bus stand from ten in the",
         "morning; call the ward office", "helpline for any complaints."]


def two_column_page():
    boxes = [box(200, 60, "Community Notice", h=44, cw=22)]
    for i, (l, r) in enumerate(zip(LEFT, RIGHT)):  # baselines aligned across columns
        boxes.append(box(50, 200 + 32 * i, l))
        boxes.append(box(480, 200 + 32 * i, r))
    return boxes


# --------------------------------------------------------------------------- #
# 1. Columns
# --------------------------------------------------------------------------- #

class TestColumns:
    def test_two_columns_read_left_then_right_never_mixed(self):
        lay = lr.reconstruct_page(two_column_page(), 1000, 600)
        plain = lay.plain_text()
        # left column is read completely before the right column starts
        assert plain.index(LEFT[-1]) < plain.index(RIGHT[0])
        for line in plain.splitlines():  # no line contains text from both columns
            assert not (any(w in line for w in ("municipal", "suspended", "pipeline"))
                        and any(w in line for w in ("Tankers", "Gandhi", "helpline")))
        assert lay.layout_type == "Multi-Column" and lay.column_splits >= 1

    def test_full_width_heading_precedes_columns(self):
        md = lr.reconstruct_page(two_column_page(), 1000, 600).markdown()
        assert md.startswith("## Community Notice")
        assert md.index("## Community Notice") < md.index(LEFT[0]) < md.index(RIGHT[0])

    def test_key_value_form_is_not_split_into_columns(self):
        rows = [("Name:", "Ravi Kumar Sharma"), ("Father's Name:", "Suresh Kumar"),
                ("Date of Birth:", "15/08/1988"), ("Address:", "12 Gandhi Street, Chennai 600017")]
        boxes = []
        for i, (k, v) in enumerate(rows):
            boxes += [box(50, 100 + 34 * i, k), box(320, 100 + 34 * i, v)]
        plain = lr.reconstruct_page(boxes, 800, 300).plain_text()
        lines = plain.splitlines()
        assert re.match(r"Name: +Ravi Kumar Sharma$", lines[0])  # row-wise, not all labels first
        assert re.match(r"Address: +12 Gandhi Street", lines[3])


# --------------------------------------------------------------------------- #
# 2. Tables
# --------------------------------------------------------------------------- #

TABLE_ROWS = [("Location", "Time", "Capacity"), ("Gandhi Park", "10:00 AM", "12000 L"),
              ("Bus Stand", "11:30 AM", "8000 L"), ("Temple Street", "2:00 PM", "10000 L")]


def table_page():
    boxes = [box(50, 40, "Tanker schedule for Monday is given below.")]
    for i, row in enumerate(TABLE_ROWS):
        for x, cell in zip((50, 330, 560), row):
            boxes.append(box(x, 100 + 34 * i, cell))
    boxes.append(box(50, 300, "Issued by the Ward Office."))
    return boxes


class TestTables:
    def test_table_rows_and_columns_reconstructed(self):
        lay = lr.reconstruct_page(table_page(), 800, 400)
        tables = [b for b in lay.blocks if b.type == "table"]
        assert len(tables) == 1
        assert tables[0].rows == [list(r) for r in TABLE_ROWS]
        assert lay.layout_type == "Tabular / Mixed"
        types = [b.type for b in lay.blocks]
        assert types == ["paragraph", "table", "paragraph"]  # reading order kept

    def test_markdown_table_round_trips(self):
        md = lr.reconstruct_page(table_page(), 800, 400).markdown()
        assert re.search(r"^\| Location +\| Time +\| Capacity +\|$", md, re.M)
        assert re.search(r"^\| -{3,} \| -{3,} \| -{3,} \|$", md, re.M)
        parsed = [b for b in lr.parse_markdown(md) if b["type"] == "table"][0]
        assert parsed["rows"] == [list(r) for r in TABLE_ROWS]

    def test_plain_text_table_columns_aligned(self):
        plain = lr.reconstruct_page(table_page(), 800, 400).plain_text()
        rows = [l for l in plain.splitlines() if "AM" in l or "PM" in l or "Capacity" in l]
        starts = {l.index(t) for l, t in zip(rows, ("Time", "10:00", "11:30", "2:00"))}
        assert len(starts) == 1  # the Time column starts at the same character offset

    def test_two_cell_rows_are_not_a_table(self):
        boxes = [box(50, 100 + 34 * i, "Item") for i in range(3)] + [box(400, 100 + 34 * i, "Value") for i in range(3)]
        assert not lr.reconstruct_page(boxes, 800, 300).has_table

    def test_native_docx_table(self):
        from docx import Document

        md = lr.reconstruct_page(table_page(), 800, 400).markdown()
        d = Document(io.BytesIO(to_docx("general", {"exact_markdown": md}, [])))
        data_tables = [t for t in d.tables if t.cell(0, 0).text == "Location"]
        assert len(data_tables) == 1
        t = data_tables[0]
        assert len(t.rows) == 4 and len(t.columns) == 3
        assert [c.text for c in t.rows[2].cells] == ["Bus Stand", "11:30 AM", "8000 L"]

    def test_native_xlsx_table(self):
        from openpyxl import load_workbook

        md = lr.reconstruct_page(table_page(), 800, 400).markdown()
        wb = load_workbook(io.BytesIO(to_xlsx("general", {"exact_markdown": md}, [])))
        ws = wb["Table 1"]
        assert list(ws.tables) == ["Table1"]  # a real Excel table (ListObject)
        assert ws.tables["Table1"].ref == "A1:C4"
        assert [c.value for c in ws[1]] == ["Location", "Time", "Capacity"]
        assert [c.value for c in ws[4]] == ["Temple Street", "2:00 PM", "10000 L"]
        summary = wb["Extraction Summary"]
        assert any("native table on sheet 'Table 1'" in str(c.value or "") for c in summary["B"])

    def test_pdf_table_and_heading(self):
        import pymupdf

        md = "## Water Notice\n\n" + lr.reconstruct_page(table_page(), 800, 400).markdown()
        with pymupdf.open(stream=to_pdf("general", {"exact_markdown": md}, []), filetype="pdf") as d:
            page = d[0]
            text = page.get_text()
            assert "Water Notice" in text and "Temple Street" in text and "10000 L" in text
            # cells are laid out in a grid: "Time" header sits right of "Location"
            loc = page.search_for("Location")[0]
            tim = page.search_for("Time")[0]
            assert abs(loc.y0 - tim.y0) < 2 and tim.x0 > loc.x1


# --------------------------------------------------------------------------- #
# 3. Lines, spacing, paragraphs, headings
# --------------------------------------------------------------------------- #

class TestSpacing:
    def test_paragraph_gap_inserts_blank_line(self):
        boxes = [box(50, 100, "First paragraph line one here."), box(50, 132, "First paragraph line two here."),
                 box(50, 230, "Second paragraph after a gap."), box(50, 262, "Second paragraph line two.")]
        lay = lr.reconstruct_page(boxes, 800, 400)
        assert lay.plain_text() == ("First paragraph line one here.\nFirst paragraph line two here.\n\n"
                                    "Second paragraph after a gap.\nSecond paragraph line two.")
        assert [b.type for b in lay.blocks] == ["paragraph", "paragraph"]

    def test_normal_line_spacing_keeps_one_paragraph(self):
        boxes = [box(50, 100 + 32 * i, f"Line number {i} of the same paragraph.") for i in range(4)]
        lay = lr.reconstruct_page(boxes, 800, 400)
        assert len(lay.blocks) == 1 and "\n\n" not in lay.plain_text()

    def test_first_line_indent_new_paragraph_without_blank_line(self):
        boxes = [box(50, 100, "The first paragraph of the story ends"), box(50, 132, "right here on this line."),
                 box(110, 164, "An indented line starts the next one"), box(50, 196, "and it continues here.")]
        lay = lr.reconstruct_page(boxes, 800, 400)
        assert len(lay.blocks) == 2
        assert lay.plain_text().splitlines()[2] == "     An indented line starts the next one"  # exact indent kept

    def test_same_baseline_merge_with_proportional_spaces(self):
        boxes = [box(50, 100, "Name:"), box(50 + CW * 5 + CW * 10, 103, "Ravi")]  # 10-char gap, 3px baseline jitter
        lay = lr.reconstruct_page(boxes, 800, 200)
        assert lay.plain_text() == "Name:" + " " * 10 + "Ravi"

    def test_left_to_right_order_regardless_of_input_order(self):
        boxes = [box(400, 100, "third"), box(50, 101, "first"), box(200, 99, "second")]
        assert re.fullmatch(r"first +second +third", lr.reconstruct_page(boxes, 800, 200).plain_text())

    def test_heading_detection(self):
        boxes = [box(50, 40, "Annual Report", h=40, cw=20),
                 box(50, 120, "Body text line one is long enough."), box(50, 152, "Body text line two.")]
        lay = lr.reconstruct_page(boxes, 800, 300)
        assert lay.blocks[0].type == "heading"
        assert lay.markdown().startswith("## Annual Report\n\nBody text line one")

    def test_multi_line_heading_stays_one_heading(self):
        boxes = [box(50, 40, "A Very Long Report Title", h=40, cw=20), box(50, 92, "That Wraps Over Two Lines", h=40, cw=20),
                 box(50, 180, "Body text line one is long enough."), box(50, 212, "Body text line two.")]
        md = lr.reconstruct_page(boxes, 900, 300).markdown()
        assert md.startswith("## A Very Long Report Title That Wraps Over Two Lines\n\n")

    def test_markdown_escapes_structural_text(self):
        boxes = [box(50, 100, "# 5 Main Road"), box(50, 132, "| not a table |")]
        md = lr.reconstruct_page(boxes, 800, 200).markdown()
        blocks = lr.parse_markdown(md)
        assert blocks == [{"type": "paragraph", "lines": ["# 5 Main Road", "| not a table |"]}]

    def test_md_to_text(self):
        md = "## Title\n\nLine a\nLine b\n\n| A | B | C |\n| --- | --- | --- |\n| 1 | 22 | 3 |\n\n---\n\nNext page"
        assert lr.md_to_text(md) == "Title\n\nLine a\nLine b\n\nA   B    C\n1   22   3\n\nNext page"

    def test_payload_shape_and_masking(self):
        pe = lr.PageEntry(side="document", page=1, layout=lr.reconstruct_page(
            [box(50, 100, "Aadhaar 4991 1234 5677 noted")], 800, 200), width=800, height=200)
        from backend.extractors import mask_aadhaar_in_text

        p = lr.build_payload([pe], mask_aadhaar_in_text)
        assert set(p) == {"exact_markdown", "plain_text", "blocks", "stats", "layout_pages"}
        assert "4991 1234 5677" not in p["exact_markdown"] + p["plain_text"] + p["blocks"][0]["text"]
        assert set(p["stats"]) >= {"pages", "blocks", "lines", "words", "layout_type"}
        b = p["blocks"][0]
        assert b["type"] == "paragraph" and all(0 <= v <= 1 for v in b["bbox"])


# --------------------------------------------------------------------------- #
# 4. Perspective correction & fallback
# --------------------------------------------------------------------------- #

def _page(w=700, h=900):
    pg = np.full((h, w, 3), 248, np.uint8)
    for i in range(14):
        cv2.putText(pg, f"Line {i} of the printed notice text", (40, 80 + i * 55), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (20, 20, 20), 2, cv2.LINE_AA)
    return pg


def _photo(pg, dst, size=(1100, 1300)):
    h, w = pg.shape[:2]
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(dst))
    out = np.full((size[1], size[0], 3), (55, 65, 75), np.uint8)
    warped = cv2.warpPerspective(pg, m, size)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, size)
    out[mask > 0] = warped[mask > 0]
    return out


class TestPerspective:
    DST = [[180, 120], [930, 70], [1010, 1220], [110, 1180]]

    def test_skewed_mobile_photo_is_flattened(self):
        photo = _photo(_page(), self.DST)
        out, info, T = exact_page_preprocess(photo)
        assert info["perspective"] == "corrected"
        assert abs(out.shape[0] / out.shape[1] - 900 / 700) < 0.12  # page aspect restored

    def test_boxes_project_back_onto_the_photo(self):
        photo = _photo(_page(), self.DST)
        quad, _ = find_page_quad(photo)
        out, _, T = exact_page_preprocess(photo)
        hh, ww = out.shape[:2]
        src = project_to_source([[0, 0], [ww - 1, 0], [ww - 1, hh - 1], [0, hh - 1]], T, photo.shape[1], photo.shape[0])
        expected = [[x / photo.shape[1], y / photo.shape[0]] for x, y in quad]
        assert np.allclose(src, expected, atol=0.02)

    def test_normal_photo_falls_back_without_warp(self):
        out, info, _ = exact_page_preprocess(_page())  # page fills the frame: no boundary
        assert info["perspective"].startswith("unchanged")
        assert "deskew_deg" in info

    def test_drawn_frame_on_a_scan_is_not_mistaken_for_the_page(self):
        pg = _page(900, 1100)
        cv2.rectangle(pg, (60, 200), (840, 950), (0, 0, 0), 4)  # axis-aligned box border on a flat scan
        _, info, _ = exact_page_preprocess(pg)
        assert info["perspective"].startswith("unchanged")


# --------------------------------------------------------------------------- #
# 5. API: digital PDF with heading + table, overlay geometry, exports
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from backend.main import app

    return TestClient(app)


def _layout_pdf():
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Water Supply Notice", fontsize=22)
    page.insert_text((72, 130), "Supply to Ward 12 will be suspended on Monday.", fontsize=11)
    page.insert_text((72, 146), "Tankers will operate at the points listed below.", fontsize=11)
    for i, row in enumerate(TABLE_ROWS):
        for x, cell in zip((72, 250, 400), row):
            page.insert_text((x, 200 + 18 * i), cell, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


class TestLayoutAPI:
    def test_general_digital_pdf_layout(self, client):
        r = client.post("/api/extract", files={"file": ("n.pdf", _layout_pdf(), "application/pdf")},
                        data={"doc_type": "general"})
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["document_type"] == "GENERAL"
        assert j["exact_markdown"].startswith("## Water Supply Notice")
        assert re.search(r"^\| Location +\| Time +\| Capacity +\|$", j["exact_markdown"], re.M)
        assert j["stats"]["layout_type"] == "Tabular / Mixed" and j["stats"]["tables"] == 1
        assert {b["type"] for b in j["blocks"]} == {"heading", "paragraph", "table"}
        lp = j["layout_pages"][0]
        assert lp["boxes"] and all(0 <= v <= 1 for b in lp["boxes"] for pt in b["src_quad"] for v in pt)
        assert len(lp["blocks"]) == len(j["blocks"])

    def test_export_edited_markdown_to_native_tables(self, client):
        md = "## Edited Title\n\n| Item | Qty | Price |\n| --- | --- | --- |\n| Tea | 2 | 30.00 |\n| Milk | 1 | 25.00 |"
        r = client.post("/api/export/docx", json={"doc_type": "general", "exact_markdown": md})
        from docx import Document

        d = Document(io.BytesIO(r.content))
        assert any(t.cell(0, 0).text == "Item" and t.cell(2, 0).text == "Milk" for t in d.tables)
        assert any(p.style.name.startswith("Heading") and p.text == "Edited Title" for p in d.paragraphs)
        x = client.post("/api/export/xlsx", json={"doc_type": "general", "exact_markdown": md})
        with zipfile.ZipFile(io.BytesIO(x.content)) as z:
            assert any(n.startswith("xl/tables/") for n in z.namelist())

    def test_txt_uses_exact_plain_text_when_unedited(self, client):
        r = client.post("/api/export/txt", json={"doc_type": "general", "exact_markdown": "## T\n\nx",
                                                 "plain_text": "      T\n\nx    y"})
        assert r.text == "      T\n\nx    y\n"
        r2 = client.post("/api/export/txt", json={"doc_type": "general", "exact_markdown": "## T\n\nx"})
        assert r2.text == "T\n\nx\n"

    def test_general_txt_exporter_direct(self):
        assert to_txt("general", {"exact_markdown": "## Head\n\nBody"}, []) == b"Head\n\nBody\n"
