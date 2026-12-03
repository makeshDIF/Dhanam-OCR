"""In-memory XLSX / PDF / DOCX report generators (no temp files)."""

from __future__ import annotations

import io
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import re

from . import layout_reconstructor as lr
from .extractors import DOC_TYPE_LABELS, FIELD_LABELS, SCHEMAS, amount_to_number, count_words

COMPANY = "Dhanam Finance and Investment Pvt. Ltd."
PRODUCT = "Dhanam OCR"
NAVY = "0F172A"
EMERALD = "059669"
SLATE = "F8FAFC"

LOGO_PATH = Path(os.environ.get(
    "DHANAM_LOGO", Path(__file__).resolve().parent.parent / "frontend" / "dhanam_logo.jpeg"))


def _logo() -> Optional[Path]:
    """Brand logo path, or None if missing (reports still render without it)."""
    return LOGO_PATH if LOGO_PATH.is_file() else None

MIME = {
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain; charset=utf-8",
}

# Characters that are illegal in OOXML (python-docx / openpyxl raise on them).
_XML_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")
XLSX_CELL_LIMIT = 32_000  # Excel hard limit is 32,767 chars per cell


def _xml_safe(s: Optional[str]) -> str:
    return _XML_ILLEGAL.sub("", s or "")


def general_markdown(fields: dict) -> str:
    """Layout Markdown (operator-edited); legacy ``extracted_text`` accepted."""
    md = next((fields[k] for k in ("exact_markdown", "extracted_text") if fields.get(k) is not None), "")
    return _xml_safe(md).strip()


def general_blocks(fields: dict) -> list[dict]:
    return lr.parse_markdown(general_markdown(fields))


def general_plain(fields: dict) -> str:
    """Exact layout plain text when unedited, else derived from the edited Markdown."""
    plain = fields.get("plain_text")
    return _xml_safe(plain).strip("\n") if plain else lr.md_to_text(general_markdown(fields))


def _general_meta(fields: dict) -> list[tuple[str, str]]:
    text = general_plain(fields)
    lines = fields.get("line_count")
    if lines in (None, ""):
        lines = sum(1 for l in text.splitlines() if l.strip())
    blocks = general_blocks(fields)
    layout = fields.get("layout_type") or ("Tabular / Mixed" if any(b["type"] == "table" for b in blocks)
                                           else "—")
    n_tables = sum(1 for b in blocks if b["type"] == "table")
    return [("Lines / Words", f"{lines} lines · {count_words(text)} words"),
            ("Layout", f"{layout}" + (f" · {n_tables} table{'s' if n_tables != 1 else ''}" if n_tables else ""))]


def _set_text(cell, value) -> None:
    """Write a value as literal text (OCR'd '=SUM(...)' must never become a formula)."""
    cell.value = value
    if isinstance(value, str) and value.startswith("="):
        cell.data_type = "s"

# Excel custom format giving Indian digit grouping (12,50,000.00) with the ₹ sign.
INR_EXCEL_FORMAT = '[>=10000000]"₹"##\\,##\\,##\\,##0.00;[>=100000]"₹"##\\,##\\,##0.00;"₹"##,##0.00'


def ordered_rows(doc_type: str, fields: dict[str, Optional[str]]) -> list[tuple[str, str, str]]:
    """[(key, label, value)] in schema order, schema keys only."""
    keys = list(SCHEMAS[doc_type].model_fields)
    return [(k, FIELD_LABELS.get(k, k), _xml_safe((fields.get(k) or "").strip() if isinstance(fields.get(k), str)
             else ("" if fields.get(k) is None else str(fields.get(k))))) for k in keys]


def _meta(doc_type: str, source: Optional[str], validations: list[dict],
          extra: Optional[list[tuple[str, str]]] = None) -> list[tuple[str, str]]:
    checks = ", ".join(f"{'✓' if v.get('ok') else '✗'} {v.get('label')}" for v in validations if v.get("label"))
    meta = [
        ("Document Type", DOC_TYPE_LABELS.get(doc_type, doc_type)),
        ("Generated On", datetime.now().strftime("%d/%m/%Y %I:%M %p")),
    ]
    if source:
        meta.append(("Source File", source))
    if checks:
        meta.append(("Validation", checks))
    meta.extend(extra or [])
    meta.append(("Status", "Operator-verified extraction"))
    return meta


# --------------------------------------------------------------------------- #
# TXT
# --------------------------------------------------------------------------- #


def item_label(doc_type: str, i: int, n: int) -> str:
    return f"{'Cheque' if doc_type == 'cheque' else 'Document'} {i} of {n}"


def to_txt(doc_type: str, fields: dict, validations: list[dict], source: Optional[str] = None,
           items: Optional[list[dict]] = None) -> bytes:
    """Plain UTF-8 text. GENERAL mode: the page text itself, nothing else.
    KYC / finance: a simple 'Label: value' listing."""
    if doc_type == "general":
        body = general_plain(fields).rstrip()
        return ((body + "\n") if body else "").encode("utf-8")
    records = items if items and len(items) > 1 else [fields]
    out = [f"{PRODUCT} — {DOC_TYPE_LABELS.get(doc_type, doc_type)} Extraction", COMPANY, ""]
    extra = [("Items", str(len(records)))] if len(records) > 1 else None
    out += [f"{k}: {v}" for k, v in _meta(doc_type, source, validations if len(records) == 1 else [], extra)]
    for i, rec in enumerate(records, 1):
        out.append("")
        if len(records) > 1:
            out.append(f"=== {item_label(doc_type, i, len(records))} ===")
        out += [f"{label}: {value or '—'}" for _, label, value in ordered_rows(doc_type, rec)]
    return ("\n".join(out) + "\n").encode("utf-8")


# --------------------------------------------------------------------------- #
# XLSX (openpyxl)
# --------------------------------------------------------------------------- #


def to_xlsx(doc_type: str, fields: dict, validations: list[dict], source: Optional[str] = None,
            items: Optional[list[dict]] = None) -> bytes:
    if items and len(items) > 1:
        return _xlsx_multi(doc_type, items, source)
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    general = doc_type == "general"
    wb = Workbook()
    ws = wb.active
    ws.title = "Extraction Summary"
    thin = Side(style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    head_fill = PatternFill("solid", fgColor=NAVY)
    alt_fill = PatternFill("solid", fgColor=SLATE)

    ws["A1"] = f"{PRODUCT} — {DOC_TYPE_LABELS.get(doc_type, doc_type)} Extraction"
    ws["A1"].font = Font(bold=True, size=14, color=NAVY)
    ws["A2"] = COMPANY
    ws["A2"].font = Font(italic=True, color=EMERALD)
    r = 4
    for k, v in _meta(doc_type, source, validations, _general_meta(fields) if general else None):
        ws.cell(r, 1, k).font = Font(bold=True, color="475569")
        ws.cell(r, 2, v).alignment = Alignment(wrap_text=True, vertical="top")
        r += 1
    r += 1

    if general:
        _xlsx_general(wb, ws, r, fields, border, head_fill, alt_fill)
        logo = _logo()
        if logo:
            from openpyxl.drawing.image import Image as XLImage

            img = XLImage(str(logo))
            img.height, img.width = 64, int(64 * img.width / img.height)
            ws.add_image(img, "C1")
        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()

    rows = ordered_rows(doc_type, fields)
    for c, h in enumerate(("Field", "Value"), 1):
        cell = ws.cell(r, c, h)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = head_fill
        cell.border = border
        cell.alignment = Alignment(vertical="center")
    header_row = r
    for i, (key, label, value) in enumerate(rows):
        r += 1
        a = ws.cell(r, 1, label)
        num = amount_to_number(value) if key in ("sanction_or_total_amount", "amount_digits") else None
        b = ws.cell(r, 2)
        _set_text(b, num if num is not None else value)
        if num is not None:
            b.number_format = INR_EXCEL_FORMAT
            b.alignment = Alignment(horizontal="left")
        else:
            b.number_format = "@"  # keep IDs / account numbers as text (no sci notation)
            b.alignment = Alignment(wrap_text=True, vertical="top")
        a.font = Font(bold=True)
        for cell in (a, b):
            cell.border = border
            if i % 2:
                cell.fill = alt_fill
    ws.freeze_panes = ws.cell(header_row + 1, 1)
    logo = _logo()
    if logo:
        from openpyxl.drawing.image import Image as XLImage

        img = XLImage(str(logo))
        img.height, img.width = 64, int(64 * img.width / img.height)
        ws.add_image(img, "C1")

    # Sheet 2: one flat record (handy for bulk import into LOS / CRM)
    rec = wb.create_sheet("Record")
    for c, (key, label, value) in enumerate(rows, 1):
        hc = rec.cell(1, c, label)
        hc.font = Font(bold=True, color="FFFFFF")
        hc.fill = head_fill
        hc.border = border
        num = amount_to_number(value) if key in ("sanction_or_total_amount", "amount_digits") else None
        vc = rec.cell(2, c)
        _set_text(vc, num if num is not None else value)
        vc.number_format = INR_EXCEL_FORMAT if num is not None else "@"
        vc.border = border
    rec.freeze_panes = "A2"

    for sheet in (ws, rec):
        widths: dict[int, int] = {}
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value is None or (sheet is ws and cell.row <= 2):
                    continue
                v = cell.value
                text = (f"₹{v:,.2f}" if isinstance(v, (int, float)) else str(v))
                longest = max((len(x) for x in text.splitlines()), default=0)
                widths[cell.column] = max(widths.get(cell.column, 0), longest)
        for col, w in widths.items():
            sheet.column_dimensions[get_column_letter(col)].width = min(max(w + 3, 12), 70)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _xlsx_multi(doc_type: str, items: list[dict], source: Optional[str]) -> bytes:
    """Several documents of one type: side-by-side comparison + 'Records' (one row each)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    n = len(items)
    thin = Side(style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    head_fill = PatternFill("solid", fgColor=NAVY)
    alt_fill = PatternFill("solid", fgColor=SLATE)
    wb = Workbook()
    ws = wb.active
    ws.title = "Extraction Summary"
    ws["A1"] = f"{PRODUCT} — {DOC_TYPE_LABELS.get(doc_type, doc_type)} Extraction ({n} items)"
    ws["A1"].font = Font(bold=True, size=14, color=NAVY)
    ws["A2"] = COMPANY
    ws["A2"].font = Font(italic=True, color=EMERALD)
    r = 4
    for k, v in _meta(doc_type, source, [], [("Items", str(n))]):
        ws.cell(r, 1, k).font = Font(bold=True, color="475569")
        ws.cell(r, 2, v)
        r += 1
    r += 1
    heads = ["Field"] + [item_label(doc_type, i, n) for i in range(1, n + 1)]
    for c, h in enumerate(heads, 1):
        cell = ws.cell(r, c, h)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = head_fill
        cell.border = border
    ws.freeze_panes = ws.cell(r + 1, 2)
    keys = ordered_rows(doc_type, items[0])
    rows_by_item = [ordered_rows(doc_type, it) for it in items]
    for ki, (key, label, _) in enumerate(keys):
        r += 1
        a = ws.cell(r, 1, label)
        a.font = Font(bold=True)
        cells = [a]
        for ci, rows in enumerate(rows_by_item, 2):
            value = rows[ki][2]
            num = amount_to_number(value) if key in ("sanction_or_total_amount", "amount_digits") else None
            cell = ws.cell(r, ci)
            _set_text(cell, num if num is not None else value)
            cell.number_format = INR_EXCEL_FORMAT if num is not None else "@"
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cells.append(cell)
        for cell in cells:
            cell.border = border
            if ki % 2:
                cell.fill = alt_fill
    ws.column_dimensions["A"].width = 24
    for c in range(2, n + 2):
        ws.column_dimensions[get_column_letter(c)].width = 38

    rec = wb.create_sheet("Records")
    for c, (_, label, _) in enumerate(keys, 1):
        h = rec.cell(1, c, label)
        h.font = Font(bold=True, color="FFFFFF")
        h.fill = head_fill
        h.border = border
    for ri, rows in enumerate(rows_by_item, 2):
        for c, (key, _, value) in enumerate(rows, 1):
            num = amount_to_number(value) if key in ("sanction_or_total_amount", "amount_digits") else None
            cell = rec.cell(ri, c)
            _set_text(cell, num if num is not None else value)
            cell.number_format = INR_EXCEL_FORMAT if num is not None else "@"
            cell.border = border
    for c, (_, label, _) in enumerate(keys, 1):
        longest = max([len(label)] + [len(str(rows[c - 1][2] or "")) for rows in rows_by_item])
        rec.column_dimensions[get_column_letter(c)].width = min(max(longest + 3, 12), 60)
    rec.freeze_panes = "A2"
    logo = _logo()
    if logo:
        from openpyxl.drawing.image import Image as XLImage

        img = XLImage(str(logo))
        img.height, img.width = 64, int(64 * img.width / img.height)
        ws.add_image(img, get_column_letter(n + 3) + "1")
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _unique_headers(row: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for i, h in enumerate(row):
        h = (h or "").strip() or f"Column {i + 1}"
        n = seen.get(h.lower(), 0)
        seen[h.lower()] = n + 1
        out.append(h if n == 0 else f"{h} ({n + 1})")
    return out


def _xlsx_general(wb, ws, r: int, fields: dict, border, head_fill, alt_fill) -> None:
    """Page content in reading order on the summary sheet; every detected table
    also becomes a native Excel table (ListObject) on its own sheet."""
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.table import Table, TableStyleInfo

    for c, h in enumerate(("Block", "Content"), 1):
        cell = ws.cell(r, c, h)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = head_fill
        cell.border = border
    ws.freeze_panes = ws.cell(r + 1, 1)
    n_tables = 0
    for bi, b in enumerate(general_blocks(fields)):
        kind = b["type"]
        if kind == "table":
            n_tables += 1
            name = f"Table {n_tables}"
            rows = [[_xml_safe(c) for c in row] for row in b["rows"]]
            ts = wb.create_sheet(name[:31])
            headers = _unique_headers(rows[0])
            for c, h in enumerate(headers, 1):
                hc = ts.cell(1, c, h)
                hc.font = Font(bold=True, color="FFFFFF")
                hc.fill = head_fill
            for ri, row in enumerate(rows[1:], 2):
                for c, val in enumerate(row, 1):
                    cell = ts.cell(ri, c)
                    _set_text(cell, val)
                    cell.number_format = "@"
            last = get_column_letter(len(headers))
            ref = f"A1:{last}{max(2, len(rows))}"
            tab = Table(displayName=f"Table{n_tables}", ref=ref)
            tab.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
            ts.add_table(tab)
            for c in range(1, len(headers) + 1):
                width = max(len(str(ts.cell(rr, c).value or "")) for rr in range(1, len(rows) + 1))
                ts.column_dimensions[get_column_letter(c)].width = min(max(width + 4, 10), 60)
            ts.freeze_panes = "A2"
            label, content = name, f"→ native table on sheet '{name}' ({len(rows) - 1} rows × {len(headers)} columns)"
        elif kind == "heading":
            label, content = "Heading", b["text"]
        elif kind == "page_break":
            label, content = "Page break", "— next page —"
        else:
            label, content = "Paragraph", "\n".join(b["lines"])
        for start in range(0, max(len(content), 1), XLSX_CELL_LIMIT):
            r += 1
            a = ws.cell(r, 1, label)
            c2 = ws.cell(r, 2)
            _set_text(c2, content[start:start + XLSX_CELL_LIMIT])
            c2.number_format = "@"
            c2.alignment = Alignment(wrap_text=True, vertical="top")
            a.alignment = Alignment(vertical="top")
            a.font = Font(bold=True, color="475569")
            if kind == "heading":
                c2.font = Font(bold=True, size=12, color=NAVY)
            elif kind == "table":
                c2.font = Font(italic=True, color=EMERALD)
                c2.hyperlink = f"#'{label}'!A1"
            for cell in (a, c2):
                cell.border = border
                if bi % 2:
                    cell.fill = alt_fill
    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 100


# --------------------------------------------------------------------------- #
# PDF (reportlab)
# --------------------------------------------------------------------------- #

_FONT_CANDIDATES = [
    # DejaVu first: it has ₹ AND ✓/✗ (Noto Sans lacks the check marks).
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
    ("/usr/share/fonts/noto/NotoSans-Regular.ttf", "/usr/share/fonts/noto/NotoSans-Bold.ttf"),
    ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"),
]
_fonts: Optional[tuple[str, str, bool]] = None


def _pdf_fonts() -> tuple[str, str, bool]:
    """Register a Unicode TTF (for ₹ and ✓). Returns (regular, bold, unicode_ok)."""
    global _fonts
    if _fonts:
        return _fonts
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    custom = os.environ.get("DHANAM_PDF_FONT")
    cands = ([(custom, os.environ.get("DHANAM_PDF_FONT_BOLD", custom))] if custom else []) + _FONT_CANDIDATES
    for reg, bold in cands:
        if reg and os.path.exists(reg) and bold and os.path.exists(bold):
            try:
                pdfmetrics.registerFont(TTFont("DhanamSans", reg))
                pdfmetrics.registerFont(TTFont("DhanamSans-Bold", bold))
                _fonts = ("DhanamSans", "DhanamSans-Bold", True)
                return _fonts
            except Exception:  # noqa: BLE001
                continue
    _fonts = ("Helvetica", "Helvetica-Bold", False)
    return _fonts


def to_pdf(doc_type: str, fields: dict, validations: list[dict], source: Optional[str] = None,
           items: Optional[list[dict]] = None) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from xml.sax.saxutils import escape

    reg, bold, uni = _pdf_fonts()

    def safe(s: str) -> str:
        s = escape(s or "")
        if not uni:
            s = s.replace("₹", "Rs. ").replace("✓", "[OK]").replace("✗", "[X]").replace("—", "-")
        return s.replace("\n", "<br/>")

    navy, emerald, slate = (colors.HexColor("#" + c) for c in (NAVY, EMERALD, SLATE))
    st_body = ParagraphStyle("b", fontName=reg, fontSize=9.5, leading=13, alignment=TA_LEFT)
    st_label = ParagraphStyle("l", parent=st_body, fontName=bold, textColor=colors.HexColor("#334155"))
    st_head = ParagraphStyle("h", parent=st_body, fontName=bold, textColor=colors.white)
    st_meta = ParagraphStyle("m", parent=st_body, fontSize=8.5, textColor=colors.HexColor("#475569"))

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=34 * mm, bottomMargin=18 * mm,
                            title=f"{PRODUCT} Extraction Summary", author=COMPANY)

    def chrome(canvas, d):
        w, h = A4
        canvas.saveState()
        canvas.setFillColor(navy)
        canvas.rect(0, h - 26 * mm, w, 26 * mm, stroke=0, fill=1)
        canvas.setFillColor(emerald)
        canvas.rect(0, h - 27.5 * mm, w, 1.5 * mm, stroke=0, fill=1)
        text_x = 18 * mm
        logo = _logo()
        if logo:
            tile = 20 * mm
            canvas.setFillColor(colors.white)
            canvas.roundRect(18 * mm, h - 23 * mm, tile, tile, 2 * mm, stroke=0, fill=1)
            canvas.drawImage(str(logo), 18.75 * mm, h - 22.25 * mm, tile - 1.5 * mm, tile - 1.5 * mm,
                             preserveAspectRatio=True, anchor="c")
            text_x = 18 * mm + tile + 5 * mm
        canvas.setFillColor(colors.white)
        canvas.setFont(bold, 16)
        canvas.drawString(text_x, h - 12 * mm, PRODUCT)
        canvas.setFont(reg, 9)
        canvas.drawString(text_x, h - 18.5 * mm, COMPANY)
        canvas.drawRightString(w - 18 * mm, h - 12 * mm, "KYC & Financial Document Extraction Summary")
        canvas.drawRightString(w - 18 * mm, h - 18.5 * mm, f"Page {d.page}")
        from reportlab.pdfbase.pdfmetrics import stringWidth

        note = ("Confidential — generated locally by Dhanam OCR. Aadhaar numbers are "
                "masked per UIDAI guidelines unless explicitly disabled by the operator.")
        avail = w - 36 * mm
        size = min(7.5, 7.5 * avail / stringWidth(note, reg, 7.5))  # shrink to fit the margins
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.setFont(reg, size)
        canvas.drawString(18 * mm, 10 * mm, note)
        canvas.restoreState()

    general = doc_type == "general"
    story = []
    meta_rows = [[Paragraph(safe(k), st_label), Paragraph(safe(v), st_meta)]
                 for k, v in _meta(doc_type, source, validations, _general_meta(fields) if general else None)]
    mt = Table(meta_rows, colWidths=[38 * mm, None])
    mt.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story += [mt, Spacer(1, 6 * mm)]

    if general:
        from reportlab.platypus import HRFlowable, PageBreak

        def pre(t: str) -> str:
            """Escape + keep exact spacing (leading indents and runs of spaces)."""
            out = []
            for line in t.split("\n"):
                lead = len(line) - len(line.lstrip(" "))
                body = re.sub(r" {2,}", lambda m: " " + "&nbsp;" * (len(m.group()) - 1), safe(line.lstrip(" ")))
                out.append("&nbsp;" * lead + body)
            return "<br/>".join(out)

        st_h2 = ParagraphStyle("h2", parent=st_body, fontName=bold, fontSize=11.5, leading=15,
                               textColor=navy, spaceAfter=4)
        st_hd = ParagraphStyle("hd", parent=st_body, fontName=bold, fontSize=13.5, leading=18,
                               textColor=navy, spaceBefore=6, spaceAfter=5)
        st_text = ParagraphStyle("t", parent=st_body, fontSize=10.5, leading=15, spaceAfter=7)
        st_cell = ParagraphStyle("c", parent=st_body, fontSize=9.5, leading=12.5)
        st_cellh = ParagraphStyle("ch", parent=st_cell, fontName=bold, textColor=colors.white)
        story.append(Paragraph("Extracted Text", st_h2))
        story.append(HRFlowable(width="100%", thickness=1.2, color=emerald, spaceBefore=1, spaceAfter=0))
        story.append(Spacer(1, 4 * mm))
        avail = A4[0] - 36 * mm
        blocks = general_blocks(fields)
        for b in blocks or [{"type": "paragraph", "lines": ["(no text)"]}]:
            if b["type"] == "heading":
                story.append(Paragraph(safe(b["text"]), st_hd))
            elif b["type"] == "paragraph":
                story.append(Paragraph(pre("\n".join(b["lines"])), st_text))
            elif b["type"] == "page_break":
                story.append(PageBreak())
            elif b["type"] == "table":
                rows = b["rows"]
                ncol = len(rows[0])
                weights = [min(40, max(4, max(len(r[c]) for r in rows))) for c in range(ncol)]
                widths = [avail * w / sum(weights) for w in weights]
                data = [[Paragraph(safe(c), st_cellh if ri == 0 else st_cell) for c in r] for ri, r in enumerate(rows)]
                t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
                style = [("BACKGROUND", (0, 0), (-1, 0), navy),
                         ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                         ("VALIGN", (0, 0), (-1, -1), "TOP"),
                         ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
                style += [("BACKGROUND", (0, i), (-1, i), slate) for i in range(2, len(data), 2)]
                t.setStyle(TableStyle(style))
                story += [t, Spacer(1, 4 * mm)]
        doc.build(story, onFirstPage=chrome, onLaterPages=chrome)
        return buf.getvalue()

    from reportlab.platypus import KeepTogether

    records = items if items and len(items) > 1 else [fields]
    st_item = ParagraphStyle("it", parent=st_body, fontName=bold, fontSize=12, leading=16, textColor=navy,
                             spaceBefore=2, spaceAfter=4)
    for ri, rec in enumerate(records, 1):
        data = [[Paragraph("Field", st_head), Paragraph("Value", st_head)]]
        for _, label, value in ordered_rows(doc_type, rec):
            data.append([Paragraph(safe(label), st_label), Paragraph(safe(value or "—"), st_body)])
        t = Table(data, colWidths=[55 * mm, None], repeatRows=1)
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), navy),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ]
        for i in range(1, len(data)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), slate))
        t.setStyle(TableStyle(style))
        block = [Paragraph(safe(item_label(doc_type, ri, len(records))), st_item)] if len(records) > 1 else []
        story += [KeepTogether(block + [t]), Spacer(1, 6 * mm)]
    story += [Spacer(1, 4 * mm),
              Paragraph(safe("Verified by (operator): ______________________      Date: ____________"), st_meta)]
    doc.build(story, onFirstPage=chrome, onLaterPages=chrome)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# DOCX (python-docx)
# --------------------------------------------------------------------------- #


def to_docx(doc_type: str, fields: dict, validations: list[dict], source: Optional[str] = None,
            items: Optional[list[dict]] = None) -> bytes:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt, RGBColor

    def shade(cell, hex_color: str) -> None:
        tc_pr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), hex_color)
        tc_pr.append(shd)

    d = Document()
    normal = d.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    logo = _logo()
    if logo:
        d.add_picture(str(logo), width=Mm(24))
    title = d.add_paragraph()
    run = title.add_run(PRODUCT)
    run.bold = True
    run.font.size = Pt(22)
    run.font.color.rgb = RGBColor.from_string(NAVY)
    sub = d.add_paragraph()
    r2 = sub.add_run(f"{COMPANY}\n{DOC_TYPE_LABELS.get(doc_type, doc_type)} — Extraction Summary")
    r2.font.color.rgb = RGBColor.from_string(EMERALD)
    r2.font.size = Pt(11)

    general = doc_type == "general"
    meta = d.add_table(rows=0, cols=2)
    for k, v in _meta(doc_type, source, validations, _general_meta(fields) if general else None):
        cells = meta.add_row().cells
        cells[0].text = k
        cells[0].paragraphs[0].runs[0].bold = True
        cells[1].text = v
    d.add_paragraph()

    if general:
        h = d.add_paragraph()
        hr = h.add_run("Extracted Text")
        hr.bold = True
        hr.font.size = Pt(13)
        hr.font.color.rgb = RGBColor.from_string(NAVY)
        for b in general_blocks(fields) or [{"type": "paragraph", "lines": ["(no text)"]}]:
            if b["type"] == "heading":
                hp = d.add_heading(level=min(max(b.get("level", 2), 1), 4))
                hrun = hp.add_run(b["text"])
                hrun.font.color.rgb = RGBColor.from_string(NAVY)
            elif b["type"] == "page_break":
                d.add_page_break()
            elif b["type"] == "table":
                rows = b["rows"]
                t = d.add_table(rows=len(rows), cols=len(rows[0]))
                t.style = "Table Grid"
                for ri, row in enumerate(rows):
                    for ci, val in enumerate(row):
                        cell = t.cell(ri, ci)
                        cell.text = val
                        if ri == 0:
                            run = cell.paragraphs[0].runs[0] if cell.paragraphs[0].runs else cell.paragraphs[0].add_run("")
                            run.bold = True
                            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                            shade(cell, NAVY)
                        elif ri % 2 == 0:
                            shade(cell, SLATE)
                d.add_paragraph()
            else:
                p = d.add_paragraph()
                p.paragraph_format.space_after = Pt(8)
                lines = b["lines"]
                for i, line in enumerate(lines):
                    run = p.add_run(line)
                    run.font.size = Pt(11)
                    if i < len(lines) - 1:
                        run.add_break()  # exact line breaks from the page
        note = d.add_paragraph("Confidential — generated locally by Dhanam OCR.")
        note.runs[0].font.size = Pt(8)
        note.runs[0].font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        buf = io.BytesIO()
        d.save(buf)
        return buf.getvalue()

    records = items if items and len(items) > 1 else [fields]
    for ri, rec in enumerate(records, 1):
        if len(records) > 1:
            hp = d.add_heading(level=2)
            hrun = hp.add_run(item_label(doc_type, ri, len(records)))
            hrun.font.color.rgb = RGBColor.from_string(NAVY)
        rows = ordered_rows(doc_type, rec)
        table = d.add_table(rows=1, cols=2)
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        hdr = table.rows[0].cells
        for cell, text in zip(hdr, ("Field", "Value")):
            cell.text = text
            rr = cell.paragraphs[0].runs[0]
            rr.bold = True
            rr.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            shade(cell, NAVY)
        for i, (_, label, value) in enumerate(rows):
            cells = table.add_row().cells
            cells[0].text = label
            cells[0].paragraphs[0].runs[0].bold = True
            cells[1].text = value or "—"
            if i % 2:
                shade(cells[0], SLATE)
                shade(cells[1], SLATE)
        if len(records) > 1:
            d.add_paragraph()

    d.add_paragraph()
    foot = d.add_paragraph("Verified by (operator): ______________________      Date: ____________")
    foot.runs[0].font.size = Pt(9)
    note = d.add_paragraph("Confidential — generated locally by Dhanam OCR. Aadhaar numbers are masked per "
                           "UIDAI guidelines unless explicitly disabled by the operator.")
    note.runs[0].font.size = Pt(8)
    note.runs[0].font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


EXPORTERS = {"xlsx": to_xlsx, "pdf": to_pdf, "docx": to_docx, "txt": to_txt}
