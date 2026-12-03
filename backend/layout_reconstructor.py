"""Exact page layout reconstruction for GENERAL mode.

Turns OCR boxes (``[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]``, text, confidence) into a
structured page that keeps the photographed layout:

1. **Columns** - recursive XY-cut on whitespace gutters. A vertical gutter only
   counts as a text-column split when *both* sides look like prose columns
   (>= 3 lines, long lines that fill the column). Key-value forms and table
   columns therefore stay row-wise instead of being read column-by-column.
2. **Tables** - inside each column, runs of consecutive rows with 3+ separated
   cells that align with the same column intervals become Markdown tables.
3. **Lines** - boxes whose vertical extents overlap by > 50 % of their height
   share a baseline; they are joined left-to-right with proportional spaces
   (one space per average character width of gap).
4. **Blocks** - line pitch > max(1.6 x median line height, 1.3 x median pitch)
   starts a new paragraph with a blank line; a first-line indent starts a new
   paragraph without one (exactly like the page); lines taller than
   1.35 x median height become ``## headings``.

Also provides a tiny Markdown dialect parser shared by the exporters, so text
the operator edits in the UI round-trips into native DOCX / PDF / XLSX tables.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

HEADING_RATIO = 1.35
PARA_GAP_RATIO = 1.6
TABLE_MIN_COLS = 3

Quad = list[list[float]]


def _median(vals: Sequence[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if not n:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _weighted_median(pairs: Sequence[tuple[float, float]]) -> float:
    """Median of values weighted by (value, weight) pairs."""
    pairs = sorted(pairs)
    total = sum(w for _, w in pairs)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= total / 2:
            return v
    return 0.0


_ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")


def clean_fragment(text: str) -> str:
    """Cosmetic clean-up of ONE OCR box's text (never drops content)."""
    t = _ZERO_WIDTH.sub("", text or "").replace("\t", " ")
    t = re.sub(r"[ \u00a0]{2,}", " ", t).strip()
    t = re.sub(r" ([,.;:!?%)\]}])(?=\s|$)", r"\1", t)
    t = re.sub(r"([(\[{]) ", r"\1", t)
    return re.sub(r"(?<=[a-z])([,;])(?=[A-Za-z])", r"\1 ", t)  # 'bank,where' -> 'bank, where'


# --------------------------------------------------------------------------- #
# Geometry primitives
# --------------------------------------------------------------------------- #


@dataclass
class Item:
    """One OCR text box. y0/y1 are derived from the quad's side edges so a
    slightly rotated long line does not get an inflated height."""

    text: str
    conf: float
    quad: Quad
    x0: float
    x1: float
    yc: float
    h: float
    bbox: tuple[float, float, float, float]

    @property
    def y0(self) -> float:
        return self.yc - self.h / 2

    @property
    def y1(self) -> float:
        return self.yc + self.h / 2


def make_item(quad: Sequence[Sequence[float]], text: str, conf: float = 1.0) -> Optional[Item]:
    text = clean_fragment(text)
    if not text:
        return None
    pts = [(float(p[0]), float(p[1])) for p in quad][:4]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    if len(pts) == 4:
        h = (math.dist(pts[0], pts[3]) + math.dist(pts[1], pts[2])) / 2
    else:
        h = max(ys) - min(ys)
    h = max(h, 1.0)
    return Item(text=text, conf=float(conf), quad=[list(p) for p in pts], x0=min(xs), x1=max(xs),
                yc=sum(ys) / len(ys), h=h, bbox=(min(xs), min(ys), max(xs), max(ys)))


@dataclass
class Line:
    items: list[Item]

    def add(self, it: Item) -> None:
        self.items.append(it)

    @property
    def sorted_items(self) -> list[Item]:
        return sorted(self.items, key=lambda i: i.x0)

    @property
    def x0(self) -> float:
        return min(i.x0 for i in self.items)

    @property
    def x1(self) -> float:
        return max(i.x1 for i in self.items)

    @property
    def yc(self) -> float:
        return _median([i.yc for i in self.items])

    @property
    def h(self) -> float:
        return _median([i.h for i in self.items])

    @property
    def y0(self) -> float:
        return self.yc - self.h / 2

    @property
    def y1(self) -> float:
        return self.yc + self.h / 2

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (min(i.bbox[0] for i in self.items), min(i.bbox[1] for i in self.items),
                max(i.bbox[2] for i in self.items), max(i.bbox[3] for i in self.items))

    def text(self, char_w: float) -> str:
        """Left-to-right join with proportional spacing."""
        out = ""
        prev: Optional[Item] = None
        for it in self.sorted_items:
            if prev is not None:
                gap = it.x0 - prev.x1
                if gap < 0.1 * char_w and out[-1:].isalpha() and it.text[:1].isalpha():
                    pass  # split mid-word (e.g. digital-PDF font change) -> no space
                elif gap > char_w:
                    out += " " * max(1, min(round(gap / char_w), 60))
                else:
                    out += " "
            out += it.text
            prev = it
        return out


def group_into_lines(items: Iterable[Item]) -> list[Line]:
    """Same-baseline merge: vertical overlap > 50 % of the smaller height."""
    lines: list[Line] = []
    for it in sorted(items, key=lambda i: i.yc):
        target = None
        for ln in reversed(lines[-4:]):
            overlap = min(it.y1, ln.y1) - max(it.y0, ln.y0)
            if overlap > 0.5 * min(it.h, ln.h):
                target = ln
                break
        if target:
            target.add(it)
        else:
            lines.append(Line([it]))
    lines.sort(key=lambda l: l.yc)
    return lines


# --------------------------------------------------------------------------- #
# Column detection (recursive XY-cut with prose-column validation)
# --------------------------------------------------------------------------- #


@dataclass
class Region:
    items: list[Item]
    col_key: tuple
    col_left: float


def _gaps(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    iv = sorted(intervals)
    out = []
    end = iv[0][1]
    for a, b in iv[1:]:
        if a > end:
            out.append((end, a))
        end = max(end, b)
    return out


def _column_like(items: list[Item], char_w: float) -> bool:
    lines = group_into_lines(items)
    if len(lines) < 3:
        return False
    width = max(i.x1 for i in items) - min(i.x0 for i in items)
    if width <= 0:
        return False
    lens = [len(" ".join(i.text for i in ln.sorted_items)) for ln in lines]
    widths = [ln.x1 - ln.x0 for ln in lines]
    return _median(lens) >= 12 and _median(widths) >= 0.55 * width


def _vertical_split(items: list[Item], char_w: float, med_h: float):
    gutter_min = max(1.5 * char_w, 0.5 * med_h)
    gaps = [g for g in _gaps([(i.x0, i.x1) for i in items]) if g[1] - g[0] >= gutter_min]
    for g0, g1 in sorted(gaps, key=lambda g: g[0] - g[1]):  # widest gutter first
        left = [i for i in items if i.x1 <= g0]
        right = [i for i in items if i.x0 >= g1]
        if _column_like(left, char_w) and _column_like(right, char_w):
            return left, right
    return None


def _horizontal_split(items: list[Item]):
    gaps = _gaps([(i.y0, i.y1) for i in items])
    if not gaps:
        return None
    g0, g1 = max(gaps, key=lambda g: g[1] - g[0])
    cut = (g0 + g1) / 2
    top = [i for i in items if i.yc < cut]
    bottom = [i for i in items if i.yc >= cut]
    return (top, bottom) if top and bottom else None


def xy_cut(items: list[Item], char_w: float, med_h: float) -> tuple[list[Region], int]:
    """Leaves in reading order + number of column splits. Iterative (no recursion limit)."""
    if not items:
        return [], 0
    out: list[Region] = []
    splits = 0
    stack = [Region(items, (), min(i.x0 for i in items))]
    while stack:
        r = stack.pop()
        if len(r.items) <= 1:
            out.append(r)
            continue
        v = _vertical_split(r.items, char_w, med_h)
        if v:
            splits += 1
            left, right = v
            stack.append(Region(right, r.col_key + ((splits, 1),), min(i.x0 for i in right)))
            stack.append(Region(left, r.col_key + ((splits, 0),), min(i.x0 for i in left)))
            continue
        hs = _horizontal_split(r.items)
        if hs:
            top, bottom = hs
            stack.append(Region(bottom, r.col_key, r.col_left))
            stack.append(Region(top, r.col_key, r.col_left))
            continue
        out.append(r)
    return out, splits


# --------------------------------------------------------------------------- #
# Blocks
# --------------------------------------------------------------------------- #


@dataclass
class Block:
    type: str  # heading | paragraph | table
    bbox: tuple[float, float, float, float]
    lines: list[tuple[int, str]] = field(default_factory=list)  # (indent chars, text)
    rows: list[list[str]] = field(default_factory=list)  # table rows (first = header)
    gap_before: bool = True  # blank line before this block in plain text
    indent: int = 0  # table indent (chars)

    @property
    def n_lines(self) -> int:
        return len(self.rows) if self.type == "table" else len(self.lines)

    @property
    def text(self) -> str:
        if self.type == "table":
            return "\n".join(" | ".join(r) for r in self.rows)
        if self.type == "heading":
            return " ".join(t.strip() for _, t in self.lines)
        return "\n".join(t.strip() for _, t in self.lines)

    def plain(self) -> str:
        if self.type == "table":
            return table_to_text(self.rows, self.indent)
        return "\n".join((" " * ind + t).rstrip() for ind, t in self.lines)

    def markdown(self) -> str:
        if self.type == "heading":
            return "## " + _md_escape_inline(self.text)
        if self.type == "table":
            return table_to_markdown(self.rows)
        return "\n".join(_md_escape_line(t.strip()) for _, t in self.lines)


def _md_escape_line(s: str) -> str:
    # Keep OCR'd text from being read back as Markdown structure.
    if re.match(r"(#{1,6}\s|\||-{3,}\s*$|\*{3,}\s*$|_{3,}\s*$)", s):
        return "\\" + s
    return s


def _md_escape_inline(s: str) -> str:
    return s.replace("\n", " ").strip()


def _pad_rows(rows: list[list[str]]) -> tuple[list[list[str]], list[int]]:
    n = max((len(r) for r in rows), default=0)
    rows = [list(r) + [""] * (n - len(r)) for r in rows]
    widths = [max((len(r[c]) for r in rows), default=0) for c in range(n)]
    return rows, widths


def table_to_markdown(rows: list[list[str]]) -> str:
    rows, widths = _pad_rows([[c.replace("|", "\\|").replace("\n", " ") for c in r] for r in rows])
    if not rows:
        return ""
    widths = [max(3, w) for w in widths]
    fmt = lambda r: "| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |"  # noqa: E731
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    return "\n".join([fmt(rows[0]), sep] + [fmt(r) for r in rows[1:]])


def table_to_text(rows: list[list[str]], indent: int = 0) -> str:
    rows, widths = _pad_rows(rows)
    return "\n".join((" " * indent + "   ".join(c.ljust(w) for c, w in zip(r, widths))).rstrip() for r in rows)


@dataclass
class _Cell:
    x0: float
    x1: float
    text: str


def _cells(line: Line, char_w: float, med_h: float) -> list[_Cell]:
    min_gap = max(2.0 * char_w, 0.6 * med_h)
    cells: list[list[Item]] = []
    for it in line.sorted_items:
        if cells and it.x0 - cells[-1][-1].x1 < min_gap:
            cells[-1].append(it)
        else:
            cells.append([it])
    return [_Cell(c[0].x0, max(i.x1 for i in c), Line(c).text(char_w)) for c in cells]


def _overlaps(c: _Cell, col: list[float]) -> bool:
    return min(c.x1, col[1]) - max(c.x0, col[0]) > 0


def _aligned(cells: list[_Cell], cols: list[list[float]]) -> bool:
    hits = 0
    for c in cells:
        n = sum(_overlaps(c, col) for col in cols)
        if n > 1:  # spans several columns -> a paragraph line, not a table row
            return False
        hits += n
    return hits >= min(2, len(cells))


def _build_table(rows: list[list[_Cell]], conts: dict[int, list[_Cell]]) -> list[list[str]]:
    ivs = sorted([c.x0, c.x1] for r in rows for c in r)
    cols: list[list[float]] = []
    for a, b in ivs:
        if cols and a < cols[-1][1]:
            cols[-1][1] = max(cols[-1][1], b)
        else:
            cols.append([a, b])

    def col_of(c: _Cell) -> int:
        return max(range(len(cols)), key=lambda k: min(c.x1, cols[k][1]) - max(c.x0, cols[k][0]))

    out = []
    for ri, r in enumerate(rows):
        vals = [""] * len(cols)
        for c in r + conts.get(ri, []):
            k = col_of(c)
            vals[k] = f"{vals[k]} {c.text}".strip()
        out.append(vals)
    return out


def _segment_tables(lines: list[Line], char_w: float, med_h: float) -> list:
    """Split one column's lines into Line / ('table', rows, lines) segments."""
    cells = [_cells(l, char_w, med_h) for l in lines]
    out: list = []
    i = 0
    while i < len(lines):
        if len(cells[i]) >= TABLE_MIN_COLS and lines[i].h <= HEADING_RATIO * med_h:
            cols = [[c.x0, c.x1] for c in cells[i]]
            rows, conts, used = [cells[i]], {}, [lines[i]]
            n3 = 1
            j = i + 1
            while j < len(lines):
                ln, prev = lines[j], lines[j - 1]
                if ln.yc - prev.yc > 2.5 * med_h or ln.h > HEADING_RATIO * med_h:
                    break
                cj = cells[j]
                if len(cj) >= 2 and _aligned(cj, cols):
                    rows.append(cj)
                    cols += [[c.x0, c.x1] for c in cj if not any(_overlaps(c, col) for col in cols)]
                    for c in cj:
                        for col in cols:
                            if _overlaps(c, col):
                                col[0], col[1] = min(col[0], c.x0), max(col[1], c.x1)
                    n3 += len(cj) >= TABLE_MIN_COLS
                elif len(cj) == 1 and _aligned(cj, cols) and ln.y0 - prev.y1 < 0.35 * med_h:
                    conts.setdefault(len(rows) - 1, []).extend(cj)  # wrapped cell text
                else:
                    break
                used.append(ln)
                j += 1
            if n3 >= 2:
                table = _build_table(rows, conts)
                if table and len(table[0]) >= TABLE_MIN_COLS:
                    out.append(("table", table, used))
                    i = j
                    continue
        out.append(lines[i])
        i += 1
    return out


def _union(boxes: Iterable[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    b = list(boxes)
    return (min(x[0] for x in b), min(x[1] for x in b), max(x[2] for x in b), max(x[3] for x in b))


@dataclass
class PageLayout:
    width: float
    height: float
    blocks: list[Block]
    column_splits: int = 0

    @property
    def has_table(self) -> bool:
        return any(b.type == "table" for b in self.blocks)

    @property
    def n_lines(self) -> int:
        return sum(b.n_lines for b in self.blocks)

    @property
    def layout_type(self) -> str:
        if self.has_table:
            return "Tabular / Mixed"
        return "Multi-Column" if self.column_splits else "Single Column"

    def markdown(self) -> str:
        return "\n\n".join(b.markdown() for b in self.blocks if b.markdown().strip())

    def plain_text(self) -> str:
        out = ""
        for b in self.blocks:
            p = b.plain()
            if not p.strip():
                continue
            if out:
                out += "\n\n" if b.gap_before else "\n"
            out += p
        return out


def reconstruct_page(boxes: Iterable[tuple], width: float = 0, height: float = 0) -> PageLayout:
    """boxes: iterable of (quad, text, confidence) in page pixel coordinates."""
    items = [it for it in (make_item(q, t, c) for q, t, c in boxes) if it]
    if not items:
        return PageLayout(width, height, [])
    char_ws = [(i.x1 - i.x0) / len(i.text) for i in items if len(i.text) >= 2]
    med_item_h = _median([i.h for i in items])
    char_w = _median(char_ws) if char_ws else 0.5 * med_item_h
    char_w = max(char_w, 1e-3)

    leaves, splits = xy_cut(items, char_w, med_item_h)
    seq: list[tuple[Line, Region]] = []
    for leaf in leaves:
        for ln in group_into_lines(leaf.items):
            seq.append((ln, leaf))
    if not seq:
        return PageLayout(width, height, [])

    # Median line height H, weighted by characters so a big multi-line title on a
    # short page cannot drag H up to its own size (body text carries the weight).
    med_h = _weighted_median([(ln.h, len(ln.text(char_w).strip()) or 1) for ln, _ in seq]) or 1.0
    pitches = [b.yc - a.yc for (a, ra), (b, rb) in zip(seq, seq[1:]) if ra.col_key == rb.col_key and b.yc > a.yc]
    med_pitch = _median(pitches) if pitches else med_h * 1.3
    para_pitch = max(PARA_GAP_RATIO * med_h, 1.3 * med_pitch)

    # group consecutive leaves of the same column into runs
    runs: list[tuple[Region, list[Line]]] = []
    for ln, reg in seq:
        if runs and runs[-1][0].col_key == reg.col_key:
            runs[-1][1].append(ln)
        else:
            runs.append((reg, [ln]))

    blocks: list[Block] = []
    for reg, lines in runs:
        left = reg.col_left
        ind = lambda l: max(0, min(80, round((l.x0 - left) / char_w)))  # noqa: E731
        cur: Optional[Block] = None
        prev: Optional[Line] = None
        first_in_run = True
        for seg in _segment_tables(lines, char_w, med_h):
            if isinstance(seg, tuple):  # table
                _, rows, used = seg
                blocks.append(Block("table", _union(l.bbox for l in used), rows=rows, gap_before=True,
                                    indent=ind(used[0])))
                cur, prev, first_in_run = None, used[-1], False
                continue
            ln = seg
            text = ln.text(char_w)
            is_heading = ln.h > HEADING_RATIO * med_h and len(text) <= 160
            big_gap = first_in_run or prev is None or (ln.yc - prev.yc) > para_pitch
            indented = (prev is not None and not first_in_run and ind(ln) >= 2 and ind(prev) <= 1
                        and cur is not None and cur.type == "paragraph")
            kind = "heading" if is_heading else "paragraph"
            if kind == "heading" and cur is not None and cur.type == "heading" and prev is not None:
                # multi-line heading: judge spacing against the heading's own size
                big_gap = (ln.yc - prev.yc) > PARA_GAP_RATIO * max(ln.h, prev.h)
            if cur is not None and cur.type == kind and not big_gap and not indented:
                cur.lines.append((ind(ln), text))
                cur.bbox = _union([cur.bbox, ln.bbox])
            else:
                after_table = blocks and blocks[-1].type == "table" and not first_in_run
                cur = Block(kind, ln.bbox, lines=[(ind(ln), text)],
                            gap_before=bool(big_gap or after_table or kind == "heading"
                                            or (blocks and blocks[-1].type == "heading")))
                blocks.append(cur)
            prev, first_in_run = ln, False
    return PageLayout(width, height, blocks, splits)


def from_plain_lines(lines: Sequence[str]) -> PageLayout:
    """No geometry available: one paragraph, lines kept exactly."""
    clean = [clean_fragment(l) for l in lines]
    clean = [l for l in clean if l]
    if not clean:
        return PageLayout(0, 0, [])
    return PageLayout(0, 0, [Block("paragraph", (0, 0, 0, 0), lines=[(0, l) for l in clean])])


# --------------------------------------------------------------------------- #
# Multi-page payload
# --------------------------------------------------------------------------- #


@dataclass
class PageEntry:
    side: str  # document | front | back
    page: int  # 1-based
    layout: PageLayout
    width: float = 0
    height: float = 0
    boxes: list[dict] = field(default_factory=list)  # {quad, src_quad, text, confidence}
    block_src: list[Optional[Quad]] = field(default_factory=list)  # normalised source quads per block


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def build_payload(pages: list[PageEntry], mask: Callable[[str], str] = lambda s: s) -> dict:
    """GENERAL-mode response: exact_markdown, plain_text, blocks, stats, layout_pages."""
    md_parts, txt_parts, blocks, layout_pages = [], [], [], []
    for pe in pages:
        lay = pe.layout
        md, txt = lay.markdown(), lay.plain_text()
        if md.strip():
            md_parts.append(md)
            txt_parts.append(txt)
        lp_blocks = []
        for bi, b in enumerate(lay.blocks):
            nb = [round(b.bbox[0] / pe.width, 5), round(b.bbox[1] / pe.height, 5),
                  round(b.bbox[2] / pe.width, 5), round(b.bbox[3] / pe.height, 5)] if pe.width and pe.height else None
            entry = {"type": b.type, "text": mask(b.text), "bbox": nb, "side": pe.side, "page": pe.page}
            if b.type == "table":
                entry["rows"] = [[mask(c) for c in r] for r in b.rows]
            blocks.append(entry)
            x0, y0, x1, y1 = b.bbox
            lp_blocks.append({"type": b.type, "quad": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                              "src_quad": pe.block_src[bi] if bi < len(pe.block_src) else None})
        layout_pages.append({"side": pe.side, "page": pe.page, "width": pe.width, "height": pe.height,
                             "layout_type": lay.layout_type, "blocks": lp_blocks,
                             "boxes": [{**bx, "text": mask(bx.get("text", ""))} for bx in pe.boxes]})
    markdown = mask("\n\n---\n\n".join(md_parts))
    plain = mask("\n\n".join(txt_parts))
    types = {pe.layout.layout_type for pe in pages if pe.layout.blocks}
    layout_type = ("Tabular / Mixed" if "Tabular / Mixed" in types else
                   "Multi-Column" if "Multi-Column" in types else "Single Column")
    stats = {"pages": len(pages), "blocks": len(blocks), "lines": sum(pe.layout.n_lines for pe in pages),
             "words": count_words(plain), "layout_type": layout_type,
             "tables": sum(1 for b in blocks if b["type"] == "table")}
    return {"exact_markdown": markdown, "plain_text": plain, "blocks": blocks, "stats": stats,
            "layout_pages": layout_pages}


# --------------------------------------------------------------------------- #
# Markdown dialect (shared by exporters; mirrored in the frontend)
# --------------------------------------------------------------------------- #

_SEP_ROW = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?$")
_HR = re.compile(r"^(-{3,}|\*{3,}|_{3,})$")


def _unescape(s: str) -> str:
    return s[1:] if re.match(r"\\[#|\-*_]", s) else s


def _split_cells(row: str) -> list[str]:
    s = row.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", s)]


def parse_markdown(md: str) -> list[dict]:
    """-> [{'type': 'heading', 'text', 'level'} | {'type': 'paragraph', 'lines'} |
           {'type': 'table', 'rows'} | {'type': 'page_break'}]"""
    blocks: list[dict] = []
    para: list[str] = []
    table: list[list[str]] = []

    def flush():
        nonlocal para, table
        if para:
            blocks.append({"type": "paragraph", "lines": para})
        if table:
            n = max(len(r) for r in table)
            blocks.append({"type": "table", "rows": [r + [""] * (n - len(r)) for r in table]})
        para, table = [], []

    for raw in (md or "").replace("\r\n", "\n").split("\n"):
        st = raw.strip()
        if not st:
            flush()
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", st)
        if m:
            flush()
            blocks.append({"type": "heading", "level": len(m.group(1)), "text": m.group(2).strip()})
            continue
        if _HR.match(st):
            flush()
            blocks.append({"type": "page_break"})
            continue
        if st.startswith("|"):
            if para:
                blocks.append({"type": "paragraph", "lines": para})
                para = []
            if _SEP_ROW.match(st):
                continue
            table.append(_split_cells(st))
            continue
        if table:
            flush()
        para.append(_unescape(raw.rstrip()))
    flush()
    return blocks


def md_to_text(md: str) -> str:
    out = []
    for b in parse_markdown(md):
        if b["type"] == "heading":
            out.append(b["text"])
        elif b["type"] == "paragraph":
            out.append("\n".join(b["lines"]))
        elif b["type"] == "table":
            out.append(table_to_text(b["rows"]))
    return "\n\n".join(out)
