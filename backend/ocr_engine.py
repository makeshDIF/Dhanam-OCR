"""In-memory OCR pipeline: PyMuPDF (PDF) -> OpenCV preprocessing -> RapidOCR.

Nothing in this module touches the filesystem: uploads arrive as ``bytes`` and
are decoded with ``BytesIO`` / ``cv2.imdecode`` / ``pymupdf.open(stream=...)``.
"""

from __future__ import annotations

import io
import logging
import os
import re
import threading
import unicodedata
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageOps

from . import layout_reconstructor as lr

log = logging.getLogger("dhanam_ocr.ocr")

PDF_DPI = int(os.environ.get("DHANAM_PDF_DPI", "250"))
DIGITAL_TEXT_MIN_CHARS = 40
MAX_PDF_PAGES = int(os.environ.get("DHANAM_MAX_PDF_PAGES", "50"))
MAX_OCR_PAGES = int(os.environ.get("DHANAM_MAX_OCR_PAGES", "10"))
UPSCALE_BELOW = 1000
UPSCALE_TARGET = 1600
MAX_SIDE = 3000
GENERAL_UPSCALE_BELOW = 1200
GENERAL_UPSCALE_TARGET = 1800
CHEQUE_ZONED = os.environ.get("DHANAM_CHEQUE_ZONES", "1") != "0"  # zone-based cheque reading
CHEQUE_ANCHORED = os.environ.get("DHANAM_CHEQUE_ANCHORED", "1") != "0"  # label-anchored regions (else fixed zones)
CHEQUE_WHITEN_ABOVE = 215  # grey level above which cheque security tints are cleared
TARGET_GLYPH_PX = 28  # median letter height the recogniser reads best (measured)
MAX_UPSCALE = 2.5
GENERAL_MAX_SIDE = 4000

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
PDF_EXTS = {".pdf"}


class DocumentError(ValueError):
    """Raised for unreadable / unsupported uploads."""


@dataclass
class OCRLine:
    text: str
    confidence: float
    box: list[float]  # x0, y0, x1, y1


@dataclass
class PageResult:
    index: int
    source: str  # "digital-text" | "ocr"
    lines: list[OCRLine] = field(default_factory=list)
    width: int = 0
    height: int = 0
    layout: Optional["lr.PageLayout"] = None  # exact page layout (GENERAL mode / digital pages)
    boxes: list[dict] = field(default_factory=list)  # OCR boxes with processed + source quads
    block_src: list = field(default_factory=list)  # per-block normalised source quads
    cheque_items: list = field(default_factory=list)  # cheque mode: one {lines, hints, label} per leaf

    @property
    def text(self) -> str:
        return "\n".join(l.text for l in self.lines)


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #


def sniff_kind(data: bytes, filename: str = "") -> str:
    """Return 'pdf' or 'image' based on magic bytes (extension as a hint only)."""
    head = data[:16]
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"\xff\xd8\xff") or head.startswith(b"\x89PNG") or (head[:4] == b"RIFF" and head[8:12] == b"WEBP"):
        return "image"
    ext = os.path.splitext(filename.lower())[1]
    raise DocumentError(f"Unsupported or corrupt file{(' (' + ext + ')') if ext else ''}. "
                        "Upload JPG, PNG, WEBP or PDF.")


def decode_image(data: bytes) -> np.ndarray:
    """Decode bytes to a BGR ndarray, honouring EXIF orientation of phone photos."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
            arr = np.asarray(im)
    except Exception as exc:  # noqa: BLE001
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            raise DocumentError("Could not decode image.") from exc
        return arr
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def rotate(img: np.ndarray, degrees: int) -> np.ndarray:
    d = int(degrees or 0) % 360
    if d == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if d == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if d == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def pdf_page_count(data: bytes) -> int:
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return doc.page_count


def render_pdf_page(doc: "pymupdf.Document", index: int, dpi: int = PDF_DPI) -> np.ndarray:
    page = doc[index]
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    png = pix.tobytes("png")  # in-memory PNG
    arr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise DocumentError(f"Could not render PDF page {index + 1}.")
    return arr


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #


def estimate_skew(gray: np.ndarray) -> float:
    """Median angle (degrees) of near-horizontal text/edge lines; 0 if unsure."""
    h, w = gray.shape[:2]
    scale = 1000 / max(h, w) if max(h, w) > 1000 else 1.0
    small = cv2.resize(gray, None, fx=scale, fy=scale) if scale != 1.0 else gray
    edges = cv2.Canny(small, 50, 150, apertureSize=3)
    min_len = max(small.shape[1] // 8, 40)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=80, minLineLength=min_len, maxLineGap=10)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in np.asarray(lines, dtype=np.float64).reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) < 15:
            angles.append(a)
    if len(angles) < 3:
        return 0.0
    return float(np.median(angles))


def deskew(img: np.ndarray, gray: Optional[np.ndarray] = None) -> tuple[np.ndarray, float]:
    gray = gray if gray is not None else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    angle = estimate_skew(gray)
    if abs(angle) < 0.5 or abs(angle) > 15:
        return img, 0.0
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, angle


def preprocess(img: np.ndarray, enhance: bool = False) -> tuple[np.ndarray, dict]:
    """Upscale low-res captures, deskew, denoise and (optionally) CLAHE-enhance."""
    info: dict = {"original_size": [int(img.shape[1]), int(img.shape[0])]}
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side < UPSCALE_BELOW:
        f = UPSCALE_TARGET / long_side
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        info["upscaled"] = round(f, 2)
    elif long_side > MAX_SIDE:
        f = MAX_SIDE / long_side
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        info["downscaled"] = round(f, 2)

    img, angle = deskew(img)
    info["deskew_deg"] = round(angle, 2)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)
    if enhance:
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        info["clahe"] = True
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    info["processed_size"] = [int(out.shape[1]), int(out.shape[0])]
    return out, info


def _deskew_matrix(img: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Deskew like :func:`deskew` but also return the 3x3 transform applied."""
    angle = estimate_skew(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if abs(angle) < 0.5 or abs(angle) > 15:
        return img, 0.0, np.eye(3)
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, angle, np.vstack([m, [0, 0, 1]])


def _scale_matrix(f: float) -> np.ndarray:
    return np.array([[f, 0, 0], [0, f, 0], [0, 0, 1]], dtype=np.float64)


def order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def _edge_angles_ok(q: np.ndarray) -> bool:
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        if not 45 <= np.degrees(np.arccos(np.clip(cosang, -1, 1))) <= 135:
            return False
    return True


def _axis_aligned(q: np.ndarray, tol_deg: float = 2.0) -> bool:
    for i in range(4):
        dx, dy = q[(i + 1) % 4] - q[i]
        ang = abs(np.degrees(np.arctan2(dy, dx))) % 90
        if min(ang, 90 - ang) > tol_deg:
            return False
    return True


def find_page_quad(img: np.ndarray) -> tuple[Optional[np.ndarray], str]:
    """Largest convex 4-point contour covering > 35 % of the frame (Canny + approxPolyDP).

    Rejected when it is already an axis-aligned rectangle (nothing to flatten) or
    when lots of edge detail lies outside it (a drawn frame / table border on a
    scan, not the paper edge) so warping can never crop real content.
    """
    h, w = img.shape[:2]
    s = 1000 / max(h, w) if max(h, w) > 1000 else 1.0
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1.0 else img
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    closed = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = small.shape[0] * small.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        if cv2.contourArea(approx) < 0.35 * frame_area:
            break  # sorted by area: nothing larger follows
        q = order_quad(approx.reshape(4, 2))
        if not _edge_angles_ok(q):
            continue
        if _axis_aligned(q):
            return None, "page already rectangular"
        mask = np.zeros(edges.shape, np.uint8)
        cv2.fillConvexPoly(mask, q.astype(np.int32), 255)
        mask = cv2.erode(mask, np.ones((9, 9), np.uint8))  # ignore the paper edge itself
        outside = cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=2) == 0
        inside_d = edges[mask > 0].mean() if (mask > 0).any() else 0.0
        outside_d = edges[outside].mean() if outside.any() else 0.0
        if inside_d and outside_d > 0.6 * inside_d:
            return None, "content outside boundary"
        return q / s, "found"
    return None, "no page boundary found"


def warp_page(img: np.ndarray, quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tl, tr, br, bl = quad
    w = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    h = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    out = cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, m.astype(np.float64)


def remove_shadows(gray: np.ndarray) -> np.ndarray:
    """Divide by a text-free background estimate (dilate removes strokes, median smooths)."""
    k = max(7, (max(gray.shape) // 150) | 1)
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((k, k), np.uint8)), min(255, (k * 3) | 1))
    return cv2.divide(gray, bg, scale=255)


def whiten_background(flat: np.ndarray, above: int = 215) -> np.ndarray:
    """Contrast-normalise so faint tints become pure white while ink stays dark.

    Indian CTS-2010 cheques carry light grey/blue pantograph security patterns
    and a VOID mark; after shadow flattening they sit in the light end of the
    range. Linear stretch from the 1st percentile (ink) to ``above`` (tint): the
    tint clips to 255 and the printed text and MICR ink gain contrast.
    """
    lo = float(np.percentile(flat, 1))
    if above - lo < 20:
        return flat
    out = (flat.astype(np.float32) - lo) * (255.0 / (above - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


def cheque_preprocess(img: np.ndarray) -> tuple[np.ndarray, dict, np.ndarray]:
    """Bank-cheque pipeline: perspective crop of the leaf (or deskew), shadow
    removal, security-background whitening, glyph-height scaling, unsharp."""
    return exact_page_preprocess(img, whiten_above=CHEQUE_WHITEN_ABOVE, mode="cheque")


def estimate_glyph_height(flat: np.ndarray) -> Optional[float]:
    """Median height (px) of letter-like connected components; None if unsure."""
    _, bw = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n < 2:
        return None
    w, h, area = stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT], stats[1:, cv2.CC_STAT_AREA]
    keep = (h >= 6) & (h <= flat.shape[0] * 0.1) & (w <= 3 * h) & (h <= 4 * w) & (area >= 12)
    return float(np.median(h[keep])) if keep.sum() >= 20 else None


def exact_page_preprocess(img: np.ndarray, whiten_above: Optional[int] = None,
                          mode: str = "general") -> tuple[np.ndarray, dict, np.ndarray]:
    """GENERAL-mode page pipeline. Returns (processed BGR image, info, T).

    ``T`` (3x3) maps source-image pixels -> processed-image pixels, so OCR boxes
    can be projected back onto the original photo for the bounding-box overlay.

    1. Cap huge photos at 3000 px.
    2. Page boundary (Canny + approxPolyDP, > 35 % of frame) -> perspective warp;
       otherwise fall back to the conservative deskew.
    3. Shadow removal: gray / (dilated + median-blurred background) * 255.
    4. Upscale so letters are ~28 px tall (measured glyph height; >= 1200 px long side).
    5. Mild unsharp mask so small fonts stay crisp.
    """
    info: dict = {"mode": mode, "pipeline": "exact-page" if mode == "general" else f"{mode}-page",
                  "original_size": [int(img.shape[1]), int(img.shape[0])]}
    T = np.eye(3)
    long_side = max(img.shape[:2])
    if long_side > MAX_SIDE:
        f = MAX_SIDE / long_side
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        T = _scale_matrix(f) @ T
        info["downscaled"] = round(f, 3)

    quad, reason = find_page_quad(img)
    if quad is not None:
        img, m = warp_page(img, quad)
        T = m @ T
        info["perspective"] = "corrected"
    else:
        info["perspective"] = f"unchanged ({reason})"
        img, angle, m = _deskew_matrix(img)
        T = m @ T
        info["deskew_deg"] = round(angle, 2)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flat = remove_shadows(gray)
    info["shadow_removed"] = True
    if whiten_above:
        flat = whiten_background(flat, whiten_above)
        info["background_whitened"] = whiten_above

    # Scale so letters are ~TARGET_GLYPH_PX tall (what the recogniser reads best;
    # measured: notice photo 71 % -> 91 % word recall). Fallback: the 1200 px rule.
    long_side = max(flat.shape[:2])
    f = GENERAL_UPSCALE_TARGET / long_side if long_side < GENERAL_UPSCALE_BELOW else 1.0
    glyph = estimate_glyph_height(flat)
    if glyph:
        info["glyph_px"] = round(glyph, 1)
        f = max(f, TARGET_GLYPH_PX / glyph)
    f = min(f, MAX_UPSCALE, GENERAL_MAX_SIDE / long_side)
    sigma = 1.0
    if f > 1.05:
        flat = cv2.resize(flat, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        T = _scale_matrix(f) @ T
        info["upscaled"] = round(f, 2)
        sigma = max(1.0, f)
    blur = cv2.GaussianBlur(flat, (0, 0), sigma)
    sharp = cv2.addWeighted(flat, 1.5, blur, -0.5, 0)
    info["unsharp"] = True
    out = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
    info["processed_size"] = [int(out.shape[1]), int(out.shape[0])]
    return out, info, T


def project_to_source(points, T: np.ndarray, src_w: int, src_h: int) -> list[list[float]]:
    """Processed-image points -> normalised (0..1) source-image points."""
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    src = cv2.perspectiveTransform(arr, np.linalg.inv(T)).reshape(-1, 2)
    return [[round(float(x) / src_w, 5), round(float(y) / src_h, 5)] for x, y in src]


# --------------------------------------------------------------------------- #
# RapidOCR
# --------------------------------------------------------------------------- #

_engine = None
_engine_lock = threading.Lock()


def get_engine():
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                from rapidocr_onnxruntime import RapidOCR

                threads = int(os.environ.get("OMP_NUM_THREADS", "4"))
                try:
                    _engine = RapidOCR(intra_op_num_threads=threads, inter_op_num_threads=1)
                except TypeError:
                    _engine = RapidOCR()
                log.info("RapidOCR engine loaded (threads=%s)", threads)
    return _engine


SEGMENT_SEP = "   "  # marks a wide horizontal gap inside one visual line (separate columns)


def group_lines(boxes: list[tuple[list[list[float]], str, float]], wide_gap: bool = False) -> list[OCRLine]:
    """Merge word boxes into visual lines sorted top-to-bottom, left-to-right.

    ``wide_gap``: boxes separated by more than 1.5x the line height are joined
    with :data:`SEGMENT_SEP` instead of one space, so columns printed on the same
    row (e.g. a cheque's branch address and its 'VALID FOR THREE MONTHS' text)
    stay separable.
    """
    items = []
    for quad, text, conf in boxes:
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        items.append({"x0": x0, "x1": x1, "y0": y0, "y1": y1, "yc": (y0 + y1) / 2,
                      "h": max(y1 - y0, 1), "text": text.strip(), "conf": float(conf)})
    items = [i for i in items if i["text"]]
    items.sort(key=lambda i: (i["yc"], i["x0"]))

    rows: list[list[dict]] = []
    for it in items:
        placed = False
        for row in reversed(rows[-3:]):
            ryc = sum(r["yc"] for r in row) / len(row)
            rh = sum(r["h"] for r in row) / len(row)
            if abs(it["yc"] - ryc) < 0.5 * min(it["h"], rh):
                row.append(it)
                placed = True
                break
        if not placed:
            rows.append([it])

    out: list[OCRLine] = []
    for row in rows:
        row.sort(key=lambda r: r["x0"])
        out.append(OCRLine(
            text=_join_row(row, wide_gap),
            confidence=sum(r["conf"] for r in row) / len(row),
            box=[min(r["x0"] for r in row), min(r["y0"] for r in row),
                 max(r["x1"] for r in row), max(r["y1"] for r in row)],
        ))
    out.sort(key=lambda l: (l.box[1] + l.box[3]) / 2)
    return out


_LONG_RUN = re.compile(r"\S{6,}")  # e.g. "MAKESHK" -> "MAKESH K"


def word_gap_cuts(img: np.ndarray, quad, gap_ratio: float = 0.33) -> list[float]:
    """x positions (image coords) of word-sized blank gaps inside one text line.

    Column ink profile of the line crop: a run of empty columns wider than
    ~1/3 of the letter height is a word gap (letter gaps are far narrower).
    """
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    x0, x1 = max(0, int(min(xs))), min(img.shape[1], int(max(xs)) + 1)
    y0, y1 = max(0, int(min(ys))), min(img.shape[0], int(max(ys)) + 1)
    if x1 - x0 < 10 or y1 - y0 < 6:
        return []
    crop = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, bw = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    rows = np.where(bw.sum(axis=1) > 0.02 * bw.shape[1])[0]
    if rows.size < 4:
        return []
    band = bw[rows[0]:rows[-1] + 1]
    th = band.shape[0]  # letter height
    ink = band.sum(axis=0) >= max(1, round(0.04 * th))
    cols = np.where(ink)[0]
    if cols.size == 0:
        return []
    cuts, run_start = [], None
    for c in range(cols[0], cols[-1] + 1):  # interior gaps only
        if not ink[c]:
            run_start = c if run_start is None else run_start
        elif run_start is not None:
            if c - run_start >= gap_ratio * th:
                cuts.append(x0 + (run_start + c) / 2)
            run_start = None
    return cuts


def respace_line(img: np.ndarray, quad, text: str, char_boxes, chars, gap_ratio: float = 0.33) -> str:
    """Re-insert word spaces the recogniser dropped (e.g. 'APPLICANTNAME').

    Letters are never changed: a space is only added between the two characters
    whose positions straddle a real blank gap in the pixels.
    """
    if not _LONG_RUN.search(text) or not chars or len(chars) != len(char_boxes):
        return text
    if "".join(chars).replace(" ", "") != text.replace(" ", ""):
        return text
    cuts = word_gap_cuts(img, quad, gap_ratio)
    if not cuts:
        return text
    centers = [sum(p[0] for p in b) / len(b) for b in char_boxes]
    seq = [(ch, cx) for ch, cx in zip(chars, centers) if ch != " "]
    breaks = {i for i in range(len(seq) - 1) for cut in cuts if seq[i][1] < cut < seq[i + 1][1]}
    # keep the recogniser's own spaces as well
    k = 0
    for ch in text:
        if ch == " " and k:
            breaks.add(k - 1)
        elif ch != " ":
            k += 1
    return "".join(ch + (" " if i in breaks else "") for i, (ch, _) in enumerate(seq)).strip()


def run_ocr_raw(img: np.ndarray, gap_ratio: float = 0.33) -> list[tuple[list[list[float]], str, float]]:
    """RapidOCR boxes as ([[x1,y1],[x2,y2],[x3,y3],[x4,y4]], text, confidence).

    Lines whose word spaces were dropped by the recogniser are re-spaced from the
    pixel gaps (see :func:`respace_line`).
    """
    engine = get_engine()
    with _engine_lock:  # onnxruntime session is shared; serialise calls
        # use_cls: per-line 0/180 deg angle classifier (upside-down text lines)
        result, _ = engine(img, use_cls=True, return_word_box=True)
    out = []
    for r in result or []:
        q, t, c = r[0], str(r[1]), float(r[2])
        if len(r) >= 5 and _LONG_RUN.search(t):
            t = respace_line(img, q, t, r[3], r[4], gap_ratio)
        out.append(([[float(x), float(y)] for x, y in q], t, c))
    return out


def _join_row(row: list[dict], wide_gap: bool) -> str:
    if not wide_gap:
        return " ".join(r["text"] for r in row)
    h = sorted(r["h"] for r in row)[len(row) // 2]
    out = row[0]["text"]
    for prev, cur in zip(row, row[1:]):
        out += (SEGMENT_SEP if cur["x0"] - prev["x1"] > 1.5 * h else " ") + cur["text"]
    return out


def run_ocr(img: np.ndarray, wide_gap: bool = False) -> list[OCRLine]:
    return group_lines(run_ocr_raw(img), wide_gap)


# --------------------------------------------------------------------------- #
# Bank cheques: MICR band + diagonal 'CANCELLED'
# --------------------------------------------------------------------------- #

_MICR_ZERO = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0"})


def _micr_variants(run: str):
    """A digit run plus versions without a stray leading/trailing '1' - OCR often
    reads the E-13B on-us / transit symbols (⑈ ⑆) as '1'."""
    yield run
    if run.startswith("1"):
        yield run[1:]
    if run.endswith("1"):
        yield run[:-1]
    if len(run) > 2 and run.startswith("1") and run.endswith("1"):
        yield run[1:-1]


def parse_micr_band(text: str) -> Optional[dict]:
    """Split a cheque's bottom MICR band into its digit groups.

    Indian CTS-2010 layout:  ⑈cheque no (6)⑈  MICR (9)⑆  base no (6)⑈  txn code (2)
    MICR = city (3) + bank (3) + branch (3). Symbols are read by OCR as
    punctuation / letters (group separators) or as a stray '1' (handled).
    Returns {'cheque_number', 'micr_code', 'base_number', 'transaction_code'} or None.
    """
    if re.search(r"[A-Za-z]{3,}", text or ""):
        return None  # words ('NRE SAVINGS A/c No 520101234567890'): a printed line, not the MICR band
    t = (text or "").translate(_MICR_ZERO)
    # a lone '1' between groups is a split E-13B symbol, never a MICR group
    runs = [r for r in re.findall(r"\d+", t) if r != "1"]
    if sum(len(r) for r in runs) < 9:
        return None

    def tail(rest: list[str]) -> dict:
        base = next((v for r in rest[:1] for v in _micr_variants(r) if len(v) == 6), None)
        txn = next((v for r in rest[1:2] if base for v in _micr_variants(r) if len(v) == 2), None)
        return {"base_number": base, "transaction_code": txn}

    # 1) separate groups: 6-digit cheque no. immediately followed by the 9-digit MICR
    for i in range(len(runs) - 1):
        for a in _micr_variants(runs[i]):
            if len(a) != 6:
                continue
            for b in _micr_variants(runs[i + 1]):
                if len(b) == 9 and b[0] != "0":
                    return {"cheque_number": a, "micr_code": b, **tail(runs[i + 2:])}
    # 2) merged groups: 6+9(+6)(+2) read as one run
    for i, r in enumerate(runs):
        for v in _micr_variants(r):
            if len(v) in (15, 21, 23) and v[6] != "0":
                return {"cheque_number": v[:6], "micr_code": v[6:15],
                        "base_number": v[15:21] or None, "transaction_code": v[21:23] or None}
    # 3) MICR alone (cheque number unreadable)
    for i, r in enumerate(runs):
        for v in _micr_variants(r):
            if len(v) == 9 and v[0] != "0":
                return {"cheque_number": None, "micr_code": v, **tail(runs[i + 1:])}
    return None


def find_micr_band(lines: list[str]) -> tuple[Optional[dict], int]:
    """Parse the bottom-most line that holds a MICR band -> (parts, line index)."""
    for i in range(len(lines) - 1, max(-1, len(lines) - 4), -1):
        digits = sum(c.isdigit() for c in lines[i].translate(_MICR_ZERO))
        if digits >= 15 or (digits >= 9 and i == len(lines) - 1):
            parsed = parse_micr_band(lines[i])
            if parsed:
                return parsed, i
    return None, -1


def find_diagonal_text(img: np.ndarray, needle: str = "CANCEL", angles=(25, -25)) -> Optional[str]:
    """OCR the image rotated by +/-angle to catch text written across it at a slant
    (e.g. 'CANCELLED' on a cancelled cheque), which upright OCR cannot read."""
    return find_diagonal_texts(img, (needle,), angles).get(needle)


def find_diagonal_texts(img: np.ndarray, needles=("CANCEL", "PAYEE"), angles=(25, -25)) -> dict[str, str]:
    """{needle: text read} for each needle found in a +/-angle rotated OCR pass."""
    found: dict[str, str] = {}
    h, w = img.shape[:2]
    for ang in angles:
        if len(found) == len(needles):
            break
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        cos, sin = abs(m[0, 0]), abs(m[0, 1])
        nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
        m[0, 2] += nw / 2 - w / 2
        m[1, 2] += nh / 2 - h / 2
        rot = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        for _, text, _ in run_ocr_raw(rot):
            compact = re.sub(r"[^A-Z]", "", text.upper())
            for nd in needles:
                if nd not in found and nd in compact:
                    found[nd] = text
    return found


# ---- multi-leaf splitting -------------------------------------------------

def find_cheque_quads(img: np.ndarray) -> list[np.ndarray]:
    """Separate cheque leaves in one photo: convex 4-point contours, each > 6 % of
    the frame with a cheque-like aspect (CTS-2010 leaf is 202 x 92 mm ~ 2.2:1)."""
    h, w = img.shape[:2]
    s = 1000 / max(h, w) if max(h, w) > 1000 else 1.0
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1.0 else img
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    closed = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame = small.shape[0] * small.shape[1]
    quads: list[np.ndarray] = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
        if cv2.contourArea(c) < 0.06 * frame:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(approx)
        if min(rw, rh) == 0 or not 1.7 <= max(rw, rh) / min(rw, rh) <= 3.2:
            continue
        q = order_quad(approx.reshape(4, 2))
        if not _edge_angles_ok(q):
            continue
        x0, y0 = q.min(axis=0)
        x1, y1 = q.max(axis=0)
        if any(min(x1, b[2]) > max(x0, b[0]) and min(y1, b[3]) > max(y0, b[1]) for b in
               [(*p.min(axis=0), *p.max(axis=0)) for p in quads]):
            continue  # overlaps a larger leaf already taken
        quads.append(q)
    quads = [q / s for q in quads]
    return sorted(quads, key=lambda q: (round(q[:, 1].mean() / (h * 0.15)), q[:, 0].mean()))


def split_cheque_leaves(img: np.ndarray) -> list[np.ndarray]:
    """Crop each cheque leaf when a photo holds several; otherwise the image itself."""
    quads = find_cheque_quads(img)
    if len(quads) < 2:
        return [img]
    return [warp_page(img, q)[0] for q in quads]


def split_lines_by_micr(lines: list) -> list[list]:
    """Leaves scanned touching each other (no outline between them): every leaf ends
    with its own MICR band, so cut the line list after each full band."""
    texts = [getattr(l, "text", l) for l in lines]
    bands = [i for i, t in enumerate(texts) if sum(c.isdigit() for c in t.translate(_MICR_ZERO)) >= 15
             and parse_micr_band(t) and parse_micr_band(t).get("cheque_number")]
    if len(bands) < 2:
        return [lines]
    groups, start = [], 0
    for b in bands:
        groups.append(lines[start:b + 1])
        start = b + 1
    if start < len(lines):
        groups[-1] = groups[-1] + lines[start:]
    return [g for g in groups if len(g) >= 3] or [lines]


# ---- orientation ------------------------------------------------------------

def _box_wh(q) -> tuple[float, float]:
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return max(xs) - min(xs), max(ys) - min(ys)


def orientation_score(raw: list) -> float:
    """Higher = more confidently read horizontal text, MICR band at the bottom."""
    score = 0.0
    for q, t, c in raw:
        w, h = _box_wh(q)
        if w >= h:
            score += c * len(re.sub(r"[^A-Za-z0-9]", "", t))
    texts = [l.text for l in group_lines(raw)]
    band, idx = find_micr_band(texts)
    if band and idx >= len(texts) - 3:
        score += 100
    if _layout_inverted(texts) is False:
        score += 50  # 'Pay' / 'Rupees' above 'Please sign above', as printed
    return score


def _digit_heavy(t: str) -> bool:
    return sum(c.isdigit() for c in t) >= 12 and len(re.findall(r"[A-Za-z]{3,}", t)) == 0


def _layout_inverted(texts: list[str]) -> Optional[bool]:
    """True if the cheque's printed order is upside down, False if upright, None if unknown.

    RapidOCR's angle classifier flips each text LINE, so an upside-down photo still
    reads word-by-word - but the lines come out in reverse order: 'Please sign
    above' before 'Pay', and the digit-only MICR band at the top.
    """
    sign = next((i for i, t in enumerate(texts) if re.search(r"sign\s*above", t, re.I)), -1)
    pay = next((i for i, t in enumerate(texts) if re.search(r"\bpay\b|\brupees\b", t, re.I)), -1)
    if sign >= 0 and pay >= 0:
        return sign < pay
    if len(texts) >= 4:
        if any(_digit_heavy(t) for t in texts[:2]):
            return True
        if any(_digit_heavy(t) for t in texts[-2:]):
            return False
    return None


def needs_reorientation(raw: list, shape) -> list[int]:
    """Rotations worth trying: [90, 270] for sideways text, [180] if the MICR band is on top."""
    if not raw:
        return [90, 270] if shape[0] > shape[1] else []
    vertical = sum(len(t) for q, t, _ in raw if _box_wh(q)[1] > 1.3 * _box_wh(q)[0])
    total = sum(len(t) for _, t, _ in raw) or 1
    if vertical / total > 0.4 or shape[0] > 1.15 * shape[1]:
        return [90, 270]
    texts = [l.text for l in group_lines(raw)]
    band, idx = find_micr_band(texts)
    if band and len(texts) >= 3 and idx < len(texts) / 2:
        return [180]  # the MICR band is printed at the bottom: found in the upper half -> upside down
    if _layout_inverted(texts):
        return [180]
    if not band:
        top = next((i for i, t in enumerate(texts[:3]) if parse_micr_band(t) and
                    sum(c.isdigit() for c in t) >= 15), None)
        if top is not None:
            return [180]
    return []


_SIGN_ANCHOR_RE = re.compile(r"(please\s*sign\s*above|sign\s*above|signature\s*above)", re.I)
_PRINTED_RE = re.compile(r"^[A-Z0-9 .,&'()/-]{3,}$")


def signature_ink(gray: np.ndarray, anchor_box, raw: list) -> float:
    """Share of the signature zone (above 'Please sign above') covered by ink strokes.

    Printed text (the holder's name, 'Authorised Signatory') is masked out; boxes
    that OCR read as scribble (mixed case / low confidence) are a signature, so
    they are NOT masked.
    """
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = anchor_box
    ah, aw = max(y1 - y0, 8), max(x1 - x0, 40)
    zx0, zx1 = int(max(0, x0 - 0.4 * aw)), int(min(W, x1 + 0.4 * aw))
    zy0, zy1 = int(max(0, y0 - 5.5 * ah)), int(max(0, y0 - 0.15 * ah))
    if zx1 - zx0 < 20 or zy1 - zy0 < 10:
        return 0.0
    ink = (gray[zy0:zy1, zx0:zx1] < 140).astype(np.uint8)
    for q, t, c in raw:
        if c >= 0.8 and (_PRINTED_RE.match(t.strip()) or _SIGN_ANCHOR_RE.search(t)):
            bx0, by0 = int(min(p[0] for p in q)) - zx0, int(min(p[1] for p in q)) - zy0
            bx1, by1 = int(max(p[0] for p in q)) - zx0, int(max(p[1] for p in q)) - zy0
            pad = int(0.25 * ah)
            ink[max(0, by0 - pad):max(0, by1 + pad), max(0, bx0 - pad):max(0, bx1 + pad)] = 0
    if ink.sum() == 0:
        return 0.0
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    widest = max((stats[i, cv2.CC_STAT_WIDTH] for i in range(1, n)), default=0)
    # a signature is a stroke spanning a fair part of the zone, not specks / pattern
    return float(ink.mean()) if widest >= 0.12 * ink.shape[1] else 0.0


def _signature_hints(proc: np.ndarray, raw: list, lines: list) -> dict[int, bool]:
    """{line index of each 'Please sign above' anchor: ink found above it}."""
    gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY) if proc.ndim == 3 else proc
    out = {}
    for i, l in enumerate(lines):
        if not _SIGN_ANCHOR_RE.search(l.text):
            continue
        anchors = [q for q, t, _ in raw if _SIGN_ANCHOR_RE.search(t)]
        boxes = sorted(anchors, key=lambda q: abs(sum(p[1] for p in q) / 4 - (l.box[1] + l.box[3]) / 2))
        if boxes:
            q = boxes[0]
            box = (min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q))
            out[i] = signature_ink(gray, box, raw) > 0.004
    return out


def _downscale(img: np.ndarray, long_side: int) -> np.ndarray:
    f = long_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img


def _cheque_leaf(leaf: np.ndarray) -> tuple[np.ndarray, dict, list, list]:
    """Preprocess + OCR one leaf, auto-rotating sideways / upside-down photos.

    Candidate orientations are scored on a reduced image (fast); only the winner
    is OCR'd at full resolution.
    """
    proc, info, _ = cheque_preprocess(leaf)
    raw = run_ocr_raw(proc)
    tries = needs_reorientation(raw, proc.shape)
    if tries:
        f0 = 1400 / max(proc.shape[:2])
        best_ang, best_sc = 0, orientation_score(raw) * min(1.0, f0)
        for ang in tries:
            small = _downscale(cheque_preprocess(rotate(leaf, ang))[0], 1400)
            sc = orientation_score(run_ocr_raw(small))
            if sc > best_sc:
                best_ang, best_sc = ang, sc
        if best_ang:
            proc, info, _ = cheque_preprocess(rotate(leaf, best_ang))
            raw = run_ocr_raw(proc)
        info["auto_rotated"] = best_ang
    lines = group_lines(raw, wide_gap=True)
    return proc, info, raw, lines


# ---- zone-based cheque reading -----------------------------------------------
# Normalised (x0, y0, x1, y1) zones of an upright CTS-2010 leaf.
CHEQUE_ZONES = {
    "crossing": (0.00, 0.00, 0.25, 0.35),
    "date": (0.66, 0.06, 0.99, 0.32),  # widened: SBI prints its boxes higher than Union
    "bank_branch": (0.22, 0.05, 0.72, 0.32),
    "payee_amount": (0.15, 0.22, 0.96, 0.68),
    "amount_box": (0.70, 0.38, 0.98, 0.62),
    "account": (0.08, 0.42, 0.55, 0.75),
    "micr": (0.05, 0.76, 0.95, 0.96),
    "holder": (0.55, 0.60, 0.99, 0.86),  # printed holder name above 'Please sign above'
}
_FRAME_ANCHORS = re.compile(
    r"(bank|\bpay\b|rupees|a\s*/\s*c\s*no|bearer|sign\s*above|valid\s*for|payable\s*at\s*par|ifs\s*code|"
    r"cheque\s*no|\bdate\b|order)", re.I)
_HANDWRITING_DIGIT = str.maketrans({"o": "0", "O": "0", "D": "0", "Q": "0", "°": "0", "。": "0", "l": "1", "I": "1",
                                    "|": "1", "!": "1", "i": "1", "Z": "2", "z": "2", "S": "5", "s": "5", "b": "6",
                                    "G": "6", "B": "8", "g": "9", "q": "9"})


def upright_cheque(img: np.ndarray, anchor_side: int = 2400):
    """-> (upright image, anchor OCR boxes on a <=anchor_side copy, scale, rotation applied).

    Portrait photos are turned 90 deg counter-clockwise (cheques are landscape); the
    printed layout order then decides whether a further 180 deg turn is needed.
    """
    applied = 0
    if img.shape[0] > 1.15 * img.shape[1]:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        applied = 270

    def anchors(im):
        f = min(1.0, anchor_side / max(im.shape[:2]))
        small = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else im
        return run_ocr_raw(small), f, small

    raw, f, small = anchors(img)
    texts = [l.text for l in group_lines(raw)]
    if _layout_inverted(texts):
        img = cv2.rotate(img, cv2.ROTATE_180)
        applied = (applied + 180) % 360
        raw, f, small = anchors(img)
    elif not applied:
        tries = needs_reorientation(raw, small.shape)
        if tries and tries != [180]:
            best = (orientation_score(raw), 0)
            for ang in tries:
                sc = orientation_score(run_ocr_raw(_downscale(rotate(small, ang), 1400)))
                if sc > best[0]:
                    best = (sc, ang)
            if best[1]:
                img = rotate(img, best[1])
                applied = best[1]
                raw, f, small = anchors(img)
    return img, raw, f, small, applied


def cheque_frame(raw: list, scale: float, shape) -> Optional[tuple[int, int, int, int]]:
    """Leaf rectangle (full-res px) from the printed anchors' extent (bank name, PAY,
    RUPEES, A/c No., OR BEARER, 'Please sign above', MICR band...). Robust to busy
    backgrounds, glare and other paper in the photo."""
    pts = []
    for q, t, c in raw:
        if c < 0.5:
            continue
        micr_like = sum(ch.isdigit() for ch in t) >= 12 and not re.search(r"[A-Za-z]{3,}", t)
        if _FRAME_ANCHORS.search(t) or micr_like:
            pts += q
    if len(pts) < 12:
        return None
    a = np.array(pts, dtype=np.float64) / scale
    x0, y0 = a.min(axis=0)
    x1, y1 = a.max(axis=0)
    w, h = x1 - x0, y1 - y0
    if w < 1 or h < 1 or w / h < 1.4:  # not a landscape cheque layout
        return None
    H, W = shape[:2]
    return (int(max(0, x0 - 0.04 * w)), int(max(0, y0 - 0.06 * h)),
            int(min(W, x1 + 0.02 * w)), int(min(H, y1 + 0.03 * h)))


def blue_ink_map(bgr: np.ndarray, clahe: bool = True) -> np.ndarray:
    """Blue/black-ballpoint isolation: B - R is high for blue pen, ~0 for white paper
    and black print (micro-print, box borders, labels) and negative for pink / red
    security tints. Contrast-normalised -> ink 0..255 (CLAHE optional: it helps word
    zones but merges strokes in digit rows)."""
    b, g, r = [ch.astype(np.float32) for ch in cv2.split(bgr)]
    ink = np.clip(b - r, 0, None)
    if float(np.median(b - r)) > 12:
        # bluish paper (SBI's light-blue leaves): the pen is blue AND darker than the tint
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        paper = float(np.percentile(gray, 75))
        ink = ink * np.clip((paper - gray) / max(paper * 0.45, 1.0), 0, 1)
    hi = float(np.percentile(ink, 99.7))
    ink = np.clip(ink * (255.0 / max(hi, 1.0)), 0, 255).astype(np.uint8)
    ink[ink < 60] = 0
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(ink) if clahe else ink


def blue_ink_enhance(bgr: np.ndarray, scale: float = 2.0, dilate: int = 0, target_width: Optional[int] = None) -> np.ndarray:
    """Black-on-white image of the handwriting only, resized for OCR."""
    ink = blue_ink_map(bgr)
    if target_width:
        scale = target_width / ink.shape[1]
    if scale != 1.0:
        ink = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    if dilate:
        ink = cv2.dilate(ink, np.ones((dilate, dilate), np.uint8))
    return cv2.cvtColor(255 - ink, cv2.COLOR_GRAY2BGR)


def _ink_rows(ink: np.ndarray) -> list[dict]:
    """Group ink components into horizontal rows (top to bottom)."""
    n, _, st, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    comps = [tuple(int(v) for v in st[i][:4]) for i in range(1, n) if st[i][4] >= 25]
    if not comps:
        return []
    hmax = max(c[3] for c in comps)
    comps = sorted((c for c in comps if c[3] >= 0.2 * hmax), key=lambda c: c[1] + c[3] / 2)
    rows: list[dict] = []
    for c in comps:
        yc = c[1] + c[3] / 2
        if rows and abs(yc - rows[-1]["yc"]) < 0.6 * max(rows[-1]["h"], c[3]):
            rows[-1]["c"].append(c)
            rows[-1]["yc"] = float(np.mean([x[1] + x[3] / 2 for x in rows[-1]["c"]]))
            rows[-1]["h"] = float(np.median([x[3] for x in rows[-1]["c"]]))
        else:
            rows.append({"c": [c], "yc": yc, "h": float(c[3])})
    return rows


def _rec(img_gray: np.ndarray) -> str:
    engine = get_engine()
    with _engine_lock:
        res, _ = engine(cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False, use_rec=True)
    return unicodedata.normalize("NFKC", str(res[0][0])) if res else ""  # full-width '６' -> '6'


def read_ink_rows(bgr: np.ndarray, pick: str = "top") -> dict:
    """Handwritten digits (date boxes, rupee box) read WITHOUT the text detector, which
    skips widely spaced single digits. Picks one row of ink ('top' = date boxes above the
    payee line, 'largest' = the amount), crops it tightly and reads it with several
    renderings. -> {'reads': [...], 'first': first-glyph read, 'glyphs': n, 'aspect': w/h}."""
    ink = blue_ink_map(bgr, clahe=False)
    rows = [r for r in _ink_rows(ink) if len(r["c"]) >= (4 if pick == "top" else 1)]
    if not rows:
        return {"reads": [], "first": "", "glyphs": 0, "aspect": 0.0}
    # 'top' (date boxes): the row of the TALLEST glyphs - handwriting is larger than the fine
    # blue print ('VALID FOR 3 MONTHS', 'D D M M Y Y Y Y') that SBI cheques print in the same ink
    if pick == "top":
        # digits: several separate, narrow glyphs (cursive words are wide joined strokes)
        digit_rows = [r for r in rows if float(np.median([c[2] / max(c[3], 1) for c in r["c"]])) <= 1.0]
        rows = digit_rows or rows
    if pick == "top":
        cands = sorted(rows, key=lambda r: -r["h"])[:3]  # printed 'D D M M Y Y Y Y' guides can look similar
        out = {"reads": [], "first": "", "glyphs": 0, "aspect": 0.0}
        for r in cands:
            one = _read_row(ink, r)
            out["reads"] += one["reads"]
            if not out["glyphs"]:
                out.update({k: one[k] for k in ("first", "glyphs", "aspect")})
        return out
    return _read_row(ink, max(rows, key=lambda r: sum(c[2] * c[3] for c in r["c"])))


def _read_row(ink: np.ndarray, row: dict) -> dict:
    cs = sorted(row["c"], key=lambda c: c[0])
    x0, x1 = cs[0][0], max(c[0] + c[2] for c in cs)
    y0, y1 = min(c[1] for c in cs), max(c[1] + c[3] for c in cs)
    pad = int(0.3 * row["h"])
    crop = ink[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    reads = []
    for dil in (0, 2, 3):
        k = cv2.dilate(crop, np.ones((dil, dil), np.uint8)) if dil else crop
        for h in (None, 48, 64):
            kk = cv2.resize(k, None, fx=h / k.shape[0], fy=h / k.shape[0], interpolation=cv2.INTER_AREA) if h else k
            reads.append(_rec(cv2.copyMakeBorder(255 - kk, 6, 6, 12, 12, cv2.BORDER_CONSTANT, value=255)))
    fx, fy, fw, fh = cs[0]  # first glyph alone (binarised + thickened, like the row reads)
    first = crop[max(0, fy - y0):fy - y0 + fh + 2 * pad, max(0, fx - x0):fx - x0 + fw + 2 * pad]
    first_read = ""
    for dil in (2, 3, 0):
        g = cv2.dilate((first > 60).astype(np.uint8) * 255, np.ones((dil, dil), np.uint8)) if dil else first
        g = cv2.resize(g, None, fx=40 / max(g.shape[0], 1), fy=40 / max(g.shape[0], 1), interpolation=cv2.INTER_AREA)
        first_read = _rec(cv2.copyMakeBorder(255 - g, 8, 8, 14, 14, cv2.BORDER_CONSTANT, value=255))
        if re.search(r"\d", first_read.translate(_HANDWRITING_DIGIT)):
            break
    return {"reads": reads, "first": first_read, "glyphs": len(cs), "aspect": (x1 - x0) / max(row["h"], 1.0)}


def crossing_lines(bgr: np.ndarray) -> bool:
    """A crossed cheque has two parallel transverse pen lines across the top-left corner
    (the legal definition of crossing). Detect them geometrically - the 'A/c Payee'
    scribbled between them is usually too small/cursive to read."""
    ink = blue_ink_map(bgr, clahe=False)
    H, W = ink.shape
    segs = cv2.HoughLinesP((ink > 0).astype(np.uint8) * 255, 1, np.pi / 180, threshold=40,
                           minLineLength=int(0.22 * min(H, W)), maxLineGap=int(0.05 * W))
    if segs is None:
        return False
    L = []
    for x1, y1, x2, y2 in np.asarray(segs).reshape(-1, 4):
        ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180)
        if 20 <= ang <= 70 or 110 <= ang <= 160:
            L.append((x1, y1, x2, y2, ang))
    for i in range(len(L)):
        for j in range(i + 1, len(L)):
            a, c = L[i], L[j]
            if abs(a[4] - c[4]) > 6:
                continue
            mx, my = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
            dx, dy = a[2] - a[0], a[3] - a[1]
            dist = abs(dy * (mx - a[0]) - dx * (my - a[1])) / max(float(np.hypot(dx, dy)), 1.0)
            if 0.03 * min(H, W) <= dist <= 0.30 * min(H, W):
                return True
    return False


def micr_strip_texts(bgr: np.ndarray) -> list[str]:
    """Dedicated MICR pass: several renderings of the bottom strip (grayscale reads
    E-13B best; an Otsu-thresholded 2.5x copy is kept as an extra candidate)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    outs = []
    for sc, otsu in ((1.5, False), (1.0, False), (2.5, True)):
        x = cv2.resize(gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC) if sc != 1.0 else gray
        if otsu:
            x = cv2.threshold(x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        for l in run_ocr(cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)):
            if sum(c.isdigit() for c in l.text) >= 10:
                outs.append(l.text)
    return outs


def _zone(leaf: np.ndarray, key: str) -> np.ndarray:
    H, W = leaf.shape[:2]
    a, b, c, d = CHEQUE_ZONES[key]
    return leaf[int(b * H):int(d * H), int(a * W):int(c * W)]


def ocr_cheque_zones(leaf: np.ndarray) -> dict:
    """Zone-by-zone reading of one upright leaf (full resolution)."""
    z: dict = {}
    z["bank_branch"] = [l.text for l in run_ocr(_downscale(_zone(leaf, "bank_branch"), 2400), wide_gap=True)]
    z["account"] = [l.text for l in run_ocr(_downscale(_zone(leaf, "account"), 2000), wide_gap=True)]
    # handwriting: blue ink only (pink tints, black micro-print and box borders removed)
    z["payee_amount"] = [l.text for l in run_ocr(blue_ink_enhance(_zone(leaf, "payee_amount"), dilate=2,
                                                                  target_width=1400))]
    z["date_rows"] = read_ink_rows(_zone(leaf, "date"), pick="top")
    z["amount_rows"] = read_ink_rows(_zone(leaf, "amount_box"), pick="largest")
    z["micr"] = micr_strip_texts(_downscale(_zone(leaf, "micr"), 2400))
    # printed ALL-CAPS name: narrower word gaps than body text -> lower re-spacing threshold
    z["holder"] = [l.text for l in group_lines(run_ocr_raw(_downscale(_zone(leaf, "holder"), 2000), 0.25), wide_gap=True)]
    cz = _zone(leaf, "crossing")
    z["crossing_lines"] = crossing_lines(cz)
    ce = blue_ink_enhance(_downscale(cz, 1200), 2.0)
    z["crossing"] = [l.text for l in run_ocr(ce)] + list(find_diagonal_texts(ce, ("PAYE", "AYEE", "CANCEL"),
                                                                          angles=(-45,)).values())
    return z


# ---- handwriting: pen-ink isolation + line crops for TrOCR ---------------------

HANDWRITING_ZONE = (0.10, 0.18, 0.97, 0.64)  # payee + amount-in-words lines
_LABEL_TEXT = re.compile(r"^\W*(pay|rupees|r?upees|or\s*bearer|or\s*order|bearer|order|only|rs\.?)\W*$", re.I)


def extract_pen_ink(crop_bgr: np.ndarray, printed_boxes: Optional[list] = None,
                    remove_vertical: bool = False) -> np.ndarray:
    """Clean black handwriting on pure white, from a cheque crop.

    * Blue ballpoint: B - 0.5 R - 0.5 G is high for blue pen and ~0 / negative for
      white paper, black print and pink / red CTS-2010 tints. On bluish paper (SBI)
      the pen must also be darker than the tint.
    * Black ballpoint (no blue ink found): dark grayscale strokes; micro-print
      specks far smaller than the handwriting are dropped.
    * Horizontal ruled baselines are removed with a wide (45, 1) MORPH_OPEN that is
      subtracted from the mask; ``remove_vertical`` also drops box borders.
    * ``printed_boxes`` (OCR quads of printed labels: PAY, RUPEES, OR BEARER, the
      rupee sign) are painted out.
    """
    b, g, r = [c.astype(np.float32) for c in cv2.split(crop_bgr)]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    paper = float(np.percentile(gray, 75))
    blue = np.clip(b - 0.5 * r - 0.5 * g, 0, None)
    if float(np.median(b - r)) > 12:  # bluish paper: the pen is blue AND darker than the tint
        blue = blue * np.clip((paper - gray) / max(paper * 0.45, 1.0), 0, 1)
    blue_mask = (blue > max(25.0, 0.35 * float(np.percentile(blue, 99.5)))).astype(np.uint8) * 255
    if blue_mask.mean() >= 255 * 0.002:
        mask = blue_mask
    else:  # black pen
        mask = ((paper - gray) > max(60.0, 0.35 * paper)).astype(np.uint8) * 255
    horiz = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (45, 1)))
    mask = cv2.subtract(mask, horiz)
    if remove_vertical:
        vk = max(15, int(mask.shape[0] * 0.35))
        mask = cv2.subtract(mask, cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                                   cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk))))
    for q in printed_boxes or []:  # fill + 3 px outline: fillPoly alone leaves boundary pixels
        cv2.fillPoly(mask, [np.int32(q)], 0)
        cv2.polylines(mask, [np.int32(q)], True, 0, 3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n > 1:  # drop specks (dust, micro-print) far smaller than the writing
        hmax = float(np.percentile(st[1:, cv2.CC_STAT_HEIGHT], 95))
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < 12 or st[i, cv2.CC_STAT_HEIGHT] < 0.2 * hmax:
                mask[lab == i] = 0
    return 255 - mask


def handwriting_lines(ink: np.ndarray, exclude: Optional[tuple] = None, min_width_frac: float = 0.06,
                      boxes: bool = False) -> list:
    """Split pen ink into single text lines (top to bottom) by clustering ink
    components on their vertical centres - robust where descenders of one line touch
    ascenders of the next. ``exclude`` = relative (x0, y0) whose lower-right area is
    ignored (the rupee box inside the payee / words region)."""
    m = (ink < 128).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    H, W = m.shape
    comps = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < 12:
            continue
        if exclude and x + w / 2 > exclude[0] * W and y + h / 2 > exclude[1] * H:
            continue
        comps.append((x, y, w, h))
    if not comps:
        return []
    comps.sort(key=lambda c: c[1] + c[3] / 2)
    rows: list[list] = []
    for c in comps:
        yc = c[1] + c[3] / 2
        if rows:
            ry = float(np.median([r[1] + r[3] / 2 for r in rows[-1]]))
            rh = float(np.median([r[3] for r in rows[-1]]))
            if abs(yc - ry) < 0.55 * max(rh, min(c[3], 2 * rh)):
                rows[-1].append(c)
                continue
        rows.append([c])
    out = []
    for row in rows:
        x0 = min(c[0] for c in row)
        x1 = max(c[0] + c[2] for c in row)
        y0 = min(c[1] for c in row)
        y1 = max(c[1] + c[3] for c in row)
        if x1 - x0 < min_width_frac * W:
            continue
        pad = max(4, int(0.15 * (y1 - y0)))
        crop = ink[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
        out.append((crop, (x0, y0, x1, y1)) if boxes else crop)
    return out


def _printed_label_boxes(bgr: np.ndarray) -> list:
    """OCR quads of printed labels (PAY, RUPEES, OR BEARER / ORDER, Hindi labels,
    the rupee sign) inside a handwriting zone, to paint out before TrOCR."""
    boxes = []
    for q, t, c in run_ocr_raw(bgr):
        t = t.strip()
        if c >= 0.5 and (_LABEL_TEXT.match(t) or re.search(r"[^\x00-\x7F]", t) or t in ("₹", "天", "F", "Z", "?")):
            boxes.append(q)
    return boxes


def read_handwriting(leaf: np.ndarray) -> dict:
    """TrOCR readings of the handwritten cheque fields (empty when TrOCR is unavailable)."""
    from . import handwriting_ocr as hw

    if not hw.available():
        return {}
    H, W = leaf.shape[:2]
    a, b, c, d = HANDWRITING_ZONE
    region = _downscale(leaf[int(b * H):int(d * H), int(a * W):int(c * W)], 2200)
    ink = extract_pen_ink(region, _printed_label_boxes(region))
    # rupee box (zone 0.70.. x, 0.40.. y) relative to this region
    box_rel = ((0.70 - a) / (c - a), (0.40 - b) / (d - b))
    lines = handwriting_lines(ink, exclude=box_rel)[:3]
    out = {"lines": [], "rejected": []}
    for l in lines:  # keep position: a rejected line 1 must not let line 2 pose as the payee
        text, mean_p, min_p, ntok = hw.read_handwritten_line_scored(l)
        ok = hw.is_confident(mean_p, min_p) and ntok < hw.MAX_NEW_TOKENS - 2
        out["lines"].append(text if ok else "")
        if not ok and text:
            out["rejected"].append({"text": text[:80], "mean_p": round(mean_p, 2), "min_p": round(min_p, 2)})
    abox = _downscale(_zone(leaf, "amount_box"), 1200)
    aink = extract_pen_ink(abox, _printed_label_boxes(abox), remove_vertical=True)
    arows = handwriting_lines(aink, min_width_frac=0.04)
    if arows:
        biggest = max(arows, key=lambda x: x.shape[0] * x.shape[1])
        text, mean_p, min_p, _ = hw.read_handwritten_line_scored(biggest)
        out["amount"] = text if hw.is_confident(mean_p, min_p) else ""
    return out


# ---- dynamic label-anchored reading ---------------------------------------------
# Regions come from extractors.cheque_regions (cut relative to the PAY / RUPEES / rupee
# box / A/c No. / DATE labels found on THIS cheque), so bank layout, camera distance and
# the desk around the leaf do not move them. The fixed CHEQUE_ZONES are only the
# fallback for leaves whose anchors could not be read.

def _is_printed_label(t: str) -> bool:
    t = t.strip()
    if _LABEL_TEXT.match(t) or t in ("₹", "天", "F", "Z", "?"):
        return True
    # Hindi labels ('या धारक को', 'रुपये'), but never a box that also holds cursive words
    return bool(re.search(r"[^\x00-\x7F]", t)) and not re.search(r"[a-z]{3,}", t)


def _region_crop(up: np.ndarray, f: float, r) -> tuple[np.ndarray, tuple[int, int]]:
    H, W = up.shape[:2]
    x0, y0, x1, y1 = (int(round(v / f)) for v in r)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    return up[y0:y1, x0:x1], (x0, y0)


def _label_quads(raw: list, anchors: dict, f: float, origin: tuple[int, int], scale: float) -> list:
    """Printed labels inside a region, as quads in the (resized) crop's pixels."""
    ox, oy = origin
    quads = []
    for q, t, c in raw:
        if c >= 0.5 and _is_printed_label(t):
            quads.append([[(x / f - ox) * scale, (y / f - oy) * scale] for x, y in q])
    for k in ("pay", "rupees", "bearer", "rupee_sign", "acno", "ddmm", "date"):
        b = anchors.get(k)
        if b is not None:
            x0, y0, x1, y1 = ((b.x0 / f - ox) * scale, (b.y0 / f - oy) * scale,
                              (b.x1 / f - ox) * scale, (b.y1 / f - oy) * scale)
            quads.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return quads


def _hw_read(crop: np.ndarray, quads: list, remove_vertical: bool = False, min_width_frac: float = 0.06,
             widest: bool = True, target_y: Optional[float] = None) -> tuple[str, Optional[dict]]:
    """Pen ink of a region -> one handwriting line -> TrOCR. The line is the one written
    on the anchor label's line (``target_y``, crop px) when given, else the widest (or
    the largest). -> (confident text or "", rejected-read info or None)."""
    from . import handwriting_ocr as hw

    ink = extract_pen_ink(crop, quads, remove_vertical=remove_vertical)
    rows = handwriting_lines(ink, min_width_frac=min_width_frac, boxes=True)
    if not rows:
        return "", None
    if target_y is not None:
        wmax = max(b[2] - b[0] for _, b in rows)
        cands = [r for r in rows if r[1][2] - r[1][0] >= 0.25 * wmax]
        # distance from the label's centre line to the row's vertical extent
        line = min(cands, key=lambda r: max(0.0, r[1][1] - target_y, target_y - r[1][3]) * 4
                   + abs((r[1][1] + r[1][3]) / 2 - target_y))[0]
    else:
        line = max((r[0] for r in rows), key=(lambda x: x.shape[1]) if widest else (lambda x: x.shape[0] * x.shape[1]))
    text, mean_p, min_p, ntok = hw.read_handwritten_line_scored(line)
    if hw.is_confident(mean_p, min_p) and ntok < hw.MAX_NEW_TOKENS - 2:
        return text, None
    return "", ({"text": text[:80], "mean_p": round(mean_p, 2), "min_p": round(min_p, 2)} if text else None)


def ocr_anchored_regions(up: np.ndarray, f: float, raw: list, inst: dict) -> dict:
    """Read one cheque's label-anchored regions from the full-resolution upright image.
    Same keys as ocr_cheque_zones (+ 'hw' TrOCR reads), so the extractor is shared."""
    from . import handwriting_ocr as hw

    R, A = inst["regions"], inst["anchors"]
    z: dict = {"anchors": sorted(A), "regions": sorted(R)}

    def crop(key, long_side):
        c, origin = _region_crop(up, f, R[key])
        if c.size == 0:
            return None, origin, 1.0
        s = min(1.0, long_side / max(c.shape[:2]))
        return (cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else c), origin, s

    def lines_of(key, long_side, gap=None):
        c, _, _ = crop(key, long_side) if key in R else (None, None, None)
        if c is None:
            return []
        if gap is not None:
            return [l.text for l in group_lines(run_ocr_raw(c, gap), wide_gap=True)]
        return [l.text for l in run_ocr(c, wide_gap=True)]

    z["bank_branch"] = lines_of("branch", 2400)
    z["account"] = lines_of("account", 2000) + lines_of("chqbox", 1600)
    z["holder"] = lines_of("holder", 2000, gap=0.25)  # printed ALL-CAPS name: narrow word gaps
    if "micr" in R:
        c, _, _ = crop("micr", 2400)
        z["micr"] = micr_strip_texts(c) if c is not None else []
    if "date" in R:
        c, _, _ = crop("date", 1400)
        z["date_rows"] = read_ink_rows(c, pick="top") if c is not None else {}
    if "amount" in R:
        c, _, _ = crop("amount", 1200)
        z["amount_rows"] = read_ink_rows(c, pick="largest") if c is not None else {}
    if "crossing" in R:
        cz, _, _ = crop("crossing", 1600)
        if cz is not None:
            z["crossing_lines"] = crossing_lines(cz)
            ce = blue_ink_enhance(_downscale(cz, 1200), 2.0)
            z["crossing"] = [l.text for l in run_ocr(ce)] + list(
                find_diagonal_texts(ce, ("PAYE", "AYEE", "CANCEL"), angles=(-45,)).values())
    # payee / words: blue-ink RapidOCR copy for the no-TrOCR fallback
    pw = [k for k in ("payee", "words1", "words2") if k in R]
    z["payee_amount"] = []
    for k in ([] if hw.available() else pw):
        c, _, _ = crop(k, 1600)
        if c is not None:
            z["payee_amount"] += [l.text for l in run_ocr(blue_ink_enhance(c, dilate=2, target_width=1400))]

    if not hw.available():
        return z
    hwz: dict = {"lines": [], "rejected": [], "anchored": True}
    reads = {}
    for k in ("payee", "words1", "words2"):
        if k not in R:
            reads[k] = ""
            continue
        c, origin, s = crop(k, 2200)
        if c is None:
            reads[k] = ""
            continue
        lab = A.get({"payee": "pay", "words1": "rupees"}.get(k, ""))
        ty = ((lab.yc / f - origin[1]) * s) if lab is not None else None
        text, rej = _hw_read(c, _label_quads(raw, A, f, origin, s), target_y=ty)
        reads[k] = text
        if rej:
            hwz["rejected"].append(rej)
    hwz["lines"] = [reads["payee"], reads["words1"], reads["words2"]]
    hwz["words"] = " ".join(t for t in (reads["words1"], reads["words2"]) if t)
    if "amount" in R:
        c, origin, s = crop("amount", 1200)
        if c is not None:
            hwz["amount"], _ = _hw_read(c, _label_quads(raw, A, f, origin, s), remove_vertical=True,
                                       min_width_frac=0.04, widest=False)
    z["hw"] = hwz
    return z


def trim_to_leaf(up: np.ndarray, f: float, leaf_rect) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Desk trim: when the photo's paper edges form a cheque quad that agrees with the
    anchor-derived leaf rectangle (IoU >= 0.6), warp it flat -> (warped leaf, quad).
    Otherwise (None, None) and the anchored regions are read from the upright image."""
    lx0, ly0, lx1, ly1 = (v / f for v in leaf_rect)
    best = None
    for q in find_cheque_quads(up):
        x0, y0 = q.min(axis=0)
        x1, y1 = q.max(axis=0)
        inter = max(0.0, min(x1, lx1) - max(x0, lx0)) * max(0.0, min(y1, ly1) - max(y0, ly0))
        union = (x1 - x0) * (y1 - y0) + (lx1 - lx0) * (ly1 - ly0) - inter
        iou = inter / max(union, 1.0)
        if iou >= 0.6 and (best is None or iou > best[0]):
            best = (iou, q)
    if best is None:
        return None, None
    return warp_page(up, best[1])[0], best[1]


def _anchored_leaf(up: np.ndarray, raw: list, f: float, small: np.ndarray, lines: list,
                   li: int) -> Optional[tuple[list[dict], dict]]:
    """One cheque item per anchored instance, or None when the labels were not found."""
    from .extractors import cheque_regions

    insts = cheque_regions(raw, small.shape[1], small.shape[0])
    if not insts or not all({"payee", "words1"} & set(i["regions"]) for i in insts):
        return None
    info: dict = {"pipeline": "cheque-anchored", "instances": len(insts), "warped": False}
    if len(insts) == 1:  # a single leaf: warp it flat when its paper edges are visible
        warped, quad = trim_to_leaf(up, f, insts[0]["leaf"])
        if warped is not None:
            w_raw = run_ocr_raw(_downscale(warped, 2400))
            wf = min(1.0, 2400 / max(warped.shape[:2]))
            w_small = (warped.shape[1] * wf, warped.shape[0] * wf)
            w_insts = cheque_regions(w_raw, w_small[0], w_small[1])
            if len(w_insts) == 1 and len(w_insts[0]["regions"]) >= len(insts[0]["regions"]):
                up, raw, f, insts = warped, w_raw, wf, w_insts
                lines = group_lines(raw, wide_gap=True)
                info["warped"] = True
                info["leaf_quad"] = np.round(quad).astype(int).tolist()
    items = []
    sig = _signature_hints(_downscale(up, 2400) if info["warped"] else small, raw, lines)
    for k, inst in enumerate(insts):
        top, bottom = inst["band"]
        band = [i for i, l in enumerate(lines) if top <= (l.box[1] + l.box[3]) / 2 < bottom]
        g_sig = [v for i, v in sig.items() if i in band]
        zones = ocr_anchored_regions(up, f, raw, inst)
        if len(insts) == 1 and not info["warped"]:
            # handwritten date boxes are hard to read: pool with the legacy date-zone reads
            frame = cheque_frame(raw, f, up.shape)
            if frame:
                legacy = read_ink_rows(_zone(up[frame[1]:frame[3], frame[0]:frame[2]], "date"), pick="top")
                dr = zones.setdefault("date_rows", {"reads": []})
                dr["reads"] = list(dr.get("reads") or []) + legacy["reads"]
        items.append({"lines": [lines[i].text for i in band] or [l.text for l in lines],
                      "hints": {"signature_detected": any(g_sig), "signature_area_found": bool(g_sig), "zones": zones},
                      "leaf": li + 1, "part": k + 1})
    info["leaf_rect"] = [int(v / f) for v in insts[0]["leaf"]] if not info["warped"] else None
    return items, info


def _zoned_leaf(leaf_img: np.ndarray, li: int) -> tuple[list[dict], dict, list]:
    """Upright -> frame -> zones -> one cheque item (or several for stacked scans)."""
    up, raw, f, small, applied = upright_cheque(leaf_img)
    lines = group_lines(raw, wide_gap=True)
    info = {"mode": "cheque", "pipeline": "cheque-zones", "auto_rotated": applied,
            "processed_size": [int(up.shape[1]), int(up.shape[0])]}
    if CHEQUE_ANCHORED:
        anchored = _anchored_leaf(up, raw, f, small, lines, li)
        if anchored:
            items, extra = anchored
            info.update(extra)
            return items, info, lines
    sig = _signature_hints(small, raw, lines)
    groups = split_lines_by_micr(lines)
    if len(groups) > 1:  # stacked leaves in one scan: line-based reading per leaf
        info["pipeline"] = "cheque-stacked"
        items = []
        for gi, group in enumerate(groups):
            ids = {id(l) for l in group}
            g_sig = [v for i, v in sig.items() if id(lines[i]) in ids]
            items.append({"lines": [l.text for l in group], "leaf": li + 1, "part": gi + 1,
                          "hints": {"signature_detected": any(g_sig), "signature_area_found": bool(g_sig)}})
        return items, info, lines
    frame = cheque_frame(raw, f, up.shape)
    leaf = up[frame[1]:frame[3], frame[0]:frame[2]] if frame else up
    info["frame"] = list(frame) if frame else None
    zones = ocr_cheque_zones(leaf)
    zones["hw"] = read_handwriting(leaf)  # TrOCR (payee, amount in words, rupee box)
    hints = {"signature_detected": any(sig.values()), "signature_area_found": bool(sig), "zones": zones}
    return [{"lines": [l.text for l in lines], "hints": hints, "leaf": li + 1, "part": 1}], info, lines


def _cheque_page(index: int, img: np.ndarray) -> tuple[PageResult, dict]:
    leaves = split_cheque_leaves(img)
    if CHEQUE_ZONED:
        all_lines, items, infos = [], [], []
        for li, leaf in enumerate(leaves):
            its, info, lines = _zoned_leaf(leaf, li)
            items += its
            all_lines += lines
            info["leaves"] = len(leaves)
            infos.append(info)
        pr = PageResult(index, "ocr", all_lines, infos[0]["processed_size"][0], infos[0]["processed_size"][1])
        pr.cheque_items = items
        merged = dict(infos[0])
        merged["cheque_items"] = len(items)
        return pr, merged
    all_lines, items, infos = [], [], []
    proc0 = None
    for li, leaf in enumerate(leaves):
        proc, info, raw, lines = _cheque_leaf(leaf)
        proc0 = proc if proc0 is None else proc0
        upright = " ".join(re.sub(r"[^A-Z]", "", l.text.upper()) for l in lines)
        needles = tuple(n for n in ("CANCEL", "PAYEE") if n not in upright)
        if needles:
            # large handwriting across the leaf: a reduced image reads it just as well, ~2x faster
            for nd, txt in find_diagonal_texts(_downscale(proc, 1600), needles).items():
                lines.append(OCRLine(txt, 0.9, [0, 0, 0, 0]))  # slanted text actually read
                info.setdefault("diagonal_text", []).append(txt)
        sig = _signature_hints(proc, raw, lines)
        for gi, group in enumerate(split_lines_by_micr(lines)):
            ids = {id(l) for l in group}
            g_sig = [v for i, v in sig.items() if id(lines[i]) in ids]
            items.append({"lines": [l.text for l in group],
                          "hints": {"signature_detected": any(g_sig), "signature_area_found": bool(g_sig)},
                          "leaf": li + 1, "part": gi + 1})
        info["leaves"] = len(leaves)
        infos.append(info)
        all_lines += lines
    pr = PageResult(index, "ocr", all_lines, proc0.shape[1], proc0.shape[0])
    pr.cheque_items = items
    merged = dict(infos[0])
    merged["cheque_items"] = len(items)
    return pr, merged


def _rotate_norm(pt: list[float], rotation: int) -> list[float]:
    """Rotate a normalised point the same way :func:`rotate` turns the image."""
    x, y = pt
    r = int(rotation or 0) % 360
    if r == 90:
        return [round(1 - y, 5), round(x, 5)]
    if r == 180:
        return [round(1 - x, 5), round(1 - y, 5)]
    if r == 270:
        return [round(y, 5), round(1 - x, 5)]
    return [x, y]


def ocr_page_layout(proc: np.ndarray, T: np.ndarray, src_w: int, src_h: int):
    """OCR a processed page and reconstruct its exact layout."""
    raw = run_ocr_raw(proc)
    layout = lr.reconstruct_page(raw, proc.shape[1], proc.shape[0])
    boxes = [{"quad": [[round(x, 1), round(y, 1)] for x, y in q], "src_quad": project_to_source(q, T, src_w, src_h),
              "text": t, "confidence": round(c, 4)} for q, t, c in raw]
    block_src = []
    for b in layout.blocks:
        x0, y0, x1, y1 = b.bbox
        block_src.append(project_to_source([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], T, src_w, src_h))
    return raw, layout, boxes, block_src


def digital_page_layout(page: "pymupdf.Page", rotation: int = 0):
    """Layout of a born-digital PDF page from PyMuPDF word boxes (no OCR needed)."""
    words = page.get_text("words")
    raw = [([[w[0], w[1]], [w[2], w[1]], [w[2], w[3]], [w[0], w[3]]], w[4], 1.0) for w in words if w[4].strip()]
    W, H = float(page.rect.width), float(page.rect.height)
    layout = lr.reconstruct_page(raw, W, H)
    rot_m = page.rotation_matrix

    def norm(pts):
        out = []
        for x, y in pts:
            p = pymupdf.Point(x, y) * rot_m if page.rotation else pymupdf.Point(x, y)
            out.append(_rotate_norm([round(p.x / W, 5), round(p.y / H, 5)], rotation))
        return out

    boxes = [{"quad": [[round(x, 2), round(y, 2)] for x, y in q], "src_quad": norm(q), "text": t, "confidence": 1.0}
             for q, t, _ in raw]
    block_src = [norm([[b.bbox[0], b.bbox[1]], [b.bbox[2], b.bbox[1]], [b.bbox[2], b.bbox[3]], [b.bbox[0], b.bbox[3]]])
                 for b in layout.blocks]
    return layout, boxes, block_src


# --------------------------------------------------------------------------- #
# High-level document processing
# --------------------------------------------------------------------------- #


@dataclass
class DocumentResult:
    kind: str
    pages: list[PageResult]
    page_count: int
    preprocess: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    elapsed_ms: int = 0

    @property
    def lines(self) -> list[str]:
        return [l.text for p in self.pages for l in p.lines]

    @property
    def mean_confidence(self) -> float:
        confs = [l.confidence for p in self.pages for l in p.lines]
        return sum(confs) / len(confs) if confs else 0.0


def _prep(img: np.ndarray, enhance: bool, mode: str) -> tuple[np.ndarray, dict, Optional[np.ndarray]]:
    if mode == "general":
        return exact_page_preprocess(img)
    if mode == "cheque":
        return cheque_preprocess(img)
    out, info = preprocess(img, enhance)
    return out, info, None


def _ocr_page(index: int, img: np.ndarray, enhance: bool, mode: str) -> tuple[PageResult, dict]:
    if mode == "cheque":
        return _cheque_page(index, img)
    proc, info, T = _prep(img, enhance, mode)
    if mode == "general":
        raw, layout, boxes, block_src = ocr_page_layout(proc, T, img.shape[1], img.shape[0])
        pr = PageResult(index, "ocr", group_lines(raw), proc.shape[1], proc.shape[0], layout, boxes, block_src)
    else:
        pr = PageResult(index, "ocr", run_ocr(proc), proc.shape[1], proc.shape[0])
    return pr, info


def process_document(data: bytes, filename: str = "", enhance: bool = False, rotation: int = 0,
                     mode: str = "standard") -> DocumentResult:
    """OCR a document. ``mode='general'`` uses the exact-page pipeline + layout reconstruction."""
    t0 = time.perf_counter()
    kind = sniff_kind(data, filename)
    pages: list[PageResult] = []
    pre_info: list[dict] = []
    warnings: list[str] = []

    if kind == "image":
        img = rotate(decode_image(data), rotation)
        pr, info = _ocr_page(0, img, enhance, mode)
        pages.append(pr)
        pre_info.append(info)
        total = 1
    else:
        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:  # noqa: BLE001
            raise DocumentError("Could not open PDF (corrupt or encrypted).") from exc
        with doc:
            if doc.needs_pass:
                raise DocumentError("PDF is password protected.")
            total = doc.page_count
            n = min(total, MAX_PDF_PAGES)
            if total > n:
                warnings.append(f"Only the first {n} of {total} pages were processed.")
            ocr_done = 0
            for i in range(n):
                page = doc[i]
                txt = page.get_text("text") or ""
                if len(txt.strip()) > DIGITAL_TEXT_MIN_CHARS:
                    lines = [OCRLine(t.strip(), 1.0, [0, 0, 0, 0]) for t in txt.splitlines() if t.strip()]
                    layout, boxes, block_src = digital_page_layout(page, rotation)  # cheap: no OCR
                    pages.append(PageResult(i, "digital-text", lines, int(page.rect.width), int(page.rect.height),
                                            layout, boxes, block_src))
                    pre_info.append({"page": i + 1, "source": "digital-text"})
                    continue
                if ocr_done >= MAX_OCR_PAGES:
                    warnings.append(f"Page {i + 1}+ skipped: OCR page limit ({MAX_OCR_PAGES}) reached.")
                    break
                img = rotate(render_pdf_page(doc, i), rotation)
                pr, info = _ocr_page(i, img, enhance, mode)
                info.update({"page": i + 1, "source": "ocr", "dpi": PDF_DPI})
                pages.append(pr)
                pre_info.append(info)
                ocr_done += 1

    return DocumentResult(kind=kind, pages=pages, page_count=total, preprocess=pre_info,
                          warnings=warnings, elapsed_ms=int((time.perf_counter() - t0) * 1000))


def preview_image(data: bytes, filename: str = "", page: int = 0, rotation: int = 0,
                  enhance: bool = False, processed: bool = True, mode: str = "standard") -> bytes:
    """PNG bytes of a page (optionally after preprocessing) for the UI previewer."""
    kind = sniff_kind(data, filename)
    if kind == "image":
        img = decode_image(data)
    else:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            page = max(0, min(page, doc.page_count - 1))
            img = render_pdf_page(doc, page, dpi=150 if not processed else PDF_DPI)
    img = rotate(img, rotation)
    if processed:
        img = _prep(img, enhance, mode)[0]
    h, w = img.shape[:2]
    if max(h, w) > 2000:  # keep preview payload light
        f = 2000 / max(h, w)
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise DocumentError("Could not encode preview.")
    return buf.tobytes()
