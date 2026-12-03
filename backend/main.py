"""Dhanam OCR — FastAPI application (API + static frontend on one origin)."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import logging  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Literal, Optional  # noqa: E402

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.responses import JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from starlette.formparsers import MultiPartParser  # noqa: E402

from . import extractors as ex  # noqa: E402
from . import handwriting_ocr  # noqa: E402
from . import layout_reconstructor as lr  # noqa: E402
from .exporters import EXPORTERS, MIME  # noqa: E402
from .ocr_engine import DocumentError, get_engine, pdf_page_count, preview_image, process_document, sniff_kind  # noqa: E402

ENGINE_LABEL = "RapidOCR (Local CPU)"
MAX_UPLOAD_MB = int(os.environ.get("DHANAM_MAX_UPLOAD_MB", "25"))
MAX_UPLOAD = MAX_UPLOAD_MB * 1024 * 1024

# Keep every multipart upload in RAM: Starlette would otherwise spool parts >1 MB
# to a temp file on disk, which is not acceptable for raw KYC images.
MultiPartParser.spool_max_size = MAX_UPLOAD + 1024 * 1024
MultiPartParser.max_part_size = MAX_UPLOAD + 1024 * 1024


class AadhaarMaskFilter(logging.Filter):
    """Defence in depth: mask any Verhoeff-valid Aadhaar number in log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        masked = ex.mask_aadhaar_in_text(msg)
        if masked != msg:
            record.msg, record.args = masked, ()
        return True


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for h in logging.getLogger().handlers:
    h.addFilter(AadhaarMaskFilter())
log = logging.getLogger("dhanam_ocr")

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        await run_in_threadpool(get_engine)  # warm the ONNX models once
    except Exception as exc:  # noqa: BLE001
        log.error("OCR engine failed to load: %s", exc)
    # TrOCR handwriting model for cheques: loaded once here (falls back to RapidOCR if missing)
    await run_in_threadpool(handwriting_ocr.load)
    yield


app = FastAPI(title="Dhanam OCR", version="1.0.0", docs_url="/api/docs", openapi_url="/api/openapi.json",
              lifespan=lifespan)


@app.middleware("http")
async def no_store(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


async def _read_upload(upload: Optional[UploadFile], label: str) -> Optional[tuple[bytes, str]]:
    if upload is None or not upload.filename:
        return None
    data = await upload.read()
    await upload.close()
    if not data:
        raise HTTPException(400, f"{label} file is empty.")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"{label} file exceeds {MAX_UPLOAD_MB} MB.")
    ext = os.path.splitext(upload.filename.lower())[1]
    if ext not in {".jpg", ".jpeg", ".png", ".webp", ".pdf"}:
        raise HTTPException(415, f"{label}: unsupported file type '{ext}'.")
    try:
        sniff_kind(data, upload.filename)
    except DocumentError as e:
        raise HTTPException(415, f"{label}: {e}") from e
    return data, upload.filename


def _layout_entries(docs) -> list[lr.PageEntry]:
    """Page layouts (with geometry) for GENERAL mode, in upload order."""
    out = []
    for side, d in docs:
        for p in d.pages:
            if p.layout is not None:
                out.append(lr.PageEntry(side=side.lower(), page=p.index + 1, layout=p.layout,
                                        width=p.width, height=p.height, boxes=p.boxes, block_src=p.block_src))
    return out


def _cheque_items(docs, lines, mask: bool, conf: float, first):
    """Extract every cheque leaf found by the OCR engine -> (first result, items payload).

    Leaves with nothing cheque-like (a back side, a blank strip) are dropped unless
    nothing else was found.
    """
    raw_items = [it for _, d in docs for p in d.pages for it in p.cheque_items]
    if not raw_items:  # digital PDF / no cheque-mode OCR: the whole text is one cheque
        raw_items = [{"lines": lines, "hints": {}, "leaf": 1, "part": 1}]
    results = []
    for it in raw_items:
        r = ex.extract(it["lines"], "cheque", mask, conf, None, it.get("hints"))
        r = r.model_copy(update={"auto_detected": first.auto_detected})
        useful = any(r.fields.get(k) for k in ("micr_code", "branch_and_ifsc", "bank_name", "account_number"))
        results.append((r, useful, it))
    kept = [x for x in results if x[1]] or results[:1]
    n = len(kept)
    items = []
    for k, (r, _, it) in enumerate(kept, 1):
        d = r.model_dump()
        items.append({"label": f"Cheque {k}" + (f" of {n}" if n > 1 else ""), "index": k,
                      "fields": d["fields"], "validations": d["validations"], "warnings": d["warnings"],
                      "confidence": d["confidence"], "field_labels": {f: ex.FIELD_LABELS[f] for f in d["fields"]}})
    head = kept[0][0]
    if n > 1:
        head = head.model_copy(update={"warnings": head.warnings + [f"{n} cheque leaves found - see the Cheque tabs."]})
    return head, items


def _safe_name(name: Optional[str]) -> str:
    return re.sub(r"[^A-Za-z0-9._ -]", "_", (name or "")[:120])


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #


@app.get("/api/health")
def health():
    engine_ok = True
    try:
        get_engine()
    except Exception:  # noqa: BLE001
        engine_ok = False
    return {
        "status": "ok" if engine_ok else "degraded",
        "ocr_engine": "RapidOCR (onnxruntime, CPU)" if engine_ok else "unavailable",
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "engine": ENGINE_LABEL,
        "handwriting": handwriting_ocr.status(),
        "max_upload_mb": MAX_UPLOAD_MB,
    }


@app.post("/api/extract")
async def extract(
    file: UploadFile = File(..., description="Front side / primary document"),
    back: Optional[UploadFile] = File(None, description="Optional back side image/PDF"),
    doc_type: str = Form("auto", description="auto | pan | aadhaar | voter | dl | cheque | financial | general"),
    mask_aadhaar: bool = Form(True),
    enhance: bool = Form(False),
    front_rotation: int = Form(0),
    back_rotation: int = Form(0),
):
    t0 = time.perf_counter()
    doc_type = (doc_type or "auto").strip().lower()
    if doc_type not in DOC_TYPES:
        raise HTTPException(422, f"Unknown doc_type '{doc_type}'. Use one of: {', '.join(sorted(DOC_TYPES))}.")
    mask_aadhaar = True  # UIDAI: Aadhaar numbers are only ever shown / exported as XXXX-XXXX-1234
    if doc_type in ex.FILE_ONLY_TYPES:
        return await _file_only(file, back, doc_type, t0)
    # GENERAL uses the mobile-photo (LAB-CLAHE + bilateral) preprocessing path. Auto-detect
    # cannot know the type before OCR, so it uses the standard path and routes afterwards.
    mode = doc_type if doc_type in ("general", "cheque") else "standard"
    front = await _read_upload(file, "Front")
    if front is None:
        raise HTTPException(400, "A document file is required.")
    back_up = await _read_upload(back, "Back")
    uploads = [u for u in (front, back_up) if u]  # in-memory only; released after extraction
    del front, back_up

    try:
        docs = [("FRONT" if len(uploads) > 1 else "DOCUMENT", await run_in_threadpool(
            process_document, *uploads[0], enhance, front_rotation, mode))]
        if len(uploads) > 1:
            docs.append(("BACK", await run_in_threadpool(
                process_document, *uploads[1], enhance, back_rotation, mode)))
    except DocumentError as e:
        raise HTTPException(422, str(e)) from e

    lines: list[str] = []
    raw_parts: list[str] = []
    pages_meta = []
    warnings: list[str] = []
    confs = []
    for side, d in docs:
        lines.extend(d.lines)
        warnings.extend(d.warnings)
        if d.lines:
            confs.append(d.mean_confidence)
        for p in d.pages:
            raw_parts.append(f"===== {side} · Page {p.index + 1} · {p.source} =====\n{p.text}")
            pages_meta.append({"side": side.lower(), "page": p.index + 1, "source": p.source,
                               "lines": len(p.lines)})

    if not any(l.strip() for l in lines):
        warnings.append("No text could be read. Try rotating the image, enabling contrast enhancement, "
                        "or uploading a sharper scan.")

    result = await run_in_threadpool(
        ex.extract, lines, doc_type, mask_aadhaar, (sum(confs) / len(confs)) if confs else 0.0,
        _layout_entries(docs))

    # Auto-detect landed on GENERAL / CHEQUE after OCR'ing with the KYC pipeline: re-OCR once
    # with that document's own pipeline (exact-page layout, or cheque background whitening +
    # MICR band + diagonal 'CANCELLED' check). Digital-text PDFs need no second pass.
    if doc_type == "auto" and result.doc_type in ("general", "cheque") and any(
            p.source == "ocr" for _, d in docs for p in d.pages):
        try:
            redo = [("FRONT" if len(uploads) > 1 else "DOCUMENT", await run_in_threadpool(
                process_document, *uploads[0], enhance, front_rotation, result.doc_type))]
            if len(uploads) > 1:
                redo.append(("BACK", await run_in_threadpool(
                    process_document, *uploads[1], enhance, back_rotation, result.doc_type)))
        except DocumentError:
            redo = None
        if redo:
            docs = redo
            lines = [l for _, d in docs for l in d.lines]
            confs = [d.mean_confidence for _, d in docs if d.lines]
            g = await run_in_threadpool(
                ex.extract, lines, result.doc_type, mask_aadhaar,
                (sum(confs) / len(confs)) if confs else 0.0, _layout_entries(docs))
            result = g.model_copy(update={"auto_detected": True})
            pages_meta, raw_parts = [], []
            warnings = [w for _, d in docs for w in d.warnings]
            for side, d in docs:
                for p in d.pages:
                    raw_parts.append(f"===== {side} · Page {p.index + 1} · {p.source} =====\n{p.text}")
                    pages_meta.append({"side": side.lower(), "page": p.index + 1, "source": p.source,
                                       "lines": len(p.lines)})
    del uploads
    raw_text = "\n\n".join(raw_parts)
    if mask_aadhaar:
        raw_text = ex.mask_aadhaar_in_text(raw_text)

    elapsed = int((time.perf_counter() - t0) * 1000)
    log.info("extract doc_type=%s detected=%s pages=%d method=%s conf=%.1f elapsed_ms=%d",
             doc_type, result.doc_type, len(pages_meta), result.method, result.confidence, elapsed)

    items_payload = None
    if result.doc_type == "cheque":
        result, items_payload = await run_in_threadpool(
            _cheque_items, docs, lines, mask_aadhaar, (sum(confs) / len(confs)) if confs else 0.0, result)

    payload = result.model_dump()
    if items_payload is not None:
        payload["items"] = items_payload
    for k in ("document_type", "exact_markdown", "plain_text", "blocks", "stats", "layout_pages",
              "extracted_text", "line_count", "word_count"):
        if payload.get(k) is None:  # GENERAL-only keys
            payload.pop(k, None)
    payload["warnings"] = warnings + payload["warnings"]
    payload.update({
        "field_labels": {k: ex.FIELD_LABELS[k] for k in result.fields},
        "raw_text": raw_text[:200_000],
        "pages": pages_meta,
        "preprocessing": [i for _, d in docs for i in d.preprocess],
        "masked": bool(mask_aadhaar),
        "elapsed_ms": elapsed,
    })
    return JSONResponse(payload)


@app.post("/api/preview")
async def preview(
    file: UploadFile = File(...),
    page: int = Form(0),
    rotation: int = Form(0),
    enhance: bool = Form(False),
    mode: Literal["standard", "general", "cheque"] = Form("standard"),
):
    up = await _read_upload(file, "Preview")
    try:
        png = await run_in_threadpool(preview_image, up[0], up[1], page, rotation, enhance, True, mode)
    except DocumentError as e:
        raise HTTPException(422, str(e)) from e
    return Response(png, media_type="image/png")


@app.post("/api/pagecount")
async def pagecount(file: UploadFile = File(...)):
    up = await _read_upload(file, "Document")
    if sniff_kind(up[0], up[1]) != "pdf":
        return {"pages": 1}
    return {"pages": await run_in_threadpool(pdf_page_count, up[0])}


DOC_TYPES = {"auto", "general"} | set(ex.SCHEMAS)


async def _file_only(file: UploadFile, back: Optional[UploadFile], doc_type: str, t0: float) -> JSONResponse:
    """Photograph / signature / long legal documents: no OCR. The upload is checked
    (type, size, pages, image dimensions) and described; it stays a file for a person
    to review. Nothing is written to disk."""
    from .ocr_engine import decode_image

    up = await _read_upload(file, "Document")
    if up is None:
        raise HTTPException(400, "A document file is required.")
    extra = await _read_upload(back, "Back")
    data, name = up
    kind = sniff_kind(data, name)
    pages, size = 1, None
    try:
        if kind == "pdf":
            pages = await run_in_threadpool(pdf_page_count, data)
        else:
            img = await run_in_threadpool(decode_image, data)
            size = (int(img.shape[1]), int(img.shape[0]))
    except DocumentError as e:
        raise HTTPException(422, str(e)) from e
    fields = ex._more.file_only_fields(doc_type, name, data, kind, pages, size)
    warnings = []
    if extra:
        warnings.append(f"A second file ({extra[1]}) was also attached; keep both files together in the loan file.")
    if doc_type == "photo" and size and min(size) < 200:
        warnings.append(f"Photograph is only {size[0]} x {size[1]} px - a sharper photo may be needed.")
    del data, extra
    elapsed = int((time.perf_counter() - t0) * 1000)
    log.info("file-only doc_type=%s kind=%s pages=%d elapsed_ms=%d", doc_type, kind, pages, elapsed)
    return JSONResponse({
        "doc_type": doc_type, "doc_type_label": ex.DOC_TYPE_LABELS[doc_type], "auto_detected": False,
        "fields": fields, "validations": [], "confidence": 100.0, "method": "no OCR - kept as file",
        "warnings": warnings, "field_labels": {k: ex.FIELD_LABELS[k] for k in fields}, "raw_text": "",
        "pages": [{"side": "document", "page": i + 1, "source": "file", "lines": 0} for i in range(pages)],
        "preprocessing": [], "masked": True, "elapsed_ms": elapsed, "file_only": True})


class ExportRequest(BaseModel):
    doc_type: str = Field(..., max_length=40)
    fields: dict[str, Optional[str]] = Field(default_factory=dict)
    validations: list[dict] = Field(default_factory=list)
    mask_aadhaar: bool = True
    source_filename: Optional[str] = None
    # GENERAL mode: the (operator-edited) full text
    exact_markdown: Optional[str] = Field(None, max_length=2_000_000)  # operator-edited layout Markdown
    plain_text: Optional[str] = Field(None, max_length=2_000_000)  # exact layout text (only if unedited)
    extracted_text: Optional[str] = Field(None, max_length=2_000_000)  # legacy alias of exact_markdown
    line_count: Optional[int] = None
    layout_type: Optional[str] = Field(None, max_length=40)
    # several documents of one type (multi-cheque upload): one fields dict per item
    items: Optional[list[dict[str, Optional[str]]]] = Field(None, max_length=50)


def _download(fmt: str, doc_type: str, data: bytes) -> Response:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"dhanam_ocr_{doc_type}_{stamp}.{fmt}"
    log.info("export fmt=%s doc_type=%s", fmt, doc_type)
    return Response(data, media_type=MIME[fmt], headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.post("/api/export/{fmt}")
def export(fmt: Literal["xlsx", "pdf", "docx", "txt"], req: ExportRequest):
    source = _safe_name(req.source_filename) or None
    if req.doc_type.lower() == "general":
        md = next((t for t in (req.exact_markdown, req.extracted_text, req.fields.get("exact_markdown"),
                                req.fields.get("extracted_text")) if t is not None), "")
        plain = req.plain_text
        md = ex.mask_aadhaar_in_text(md)  # always (UIDAI)
        plain = ex.mask_aadhaar_in_text(plain) if plain is not None else None
        gfields = {"exact_markdown": md, "plain_text": plain, "line_count": req.line_count,
                   "layout_type": req.layout_type}
        return _download(fmt, "general", EXPORTERS[fmt]("general", gfields, [], source))

    doc = req.doc_type.lower()
    if doc not in ex.SCHEMAS:
        raise HTTPException(422, f"Unknown doc_type '{req.doc_type}'.")
    fields = _normalise_fields(doc, req.fields, True)
    items = [_normalise_fields(doc, it, True) for it in (req.items or [])]
    if len(items) > 1:
        return _download(fmt, doc, EXPORTERS[fmt](doc, items[0], [], source, items=items))
    return _download(fmt, doc, EXPORTERS[fmt](doc, fields, req.validations, source))


def _normalise_fields(doc: str, raw: dict, mask_aadhaar: bool) -> dict:
    """Schema-filter operator-edited fields (unknown keys dropped) and normalise formats."""
    schema = ex.SCHEMAS[doc]
    fields = {k: (raw.get(k) or None) for k in schema.model_fields}
    fields = {k: (v.strip() if isinstance(v, str) else v) for k, v in fields.items()}
    if doc == "aadhaar" and mask_aadhaar and fields.get("aadhaar_number"):
        fields["aadhaar_number"] = ex.mask_aadhaar(fields["aadhaar_number"])
    if doc == "cheque" and fields.get("amount_digits"):
        fields["amount_digits"] = ex.format_inr(fields["amount_digits"])
    if doc == "financial" and fields.get("sanction_or_total_amount"):
        fields["sanction_or_total_amount"] = ex.format_inr(fields["sanction_or_total_amount"])
    if fields.get("dl_number"):
        fields["dl_number"] = re.sub(r"\s+", " ", fields["dl_number"].upper())
    if fields.get("blood_group"):
        fields["blood_group"] = fields["blood_group"].upper().replace(" ", "")
    for k in ("pan_number", "epic_number", "ifsc_code", "gstin", "employee_pan", "employer_tan", "cin",
              "passport_number"):
        if fields.get(k):
            fields[k] = fields[k].upper().replace(" ", "")
    for k in ex._more.MONEY_FIELDS:
        if fields.get(k):
            fields[k] = ex.format_inr(fields[k]) or fields[k]
    return fields


# --------------------------------------------------------------------------- #
# Static frontend (mounted last so /api/* wins)
# --------------------------------------------------------------------------- #

app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
