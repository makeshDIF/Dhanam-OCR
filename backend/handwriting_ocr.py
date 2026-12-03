"""Handwriting recognition for cheques: Microsoft TrOCR (base, handwritten) on CPU.

RapidOCR's recogniser is trained on printed text and garbles cursive payee names
and amounts in words. TrOCR is a transformer trained on handwritten lines, used
here only for the handwritten cheque zones (payee, amount in words, rupee box).

* Loaded once (singleton) and shared; calls are serialised with a lock.
* CPU only, greedy decoding (beam search measured no better on cheques, 2x slower).
* Never downloads at request time: the weights must already be in the local
  Hugging Face cache (``./run.sh --setup`` fetches them once). If they are missing,
  ``available()`` is False and callers fall back to RapidOCR.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Optional

import numpy as np

log = logging.getLogger("dhanam_ocr.handwriting")

MODEL_ID = os.environ.get("DHANAM_TROCR_MODEL", "microsoft/trocr-base-handwritten")
ENABLED = os.environ.get("DHANAM_HANDWRITING", "1") != "0"
MAX_NEW_TOKENS = 48
# TrOCR's decoder is a language model: given no real handwriting it invents fluent text
# ('What links here...', 'In addition to the United States Senator...'). Measured on real
# cheques, genuine lines have mean token probability >= 0.78 and min >= 0.15; inventions
# have mean ~0.4 or a token near zero. Lines below these are rejected.
MIN_MEAN_PROB = 0.60
MIN_TOKEN_PROB = 0.10

_lock = threading.Lock()
_model = None
_processor = None
_error: Optional[str] = None


def load() -> bool:
    """Load TrOCR from the local cache (idempotent). Returns True when ready."""
    global _model, _processor, _error
    if _model is not None:
        return True
    if not ENABLED:
        _error = "disabled (DHANAM_HANDWRITING=0)"
        return False
    with _lock:
        if _model is not None:
            return True
        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            from transformers.utils import logging as hf_logging

            hf_logging.set_verbosity_error()  # no progress bars / load reports in the server log
            torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
            _processor = TrOCRProcessor.from_pretrained(MODEL_ID, local_files_only=True)
            model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID, local_files_only=True)
            _model = model.to("cpu").eval()
            _error = None
            log.info("TrOCR handwriting model loaded (%s, cpu)", MODEL_ID)
            return True
        except Exception as exc:  # noqa: BLE001 - missing weights / packages: fall back, never crash
            _error = f"{type(exc).__name__}: {exc}"[:300]
            log.warning("TrOCR unavailable (%s) - handwriting falls back to RapidOCR", _error)
            return False


def available() -> bool:
    return _model is not None or load()


def status() -> dict:
    return {"model": MODEL_ID, "loaded": _model is not None, "error": _error}


def read_handwritten_line(crop: np.ndarray) -> str:
    """Transcribe ONE line of handwriting (BGR or grayscale crop, ink dark on light).
    Returns "" when the read is not confident (likely invented text)."""
    text, mean_p, min_p, _ = read_handwritten_line_scored(crop)
    return text if is_confident(mean_p, min_p) else ""


def is_confident(mean_p: float, min_p: float) -> bool:
    return mean_p >= MIN_MEAN_PROB and min_p >= MIN_TOKEN_PROB


def read_handwritten_line_scored(crop: np.ndarray) -> tuple[str, float, float, int]:
    """-> (text, mean token probability, min token probability, tokens)."""
    if crop is None or crop.size == 0 or not available():
        return "", 0.0, 0.0, 0
    import cv2
    import torch
    from PIL import Image

    rgb = cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB) if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    with _lock:
        pixel_values = _processor(images=Image.fromarray(rgb), return_tensors="pt").pixel_values
        with torch.inference_mode():
            gen = _model.generate(pixel_values, max_new_tokens=MAX_NEW_TOKENS, num_beams=1,
                                  output_scores=True, return_dict_in_generate=True)
            probs = _model.compute_transition_scores(gen.sequences, gen.scores, normalize_logits=True)[0].exp()
        seq = gen.sequences[0]
        p = [float(x) for x in probs]
        # TrOCR often reads the line correctly, then keeps "writing" (invented tail with a
        # near-zero token). Cut at the first unconfident token and judge the prefix.
        cut = next((i for i, x in enumerate(p) if x < MIN_TOKEN_PROB), len(p))
        if 0 < cut < len(p) and cut >= 3 and sum(p[:cut]) / cut >= MIN_MEAN_PROB:
            seq, p = seq[:1 + cut], p[:cut]
        text = _processor.tokenizer.decode(seq, skip_special_tokens=True).strip()
    if not p or _looks_invented(text):
        return text, 0.0, 0.0, len(p)
    return text, sum(p) / len(p), min(p), len(p)


def _looks_invented(text: str) -> bool:
    """TrOCR's decoder sometimes emits memorised web boilerplate ('What links hereRelated
    changesUpload file...'): words glued with internal lower->Upper joins."""
    import re

    return len(re.findall(r"[a-z][A-Z][a-z]", text)) >= 2
