"""Schema-filtered field extractors for Indian KYC & financial documents.

Every extractor consumes a list of text lines that are already sorted
top-to-bottom (and left-to-right inside a line) by the OCR engine, and returns
ONLY the fields of its Pydantic schema. Identifiers are accepted only when they
pass format / checksum validation (Verhoeff for Aadhaar, mod-36 for GSTIN).

Extraction is fully deterministic (regex, checksums, spatial line-anchoring)
and runs entirely on the local CPU - no LLM or network service is required.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
import os
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Callable, Iterable, Literal, Optional

from pydantic import BaseModel

from . import layout_reconstructor as lr


DocType = str  # pan | aadhaar | voter | dl | cheque | financial | general | doc_extractors types

DOC_TYPE_LABELS: dict[str, str] = {
    "pan": "PAN Card",
    "aadhaar": "Aadhaar Card",
    "voter": "Voter ID (EPIC)",
    "dl": "Driving Licence",
    "cheque": "Bank Cheque",
    "financial": "Financial Document",
    "general": "General Text / Any Page Photo",
}
# Auto-detect thresholds: below these the upload is treated as GENERAL text
# instead of forcing KYC / finance fields onto it.
KYC_MIN_SCORE = 3
FINANCE_MIN_SCORE = 5

# --------------------------------------------------------------------------- #
# Pydantic schemas – the ONLY fields that ever leave the extractor.
# --------------------------------------------------------------------------- #


class PANFields(BaseModel):
    pan_number: Optional[str] = None
    name: Optional[str] = None
    father_name: Optional[str] = None
    dob: Optional[str] = None


class AadhaarFields(BaseModel):
    name: Optional[str] = None
    dob: Optional[str] = None
    gender: Optional[str] = None
    aadhaar_number: Optional[str] = None
    address: Optional[str] = None
    pin_code: Optional[str] = None
    phone_number: Optional[str] = None


class VoterFields(BaseModel):
    epic_number: Optional[str] = None
    name: Optional[str] = None
    father_or_husband_name: Optional[str] = None
    address: Optional[str] = None


class DLFields(BaseModel):
    dl_number: Optional[str] = None
    name: Optional[str] = None
    relation_name: Optional[str] = None
    dob: Optional[str] = None
    blood_group: Optional[str] = None
    address: Optional[str] = None
    pin_code: Optional[str] = None
    date_of_issue: Optional[str] = None
    valid_till: Optional[str] = None


class ChequeFields(BaseModel):
    document_type: Optional[str] = "CHEQUE"
    bank_name: Optional[str] = None
    branch_and_ifsc: Optional[str] = None
    account_number: Optional[str] = None
    account_type: Optional[str] = "Regular"
    account_holder_name: Optional[str] = None
    cheque_number: Optional[str] = None
    micr_code: Optional[str] = None
    cheque_date: Optional[str] = ""
    payee_name: Optional[str] = ""
    amount_digits: Optional[str] = ""
    amount_words: Optional[str] = ""
    amount_verified: Optional[str] = ""  # Matched | Mismatch — Check Manually | "" (no amount written)
    crossing_status: Optional[str] = "Bearer / Order"
    signature_detected: Optional[str] = "No"


class FinanceFields(BaseModel):
    document_subtype: Optional[str] = None
    account_or_entity_name: Optional[str] = None
    account_number: Optional[str] = None
    ifsc_code: Optional[str] = None
    gstin: Optional[str] = None
    pan_number: Optional[str] = None
    sanction_or_total_amount: Optional[str] = None
    statement_or_doc_date: Optional[str] = None


SCHEMAS: dict[str, type[BaseModel]] = {
    "pan": PANFields,
    "aadhaar": AadhaarFields,
    "voter": VoterFields,
    "dl": DLFields,
    "cheque": ChequeFields,
    "financial": FinanceFields,
}

FIELD_LABELS: dict[str, str] = {
    "pan_number": "PAN Number",
    "name": "Name",
    "father_name": "Father's Name",
    "dob": "Date of Birth",
    "aadhaar_number": "Aadhaar Number",
    "address": "Address",
    "phone_number": "Phone Number",
    "pin_code": "PIN Code",
    "epic_number": "EPIC Number",
    "father_or_husband_name": "Father's / Husband's Name",
    "dl_number": "DL No.",
    "relation_name": "Son / Daughter / Wife of",
    "blood_group": "Blood Group",
    "date_of_issue": "Date of Issue",
    "valid_till": "Valid Till",
    "document_type": "Document Type",
    "bank_name": "Bank Name",
    "branch_and_ifsc": "Branch & IFSC",
    "account_type": "Account Type",
    "account_holder_name": "Account Holder Name",
    "cheque_number": "Cheque Number",
    "micr_code": "MICR Code",
    "cheque_date": "Cheque Date",
    "payee_name": "Payee Name",
    "amount_digits": "Amount (₹)",
    "amount_words": "Amount in Words",
    "amount_verified": "Amount Verified",
    "crossing_status": "Crossing Status",
    "signature_detected": "Signature Detected",
    "document_subtype": "Document Subtype",
    "account_or_entity_name": "Account / Entity Name",
    "account_number": "Account Number",
    "ifsc_code": "IFSC Code",
    "gstin": "GSTIN",
    "sanction_or_total_amount": "Sanction / Total Amount",
    "statement_or_doc_date": "Statement / Document Date",
}


class Validation(BaseModel):
    field: str
    label: str
    ok: bool


class GeneralResult(BaseModel):
    """GENERAL mode output: the exact page layout, nothing filtered out."""

    document_type: Literal["GENERAL"] = "GENERAL"
    exact_markdown: str = ""
    plain_text: str = ""
    blocks: list[dict] = []
    stats: dict = {}
    layout_pages: list[dict] = []
    # backward-compatible aliases (plain_text / stats.lines / stats.words)
    extracted_text: str = ""
    line_count: int = 0
    word_count: int = 0


class ExtractionResult(BaseModel):
    doc_type: DocType
    doc_type_label: str
    auto_detected: bool = False
    fields: dict[str, Optional[str]]
    validations: list[Validation] = []
    confidence: float = 0.0
    method: str = "deterministic"
    warnings: list[str] = []
    # GENERAL mode only (None / absent for KYC & finance documents)
    document_type: Optional[str] = None
    exact_markdown: Optional[str] = None
    plain_text: Optional[str] = None
    blocks: Optional[list[dict]] = None
    stats: Optional[dict] = None
    layout_pages: Optional[list[dict]] = None
    extracted_text: Optional[str] = None
    line_count: Optional[int] = None
    word_count: Optional[int] = None


# --------------------------------------------------------------------------- #
# Verhoeff checksum & Aadhaar masking
# --------------------------------------------------------------------------- #

_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def verhoeff_checksum(number: str) -> int:
    """Return the Verhoeff check digit for ``number`` (digits only)."""
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return _VERHOEFF_INV[c]


def verhoeff_validate(number: str) -> bool:
    """True when ``number`` (digits, spaces/hyphens allowed) passes Verhoeff."""
    digits = re.sub(r"[\s-]", "", number or "")
    if not digits.isdigit() or not digits:
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def is_valid_aadhaar(number: str) -> bool:
    digits = re.sub(r"[\s-]", "", number or "")
    # UIDAI never issues numbers starting with 0 or 1.
    return bool(re.fullmatch(r"[2-9]\d{11}", digits)) and verhoeff_validate(digits)


def mask_aadhaar(number: Optional[str]) -> Optional[str]:
    """UIDAI-style mask: ``XXXX-XXXX-1234``. Already-masked values pass through."""
    if not number:
        return number
    digits = re.sub(r"\D", "", number)
    if len(digits) >= 4 and (len(digits) == 12 or re.search(r"[xX*]", number)):
        return f"XXXX-XXXX-{digits[-4:]}"
    return number


def format_aadhaar(number: str) -> str:
    d = re.sub(r"\D", "", number)
    return f"{d[0:4]} {d[4:8]} {d[8:12]}" if len(d) == 12 else number


_AADHAAR_IN_TEXT = re.compile(r"(?<![\d])([2-9]\d{3})[\s-]?(\d{4})[\s-]?(\d{4})(?![\d])")


def mask_aadhaar_in_text(text: str) -> str:
    """Mask every Verhoeff-valid 12-digit Aadhaar number inside free text."""

    def _sub(m: re.Match) -> str:
        digits = "".join(m.groups())
        return f"XXXX-XXXX-{digits[-4:]}" if is_valid_aadhaar(digits) else m.group(0)

    return _AADHAAR_IN_TEXT.sub(_sub, text or "")


# --------------------------------------------------------------------------- #
# Format validators
# --------------------------------------------------------------------------- #

PAN_RE = re.compile(r"[A-Z]{5}[0-9]{4}[A-Z]")
EPIC_RE = re.compile(r"[A-Z]{3}[0-9]{7}")
IFSC_RE = re.compile(r"[A-Z]{4}0[A-Z0-9]{6}")
GSTIN_RE = re.compile(r"[0-3][0-9][A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]")
PIN_RE = re.compile(r"(?<!\d)([1-9][0-9]{2})\s?([0-9]{3})(?!\d)")
PAN_HOLDER_TYPES = set("PCHFATBLJG")


def is_pan_format(pan: Optional[str]) -> bool:
    """[A-Z]{5}[0-9]{4}[A-Z] only."""
    return bool(pan) and bool(PAN_RE.fullmatch(pan))


def is_valid_pan(pan: Optional[str]) -> bool:
    """Format + 4th character is a real PAN holder type (P, C, H, F, A, T, B, L, J, G)."""
    return is_pan_format(pan) and pan[3] in PAN_HOLDER_TYPES


def is_valid_epic(epic: Optional[str]) -> bool:
    return bool(epic) and bool(EPIC_RE.fullmatch(epic))


def is_valid_ifsc(ifsc: Optional[str]) -> bool:
    return bool(ifsc) and bool(IFSC_RE.fullmatch(ifsc))


_GST_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def gstin_check_char(first14: str) -> str:
    total = 0
    for i, ch in enumerate(first14):
        v = _GST_CHARS.index(ch) * (2 if i % 2 else 1)
        total += v // 36 + v % 36
    return _GST_CHARS[(36 - total % 36) % 36]


def is_valid_gstin(gstin: Optional[str]) -> bool:
    if not gstin or not GSTIN_RE.fullmatch(gstin):
        return False
    return gstin_check_char(gstin[:14]) == gstin[14]


def is_valid_phone(phone: Optional[str]) -> bool:
    return bool(phone) and bool(re.fullmatch(r"[6-9]\d{9}", re.sub(r"\D", "", phone)[-10:] or ""))


# --------------------------------------------------------------------------- #
# OCR-confusion repair
# --------------------------------------------------------------------------- #

_TO_DIGIT = str.maketrans({"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1",
                           "T": "1", "J": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "A": "4"})
_TO_ALPHA = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "4": "A"})


def _repair(token: str, pattern: str) -> str:
    """Force each char of ``token`` to letter (L) or digit (D) per ``pattern``."""
    out = []
    for ch, kind in zip(token, pattern):
        out.append(ch.translate(_TO_DIGIT) if kind == "D" else ch.translate(_TO_ALPHA))
    return "".join(out)


def _tokens(line: str) -> list[str]:
    return re.findall(r"[A-Z0-9]+", line.upper())


def find_pattern(lines: Iterable[str], regex: re.Pattern, length: int, shape: str,
                 validator: Callable[[str], bool]) -> tuple[Optional[str], bool]:
    """Locate an identifier. Returns (value, was_repaired).

    Pass 1: strict regex on each line with whitespace removed.
    Pass 2: per-token positional repair of common OCR confusions (O/0, I/1, S/5...).
    """
    lines = list(lines)
    for line in lines:
        compact = re.sub(r"[^A-Z0-9]", "", line.upper())
        for m in regex.finditer(compact):
            if validator(m.group(0)):
                return m.group(0), False
    for line in lines:
        toks = _tokens(line)
        # also try joining adjacent tokens (OCR sometimes splits IDs)
        cands = toks + [a + b for a, b in zip(toks, toks[1:])]
        for tok in cands:
            if len(tok) == length:
                fixed = _repair(tok, shape)
                if validator(fixed):
                    return fixed, True
    return None, False


def normalize_digits_line(line: str) -> str:
    """Repair letter/digit confusion inside tokens that are mostly digits."""

    def fix(m: re.Match) -> str:
        tok = m.group(0)
        n_digits = sum(c.isdigit() for c in tok)
        if n_digits >= max(2, int(len(tok) * 0.6)):
            return tok.upper().translate(_TO_DIGIT)
        return tok

    return re.sub(r"[A-Za-z0-9|]{4,}", fix, line.replace("|", "1"))


# --------------------------------------------------------------------------- #
# Generic text helpers
# --------------------------------------------------------------------------- #

_NOISE_WORDS = {
    "INCOMETAXDEPARTMENT", "GOVTOFINDIA", "GOVERNMENTOFINDIA", "PERMANENTACCOUNTNUMBER",
    "PERMANENTACCOUNTNUMBERCARD", "SIGNATURE", "INCOMETAX", "DEPARTMENT", "INDIA",
    "UNIQUEIDENTIFICATIONAUTHORITYOFINDIA", "AADHAAR", "MERAAADHAARMERIPEHCHAAN",
    "ELECTIONCOMMISSIONOFINDIA", "IDENTITYCARD", "MALE", "FEMALE", "TRANSGENDER",
    "ADDRESS", "DOB", "DATEOFBIRTH", "YEAROFBIRTH", "NAME", "FATHERSNAME", "GOVT",
    "ENROLMENTNO", "TO", "VID", "ELECTORSNAME", "ELECTORSPHOTOIDENTITYCARD",
    "HUSBANDSNAME", "SEX", "GENDER", "AGE", "AADHAARNO", "YOURAADHAARNO", "HELPUIDAIGOVIN",
    "WWWUIDAIGOVIN", "PHOTO", "IDENTITY", "CARD", "ISSUEDATE", "DOWNLOADDATE", "PRINTDATE",
}
_LABEL_WORDS = re.compile(
    r"\b(name|father|husband|mother|relation|dob|date|birth|address|gender|sex|male|female|"
    r"government|govt|india|income|department|permanent|account|number|card|signature|"
    r"aadhaar|aadhar|uidai|election|commission|identity|elector|epic|vid|mobile|phone)\b",
    re.I,
)
_STOP_ADDRESS = re.compile(
    r"(uidai|help@|www\.|(?<!\d)1947(?!\d)|aadhaar|aadhar|vid\s*:|enrol|signature|electoral registration|"
    r"download date|issue date|generation date|print date|mera aadhaar|date of issue|"
    r"\bmobile\b|\bmob\s*(no|:)|\bphone\b|\bcontact\s*no)",
    re.I,
)


def ascii_ratio(s: str) -> float:
    s = s.strip()
    if not s:
        return 0.0
    return sum(1 for c in s if ord(c) < 128) / len(s)


def clean_value(s: str) -> str:
    s = re.sub(r"^[\s:;\-–—/|.,]+", "", s)
    s = re.sub(r"[\s:;\-–—/|,]+$", "", s)
    return re.sub(r"\s{2,}", " ", s).strip()


def compact_upper(s: str) -> str:
    return re.sub(r"[^A-Z]", "", s.upper())


_FILLER_WORDS = {"of", "the", "s", "to", "no", "and", "your", "or", "in"}


def _is_label_only(s: str) -> bool:
    """True when every word is label vocabulary ("Father's Name", "Date of Birth",
    "Permanent Account Number Card"). A value that merely *contains* a label word -
    e.g. the specimen "APPLICANT'S FATHER NAME" - is still a valid name."""
    words = re.findall(r"[A-Za-z]+", s)
    return bool(words) and all(_LABEL_WORDS.fullmatch(w) or w.lower() in _FILLER_WORDS for w in words)


def is_name_like(s: str) -> bool:
    s = clean_value(s)
    if not (3 <= len(s) <= 60) or ascii_ratio(s) < 0.95:
        return False
    if re.search(r"\d", s) or not re.fullmatch(r"[A-Za-z][A-Za-z .']*", s):
        return False
    if compact_upper(s) in _NOISE_WORDS or _is_label_only(s):
        return False
    words = s.split()
    if not 1 <= len(words) <= 6:
        return False
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 3


def is_entity_like(s: str) -> bool:
    s = clean_value(s)
    if not (3 <= len(s) <= 90) or ascii_ratio(s) < 0.95:
        return False
    alpha = sum(c.isalpha() for c in s)
    if alpha < 3 or alpha / max(len(s.replace(" ", "")), 1) < 0.7:
        return False
    return compact_upper(s) not in _NOISE_WORDS


def tidy_name(s: str) -> str:
    s = clean_value(s)
    s = re.sub(r"^(mr|mrs|ms|miss|shri|smt|kumari|dr)\.?\s+", "", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


def find_labeled(lines: list[str], label: re.Pattern, validator: Callable[[str], bool],
                 exclude: Optional[re.Pattern] = None, lookahead: int = 2,
                 start: int = 0) -> tuple[Optional[str], int]:
    """Spatial line-anchoring: value right of the label, else on the next lines."""
    for i in range(start, len(lines)):
        line = lines[i]
        m = label.search(line)
        if not m or (exclude and exclude.search(line)):
            continue
        rest = clean_value(line[m.end():])
        if rest and validator(rest):
            return rest, i
        for j in range(i + 1, min(i + 1 + lookahead, len(lines))):
            cand = clean_value(lines[j])
            if not cand:
                continue
            if validator(cand):
                return cand, j
            if label.search(cand):
                break
    return None, -1


# --------------------------------------------------------------------------- #
# Dates & amounts
# --------------------------------------------------------------------------- #

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_DATE_PATTERNS = [
    re.compile(r"(?<!\d)(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*((?:19|20)\d{2})(?!\d)"),
    re.compile(r"(?<!\d)(\d{1,2})[\s\-/.,]*([A-Za-z]{3,9})[\s\-/.,]*((?:19|20)\d{2})(?!\d)"),
    re.compile(r"\b([A-Za-z]{3,9})\s+(\d{1,2}),?\s+((?:19|20)\d{2})(?!\d)"),
    re.compile(r"(?<!\d)((?:19|20)\d{2})-(\d{2})-(\d{2})(?!\d)"),
]


def _mk_date(d: int, m: int, y: int) -> Optional[str]:
    try:
        return datetime(y, m, d).strftime("%d/%m/%Y")
    except ValueError:
        return None


def find_dates(text: str) -> list[tuple[int, str]]:
    """All parseable dates in ``text`` as (position, 'DD/MM/YYYY')."""
    found: list[tuple[int, str]] = []
    for idx, pat in enumerate(_DATE_PATTERNS):
        for m in pat.finditer(text):
            g = m.groups()
            out = None
            if idx == 0:
                out = _mk_date(int(g[0]), int(g[1]), int(g[2]))
            elif idx == 1:
                mon = _MONTHS.get(g[1][:3].lower())
                out = _mk_date(int(g[0]), mon, int(g[2])) if mon else None
            elif idx == 2:
                mon = _MONTHS.get(g[0][:3].lower())
                out = _mk_date(int(g[1]), mon, int(g[2])) if mon else None
            else:
                out = _mk_date(int(g[2]), int(g[1]), int(g[0]))
            if out:
                found.append((m.start(), out))
    found.sort()
    return found


def first_date(text: str) -> Optional[str]:
    d = find_dates(text)
    return d[0][1] if d else None


_AMOUNT_RE = re.compile(
    r"(?:₹|rs\.?|inr|rupees)?\s*((?:\d{1,3}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)"
    r"(?:\s*(?:/-|cr\b|dr\b))?",
    re.I,
)


def parse_amount(s: str) -> Optional[Decimal]:
    """Pick the most plausible monetary amount inside ``s``."""
    best: Optional[Decimal] = None
    for m in _AMOUNT_RE.finditer(s):
        raw = m.group(1).replace(",", "")
        # skip percentages, years, and dates
        tail = s[m.end(): m.end() + 2]
        if "%" in tail or re.match(r"\s*[/\-]\s*\d", s[m.end():]):
            continue
        try:
            val = Decimal(raw)
        except InvalidOperation:
            continue
        if val <= 0:
            continue
        has_sep = "," in m.group(1) or "." in m.group(1)
        if not has_sep and (len(raw) > 12 or (1900 <= val <= 2100)):
            continue
        if best is None or val > best:
            best = val
    return best


def format_inr(value) -> Optional[str]:
    """Indian numbering: 1250000 -> '₹12,50,000.00'."""
    if value is None or value == "":
        return None
    if isinstance(value, str):
        parsed = parse_amount(value)
        if parsed is None:
            return value
        value = parsed
    try:
        dec = Decimal(str(value)).quantize(Decimal("0.01"))
    except InvalidOperation:
        return str(value)
    neg = dec < 0
    whole, frac = f"{abs(dec):.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return f"{'-' if neg else ''}₹{whole}.{frac}"


def amount_to_number(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    v = parse_amount(s)
    return float(v) if v is not None else None


# --------------------------------------------------------------------------- #
# Address block (up to the 6-digit PIN)
# --------------------------------------------------------------------------- #


_PIN_CONFUSABLE = str.maketrans({"O": "0", "o": "0", "D": "0", "I": "1", "l": "1", "|": "1"})
_PIN_LIKE = re.compile(r"(?<![A-Za-z0-9])([0-9OoDIl|]{3})(\s?)([0-9OoDIl|]{3})(?![A-Za-z0-9])")


def fix_pin_ocr(text: str) -> str:
    """Repair OCR letter/digit confusion inside PIN-shaped tokens ('6oo017' -> '600017').

    Only touches 6-character tokens made purely of digits and O/o/D/I/l/| with at
    least 3 real digits, so ordinary words are never altered.
    """

    def _sub(m: re.Match) -> str:
        raw = m.group(1) + m.group(3)
        if sum(c.isdigit() for c in raw) < 3 or raw.isdigit():
            return m.group(0)
        fixed = raw.translate(_PIN_CONFUSABLE)
        return fixed[:3] + m.group(2) + fixed[3:] if fixed[0] != "0" else m.group(0)

    return _PIN_LIKE.sub(_sub, text)


def _cut_at_pin(text: str) -> tuple[str, bool]:
    text = fix_pin_ocr(text)
    m = PIN_RE.search(text)
    if not m:
        return text, False
    return text[: m.start()] + m.group(1) + m.group(2), True


def _drop_regional_echo(run: str) -> str:
    """'600017 Tamil Nadu - 600017' -> 'Tamil Nadu - 600017'.

    On side-by-side bilingual cards the regional half often ends in the same
    number (PIN, house no.) that the English half repeats; with no regional letters
    in between, it sticks to the front of the English run.
    """
    # (a) a PIN that the English half repeats later: '600017 Tamil Nadu - 600017'
    m = re.match(r"([1-9]\d{5})\s*[,\-]?\s+(?=[A-Za-z])", run)
    if m and re.search(rf"(?<!\d){m.group(1)}(?!\d)", run[m.end():]):
        return run[m.end():]
    # (b) a number immediately repeated: '45 45, MG Road' (regional '45' + English '45')
    m = re.match(r"(\d+[\w/-]*)\s+(?=\1\b)", run)
    if m:
        return run[m.end():]
    return run


_RELATION = re.compile(r"\b[SDWC]\s*/\s*O\b", re.I)


def english_part(line: str) -> str:
    """The Latin-script part of a mixed-script OCR line.

    Keeps runs that contain letters; a digits-only run (e.g. the PIN printed on the
    regional side) is used only when there is no English text on the line at all.
    """
    runs = [r.strip(" ,:;-|") for r in re.split(r"[^\x00-\x7F]+", line or "")]
    runs = [_drop_regional_echo(r) for r in runs if r]
    worded = [r for r in runs if re.search(r"[A-Za-z]{2,}", r)]
    if worded:
        return " ".join(worded)
    return " ".join(r for r in runs if PIN_RE.search(fix_pin_ocr(r)))


_PIN_LABEL = re.compile(r"\b(pin\s*code|pincode|pin|postal\s*code)\b\W{0,3}", re.I)


def find_pin(lines: list[str], address: Optional[str] = None) -> Optional[str]:
    """6-digit Indian PIN ([1-9][0-9]{5}) for the address.

    Order: the PIN inside the address block; a labelled 'PIN Code: ...'; the first
    PIN after the 'Address' label; any other PIN line. Aadhaar / VID / phone
    numbers can't match (digit look-arounds) and help-desk lines are skipped.
    """
    def pin_in(text: str) -> Optional[str]:
        m = PIN_RE.search(fix_pin_ocr(text or ""))
        return m.group(1) + m.group(2) if m else None

    if address and (p := pin_in(address)):
        return p
    eng = [english_part(l) for l in lines]
    usable = [(i, e) for i, e in enumerate(eng)
              if e and not _STOP_ADDRESS.search(e) and not re.search(r"\bVID\b", e, re.I)]
    for _, e in usable:
        m = _PIN_LABEL.search(e)
        if m and (p := pin_in(e[m.end():])):
            return p
    addr_at = next((i for i, e in enumerate(eng) if re.search(r"\baddress\b", e, re.I)), -1)
    for i, e in usable:
        if i > addr_at and (p := pin_in(e)):
            return p
    return next((p for _, e in usable if (p := pin_in(e))), None)


def extract_address(lines: list[str], label: re.Pattern = re.compile(r"\baddress\b", re.I),
                    max_lines: int = 10, require_pin: bool = False, extra_stop: Optional[re.Pattern] = None,
                    relation_start: bool = True, exclude: Iterable[str] = ()) -> Optional[str]:
    """Address block up to the 6-digit PIN.

    ``extra_stop``: document-specific labels that end the block (DL: Blood Group,
    Validity...). ``relation_start``: on Aadhaar the address opens with 'S/O ...';
    on a DL that is a separate field, so it must not start the address.
    ``exclude``: values already used by other fields (name, relation) never join it.
    """
    excluded = {compact_upper(e) for e in exclude if e}

    def stops(t: str) -> bool:
        return bool(_STOP_ADDRESS.search(t) or (extra_stop and extra_stop.search(t))
                    or (excluded and compact_upper(t) in excluded))

    start = -1
    first = ""
    for i, line in enumerate(lines):
        eng = english_part(line)
        m = label.search(eng)
        if m:
            start, first = i, eng[m.end():]
            break
    if start < 0 and relation_start:
        for i, line in enumerate(lines):
            eng = english_part(line)
            m = re.search(r"\b([SDWC]\s*/\s*O|[SDWC]\s+O)\b", eng, re.I)
            if m:
                start, first = i, eng[m.start():]
                break
    if start < 0:
        # fallback: the PIN line plus the lines just above it
        for i, line in enumerate(lines):
            eng = english_part(line)
            if PIN_RE.search(fix_pin_ocr(eng)) and not stops(eng):
                block = [english_part(l) for l in lines[max(0, i - 3): i + 1]]
                block = [b for b in block if b and not stops(b)]
                text, _ = _cut_at_pin(", ".join(clean_value(b) for b in block))
                return _tidy_address(text) or None
        return None

    parts: list[str] = []
    pin_found = False
    candidates = [first] + lines[start + 1: start + 1 + max_lines]
    for k, raw in enumerate(candidates):
        # Bilingual cards print the regional-language address beside the English one, so
        # OCR lines mix scripts: keep the English part; skip purely regional lines
        # instead of ending the address there (the PIN usually comes after them).
        seg = clean_value(english_part(raw) if k > 0 else raw)
        if not seg:
            continue
        if k > 0 and stops(seg):
            if parts:
                break
            continue
        if _AADHAAR_IN_TEXT.search(normalize_digits_line(seg)) and k > 0:
            break
        if not parts and relation_start:
            # Addresses open with the relation marker; anything before it on the first
            # line is OCR junk from the regional-language half (e.g. '3,12 S/O Ramesh').
            m = _RELATION.search(seg)
            if m and m.start() > 0:
                seg = seg[m.start():]
        seg, pin_found = _cut_at_pin(seg)
        parts.append(seg)
        if pin_found:
            break
    if require_pin and not pin_found:
        return None
    return _tidy_address(", ".join(parts)) or None


def _tidy_address(s: str) -> str:
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"(,\s*){2,}", ", ", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip(" ,:-")


# --------------------------------------------------------------------------- #
# Extraction context
# --------------------------------------------------------------------------- #


@dataclass
class Ctx:
    lines: list[str]
    validations: list[Validation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    hints: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    def check(self, fld: str, ok: bool, ok_label: str, bad_label: str) -> None:
        self.validations.append(Validation(field=fld, label=ok_label if ok else bad_label, ok=ok))


def _dob(lines: list[str]) -> Optional[str]:
    lab = re.compile(r"(date\s*of\s*birth|\bdob\b|birth|d\.o\.b)", re.I)
    for i, line in enumerate(lines):
        if lab.search(line):
            for cand in [line] + lines[i + 1: i + 3]:
                d = first_date(cand)
                if d:
                    return d
    yob = re.search(r"(year\s*of\s*birth|\byob\b)\D{0,5}((?:19|20)\d{2})", "\n".join(lines), re.I)
    if yob:
        return yob.group(2)
    for line in lines:
        d = first_date(line)
        if d:
            return d
    return None


# --------------------------------------------------------------------------- #
# PAN
# --------------------------------------------------------------------------- #

_PAN_HEADER = re.compile(r"(income|tax|department|govt|government|india)", re.I)


def extract_pan(ctx: Ctx) -> PANFields:
    lines = ctx.lines
    out = PANFields()
    pan, repaired = find_pattern(lines, PAN_RE, 10, "LLLLLDDDDL", is_valid_pan)
    holder_ok = pan is not None
    if pan is None:
        # Exact [A-Z]{5}[0-9]{4}[A-Z] read whose 4th char is not a holder type (e.g. the
        # specimen "ABCDE1234F"): keep it for the operator, flagged - never discard a clean read.
        # Exact matches only here (no O/0-style repair), so noise cannot produce a PAN.
        pan = next((m.group(0) for l in lines for m in PAN_RE.finditer(re.sub(r"[^A-Z0-9]", "", l.upper()))), None)
        if pan:
            ctx.warnings.append(
                f"PAN 4th character '{pan[3]}' is not a standard holder type (P, C, H, F, A, T, B, L, J, G) - "
                "specimen card or OCR error; please verify.")
    out.pan_number = pan
    if repaired:
        ctx.warnings.append("PAN number was reconstructed from OCR-confused characters; please verify.")

    father_lab = re.compile(r"(father\W*'?\W*s?\W*name|pita|father)", re.I)
    name_lab = re.compile(r"\bname\b", re.I)
    father, _ = find_labeled(lines, father_lab, is_name_like)
    name, _ = find_labeled(lines, name_lab, is_name_like, exclude=re.compile(r"father|pita", re.I))

    if not name or not father:
        # Legacy PAN layout: NAME, FATHER'S NAME, DOB under the header, no labels.
        hdr = max((i for i, l in enumerate(lines) if _PAN_HEADER.search(l)), default=-1)
        dob_idx = next((i for i, l in enumerate(lines) if i > hdr and first_date(l)), len(lines))
        block = [tidy_name(l) for l in lines[hdr + 1: dob_idx] if is_name_like(l)]
        if not name and block:
            name = block[0]
        if not father and len(block) > 1:
            father = block[1] if block[1] != name else (block[2] if len(block) > 2 else None)

    out.name = tidy_name(name) if name else None
    out.father_name = tidy_name(father) if father else None
    out.dob = _dob(lines)
    ctx.check("pan_number", is_pan_format(out.pan_number), "PAN Format Valid", "PAN Not Found / Invalid")
    if out.pan_number and not holder_ok:
        ctx.check("pan_number", False, "", f"PAN Holder Type '{out.pan_number[3]}' Unusual")
    return out


# --------------------------------------------------------------------------- #
# Aadhaar
# --------------------------------------------------------------------------- #


def find_aadhaar_numbers(lines: list[str]) -> list[str]:
    counts: dict[str, int] = {}
    for line in lines:
        if re.search(r"\bVID\b", line, re.I):
            continue
        norm = normalize_digits_line(line)
        for m in re.finditer(r"(?<![\d])(?<!\d\s)([2-9]\d{3})[\s-]?(\d{4})[\s-]?(\d{4})(?![\d])(?!\s\d)", norm):
            digits = "".join(m.groups())
            if is_valid_aadhaar(digits):
                counts[digits] = counts.get(digits, 0) + 1
    return sorted(counts, key=lambda d: -counts[d])


def extract_aadhaar(ctx: Ctx) -> AadhaarFields:
    lines = ctx.lines
    out = AadhaarFields()
    nums = find_aadhaar_numbers(lines)
    if nums:
        out.aadhaar_number = format_aadhaar(nums[0])
    else:
        raw = re.search(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)", "\n".join(normalize_digits_line(l) for l in lines))
        if raw:
            ctx.warnings.append("A 12-digit number was found but failed the Verhoeff checksum; it was discarded.")

    # Name: line above DOB / YoB / Gender (card), or after "To" (e-Aadhaar letter), or labelled.
    name = None
    anchor = re.compile(r"(dob|date\s*of\s*birth|year\s*of\s*birth|yob|birth|\bmale\b|\bfemale\b)", re.I)
    for i, line in enumerate(lines):
        if anchor.search(line):
            for j in range(i - 1, max(-1, i - 4), -1):
                if is_name_like(lines[j]):
                    name = lines[j]
                    break
            if name:
                break
    if not name:
        for i, line in enumerate(lines):
            if re.fullmatch(r"\s*to\s*,?\s*", line, re.I):
                for cand in lines[i + 1: i + 4]:
                    if is_name_like(cand):
                        name = cand
                        break
                break
    if not name:
        name, _ = find_labeled(lines, re.compile(r"\bname\b", re.I), is_name_like)
    out.name = tidy_name(name) if name else None
    from .doc_extractors import aadhaar_dob, aadhaar_gender

    out.dob = aadhaar_dob(lines)
    out.gender = aadhaar_gender(ctx.text)

    out.address = extract_address(lines)
    out.pin_code = find_pin(lines, out.address)
    if out.pin_code and out.address and not PIN_RE.search(out.address):
        out.address = f"{out.address}, {out.pin_code}"  # address always runs up to the PIN
    elif out.pin_code and not out.address:
        ctx.warnings.append("PIN code found but no address block - upload the back side for the full address.")

    phone = None
    lab = re.compile(r"(mobile|mob\.?|phone|ph\.?|contact)\s*(no\.?|number)?", re.I)
    for i, line in enumerate(lines):
        if lab.search(line):
            for cand in [line] + lines[i + 1: i + 2]:
                m = re.search(r"(?<!\d)(?:\+?91[\s-]?)?([6-9]\d{4}\s?\d{5})(?!\d)", normalize_digits_line(cand))
                if m:
                    phone = re.sub(r"\s", "", m.group(1))
                    break
        if phone:
            break
    if not phone:
        aad = set(nums)
        for line in lines:
            m = re.search(r"(?<![\d\s])(?:\+?91[\s-]?)?([6-9]\d{9})(?!\d)", normalize_digits_line(line))
            if m and not any(m.group(1) in a for a in aad):
                phone = m.group(1)
                break
    out.phone_number = phone

    ctx.check("aadhaar_number", bool(out.aadhaar_number), "Verhoeff Validated", "Aadhaar Not Found / Checksum Failed")
    if out.address or out.pin_code:
        ctx.check("pin_code", bool(out.pin_code), "PIN Code Found", "PIN Code Missing")
    return out


# --------------------------------------------------------------------------- #
# Voter ID (EPIC)
# --------------------------------------------------------------------------- #


def extract_voter(ctx: Ctx) -> VoterFields:
    lines = ctx.lines
    out = VoterFields()
    epic, repaired = find_pattern(lines, EPIC_RE, 10, "LLLDDDDDDD", is_valid_epic)
    out.epic_number = epic
    if repaired:
        ctx.warnings.append("EPIC number was reconstructed from OCR-confused characters; please verify.")

    rel_lab = re.compile(r"(father|husband|mother|relation|guardian)\W*'?\W*s?\W*(name)?", re.I)
    name_lab = re.compile(r"(elector\W*'?\W*s?\W*name|\bname\b)", re.I)
    name, _ = find_labeled(lines, name_lab, is_name_like, exclude=rel_lab)
    rel, _ = find_labeled(lines, rel_lab, is_name_like)
    out.name = tidy_name(name) if name else None
    out.father_or_husband_name = tidy_name(rel) if rel else None
    out.address = extract_address(lines)
    ctx.check("epic_number", is_valid_epic(out.epic_number), "EPIC Format Valid", "EPIC Not Found / Invalid")
    return out


# --------------------------------------------------------------------------- #
# Driving Licence
# --------------------------------------------------------------------------- #

# State / UT codes used in Sarathi DL numbers (incl. legacy OR, UA, CG/CT, TS/TG).
DL_STATE_CODES = set("AN AP AR AS BR CH CG CT DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL "
                     "OD OR PB PY RJ SK TG TN TR TS UA UK UP WB".split())
# SS RR[X] YYYY NNNNNNN  ->  e.g. TN01 20110012345, or TN78Z 20170005135 where the RTO
# code carries a letter suffix (several Tamil Nadu unit offices: 78Z, 01W, 37Z ...).
DL_RE = re.compile(r"[A-Z]{2}[0-9]{2}[A-Z]?(?:19|20)[0-9]{2}[0-9]{7}")
_DL_PARTS = re.compile(r"([A-Z]{2})([0-9]{2}[A-Z]?)((?:19|20)[0-9]{2})([0-9]{7})")


def is_valid_dl(dl: Optional[str]) -> bool:
    m = _DL_PARTS.fullmatch(re.sub(r"[\s-]", "", dl or "").upper())
    return bool(m) and m.group(1) in DL_STATE_CODES and 1950 <= int(m.group(3)) <= datetime.now().year


def format_dl(dl: str) -> str:
    m = _DL_PARTS.fullmatch(re.sub(r"[\s-]", "", dl).upper())
    return f"{m.group(1)}{m.group(2)} {m.group(3)}{m.group(4)}" if m else dl


def find_dl_number(lines: list[str]) -> tuple[Optional[str], bool]:
    """Sarathi-format DL number (state code checked); OCR O/0-style repair allowed."""
    dl, repaired = find_pattern(lines, DL_RE, 15, "LLDDDDDDDDDDDDD", is_valid_dl)
    if not dl:
        dl, repaired = find_pattern(lines, DL_RE, 16, "LLDDLDDDDDDDDDDD", is_valid_dl)
    return (format_dl(dl) if dl else None), repaired


_DL_DATE_LABELS = re.compile(
    r"(?P<dob>date\s*of\s*birth|birth\s*date|\bd\.?\s*o\.?\s*b\b)"
    r"|(?P<issue>date\s*of\s*(?:first\s*)?issue|(?:first\s*)?issue\s*date|issued\s*on|\bd\.?\s*o\.?\s*i\b)"
    r"|(?P<nt>valid(?:ity)?\s*(?:till|upto|up\s*to)?\s*\(?\s*n\.?\s*t\.?\s*\)?)"
    r"|(?P<tr>valid(?:ity)?\s*(?:till|upto|up\s*to)?\s*\(?\s*t\.?\s*r\.?\s*\)?)"
    r"|(?P<valid>valid(?:ity)?\s*(?:till|upto|up\s*to|thru|through)?|expiry\s*date|date\s*of\s*expiry)",
    re.I)


def _dl_labelled_dates(lines: list[str]) -> dict[str, str]:
    """Map DL date labels to dates.

    Handles 'Label: date' on one line and the grid layout of new cards, where
    several labels share a line and their dates sit in the same order on the next.
    """
    out: dict[str, str] = {}
    for i, line in enumerate(lines):
        labels = [(m.start(), m.end(), m.lastgroup) for m in _DL_DATE_LABELS.finditer(line)]
        if not labels:
            continue
        kinds = {k for _, _, k in labels}
        if kinds & {"nt", "tr", "valid"} and "issue" not in kinds:
            # OCR often drops 'of Issue': a bare 'Date' in the same header row is the issue date
            for bm in re.finditer(r"\bdate\b(?!\s*of\s*birth)", line, re.I):
                if not any(a <= bm.start() < b for a, b, _ in labels):
                    labels.append((bm.start(), bm.end(), "issue"))
            labels.sort()
        pending = []
        for k, (_, m_end, kind) in enumerate(labels):
            seg_end = labels[k + 1][0] if k + 1 < len(labels) else len(line)
            d = first_date(line[m_end:seg_end])
            if d:
                out.setdefault(kind, d)
            else:
                pending.append(kind)
        if pending and i + 1 < len(lines):
            nxt = [d for _, d in find_dates(lines[i + 1])]
            if len(nxt) >= len(pending):  # grid layout: labels and dates in the same order
                for kind, d in zip(pending, nxt):
                    out.setdefault(kind, d)
            elif len(pending) == 1 and nxt:
                out.setdefault(pending[0], nxt[0])
    return out


def _as_date(s: Optional[str]) -> Optional[datetime]:
    try:
        return datetime.strptime(s, "%d/%m/%Y") if s else None
    except ValueError:
        return None


_BLOOD_RE = re.compile(
    r"(?<![A-Za-z0-9])(AB|A|B|O|0)\s*(\+\s*ve|-\s*ve|\+|-|−|positive|negative|pos\b|neg\b|\(\s*[+-]\s*\)?|\s*ve\b)",
    re.I)


def _norm_blood(m: re.Match) -> Optional[str]:
    grp = m.group(1).upper().replace("0", "O")
    sign = m.group(2).lower().replace(" ", "")
    if sign.startswith(("+", "pos", "(+")):
        return grp + "+"
    if sign.startswith(("-", "−", "neg", "(-")):
        return grp + "-"
    return None


def find_blood_group(lines: list[str]) -> Optional[str]:
    return find_blood_group_ex(lines)[0]


_DATE_ANY = re.compile(r"\d{1,2}\s*[/\-.]\s*\d{1,2}\s*[/\-.]\s*\d{2,4}")


def find_blood_group_ex(lines: list[str]) -> tuple[Optional[str], bool]:
    """-> (blood group, repaired). ``repaired`` when OCR read '+' as '4' ('04' -> 'O+')."""
    lab = re.compile(r"(blood\s*group|blood\s*grp|\bb\.?\s*g\.?(?=\s*[:\-]|\s*$|\s+(?:AB|A|B|O|0)\s*[+-]))", re.I)
    for i, line in enumerate(lines):
        m = lab.search(line)
        if not m:
            continue
        cands = [line[m.end():]] + lines[i + 1:i + 2]
        for cand in cands:
            bm = _BLOOD_RE.search(cand)
            if bm and (bg := _norm_blood(bm)):
                return bg, False
        for cand in cands:  # label context only: '+' read as '4' -> 'O4' / '04' / 'B4'
            bm = re.search(r"(?<![\w\-/])(AB|A|B|O|0)\s*4(?![\w\-/])", _DATE_ANY.sub(" ", cand))
            if bm:
                return bm.group(1).upper().replace("0", "O") + "+", True
    # no label: accept a single unambiguous standalone token like 'B+'
    # strict: sign glued to the group ('B+', 'O-ve') or spelled out ('AB Positive')
    hits = {bg for l in lines for bm in re.finditer(
        r"(?<![A-Za-z0-9])(AB|A|B|O)(?:([+-])(?:ve)?(?=\s|$|[,.;)])|\s+(positive|negative)\b)", l, re.I)
        if (bg := bm.group(1).upper() + ("+" if (bm.group(2) or bm.group(3)).lower().startswith(("+", "p")) else "-"))}
    return (hits.pop() if len(hits) == 1 else None), False


_DL_RELATION_LAB = re.compile(
    r"(son\s*/\s*daughter\s*/\s*wife\s*of|son\s*/\s*wife\s*/\s*daughter\s*of|s\s*/\s*d\s*/\s*w\s*of|"
    r"s\s*/\s*w\s*/\s*d\s*of|s\s*/\s*dw\s*of|sdw\s*of|s\s*/\s*d\s*/\s*w\S*|\b[sdw]\s*/\s*o\b|"
    r"\bson\s*/\s*\S*|"  # OCR-damaged 'Son/Daughter/Wife of' e.g. 'Son/DaugnterNifeof'
    r"father'?s?\s*name|husband'?s?\s*name|guardian'?s?\s*name|\bfather\b|\bhusband\b)\s*:?", re.I)


_DL_ADDRESS_LAB = re.compile(r"\b(?:permanent\s+|present\s+|residential\s+)?(?:address|addr\.?)\b\s*:?|\badd\s*:", re.I)
# Labels that follow the address on a DL - the block must end there if no PIN was printed.
_DL_ADDRESS_STOP = re.compile(
    r"(licen[cs]ing\s+authority|\bvalid|issue\s*date|date\s+of|\bd\.?o\.?[bi]\b|blood|\bb\.?g\.?\s*:|"
    r"class\s+of\s+vehicle|\bcov\b|\bmcwg\b|\blmv\b|ignature|authorit|issuin|holder|\bform\s*\d|"
    r"\brule\s*\d|\bbadge|emergency|organ\s+donor|"
    r"\bname\b|son\s*/|s\s*/\s*d\s*/\s*w|\b[sdw]\s*/\s*o\b|\bdl\s*no|licen[cs]e\s*no|driving\s+licen)", re.I)


def extract_dl(ctx: Ctx) -> DLFields:
    lines = ctx.lines
    out = DLFields()
    out.dl_number, repaired = find_dl_number(lines)
    if repaired:
        ctx.warnings.append("DL number was reconstructed from OCR-confused characters; please verify.")
    if not out.dl_number:
        # Older / non-Sarathi formats: take the labelled value as printed, flagged.
        lab = re.compile(r"\b(?:dl|licen[cs]e)\s*(?:no|number|#)\.?\s*[:\-]?\s*", re.I)
        for line in lines:
            m = lab.search(line)
            if m:
                v = re.sub(r"\s{2,}", " ", line[m.end():]).strip(" :-")
                v = v.split("  ")[0]
                if re.search(r"\d", v) and 6 <= len(re.sub(r"\W", "", v)) <= 20:
                    out.dl_number = v.upper()
                    ctx.warnings.append("DL number is not in the standard SS-RR-YYYY-NNNNNNN format; please verify.")
                    break

    name, _ = find_labeled(lines, re.compile(r"\bname\b\s*:?", re.I), is_name_like, exclude=_DL_RELATION_LAB)
    rel, rel_i = find_labeled(lines, _DL_RELATION_LAB, is_name_like)
    if not name and rel_i > 0:
        # unlabelled card: the holder's name is printed right above the 'S/O ...' line
        for j in range(rel_i - 1, max(-1, rel_i - 3), -1):
            if _DL_RELATION_LAB.search(lines[j]):
                continue
            if is_name_like(lines[j]) and compact_upper(lines[j]) not in ("DRIVINGLICENCE", "DRIVINGLICENSE"):
                name = lines[j]
                break
    out.name = tidy_name(name) if name else None
    out.relation_name = tidy_name(rel) if rel else None

    # Address + PIN. DL numbers and dates are kept out so their digits can never pose as a PIN.
    addr_lines = [l for l in lines if not DL_RE.search(re.sub(r"[^A-Z0-9]", "", l.upper()))]
    out.address = extract_address(addr_lines, label=_DL_ADDRESS_LAB, extra_stop=_DL_ADDRESS_STOP,
                                  relation_start=False, exclude=(out.name, out.relation_name))
    out.pin_code = find_pin([l for l in addr_lines if not find_dates(l)], out.address)
    if out.pin_code and out.address and not PIN_RE.search(out.address):
        out.address = f"{out.address}, {out.pin_code}"
    elif out.pin_code and not out.address:
        ctx.warnings.append("PIN code found but no address block - upload the back side for the full address.")
    if out.address and not out.pin_code and (pm := re.search(r"(?<!\d)\d{4,5}\s*$", out.address)):
        ctx.warnings.append(f"PIN looks incomplete (read '{pm.group(0).strip()}', a PIN has 6 digits) - a faint digit "
                            "was probably missed; please enter the PIN code.")

    d = _dl_labelled_dates(lines)
    out.dob = d.get("dob")
    out.date_of_issue = d.get("issue")
    out.valid_till = d.get("nt") or d.get("valid") or d.get("tr")
    # Unlabelled dates: DOB is the earliest, validity the latest, issue in between.
    if not (out.dob and out.date_of_issue and out.valid_till):
        known = {out.dob, out.date_of_issue, out.valid_till}
        rest = sorted({dt for l in lines for _, dt in find_dates(l)} - known, key=lambda s: _as_date(s) or datetime.min)
        rest = [r for r in rest if _as_date(r)]
        if rest and not out.dob and (_as_date(rest[0]).year <= datetime.now().year - 16):
            out.dob = rest.pop(0)
        if rest and not out.valid_till and _as_date(rest[-1]) > datetime.now():
            out.valid_till = rest.pop()
        if rest and not out.date_of_issue:
            past = [r for r in rest if _as_date(r) <= datetime.now()]
            out.date_of_issue = past[-1] if past else None
    out.blood_group, bg_repaired = find_blood_group_ex(lines)
    if bg_repaired:
        ctx.warnings.append(f"Blood group read as '{out.blood_group[:-1]}4' and corrected to {out.blood_group} "
                            "(OCR often reads '+' as '4'); please verify.")
    if out.valid_till and out.date_of_issue:
        vt, di = _as_date(out.valid_till), _as_date(out.date_of_issue)
        if vt and di and vt < di:  # a licence can't expire before it is issued
            out.valid_till, out.date_of_issue = out.date_of_issue, out.valid_till
            ctx.warnings.append("Date of Issue and Valid Till were swapped by layout; corrected - please verify.")

    ctx.check("dl_number", is_valid_dl(out.dl_number), "DL Format Valid", "DL No. Not Found / Non-standard")
    if out.address or out.pin_code:
        ctx.check("pin_code", bool(out.pin_code), "PIN Code Found", "PIN Code Missing")
    vt = _as_date(out.valid_till)
    if vt:
        ok = vt.date() >= datetime.now().date()
        ctx.check("valid_till", ok, "Licence Valid", "Licence Expired")
    return out


# --------------------------------------------------------------------------- #
# Bank cheque (CTS-2010)
# --------------------------------------------------------------------------- #

# IFSC prefix -> bank. Used to name the bank when the logo/name is not OCR-readable
# and to cross-check the printed name.
IFSC_BANKS = {
    "SBIN": "State Bank of India", "HDFC": "HDFC Bank", "ICIC": "ICICI Bank", "UTIB": "Axis Bank",
    "KKBK": "Kotak Mahindra Bank", "PUNB": "Punjab National Bank", "BARB": "Bank of Baroda",
    "CNRB": "Canara Bank", "UBIN": "Union Bank of India", "IDIB": "Indian Bank", "IOBA": "Indian Overseas Bank",
    "BKID": "Bank of India", "CBIN": "Central Bank of India", "IBKL": "IDBI Bank", "YESB": "Yes Bank",
    "INDB": "IndusInd Bank", "FDRL": "Federal Bank", "SIBL": "South Indian Bank", "KVBL": "Karur Vysya Bank",
    "CIUB": "City Union Bank", "TMBL": "Tamilnad Mercantile Bank", "KARB": "Karnataka Bank", "UCBA": "UCO Bank",
    "MAHB": "Bank of Maharashtra", "PSIB": "Punjab & Sind Bank", "IDFB": "IDFC First Bank", "RATN": "RBL Bank",
    "BDBL": "Bandhan Bank", "AUBL": "AU Small Finance Bank", "DCBL": "DCB Bank", "DLXB": "Dhanlaxmi Bank",
    "JAKA": "Jammu & Kashmir Bank", "ESFB": "Equitas Small Finance Bank", "LAVB": "Lakshmi Vilas Bank",
    "CSBK": "CSB Bank", "UJVN": "Ujjivan Small Finance Bank", "SCBL": "Standard Chartered Bank",
    "CITI": "Citibank", "HSBC": "HSBC", "DBSS": "DBS Bank", "SRCB": "Saraswat Co-operative Bank",
    "COSB": "Cosmos Co-operative Bank", "TJSB": "TJSB Sahakari Bank", "SVCB": "SVC Co-operative Bank",
    "APGB": "Andhra Pradesh Grameena Vikas Bank", "KVGB": "Karnataka Vikas Grameena Bank",
}
_BANK_ALIASES = {"STATEBANKOFINDIA": "State Bank of India", "SBI": "State Bank of India",
                 "PNB": "Punjab National Bank", "IDFCFIRSTBANK": "IDFC First Bank", "AXISBANK": "Axis Bank",
                 "JKBANK": "Jammu & Kashmir Bank", "JAMMUANDKASHMIRBANK": "Jammu & Kashmir Bank",
                 "PUNJABANDSINDBANK": "Punjab & Sind Bank"}


def _bank_keys() -> list[tuple[str, str]]:
    keys = {re.sub(r"[^A-Z]", "", n.upper()): n for n in IFSC_BANKS.values()}
    keys.update(_BANK_ALIASES)
    return sorted(keys.items(), key=lambda kv: -len(kv[0]))  # longest first: 'State Bank of India' before 'Bank of India'


def find_bank_name(lines: list[str], top: int = 10) -> tuple[Optional[str], int]:
    """Bank printed at the top of the cheque (exact, then fuzzy for OCR damage)."""
    import difflib

    keys = _bank_keys()
    for i, line in enumerate(lines[:top]):
        compact = re.sub(r"[^A-Z]", "", line.upper())
        for key, name in keys:
            if len(key) >= 5 and key in compact or (len(key) < 5 and re.search(rf"\b{key}\b", line.upper())):
                return name, i
    for i, line in enumerate(lines[:top]):
        compact = re.sub(r"[^A-Z]", "", line.upper())
        for key, name in keys:
            if len(key) < 8:
                continue
            for j in range(0, max(1, len(compact) - len(key) + 1)):
                if difflib.SequenceMatcher(None, compact[j:j + len(key)], key).ratio() >= 0.86:
                    return name, i
    return None, -1


def find_ifsc(lines: list[str]) -> Optional[str]:
    """IFSC [A-Z]{4}0[A-Z0-9]{6}; tolerates 'IFS Code:' labels, an O read for the 5th-char 0,
    and a code split by OCR into two tokens.

    Lines carrying an 'IFS' label are searched first. Elsewhere a candidate must start
    with a known bank prefix: running text glued by OCR ('...INDIA COMMERCIAL' ->
    'DIAC0MMERCI', 'COIMBATORE 6410' -> 'MBAT0RE6410') otherwise looks like an IFSC.
    """
    labelled = [l for l in lines if re.search(r"IFS", l.upper())]
    for l in labelled:
        m = re.search(r"IFS\w*\s*(?:CODE|C0DE|C0de)?\s*[:\-.]?\s*([A-Z0-9 ]{11,13})", l.upper().replace("C0DE", "CODE"))
        if m:
            tok = m.group(1).replace(" ", "")[:11]
            cand = tok[:4] + "0" + tok[5:] if len(tok) == 11 and tok[4] in "0O" else tok
            if is_valid_ifsc(cand) and sum(c.isdigit() for c in cand[5:]) >= 2:
                return cand
    for line in labelled + [l for l in lines if l not in labelled]:
        toks = re.findall(r"[A-Z0-9]+", line.upper())
        for tok in toks + [a + b for a, b in zip(toks, toks[1:])]:
            for m in re.finditer(r"(?=([A-Z]{4}[0O][A-Z0-9]{6}))", tok):
                cand = m.group(1)
                cand = cand[:4] + "0" + cand[5:]
                if not is_valid_ifsc(cand) or sum(c.isdigit() for c in cand[5:]) < 2:
                    continue
                if cand[:4] in IFSC_BANKS or (re.search(r"IFS", line.upper()) and len(tok) in (11, 15, 16, 22)):
                    return cand
    return None


def _segments(line: str) -> list[str]:
    """Columns printed on one row (cheque-mode OCR separates them with 3+ spaces)."""
    return [s.strip() for s in re.split(r"\s{3,}", line) if s.strip()]


_CHEQUE_NOISE = re.compile(
    r"valid\s*for\s*(?:three|3|03)\s*months(?:\s*only)?(?:\s*from\s*the\s*date\s*of\s*(?:issue|cheque))?|"
    r"(?-i:\b(?:[DMY]\s+){2,}[DMY]\b)|\bD\s*D\s*M\s*M\s*Y\s*Y\s*Y\s*Y\b|\bCTS[\s\-]*2010\b|\bnot\s+over\b.*$", re.I)
_BRANCH_STOP = re.compile(
    r"(\bIFS|\bIFSC|\bMICR\b|^\s*pay\b|\brupees\b|\bbearer\b|\border\b|\ba\s*/\s*c\b|\baccount\b|"
    r"\bsign\b|signator|\bvalid\b|₹|\bRs\.?\s*\d|\bdate\b)", re.I)


def _branch_name(lines: list[str], bank_idx: int, ifsc_idx: int) -> Optional[str]:
    """Branch name printed under the bank name (left column). Prefers the line that
    says 'BRANCH'; drops 'Branch Code', IFSC text and the right-hand column."""
    start = bank_idx + 1 if bank_idx >= 0 else max(0, ifsc_idx - 3) if ifsc_idx >= 0 else -1
    if start < 0:
        return None
    cands = []
    for line in lines[start:start + 5]:
        segs = _segments(line)
        seg = _CHEQUE_NOISE.sub(" ", segs[0] if segs else "")
        seg = re.sub(r"\(?\s*branch\s*code\s*[:\-]?\s*\w*\s*\)?", " ", seg, flags=re.I)
        m = _BRANCH_STOP.search(seg)
        head = clean_value(seg[:m.start()] if m else seg)
        if head and len(re.findall(r"[A-Za-z]", head)) >= 3 and not _CHEQUE_EXCLUDE.search(head):
            cands.append(head)
        if m:
            break
    if not cands:
        return None
    named = [c for c in cands if re.search(r"\bbranch\b", c, re.I)]
    return _tidy_address(named[0] if named else cands[0])


_SIGN_ANCHOR = re.compile(r"(please\s*sign\s*above|sign\s*above|authori[sz]ed\s*signator|signatory)", re.I)
_NOT_HOLDER = re.compile(r"(sign|signator|please|\bbank\b|branch|rupees|bearer|\bpay\b|valid|a\s*/\s*c|\bifs|"
                         r"micr|cts|\bdate\b|payable|cheque|order|only|cancel)", re.I)


_WATERMARK_TOKEN = re.compile(r"(STATE|BANK|INDIA|NDIA|INDA|NDLA|OFIN)", re.I)


def _holder_candidate(seg: str) -> Optional[str]:
    # watermark micro-text ('RdIEE市STATEBANKOF NDIA ...') and non-Latin OCR junk are not the name
    toks = seg.split()
    if any(re.search(r"[^\x00-\x7F]", t) or _WATERMARK_TOKEN.search(t) for t in toks):
        keep = []
        for t in reversed(toks):  # the name is the clean tail of the line
            if re.search(r"[^\x00-\x7F]", t) or _WATERMARK_TOKEN.search(t) or (re.search(r"[a-z]", t) and re.search(r"[A-Z]{2}", t)):
                break
            keep.insert(0, t)
        seg = " ".join(keep)
    # drop printed cheque markings first ('CTS-2010 RAVI KUMAR' when columns were not separated)
    s = re.sub(r"^\s*(for|m\s*/\s*s\.?)\s+", "", clean_value(_CHEQUE_NOISE.sub(" ", seg)), flags=re.I)
    s = _SIGN_ANCHOR.sub("", s).strip(" ,.:-")
    if not s or _NOT_HOLDER.search(s) or re.search(r"\d{3,}", s):
        return None
    return s if is_entity_like(s) and len(s.split()) <= 8 else None


def _account_holder(lines: list[str], micr_idx: int) -> Optional[str]:
    anchor = next((i for i in range(len(lines) - 1, -1, -1) if _SIGN_ANCHOR.search(lines[i])), -1)
    if anchor >= 0:
        # same row, left of 'Please sign above' (rare) is skipped; look at the rows just above, right-most first
        for j in range(anchor - 1, max(-1, anchor - 4), -1):
            for seg in reversed(_segments(lines[j])):
                if (name := _holder_candidate(seg)):
                    return name
        m = _SIGN_ANCHOR.search(lines[anchor])
        if m and (name := _holder_candidate(lines[anchor][:m.start()].split("   ")[-1])):
            return name
    # no anchor: right-most name-like segment in the rows just above the MICR band
    end = micr_idx if micr_idx >= 0 else len(lines)
    for j in range(end - 1, max(-1, end - 4), -1):
        segs = _segments(lines[j])
        if len(segs) > 1 and (name := _holder_candidate(segs[-1])):
            return name
    return None


# Printed figures that are NOT the account number / amount: SBI 'Prefix: 012345',
# 'VALID UPTO 10 LACS', 'NOT OVER RS 10,00,000', 'Payable at par', branch codes, phones.
_CHEQUE_EXCLUDE = re.compile(
    r"(prefix|\blacs?\b|\blakhs?\b|valid\s*up\s*to|valid\s*for\s*rs|not\s*(?:valid\s*)?(?:over|above|exceeding)|"
    r"payable\s*at\s*par|branch\s*code|\bph(?:one)?\b\.?|\btel\b|\bfax\b|multi\s*-?\s*city|\bcbs\s*code)", re.I)
# the limit / prefix PHRASES themselves (removed in place, so an account number printed on
# the same line - 'A/c No. 31804505769 VALID FOR Rs. 10.00 Lacs & UNDER' - survives)
_EXCLUDE_PHRASES = re.compile(
    r"(prefix\s*[:\-]?\s*[A-Z0-9]*|valid\s*(?:up\s*to|for)?\s*(?:rs\.?)?\s*[\d.,]*\s*(?:lacs?|lakhs?)\b.*|"
    r"valid\s*for\s*rs\.?\s*[\d.,]*.*|not\s*(?:valid\s*)?(?:over|above|exceeding)\s*(?:rs\.?)?\s*[\d,.]*.*|"
    r"cbs\s*code\s*[:\-]?\s*\d*|branch\s*code\s*[:\-]?\s*\d*)", re.I)
_ACCT_LABEL = re.compile(
    r"(?:(?:sb|s\.b\.|ca|cc|od|nre|nro|savings|current)\s*)?(?:a\s*/\s*c\.?\s*(?:no|number|num)?|"
    r"acc(?:oun)?t\.?\s*(?:no|number|num))\.?\s*[:\-]?", re.I)


def _strip_excluded(line: str) -> str:
    """Remove limit / prefix / branch-code phrases from one OCR line, keeping the rest."""
    segs = [_EXCLUDE_PHRASES.sub(" ", s).strip() for s in (_segments(line) or [line])]
    return "   ".join(s for s in segs if s and not _CHEQUE_EXCLUDE.search(s))


def _join_boxed_digits(s: str) -> str:
    # account numbers printed one digit per box: '3 0 1 2|3 4' -> '301234' (single separators only)
    return re.sub(r"(?<=\d)[ |\-](?=\d)", "", s)


def _cheque_account_number(lines: list[str], exclude: set[str], bank: Optional[str] = None) -> Optional[str]:
    clean = [_strip_excluded(l) for l in lines]
    micr_like = {e for e in exclude if e and len(e) == 9}

    def ok(v: str) -> bool:
        # reject figures that ARE (part of) the MICR band or contain the MICR code
        return (v.isdigit() and 9 <= len(v) <= 18 and v not in exclude and not any(e and v in e for e in exclude)
                and not any(m in v for m in micr_like))

    for i, line in enumerate(clean):  # 1) the 'A/c No.' box
        m = _ACCT_LABEL.search(line)
        if not m:
            continue
        for cand in [line[m.end():]] + clean[i + 1:i + 2]:
            seg = (_segments(cand) or [""])[0]
            mm = re.search(r"(?<![\dA-Z])(\d{9,18})(?!\d)", _join_boxed_digits(seg))
            if mm and ok(mm.group(1)):
                return mm.group(1)
    want = BANK_ACCOUNT_LENGTHS.get(bank or "", set())
    cands = []  # 2) unlabelled: in reading order, the bank's own length first
    for line in clean:
        for m in re.finditer(r"(?<![\dA-Z])(\d{9,18})(?!\d)", _join_boxed_digits(line)):
            if ok(m.group(1)) and m.group(1) not in cands:
                cands.append(m.group(1))
    cands.sort(key=lambda v: (len(v) not in want, not 11 <= len(v) <= 16))
    return cands[0] if cands else None


def _account_type(lines: list[str]) -> str:
    text = " ".join(lines).upper()
    if re.search(r"\bN\.?\s?R\.?\s?E\b", text):
        return "NRE"
    if re.search(r"\bS\.?\s?B\.?(?![A-Z])(?=\s*(?:A\s*/\s*C|ACC|ACCOUNT|NO\b|SAVINGS))|SAVINGS\s*(?:BANK|A\s*/\s*C|ACC|ACCOUNT)",
                 text):
        return "SB"
    return "Regular"


def _cheque_date(lines: list[str], skip: set[int]) -> Optional[str]:
    now = datetime.now()
    for i, line in enumerate(lines):
        if i in skip or _CHEQUE_NOISE.search(line) and "date" in line.lower() and not re.search(r"\d", line):
            continue
        txt = _CHEQUE_NOISE.sub(" ", line)
        for _, d in find_dates(txt):
            dt = _as_date(d)
            if dt and 1990 <= dt.year <= now.year + 1:
                return d
        # date boxes filled digit by digit: 'D D M M Y Y Y Y' -> '1 5 0 8 2 0 2 4'. The faint
        # printed guide is often not read, so also accept an 8-digit value standing alone in
        # the top-right column of the first rows (where the date boxes are printed).
        top_right = i < 4 and any(re.fullmatch(r"(?:\d\s?){8}", s) for s in _segments(line)[1:])
        if top_right or re.search(r"\bD\s*D\b|\bY\s*Y\s*Y\s*Y\b", line) or (i > 0 and re.search(r"\bD\s*D\b", lines[i - 1])):
            m = re.search(r"(?<!\d)((?:\d\s?){8})(?!\d)", txt)
            if m:
                d8 = re.sub(r"\s", "", m.group(1))
                if (dd := _mk_date(int(d8[:2]), int(d8[2:4]), int(d8[4:]))) and 1990 <= int(d8[4:]) <= now.year + 1:
                    return dd
    return None


def _payee(lines: list[str]) -> Optional[str]:
    for line in lines:
        for seg in _segments(line) or [line]:
            m = re.match(r"\s*pay\b\s*[:\-]?\s*", seg, re.I)
            if not m:
                continue
            v = re.sub(r"\b(or\s+bearer|or\s+order|bearer|order)\b.*$", "", seg[m.end():], flags=re.I)
            v = re.sub(r"\brupees\b.*$", "", v, flags=re.I)
            v = clean_value(v.strip(" _.~-"))  # the Pay line's printed underline / dots
            if v and is_entity_like(v) and not _NOT_HOLDER.search(v):
                return tidy_name(v)
    return None


_AMOUNT_MARK = re.compile(r"(₹|\bRs\.?|\bINR\b|/-|\*\*)", re.I)


def _cheque_amount(lines: list[str], skip: set[int]) -> str:
    for i, line in enumerate(lines):
        if i in skip:
            continue
        for seg in _segments(_strip_excluded(line)) or []:
            mark = _AMOUNT_MARK.search(seg)
            if not mark or re.search(r"\b(a\s*/\s*c|ifs|micr|cts)\b", seg, re.I):
                continue
            m = re.search(r"([0-9][0-9,]*(?:\.\d{1,2})?)\s*(?:/-)?", seg[mark.start():] if not seg.rstrip().endswith("/-")
                          or re.search(r"\d", seg[mark.start():]) else seg)
            if m:
                v = parse_amount(m.group(1) + ("" if "," in m.group(1) or "." in m.group(1) else ".00"))
                if v is not None and v >= 1:
                    return format_inr(v)
    return ""


def _amount_words(lines: list[str]) -> str:
    for line in lines:
        m = re.search(r"\brupees\b\s*[:\-]?\s*", line, re.I)
        if not m:
            continue
        rest = (_segments(line[m.end():]) or [""])[0]  # stop at the ₹ box column
        rest = re.split(r"₹|\bRs\.?\s*\d|\d", rest)[0]
        rest = re.sub(r"[^\x00-\x7F]+", " ", rest)
        rest = clean_value(re.sub(r"\s{2,}", " ", rest))
        if len(re.findall(r"[A-Za-z]", rest)) >= 3 and not re.fullmatch(r"(only|or\s+bearer|bearer)", rest, re.I):
            return rest
    return ""


# Account-number lengths used by each bank's core banking system (a read with another
# length usually means OCR dropped or added a digit - flag it, never "fix" it).
BANK_ACCOUNT_LENGTHS = {
    "State Bank of India": {11}, "Union Bank of India": {12, 15}, "Indian Bank": {9, 10, 11},
    "ICICI Bank": {12}, "Axis Bank": {15}, "HDFC Bank": {13, 14}, "Punjab National Bank": {16},
    "Bank of Baroda": {14}, "Canara Bank": {13, 14}, "Kotak Mahindra Bank": {10, 14}, "IDBI Bank": {15, 16},
}

# ---- zone-aware helpers (cheque) ------------------------------------------------

# MICR bank codes (digits 4-6 of the 9-digit MICR), incl. banks merged into them.
MICR_BANK_CODES = {
    "State Bank of India": {"002"}, "Union Bank of India": {"026", "011", "017"}, "Indian Bank": {"019", "010"},
    "Indian Overseas Bank": {"020"}, "Canara Bank": {"015", "025"}, "Bank of India": {"013"},
    "Punjab National Bank": {"024", "022", "027"}, "Bank of Baroda": {"012", "018", "029"},
    "Central Bank of India": {"016"}, "UCO Bank": {"028"}, "Bank of Maharashtra": {"014"},
    "Punjab & Sind Bank": {"023"}, "HDFC Bank": {"240"}, "ICICI Bank": {"229"}, "Axis Bank": {"211"},
}
# OCR readings of E-13B glyphs -> digits ('L' is how RapidOCR reads the E-13B 4)
_E13B = str.maketrans({"L": "4", "O": "0", "o": "0", "D": "0", "Q": "0", "B": "8", "S": "5", "b": "6", "G": "6",
                       "I": "1", "l": "1", "|": "1", "!": "1"})


def decode_micr(texts: list[str], bank: Optional[str] = None, box_cheque: Optional[str] = None) -> tuple[Optional[dict], list[str]]:
    """Best (cheque no, MICR) from several MICR-strip readings -> (parts, checks passed).

    Each reading is tried as clean groups and as a digit stream in which E-13B
    symbols may appear as stray '1'/'8' digits. Candidates are ranked by
    independent checks: the bank's MICR code in digits 4-6 and the printed
    'Cheque No.' box. Nothing is invented - only splits of what was read.
    """
    from .ocr_engine import parse_micr_band

    codes = MICR_BANK_CODES.get(bank or "")
    best, best_score, best_checks = None, -1.0, []
    for t in texts:
        cands = []
        p = parse_micr_band(t)
        if p and p.get("micr_code"):
            cands.append((p.get("cheque_number"), p["micr_code"], 1.0))
        s = re.sub(r"\D", "", (t or "").translate(_E13B))
        for i in range(0, min(4, max(0, len(s) - 14))):
            for k in range(0, 3):
                cq, mc = s[i:i + 6], s[i + 6 + k:i + 15 + k]
                if len(cq) == 6 and len(mc) == 9 and mc[0] != "0" and all(ch in "18" for ch in s[i + 6:i + 6 + k]):
                    # E-13B layout: one on-us symbol each side of the cheque no. (read as '1'/'8')
                    shape = (0.3 if s[:i] in ("1", "8") else 0.0) + (0.2 if k == 1 else 0.0)
                    cands.append((cq, mc, shape - 0.1 * (i + k)))
        for cq, mc, base in cands:
            checks, score = [], base
            if codes and mc[3:6] in codes:
                score += 3
                checks.append("bank_code")
            if box_cheque and cq == box_cheque:
                score += 3
                checks.append("cheque_box")
            if score > best_score:
                best, best_score, best_checks = {"cheque_number": cq, "micr_code": mc}, score, checks
    return best, best_checks


def _box_cheque_number(lines: list[str]) -> Optional[str]:
    """Union Bank (and some others) print the cheque number in a middle 'Cheque No.' box
    as series + number (72054561 -> 054561)."""
    for i, l in enumerate(lines):
        m = re.search(r"(?:cheque|chq)\.?\s*no\.?\s*[:\-]?", l, re.I)
        if not m:
            continue
        for cand in [l[m.end():]] + lines[i + 1:i + 2]:
            mm = re.search(r"(?<!\d)(\d{6,8})(?!\d)", cand)
            if mm:
                return mm.group(1)[-6:]
    return None


# Cheque-printer imprint ('29/07/2025 Manipal Payment & Identity Solutions Ltd - KA / CTS-2010'):
# its date is the print date, never the cheque date.
_PRINTER_HEADER = re.compile(r"(manipal|identity\s*solutions|payment\s*&|security\s*print|\bprinted\s*by\b|"
                             r"cts[\s\-/]*2010)", re.I)


def _digits_of(read: str) -> str:
    import unicodedata

    from .ocr_engine import _HANDWRITING_DIGIT

    return re.sub(r"\D", "", unicodedata.normalize("NFKC", read or "").translate(_HANDWRITING_DIGIT))


def _date_from_digits(reads) -> Optional[str]:
    """Handwritten DDMMYYYY boxes, read as one row with several renderings ('1b061026').
    Look-alike glyphs map to digits; only full 8-digit reads count (a 6-digit read like
    '160126' would silently give the wrong month); the year is always 20YY on a cheque,
    so its last two digits decide it. Majority vote across renderings."""
    from collections import Counter

    votes: Counter = Counter()
    now = datetime.now().year
    for r in ([reads] if isinstance(reads, str) else reads or []):
        s = _digits_of(r)
        if len(s) != 8:
            continue
        d = _mk_date(int(s[:2]), int(s[2:4]), 2000 + int(s[6:8]))
        if d and now - 2 <= 2000 + int(s[6:8]) <= now + 2:
            votes[d] += 1
    return votes.most_common(1)[0][0] if votes else None


def spaced_amount(text: str) -> Optional[str]:
    """'3 00 000' / '3,00,000/-' / '₹ 3 00 000.00' -> '₹3,00,000.00' (digits only, spaces joined)."""
    m = re.search(r"(\d[\d ,]*\d|\d)(\.\d{1,2})?", text or "")
    if not m:
        return None
    digits = re.sub(r"[ ,]", "", m.group(1))
    if not 1 <= len(digits) <= 11:
        return None
    v = parse_amount(digits + (m.group(2) or ".00"))
    return format_inr(v) if v is not None and v >= 1 else None


_ONES = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve",
         "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"]
_TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]


def indian_words(n: int) -> str:
    """300000 -> 'Three Lakh'; 1250550 -> 'Twelve Lakh Fifty Thousand Five Hundred Fifty'."""
    def two(x):
        return _ONES[x] if x < 20 else (_TENS[x // 10] + (" " + _ONES[x % 10] if x % 10 else ""))

    def three(x):
        return ((_ONES[x // 100] + " Hundred" + (" " if x % 100 else "")) if x >= 100 else "") + (two(x % 100) if x % 100 else "")

    parts = []
    for div, name in ((10 ** 7, "Crore"), (10 ** 5, "Lakh"), (10 ** 3, "Thousand")):
        if n >= div:
            q = n // div
            parts.append(f"{indian_words(q) if q >= 100 and name == 'Crore' else two(q)} {name}")
            n %= div
    if n:
        parts.append(three(n))
    return " ".join(p.strip() for p in parts if p.strip()) or "Zero"


def _similar(a: str, b: str) -> float:
    import difflib

    k = lambda s: re.sub(r"[^a-z]", "", (s or "").lower())  # noqa: E731
    return difflib.SequenceMatcher(None, k(a), k(b)).ratio()


KNOWN_PAYEES = [p.strip() for p in os.environ.get(
    "DHANAM_KNOWN_PAYEES",
    "Dhanam Investment and Finance Private Limited;Dhanam Corporate Services Private Limited").split(";") if p.strip()]
PAYEE_MATCH_MIN = 0.62  # similarity of the handwriting read to a known payee
PAYEE_SNAP_CUTOFF = 78  # rapidfuzz ratio (0-100) to snap a TrOCR payee read to a known entity
PAYEE_SNAP_MARGIN = 10  # ...and that many points clear of the next entity
PAYEE_HEAD_CUTOFF = 86  # first-three-words fallback (garbled tail), stricter
AMOUNT_MATCHED = "Matched"
AMOUNT_MISMATCH = "Mismatch — Check Manually"


def _payee_key(s: str) -> str:
    from rapidfuzz import utils

    s = utils.default_process(s or "")
    return re.sub(r"\bltd\b", "limited", re.sub(r"\bpvt\b", "private", s))


def snap_payee(candidates: list[str]) -> tuple[Optional[str], float]:
    """Snap a handwriting read to a known Dhanam entity with rapidfuzz.

    Scorer: plain ``fuzz.ratio`` on normalised text (pvt -> private, ltd -> limited).
    WRatio / token_set_ratio were rejected: they score 'Dhanam Private Limited' as
    86-100 for BOTH entities. A snap needs >= PAYEE_SNAP_CUTOFF and a clear margin over
    the other entity; otherwise (None, best score) and the raw read is kept.
    """
    from rapidfuzz import fuzz, process

    best: tuple[Optional[str], float, float] = (None, 0.0, 0.0)
    variants = []
    for c in [c for c in candidates if c and c.strip()]:
        variants.append(c)
        toks = c.split()  # also cut after the last 'limited' / 'ltd'-like word (OCR noise after the name)
        ends = [i for i, t in enumerate(toks) if fuzz.ratio(_payee_key(t), "limited") >= 75 or _payee_key(t) == "ltd"]
        if ends and ends[-1] < len(toks) - 1:
            variants.append(" ".join(toks[:ends[-1] + 1]))
    for cand in variants:
        ranked = process.extract(cand, KNOWN_PAYEES, scorer=fuzz.ratio, processor=_payee_key, limit=2)
        if not ranked:
            continue
        top, runner = ranked[0], (ranked[1][1] if len(ranked) > 1 else 0.0)
        if top[1] > best[1]:
            best = (top[0], top[1], runner)
    name, score, runner = best
    if name and score >= PAYEE_SNAP_CUTOFF and score - runner >= PAYEE_SNAP_MARGIN:
        return name, score
    # TrOCR often reads the distinctive head ('Dhanam Corporate Service') and then garbles
    # the tail ('. Dist. in' for 'Pvt Ltd'): compare the first three words only, stricter.
    heads = {k: " ".join(_payee_key(k).split()[:3]) for k in KNOWN_PAYEES}
    for cand in variants:
        toks = _payee_key(cand).split()
        if len(toks) < 3:
            continue
        ranked = sorted(((fuzz.ratio(" ".join(toks[:3]), h), k) for k, h in heads.items()), reverse=True)
        runner = ranked[1][0] if len(ranked) > 1 else 0.0
        if ranked[0][0] >= PAYEE_HEAD_CUTOFF and ranked[0][0] - runner >= PAYEE_SNAP_MARGIN:
            return ranked[0][1], ranked[0][0]
    return None, score


def amount_candidates(text: str) -> list[int]:
    """Well-formed rupee figures in a handwriting read ('3,00,000' / '3 00 000' / '300000' /
    '300,000.00'); malformed ones ('5.500.00', '3441.000') are not candidates."""
    out = []
    for m in re.finditer(r"\d[\d,.\s]*\d", text or ""):  # a whole number run, judged as one
        g = m.group(0).strip(" ,")
        if g.count(".") > 1 or re.search(r"\.(?!\d{2}$)", g):
            continue  # '5.500.00', '3441.000': malformed - the run is rejected as a whole
        if re.fullmatch(r"\d{1,3}(?:[,\s]\d{2,3})*(?:\.\d{2})?|\d+(?:\.\d{2})?", g):
            n = int(re.sub(r"[,\s]", "", g.split(".")[0]))
            if n >= 10:
                out.append(n)
    return out


def _clean_words(text: str) -> str:
    """'PEES Three lakhs only . "' -> 'Three lakhs only' (printed RUPEES label, stray marks)."""
    t = re.sub(r"[^A-Za-z\s]", " ", text or "")
    toks = t.split()
    while toks and re.fullmatch(r"r?u?p?e+s?|res|rs|pees|rupee?s?", toks[0], re.I):
        toks = toks[1:]
    return " ".join(toks)
PAYEE_MATCH_MARGIN = 0.10  # ...and clearly closer to it than to any other known payee

_NUM_WORDS = {w.lower(): i for i, w in enumerate(_ONES) if w} | {w.lower(): 10 * i for i, w in enumerate(_TENS) if w}
_MULTIPLIERS = {"crore": 10 ** 7, "crores": 10 ** 7, "lakh": 10 ** 5, "lakhs": 10 ** 5, "lac": 10 ** 5, "lacs": 10 ** 5,
                "thousand": 1000, "hundred": 100}


def amount_from_words(words: str, lead_digit: Optional[str] = None, est_digits: Optional[float] = None) -> Optional[int]:
    """'Thvet lakhs only' + first rupee-box digit '3' (+ row width ~6 digits) -> 300000.

    Multiplier words (lakh, thousand...) match fuzzily. A number word may be ambiguous
    ('Thvet' ~ three 0.60 / twelve / thirty 0.55): only words within 0.05 of the best
    match are kept, and the first digit read independently from the rupee box and the
    box's width must leave exactly ONE amount. Otherwise None - never a guess.
    """
    import difflib
    from itertools import product

    words = re.sub(r"(?<=[a-z])[.\-'](?=[a-z])", "", (words or "").lower())  # 'thve.t' -> 'thvet'
    toks = [t for t in re.findall(r"[a-z]+", words) if len(t) > 1 and t not in ("and", "rupees", "rs")
            and difflib.SequenceMatcher(None, t, "only").ratio() < 0.6  # 'only' / 'olty' / 'onuy'
            and t not in ("under", "ondy", "orly", "omly")]  # TrOCR's usual misreads of a cursive 'only' 
    plan = []  # ('mult', value) | ('num', [candidate values])
    for t in toks:
        mult = difflib.get_close_matches(t, list(_MULTIPLIERS), n=1, cutoff=0.75)
        if mult:
            plan.append(("mult", _MULTIPLIERS[mult[0]]))
            continue
        sims = sorted(((difflib.SequenceMatcher(None, t, w).ratio(), v) for w, v in _NUM_WORDS.items()), reverse=True)
        if not sims or sims[0][0] < 0.5:
            # last chance before giving up: a badly read multiplier ('hondrfd' = hundred)
            mult = difflib.get_close_matches(t, list(_MULTIPLIERS), n=1, cutoff=0.55)
            if mult and len(t) >= 5:
                plan.append(("mult", _MULTIPLIERS[mult[0]]))
                continue
            return None
        plan.append(("num", sorted({v for sc, v in sims if sc >= sims[0][0] - 0.05})))
    if not plan:
        return None

    def total_of(choice):
        total, cur, it = 0, 0, iter(choice)
        for kind, val in plan:
            if kind == "num":
                cur += next(it)
            elif val == 100:
                cur = max(cur, 1) * 100
            else:
                total += max(cur, 1) * val
                cur = 0
        return total + cur

    options = [vals for kind, vals in plan if kind == "num"]
    totals = {total_of(c) for c in product(*options)} if options else {total_of(())}
    if lead_digit and len(totals) > 1:  # a single-glyph read only breaks ties - it is too weak to veto
        totals = {t for t in totals if str(t)[0] == lead_digit} or totals
    if est_digits:
        totals = {t for t in totals if abs(len(str(t)) - est_digits) <= 1}
    return totals.pop() if len(totals) == 1 else None


_PRINTED_LABELS = re.compile(
    r"\b(a\s*/?\s*c\.?\s*no|account|multi\s*-?\s*city|payable|branches|prefix|valid|cheque|cts|bearer|order|"
    r"rupees|please\s*sign|signator|sbi|state\s*bank)\b", re.I)


def _handwriting_lines(zlines: list[str]) -> list[str]:
    """Blue-ink zone lines that hold handwritten words. Whole lines are kept (wide gaps in
    cursive are not columns); digit-heavy lines (the rupee box) and blue-PRINTED labels
    (SBI prints its labels in blue) are dropped, trailing 'OR ORDER'/'OR BEARER' removed."""
    out = []
    for l in zlines:
        t = re.sub(r"[^\x00-\x7F]+", " ", l)
        t = re.sub(r"\b(?:or\s*)?(?:bearer|order|oror\w*)\b.*$", "", t, flags=re.I)
        t = re.sub(r"\s{2,}", " ", t).strip(" _.~-:")
        if len(re.findall(r"[A-Za-z]", t)) < 4 or sum(c.isdigit() for c in t) >= 4:
            continue
        if _PRINTED_LABELS.search(t) and len(_PRINTED_LABELS.findall(t)) * 3 >= len(t.split()):
            continue
        out.append(t)
    return out


_PAYEE_COMMON = {"and", "the", "private", "pvt", "limited", "ltd", "co", "company", "of"}


def _payee_score(read: str, name: str) -> float:
    """max(character similarity, share of the name's words found in the read). A word
    match must include at least one distinctive word (not 'private' / 'limited')."""
    import difflib

    words = [w for w in re.findall(r"[a-z]+", name.lower())]
    got = [w for w in re.findall(r"[a-z]+", re.sub(r"\bpvt\b", "private", re.sub(r"\bltd\b", "limited", read.lower())))]
    hit = [w for w in words if any(difflib.SequenceMatcher(None, w, g).ratio() >= 0.72 for g in got)]
    distinctive = [w for w in hit if w not in _PAYEE_COMMON]
    cover = len(hit) / len(words) if words and distinctive else 0.0
    return max(_similar(read, name), cover)


_AC_PAYEE = re.compile(r"A\s*/?\s*C\.?\s*PAYEE|ACCOUNT\s*PAYEE|ACPAYEE", re.I)


def extract_cheque(ctx: Ctx) -> ChequeFields:
    from .ocr_engine import find_micr_band

    lines = ctx.lines
    z = ctx.hints.get("zones") or {}
    out = ChequeFields()
    zb, za = z.get("bank_branch") or [], z.get("account") or []

    # ---- bank / branch / IFSC (top-centre zone first, then the whole leaf)
    ifsc = find_ifsc(zb) or find_ifsc(lines)
    name, bank_idx = find_bank_name(zb + lines, top=len(zb) + 10)
    by_ifsc = IFSC_BANKS.get((ifsc or "")[:4])
    out.bank_name = name or by_ifsc
    if name and by_ifsc and name != by_ifsc:
        ctx.warnings.append(f"Bank name '{name}' does not match IFSC prefix {ifsc[:4]} ({by_ifsc}); please verify.")
    banks_seen = {n for l in (zb + lines) for n in [find_bank_name([l], top=1)[0]] if n}
    banks_seen |= {IFSC_BANKS[p] for p in {(find_ifsc([l]) or "")[:4] for l in lines} if p in IFSC_BANKS}
    # 'Bank of India' read from a watermark fragment of 'State Bank of India' is not a second bank
    banks_seen = {b for b in banks_seen if not any(b != o and b.lower() in o.lower() for o in banks_seen)}
    if len(banks_seen) > 1:
        ctx.warnings.append(f"This photo seems to show more than one cheque ({', '.join(sorted(banks_seen))}) - "
                            "please photograph each cheque separately.")
    branch = _branch_from_zone(zb) if zb else None
    if not branch:
        ifsc_idx = next((i for i, l in enumerate(lines) if ifsc and ifsc[:4] in l.upper()), -1)
        branch = _branch_name(lines, find_bank_name(lines)[1], ifsc_idx)
    out.branch_and_ifsc = ", ".join(p for p in (branch, f"IFSC: {ifsc}" if ifsc else None) if p) or None

    # ---- MICR (dedicated strip pass + full-page band), cross-checked
    box_cq = _box_cheque_number(za + lines)
    band, micr_idx = find_micr_band(lines)
    micr_texts = list(z.get("micr") or []) + ([lines[micr_idx]] if micr_idx >= 0 else [])
    micr, checks = decode_micr(micr_texts, out.bank_name, box_cq)
    if micr:
        out.cheque_number, out.micr_code = micr["cheque_number"], micr["micr_code"]
    if not out.cheque_number and box_cq:
        out.cheque_number = box_cq
        ctx.warnings.append("Cheque number taken from the printed 'Cheque No.' box (MICR band unreadable).")
    elif box_cq and out.cheque_number and box_cq != out.cheque_number:
        ctx.warnings.append(f"MICR cheque no. {out.cheque_number} differs from the 'Cheque No.' box ({box_cq}); please verify.")
    printed_micr = next((m.group(1) for l in lines for m in
                         [re.search(r"MICR\s*(?:code|no\.?)?\s*[:\-]?\s*(\d{9})(?!\d)", l, re.I)] if m), None)
    if printed_micr and not out.micr_code:
        out.micr_code = printed_micr
    codes = MICR_BANK_CODES.get(out.bank_name or "")
    if out.micr_code and codes and out.micr_code[3:6] not in codes:
        ctx.warnings.append(f"MICR {out.micr_code}: bank code {out.micr_code[3:6]} is not {out.bank_name}'s "
                            f"({'/'.join(sorted(codes))}) - a digit may be misread; please verify.")

    # ---- account, type, holder
    skip = {micr_idx}
    exclude = {v for v in (out.micr_code, out.cheque_number) if v}
    exclude |= {re.sub(r"\D", "", t) for t in micr_texts}
    body = za + [l for i, l in enumerate(lines) if i not in skip and not _PRINTER_HEADER.search(l)]
    # the A/c No. zone is the precise source; the whole leaf is the fallback
    out.account_number = (_cheque_account_number(za, exclude, out.bank_name) if za else None) or \
        _cheque_account_number(body, exclude, out.bank_name)
    want = BANK_ACCOUNT_LENGTHS.get(out.bank_name or "")
    if out.account_number and want and len(out.account_number) not in want:
        ctx.warnings.append(
            f"{out.bank_name} account numbers have {' or '.join(map(str, sorted(want)))} digits; read "
            f"{len(out.account_number)} ({out.account_number}) - a digit may have been missed, please verify.")
    out.account_type = _account_type(lines + zb + za)
    out.account_holder_name = (_account_holder(z["holder"], -1) if z.get("holder") else None) or \
        _account_holder(lines, micr_idx)

    # ---- date: the DDMMYYYY boxes (never the printer's header date)
    zoned = bool(z)
    date = _date_from_digits((z.get("date_rows") or {}).get("reads") or z.get("date_digits"))
    if date:
        ctx.warnings.append(f"Cheque date {date} read from handwriting - please verify.")
    elif not zoned:  # text-only input: printed dates, printer header lines excluded
        date = _cheque_date([l for l in lines if not _PRINTER_HEADER.search(l)], set())
    out.cheque_date = date or ""

    # ---- handwriting: payee, amount in words, amount in digits
    hwz = z.get("hw") or {}
    if hwz.get("lines"):
        _trocr_handwriting(ctx, out, hwz, z, micr_texts, lines, skip)
    else:  # TrOCR unavailable: RapidOCR on the blue-ink zone
        _rapidocr_handwriting(ctx, out, z, micr_texts, lines, skip, micr_idx)

    # ---- crossing
    compact = " ".join(re.sub(r"[^A-Z]", "", l.upper()) for l in lines + (z.get("crossing") or []))
    cross_text = any(re.search(r"PAYE|AYEE", re.sub(r"[^A-Z]", "", t.upper())) for t in (z.get("crossing") or []))
    if "CANCEL" in compact:
        out.crossing_status = "Cancelled"
    elif any(_AC_PAYEE.search(l) for l in lines) or "ACPAYEE" in compact or cross_text:
        out.crossing_status = "A/c Payee"
    elif z.get("crossing_lines"):
        out.crossing_status = "A/c Payee"
        ctx.warnings.append("Crossing lines found across the top-left corner (account-payee crossing); "
                            "the text between them is not readable - please verify.")
    else:
        out.crossing_status = "Bearer / Order"
    out.signature_detected = "Yes" if ctx.hints.get("signature_detected") else "No"

    ctx.check("branch_and_ifsc", bool(ifsc), "IFSC Format Valid", "IFSC Not Found")
    ctx.check("micr_code", bool(out.micr_code and out.cheque_number), "MICR Band Parsed", "MICR Band Not Read")
    if "bank_code" in checks:
        ctx.check("micr_code", True, f"MICR Bank Code {out.micr_code[3:6]} ✓", "")
    if "cheque_box" in checks:
        ctx.check("cheque_number", True, "Cheque No. Matches Box", "")
    ctx.check("account_number", bool(out.account_number), "A/c No. Found", "A/c No. Not Found")
    return out


def _rapidocr_handwriting(ctx, out, z, micr_texts, lines, skip, micr_idx):
    """Handwritten fields from RapidOCR reads of the blue-ink zone (no TrOCR)."""
    hw = _handwriting_lines(z.get("payee_amount") or [])
    holder_guess = (_account_holder(z["holder"], -1) if z.get("holder") else None) or _account_holder(lines, micr_idx) or ""
    if hw and holder_guess and max(_similar(hw[0], h) for h in re.split(r"\s*/\s*", holder_guess)) >= 0.6:
        hw = hw[1:]  # that line is the drawer's signature, not the payee
    payee_raw = hw[0] if hw else ""
    words_raw = " ".join(hw[1:3])  # amount in words may wrap onto a second line
    if payee_raw:
        ranked = sorted(((_payee_score(payee_raw, p), p) for p in KNOWN_PAYEES), reverse=True)
        top = ranked[0] if ranked else (0.0, None)
        runner = ranked[1][0] if len(ranked) > 1 else 0.0
        if top[0] >= PAYEE_MATCH_MIN and top[0] - runner >= PAYEE_MATCH_MARGIN:
            out.payee_name = top[1]
            ctx.warnings.append(f"Payee matched to known payee '{top[1]}' (handwriting read as '{payee_raw}').")
        else:
            out.payee_name = payee_raw
            ctx.warnings.append("Payee read from handwriting - please verify.")
    else:
        out.payee_name = _payee(lines) or ""

    amount, derived = None, False
    ar = z.get("amount_rows") or {}
    for read in ar.get("reads") or ([z["amount_digits"]] if z.get("amount_digits") else []):
        if re.fullmatch(r"[\s₹=Rs.,/\-\dOoDlI|]*", read or "") and len(_digits_of(read)) >= 2:
            amount = spaced_amount(_digits_of(read) if " " not in read else read.translate(_E13B))
            if amount:
                ctx.warnings.append(f"Amount {amount} read from handwriting - please verify.")
                break
    if not amount and words_raw:
        lead = _digits_of(ar.get("first", ""))[:1] or None
        n = amount_from_words(words_raw, lead)
        if n:
            amount, derived = format_inr(n), True
            ctx.warnings.append(f"Amount {amount} derived from the words '{words_raw}'"
                                + (f" and the first rupee-box digit '{lead}'" if lead else "") + " - please verify.")
    if not amount:
        amount = _cheque_amount(lines, skip | {i for i, l in enumerate(lines) if out.account_number and
                                              out.account_number in _join_boxed_digits(l)}) or None
    if not amount:
        for l in lines + (z.get("payee_amount") or []):
            m = re.search(r"(₹|\bRs\.?)\s*([\d ,]+(?:\.\d{1,2})?)\s*(?:/-)?", l)
            if m and (amount := spaced_amount(m.group(2))):
                break
    if amount:
        digits = re.sub(r"\D", "", amount)[:-2]  # without the paise
        printed = " ".join(micr_texts + [out.account_number or "", out.cheque_number or "", out.micr_code or ""])
        if len(digits) >= 4 and digits in re.sub(r"\D", "", printed):
            ctx.warnings.append(f"Discarded amount {amount}: the digits belong to a printed number (MICR / A/c).")
            amount = None
    out.amount_digits = amount or ""
    if not out.amount_digits and (ar.get("reads") or words_raw):
        ctx.warnings.append("Handwritten amount could not be read reliably - please enter it.")

    words = words_raw or _amount_words(lines)
    if out.amount_digits:
        n = int(float(re.sub(r"[^\d.]", "", out.amount_digits)))
        canon = indian_words(n) + " Only"
        if words and (amount_from_words(words, str(n)[0]) == n or _similar(words, canon) >= 0.75):
            words = canon  # the handwriting agrees with the digits
            if not derived:  # digits taken from the words can't "match" them
                ctx.check("amount_words", True, "Amount Words Match Digits", "")
        elif words:
            ctx.warnings.append(f"Amount in words '{words}' may not match {out.amount_digits} ({canon}); please verify.")
    elif words and words_raw:
        ctx.warnings.append("Amount in words read from handwriting - please verify.")
    out.amount_words = words or ""

    out.amount_verified = (AMOUNT_MATCHED if any(v.label == "Amount Words Match Digits" for v in ctx.validations)
                           else AMOUNT_MISMATCH if out.amount_digits else "")


def _one_zero_off(a: str, b: str) -> bool:
    """'50000000' vs '5000000': equal after removing one '0' from the longer."""
    if abs(len(a) - len(b)) != 1:
        return False
    long_, short = (a, b) if len(a) > len(b) else (b, a)
    return any(long_[i] == "0" and long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def _trocr_handwriting(ctx, out, hwz, z, micr_texts, lines, skip):
    """Handwritten fields from TrOCR line reads (payee, amount in words, rupee box),
    verified against each other."""
    hl = [l or "" for l in hwz.get("lines", [])]  # "" = rejected as not confident (position kept)
    for rj in hwz.get("rejected") or []:
        ctx.warnings.append(f"Ignored an unreliable handwriting read ('{rj['text']}', confidence "
                            f"{rj['mean_p']:.2f}) - likely no real writing there.")
    # amount in words: the line that parses as Indian number words (a long cursive payee
    # sometimes splits into an extra fragment line, so it is not always line 2)
    words, words_n = "", None
    joined = _clean_words(hwz.get("words") or "")  # anchored: both RUPEES lines, in order
    if joined and amount_from_words(joined):
        words, words_n = joined, amount_from_words(joined)
    for l in [x for x in hl[1:] if x and not words]:
        cw = _clean_words(l)
        n = amount_from_words(cw)
        if n:
            words, words_n = cw, n
            break
    if not words:
        for l in ([hwz["words"]] if hwz.get("words") else []) + [x for x in hl[1:] if x]:
            if re.search(r"lakh|thousand|hundred|crore|only", l, re.I):
                words = _clean_words(l)
                break
    # payee: line 1, also tried joined with a following fragment line
    payee_raw = hl[0] if hl else ""
    # (anchored regions already separate the PAY line from the RUPEES lines)
    frag = [] if hwz.get("anchored") else [l for l in hl[1:] if l and _clean_words(l) != words]
    cands = [payee_raw] + ([payee_raw + " " + frag[0]] if frag else [])
    snapped, score = snap_payee(cands)
    if snapped:
        out.payee_name = snapped
        ctx.warnings.append(f"Payee '{snapped}' (handwriting read as '{payee_raw}', match {score:.0f}).")
    elif payee_raw:
        raw = re.sub(r"\b(?:or\s*)?(?:bearer|order)\b.*$", "", payee_raw, flags=re.I).strip(" ,.;:\"'")
        toks = re.findall(r"[A-Za-z]+", raw)  # initials count ('P JEYALAKSHMI'), one stray word does not
        if (len(toks) >= 2 and any(len(t) >= 3 for t in toks)) or raw.lower() in ("self", "cash"):
            out.payee_name = raw
            ctx.warnings.append("Payee read from handwriting - please verify.")
    out.amount_words = words

    # amount in digits: TrOCR read of the rupee box (+ RapidOCR row reads), verified
    printed = re.sub(r"\D", "", " ".join(micr_texts + [out.account_number or "", out.cheque_number or "",
                                                         out.micr_code or ""]))
    from collections import Counter

    digit_cands = amount_candidates(hwz.get("amount", ""))
    # RapidOCR row reads are weak evidence: a figure counts only if two renderings agree
    votes = Counter(n for read in (z.get("amount_rows") or {}).get("reads") or []
                    if re.fullmatch(r"[\s₹=Rs.,/\-\dOoDlI|]*", read or "")
                    for n in set(amount_candidates(_digits_of(read))))
    digit_cands += [n for n, c in votes.items() if c >= 2 and n not in digit_cands]
    digit_cands = [n for n in digit_cands if len(str(n)) < 4 or str(n) not in printed]  # not MICR / A/c digits
    if words_n and words_n in digit_cands:
        out.amount_digits, out.amount_verified = format_inr(words_n), AMOUNT_MATCHED
        ctx.check("amount_words", True, "Amount Words Match Digits", "")
    elif words_n and any(_one_zero_off(str(n), str(words_n)) for n in digit_cands):
        # '50,00,000' read as '50,000,000' (western grouping adds a zero): the words decide
        out.amount_digits, out.amount_verified = format_inr(words_n), AMOUNT_MISMATCH
        ctx.warnings.append(f"Rupee box read as {format_inr(digit_cands[0])}, one zero away from the words "
                            f"({format_inr(words_n)}) - amount taken from the words; check manually.")
    elif digit_cands:
        out.amount_digits, out.amount_verified = format_inr(digit_cands[0]), AMOUNT_MISMATCH
        ctx.warnings.append(f"Rupee box read as {format_inr(digit_cands[0])}"
                            + (f" but the words say {format_inr(words_n)}" if words_n else "") + " - check manually.")
    elif words_n:
        out.amount_digits, out.amount_verified = format_inr(words_n), AMOUNT_MISMATCH
        ctx.warnings.append(f"Rupee box unreadable - amount {format_inr(words_n)} taken from the words; check manually.")
    else:
        out.amount_digits = _cheque_amount(lines, skip) or ""
        if out.amount_digits and re.sub(r"\D", "", out.amount_digits)[:-2] in printed:
            ctx.warnings.append(f"Discarded amount {out.amount_digits}: the digits belong to a printed number (MICR / A/c).")
            out.amount_digits = ""
        out.amount_verified = AMOUNT_MISMATCH if (out.amount_digits or words) else ""
        if words or hwz.get("amount"):
            ctx.warnings.append("Handwritten amount could not be read reliably - please enter it.")


def _branch_from_zone(zlines: list[str]) -> Optional[str]:
    """Branch name + address from the top-centre zone, up to 'IFS Code' / 'Tel' / 'Fax':
    bank-name fragments, Hindi, branch codes like '(12770)-' and OCR junk are dropped."""
    bank_words = re.compile(r"\b(?:state\s*)?(?:b?ank|union\s*bank|indian\s*bank)\s*(?:of\s*)?(?:india|lndia)?\b|"
                            r"\bof\s*india\b|\bofindia\b|\bunion\s*bank\b", re.I)
    parts = []
    for l in zlines:
        cut_at = re.search(r"\bIFS|\b(Tel|Fax|Ph|MICR|Phone)\b", l, re.I)  # 'IFSC0de:' too
        text = l[:cut_at.start()] if cut_at else l
        for seg in _segments(text) or [text]:
            seg = re.sub(r"[^\x00-\x7F]+", " ", seg)
            seg = bank_words.sub(" ", seg)
            seg = re.sub(r"^\W*\(?\s*\d{3,6}\s*\)?\s*-\s*", "", seg.strip())  # '(12770)-ELAKKIMPATTI'
            seg = re.sub(r"\s+(DATE|DAT)$", "", seg.strip(" ,.-"), flags=re.I)
            if len(re.findall(r"[A-Za-z]", seg)) >= 4 and not _CHEQUE_NOISE.search(seg) and \
                    not re.fullmatch(r"[A-Za-z]{1,5}", seg) and not _PRINTED_LABELS.search(seg):
                parts.append(re.sub(r"\s{2,}", " ", seg))
        if cut_at:
            break
    return _tidy_address(", ".join(parts)) if parts else None

# --------------------------------------------------------------------------- #
# Dynamic label-anchored cheque regions
# --------------------------------------------------------------------------- #
# Every CTS-2010 cheque prints the same labels (PAY, RUPEES, the rupee box, A/c No.,
# IFS Code, DATE / D D M M Y Y Y Y, OR BEARER / OR ORDER, 'Please sign above', the
# MICR band), but banks place them differently and photos vary in distance and
# framing. Regions are therefore cut RELATIVE TO THE LABELS FOUND ON THIS CHEQUE,
# sized in multiples of the label's own text height h (scale-free).

_ANCHOR_RX = {
    "pay": re.compile(r"^\W*pay\b(?!able)", re.I),
    "rupees": re.compile(r"rupees", re.I),
    "bearer": re.compile(r"(?:or\s*)?(?:bearer|order)", re.I),
    "acno": re.compile(r"\b[av]\s*/?\s*c\s*\.?\s*no\b", re.I),
    "ifs": re.compile(r"\bifs", re.I),
    "ddmm": re.compile(r"d\s*d\s*m\s*m\s*y", re.I),
    "date": re.compile(r"^\W*date\W*$", re.I),
    "sign": re.compile(r"sign\s*above|please\s*sign", re.I),
    "chqno": re.compile(r"(?:cheque|chq)\s*\.?\s*no", re.I),
}
_RUPEE_GLYPHS = {"₹", "天", "F", "Z", "?", "₹.", "*", "R"}


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str = ""

    @property
    def h(self) -> float:
        return max(self.y1 - self.y0, 1.0)

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2


def _box(q, t) -> Box:
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return Box(min(xs), min(ys), max(xs), max(ys), t)


def _label_part(b: Box, rx: re.Pattern) -> Box:
    """Sub-box of the label inside a merged OCR box ('PAY Dhanam ...', 'Y4RUPEES'),
    estimated from the character positions of the match."""
    m = rx.search(b.text)
    if not m or len(b.text) <= 1:
        return b
    cw = (b.x1 - b.x0) / len(b.text)
    return Box(b.x0 + cw * m.start(), b.y0, b.x0 + cw * m.end(), b.y1, b.text[m.start():m.end()])


def _micr_like(t: str) -> bool:
    return sum(c.isdigit() for c in t) >= 12 and not re.search(r"[A-Za-z]{3,}", t)


def cheque_regions(boxes: list, W: float, H: float) -> list[dict]:
    """OCR boxes [(quad, text, conf)] of an upright leaf -> one dict per cheque found:
    {'band': (y0, y1), 'anchors': {name: Box}, 'regions': {name: (x0, y0, x1, y1)}}.

    Several cheques in one photo (stacked) give several PAY / RUPEES anchors - each
    gets its own band. Missing anchors fall back to siblings (OR BEARER sits on the
    PAY line; the rupee box lies between RUPEES and A/c No.).
    """
    all_boxes = [_box(q, t) for q, t, c in boxes if c >= 0.3 and t.strip()]
    found: dict[str, list[Box]] = {k: [] for k in _ANCHOR_RX}
    for b in all_boxes:
        for k, rx in _ANCHOR_RX.items():
            if rx.search(b.text):
                found[k].append(_label_part(b, rx) if k in ("pay", "rupees", "acno", "bearer") else b)
    rupee_glyphs = [b for b in all_boxes if b.text.strip() in _RUPEE_GLYPHS or b.text.strip().startswith("₹")]
    micr = sorted((b for b in all_boxes if _micr_like(b.text)), key=lambda b: b.y0)

    # one instance per RUPEES label (the most reliably read anchor), else per PAY / BEARER
    seeds = sorted(found["rupees"] or found["pay"] or found["bearer"], key=lambda b: b.y0)
    seeds = [s for i, s in enumerate(seeds) if i == 0 or s.y0 - seeds[i - 1].y0 > 0.15 * H]
    if not seeds:
        return []
    bounds = [0.0]
    for a, b in zip(seeds, seeds[1:]):
        signs = [s for s in found["sign"] if a.y1 < s.y0 < b.y0]
        bounds.append(((signs[0].y1 if signs else a.y1) + b.y0) / 2 if signs else (a.y0 + b.y0) / 2 + 0.1 * (b.y0 - a.y0))
    bounds.append(float(H))
    out = []
    for i, seed in enumerate(seeds):
        top, bottom = bounds[i], bounds[i + 1]
        inside = lambda b: top <= b.yc < bottom  # noqa: E731
        A = {k: sorted((b for b in v if inside(b)), key=lambda b: b.y0) for k, v in found.items()}
        pick = lambda k: (A[k][0] if A[k] else None)  # noqa: E731
        rupees, pay, bearer, acno, sign = pick("rupees"), pick("pay"), pick("bearer"), pick("acno"), pick("sign")
        ddmm, date, ifs, chq = pick("ddmm"), pick("date"), pick("ifs"), pick("chqno")
        h = (rupees or pay or bearer).h
        right = max([b.x1 for b in (bearer, ddmm) if b] + [0.0]) or 0.97 * W
        # every width below is a fraction of the anchored leaf span, never of the photo
        left0 = min([b.x0 for b in (pay, rupees, acno) if b] or [max(0.0, right - 40 * h)])
        span = max(right - left0, 10 * h)
        if pay is None and bearer is not None:  # PAY merged with the handwriting: OR BEARER is on its line
            pay = Box((rupees.x0 if rupees else left0), bearer.y0, (rupees.x0 if rupees else left0) + 2.5 * h,
                      bearer.y1, "PAY*")
        R: dict[str, tuple] = {}
        if pay:
            ph = pay.h
            R["payee"] = (pay.x1 + 0.2 * ph, pay.y0 - 1.6 * ph, (bearer.x0 if bearer else left0 + 0.85 * span),
                          pay.y1 + 0.7 * ph)
        glyph = next((g for g in sorted(rupee_glyphs, key=lambda g: -g.x0)
                      if inside(g) and g.x0 > left0 + 0.5 * span and (not rupees or g.y0 > rupees.y0 - h)), None)
        if rupees:
            rh = rupees.h
            l1_bottom = rupees.y1 + 0.7 * rh
            # top: halfway down from the PAY line, so the payee's descenders stay out
            w1_top = max(rupees.y0 - 1.5 * rh, (pay.yc + 0.15 * (rupees.yc - pay.yc)) if pay else 0.0)
            R["words1"] = (rupees.x1 + 0.2 * rh, w1_top, right, l1_bottom)
            box_top = glyph.y0 if glyph else l1_bottom
            stop = acno.y0 if acno else l1_bottom + 3.0 * rh
            R["words2"] = (rupees.x0, l1_bottom, (glyph.x0 - 0.5 * rh) if glyph else left0 + 0.68 * span,
                           min(stop, max(box_top, l1_bottom) + 2.2 * rh))
        if glyph:
            gh = glyph.h
            R["amount"] = (glyph.x1 + 0.1 * gh, glyph.y0 - 0.6 * gh, right + 0.03 * span, glyph.y1 + 0.6 * gh)
        elif rupees:  # rupee sign not read: the box sits right, between the RUPEES line and A/c No.
            R["amount"] = (left0 + 0.68 * span, rupees.y0 - 0.3 * rupees.h, right + 0.03 * span, acno.y0 if acno else rupees.y1 + 3.0 * h)
        if ddmm:  # the handwritten digits sit in the boxes directly above the 'D D M M Y Y Y Y' guide
            # (the guide text is tiny; the boxes are about one eighth of its width tall)
            box_h = max(3.2 * ddmm.h, 0.20 * (ddmm.x1 - ddmm.x0))
            dw = ddmm.x1 - ddmm.x0  # the guide is often read short ('D D M M Y Y'): widen right
            R["date"] = (ddmm.x0 - 0.06 * dw, ddmm.y0 - box_h, max(ddmm.x1 + 0.10 * dw, right) + 0.02 * span,
                         ddmm.y0 + 0.2 * ddmm.h)
        elif date:
            R["date"] = (date.x1, date.y0 - 1.2 * date.h, right, date.y1 + 1.4 * date.h)
        elif pay or bearer:  # no date label read: the boxes sit top-right, just above the PAY / OR BEARER line
            ref = bearer or pay
            R["date"] = (left0 + 0.62 * span, ref.y0 - 4.0 * ref.h, right + 0.03 * span, ref.y0 - 0.3 * ref.h)
        if acno:
            R["account"] = (acno.x1, acno.y0 - 1.0 * acno.h, min(W, acno.x1 + 0.45 * span), acno.y1 + 1.6 * acno.h)
        head_end = (pay.y0 - 0.3 * pay.h) if pay else (rupees.y0 - 2.5 * h if rupees else top + 0.3 * (bottom - top))
        R["branch"] = (0.0, top, (ddmm.x0 if ddmm else left0 + 0.80 * span), head_end)
        R["crossing"] = (0.0, top, 0.30 * W, (pay.y1 if pay else head_end))
        if sign:
            R["holder"] = (max(0.0, sign.x0 - 0.8 * (sign.x1 - sign.x0)), sign.y0 - 4.0 * sign.h, W, sign.y0)
        band_micr = [m for m in micr if inside(m) or (top <= m.y0 < bottom + 0.05 * H)]
        if band_micr:
            m = band_micr[-1]
            R["micr"] = (0.0, m.y0 - 1.0 * m.h, W, min(H, m.y1 + 1.0 * m.h))
        elif sign:
            R["micr"] = (0.0, sign.y1 + 0.3 * sign.h, W, bottom)
        if chq:
            R["chqbox"] = (chq.x0, chq.y0 - 0.5 * chq.h, min(W, chq.x1 + 0.25 * span), chq.y1 + 1.5 * chq.h)
        # the leaf itself (desk / table / other paper trimmed): anchored left edge, the header
        # above PAY (about as tall as PAY -> A/c No.), down to the MICR band
        left = min(b.x0 for b in (pay, rupees, acno) if b)
        span = max(right - left, 10 * h)
        if pay and acno and acno.y0 > pay.y0:
            head_top = pay.y0 - 1.05 * (acno.y0 - pay.y0)
        else:
            head_top = (pay or rupees).y0 - 6.0 * h
        leaf = (max(0.0, left - 0.10 * span), max(top, head_top), min(float(W), right + 0.05 * span),
                min(bottom, R["micr"][3] if "micr" in R else bottom))
        if "branch" in R:
            R["branch"] = (leaf[0], leaf[1], R["branch"][2], R["branch"][3])
        if "crossing" in R:
            R["crossing"] = (leaf[0], leaf[1], leaf[0] + 0.30 * (leaf[2] - leaf[0]), R["crossing"][3])
        top, bottom = max(top, leaf[1]), min(bottom, leaf[3])
        clip = lambda r: (max(leaf[0], r[0]), max(top, r[1]), min(leaf[2], r[2]), min(bottom, r[3]))  # noqa: E731
        R = {k: clip(v) for k, v in R.items() if clip(v)[2] - clip(v)[0] > 4 and clip(v)[3] - clip(v)[1] > 4}
        out.append({"band": (bounds[i], bounds[i + 1]), "leaf": leaf, "regions": R,
                    "anchors": {k: v for k, v in (("pay", pay), ("rupees", rupees), ("rupee_sign", glyph),
                                                  ("acno", acno), ("ifs", ifs), ("ddmm", ddmm), ("date", date),
                                                  ("bearer", bearer), ("sign", sign), ("chqno", chq)) if v}})
    return out


# --------------------------------------------------------------------------- #
# Financial documents
# --------------------------------------------------------------------------- #

SUBTYPE_KEYWORDS = {
    "Bank Statement": [r"statement\s+of\s+account", r"account\s+statement", r"opening\s+balance",
                       r"closing\s+balance", r"withdrawal", r"deposit", r"transaction", r"cheque",
                       r"narration", r"value\s+date", r"balance"],
    "Sanction Letter": [r"sanction", r"sanctioned", r"loan\s+amount", r"rate\s+of\s+interest",
                        r"tenure", r"\bemi\b", r"processing\s+fee", r"borrower", r"repayment"],
    "GST Return": [r"gstr", r"gst\s+return", r"form\s+gstr", r"return\s+period", r"outward\s+supplies",
                   r"input\s+tax\s+credit", r"\bitc\b", r"tax\s+period", r"arn"],
    "Invoice": [r"tax\s+invoice", r"\binvoice\b", r"bill\s+to", r"invoice\s+no", r"\bhsn\b",
                r"\bqty\b", r"quantity", r"ship\s+to", r"amount\s+in\s+words", r"\bsac\b"],
}

AMOUNT_LABELS = {
    "Sanction Letter": [r"sanction(ed)?\s+(loan\s+)?amount", r"loan\s+amount", r"amount\s+of\s+(the\s+)?loan",
                        r"facility\s+amount", r"limit\s+sanctioned", r"sanctioned\s+limit", r"amount\s+sanctioned"],
    "Invoice": [r"grand\s+total", r"invoice\s+(total|value|amount)", r"total\s+amount(\s+payable)?",
                r"amount\s+payable", r"net\s+(amount|payable)", r"\btotal\b"],
    "GST Return": [r"total\s+tax\s+(payable|liability|paid)", r"tax\s+payable", r"total\s+liability",
                   r"total\s+taxable\s+value", r"\btotal\b"],
    "Bank Statement": [r"closing\s+balance", r"available\s+balance", r"ledger\s+balance", r"\bbalance\b"],
}

NAME_LABELS = {
    "Bank Statement": [r"account\s+holder('?s)?\s+name", r"account\s+name", r"customer\s+name", r"a/c\s+name",
                       r"\bname\b"],
    "Sanction Letter": [r"name\s+of\s+(the\s+)?borrower", r"borrower('?s)?\s+name", r"\bborrower\b",
                        r"applicant('?s)?\s+name", r"customer\s+name", r"\bname\b"],
    "GST Return": [r"legal\s+name(\s+of\s+(the\s+)?(registered\s+person|business))?", r"trade\s+name",
                   r"name\s+of\s+(the\s+)?taxpayer", r"\bname\b"],
    "Invoice": [r"bill(ed)?\s+to", r"buyer", r"customer\s+name", r"\bm/s\.?", r"\bname\b"],
}

DATE_LABELS = {
    "Bank Statement": [r"statement\s+(date|period)", r"period", r"from\s+date", r"\bdate\b"],
    "Sanction Letter": [r"date\s+of\s+sanction", r"sanction\s+date", r"\bdated\b", r"\bdate\b"],
    "GST Return": [r"date\s+of\s+(filing|arn)", r"filing\s+date", r"\bdate\b", r"tax\s+period", r"return\s+period"],
    "Invoice": [r"invoice\s+date", r"date\s+of\s+invoice", r"\bdated\b", r"\bdate\b"],
}

_COMPANY_HINT = re.compile(r"\b(pvt|private|ltd|limited|llp|enterprises?|traders?|industries|"
                           r"corporation|company|co\.|associates|solutions|agencies|& sons)\b", re.I)


def detect_finance_subtype(text: str) -> str:
    low = text.lower()
    scores = {k: sum(len(re.findall(p, low)) for p in pats) for k, pats in SUBTYPE_KEYWORDS.items()}
    # strong signals
    if re.search(r"gstr[\s-]*\d", low):
        scores["GST Return"] += 10
    if re.search(r"tax\s+invoice", low):
        scores["Invoice"] += 5
    if re.search(r"sanction\s+letter|letter\s+of\s+sanction", low):
        scores["Sanction Letter"] += 10
    if re.search(r"statement\s+of\s+account|account\s+statement", low):
        scores["Bank Statement"] += 5
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "Bank Statement"


def _labeled_amount(lines: list[str], patterns: list[str]) -> Optional[Decimal]:
    for p in patterns:
        rx = re.compile(p, re.I)
        hits = [i for i, l in enumerate(lines) if rx.search(l)]
        # 'total'/'balance' style labels: the last occurrence is usually the final figure
        order = reversed(hits) if p in (r"\btotal\b", r"\bbalance\b", r"closing\s+balance") else hits
        for i in order:
            m = rx.search(lines[i])
            for cand in [lines[i][m.end():]] + lines[i + 1: i + 2]:
                v = parse_amount(cand)
                if v is not None and v >= 1:
                    return v
    return None


def _labeled_text(lines: list[str], patterns: list[str], validator) -> Optional[str]:
    for p in patterns:
        val, _ = find_labeled(lines, re.compile(p, re.I), validator, lookahead=2)
        if val:
            return val
    return None


def _account_number(lines: list[str]) -> Optional[str]:
    lab = re.compile(r"(a\s*/\s*c|acc(oun)?t|account)\s*(no|number|num|#)?\.?\s*[:\-]?", re.I)
    for i, line in enumerate(lines):
        m = lab.search(line)
        if not m:
            continue
        if re.search(r"account\s+(name|type|holder|branch|statement|summary|opening)", line, re.I) \
                and not re.search(r"\b(no|number)\b|#", line, re.I):
            continue
        for cand in [line[m.end():]] + lines[i + 1: i + 2]:
            mm = re.search(r"(?<![\dA-Z])([0-9Xx*]{2,}[0-9]{4,}|[0-9]{9,18})(?![\d])",
                           re.sub(r"(?<=\d)[\s-](?=\d)", "", cand))
            if mm and 9 <= len(mm.group(1)) <= 20:
                return mm.group(1).upper()
    return None


def extract_financial(ctx: Ctx) -> FinanceFields:
    lines = ctx.lines
    text = ctx.text
    out = FinanceFields()
    subtype = detect_finance_subtype(text)
    out.document_subtype = subtype

    gstin = None
    for line in lines:
        compact = re.sub(r"[^A-Z0-9]", "", line.upper())
        gstin = next((m.group(0) for m in GSTIN_RE.finditer(compact) if is_valid_gstin(m.group(0))), None)
        if gstin:
            break
    out.gstin = gstin

    # PAN: standalone word (a PAN embedded inside a GSTIN has no word boundary), else derived from GSTIN.
    pan = None
    for line in lines:
        pan = next((m.group(0) for m in re.finditer(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", line.upper())
                    if is_valid_pan(m.group(0))), None)
        if pan:
            break
    if not pan and gstin:
        pan = gstin[2:12]
        ctx.warnings.append("PAN derived from GSTIN (characters 3-12).")
    out.pan_number = pan

    ifsc = None
    for line in lines:
        up = line.upper()
        for tok in re.findall(r"[A-Z0-9]{11}", re.sub(r"[^A-Z0-9 ]", " ", up)):
            fixed = tok[:4] + tok[4].replace("O", "0") + tok[5:]
            if is_valid_ifsc(fixed) and not fixed.isalpha():
                ifsc = fixed
                break
        if ifsc:
            break
    out.ifsc_code = ifsc

    out.account_number = _account_number(lines)

    amt = _labeled_amount(lines, AMOUNT_LABELS[subtype])
    out.sanction_or_total_amount = format_inr(amt) if amt is not None else None

    # Date
    date_val = None
    if subtype == "Bank Statement":
        m = re.search(r"(?:from|period)\s*:?\s*(.{6,20}?)\s+(?:to|-|–)\s+(.{6,20})", text, re.I)
        if m:
            d1, d2 = first_date(m.group(1)), first_date(m.group(2))
            if d1 and d2:
                date_val = f"{d1} to {d2}"
    if not date_val:
        for p in DATE_LABELS[subtype]:
            rx = re.compile(p, re.I)
            for i, line in enumerate(lines):
                mm = rx.search(line)
                if mm:
                    for cand in [line[mm.end():]] + lines[i + 1: i + 2]:
                        d = first_date(cand)
                        if d:
                            date_val = d
                            break
                if date_val:
                    break
            if date_val:
                break
    out.statement_or_doc_date = date_val or first_date(text)

    # Entity / account holder name
    name = None
    m = re.search(r"\bdear\s+(?:sir|madam)?[\s,/]*(?:(?:mr|mrs|ms|m/s|shri|smt)\.?\s+)?([A-Za-z][A-Za-z .&]{2,60})", text, re.I)
    if subtype == "Sanction Letter" and m and is_entity_like(m.group(1)) and not re.match(r"(sir|madam)\b", m.group(1), re.I):
        name = m.group(1)
    if not name:
        name = _labeled_text(lines, NAME_LABELS[subtype], is_entity_like)
    if not name:
        name = next((clean_value(l) for l in lines[:15] if _COMPANY_HINT.search(l) and is_entity_like(l)), None)
    out.account_or_entity_name = tidy_name(name).strip(" ,.") if name else None

    if out.ifsc_code:
        ctx.check("ifsc_code", True, "IFSC Format Valid", "")
    if out.gstin:
        ctx.check("gstin", True, "GSTIN Checksum Valid", "")
    if out.pan_number:
        ctx.check("pan_number", is_valid_pan(out.pan_number), "PAN Format Valid", "PAN Invalid")
    if not (out.ifsc_code or out.gstin or out.pan_number):
        ctx.validations.append(Validation(field="", label="No Validatable IDs Found", ok=False))
    return out


# --------------------------------------------------------------------------- #
# Auto-detection
# --------------------------------------------------------------------------- #


def detect_doc_type(text: str) -> tuple[DocType, float]:
    low = text.lower()
    compact = re.sub(r"[^a-z0-9]", "", low)
    lines = text.splitlines()
    s = {"pan": 0.0, "aadhaar": 0.0, "voter": 0.0, "dl": 0.0, "cheque": 0.0, "financial": 0.0}
    from . import doc_extractors as more

    s.update(more.detect_scores(compact, text))
    for kw, w in [("incometax", 3), ("permanentaccountnumber", 4), ("govtofindia", 1)]:
        s["pan"] += w if kw in compact else 0
    for kw, w in [("aadhaar", 4), ("aadhar", 3), ("uidai", 4), ("uniqueidentification", 4),
                  ("meraaadhaar", 3), ("enrolment", 2), ("governmentofindia", 1)]:
        s["aadhaar"] += w if kw in compact else 0
    for kw, w in [("electioncommission", 5), ("elector", 3), ("epic", 2), ("identitycard", 1)]:
        s["voter"] += w if kw in compact else 0
    for kw, w in [("drivinglicen", 6), ("drivinglicense", 1), ("licensingauthority", 3),
                  ("transportdepartment", 3), ("validitynt", 3), ("validitytr", 2), ("bloodgroup", 2),
                  ("classofvehicle", 2), ("dlno", 2)]:
        s["dl"] += w if kw in compact else 0
    for kw, w in [("validforthreemonths", 5), ("validfor3months", 5), ("validfor03months", 5),
                  ("pleasesignabove", 5), ("orbearer", 4), ("cts2010", 4), ("ifscode", 3), ("rupees", 2),
                  ("authorisedsignator", 1), ("authorizedsignator", 1), ("cancelled", 1)]:
        s["cheque"] += w if kw in compact else 0
    s["cheque"] += 1 if re.search(r"\bpay\b", low) else 0
    s["cheque"] += 1 if re.search(r"\bcbs\b", low) else 0
    from .ocr_engine import find_micr_band

    if find_micr_band(lines)[0]:
        s["cheque"] += 4
    if not (find_bank_name(lines)[0] or find_ifsc(lines)):
        s["cheque"] = 0.0  # a cheque always names its bank (printed name or IFSC)
    for kw, w in [("statementofaccount", 4), ("ifsc", 2), ("sanction", 3), ("gstr", 4), ("gstin", 2),
                  ("invoice", 3), ("openingbalance", 3), ("closingbalance", 3), ("loanamount", 3),
                  ("rateofinterest", 2), ("withdrawal", 2), ("hsn", 2), ("taxable", 2)]:
        s["financial"] += w if kw in compact else 0
    if find_pattern(lines, PAN_RE, 10, "LLLLLDDDDL", is_valid_pan)[0]:
        s["pan"] += 2
    if find_aadhaar_numbers(lines):
        s["aadhaar"] += 4
    if find_pattern(lines, EPIC_RE, 10, "LLLDDDDDDD", is_valid_epic)[0]:
        s["voter"] += 2
    if find_dl_number(lines)[0]:
        s["dl"] += 3
    if s["bank_statement"] >= FINANCE_MIN_SCORE and s["bank_statement"] >= s["financial"] - 3:
        s["financial"] = min(s["financial"], s["bank_statement"] - 0.5)  # a statement is its own type now
    best = max(s, key=s.get)
    total = sum(s.values())
    need = KYC_MIN_SCORE if best in ("pan", "aadhaar", "voter", "dl", "cheque") else FINANCE_MIN_SCORE
    if s[best] < need:
        # Not a recognisable KYC card or structured finance document: book page,
        # letter, notice, notes, receipt... -> full-text GENERAL mode.
        return "general", round(1 - s[best] / (need * 2), 2)
    return best, round(s[best] / total, 2)


# --------------------------------------------------------------------------- #
# GENERAL text (book pages, letters, notices, notes, receipts, any photo)
# --------------------------------------------------------------------------- #

def count_words(text: str) -> int:
    return lr.count_words(text)


def extract_general(pages: Optional[list["lr.PageEntry"]], lines: list[str], mask: bool = True) -> GeneralResult:
    """Exact page layout (columns, tables, headings, spacing) for GENERAL mode.

    ``pages`` come from the OCR engine with geometry; without them (lines only)
    the text is kept line-for-line as a single paragraph.
    """
    if not pages:
        pages = [lr.PageEntry(side="document", page=1, layout=lr.from_plain_lines(lines))]
    # privacy guard: an Aadhaar letter photographed as a "page" is still masked
    payload = lr.build_payload(pages, mask_aadhaar_in_text if mask else (lambda t: t))
    st = payload["stats"]
    return GeneralResult(**payload, extracted_text=payload["plain_text"], line_count=st["lines"],
                         word_count=st["words"])

# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #

EXTRACTORS = {
    "pan": extract_pan,
    "aadhaar": extract_aadhaar,
    "voter": extract_voter,
    "dl": extract_dl,
    "cheque": extract_cheque,
    "financial": extract_financial,
}

_KEY_FIELDS = {
    "pan": ["pan_number", "name"],
    "aadhaar": ["aadhaar_number", "name"],
    "voter": ["epic_number", "name"],
    "dl": ["dl_number", "name"],
    "cheque": ["branch_and_ifsc", "account_number", "micr_code"],
    "financial": ["document_subtype"],
}


def extract(lines: list[str], doc_type: str = "auto", mask: bool = True,
            ocr_confidence: float = 1.0, layout_pages: Optional[list["lr.PageEntry"]] = None,
            hints: Optional[dict] = None) -> ExtractionResult:
    """Route to the right extractor.

    ``layout_pages`` (page layouts with geometry from the OCR engine) are used
    only in GENERAL mode.
    """
    lines = [l for l in (s.strip() for s in lines) if l]
    text = "\n".join(lines)
    doc_type = (doc_type or "auto").lower()
    auto = doc_type == "auto"
    warnings: list[str] = []
    if auto:
        doc_type, _ = detect_doc_type(text)
    if doc_type == "general":
        g = extract_general(layout_pages, lines, mask)
        if not g.plain_text.strip():
            warnings.append("No readable text was found on this page.")
        return ExtractionResult(
            doc_type="general", doc_type_label=DOC_TYPE_LABELS["general"], auto_detected=auto,
            fields={}, validations=[], confidence=round(max(0.0, min(1.0, ocr_confidence)) * 100, 1),
            method="exact page layout · columns / tables / headings", warnings=warnings, **g.model_dump())
    if doc_type not in EXTRACTORS:
        raise ValueError(f"Unsupported document type: {doc_type}")

    ctx = Ctx(lines=lines, warnings=warnings, hints=hints or {})
    model = EXTRACTORS[doc_type](ctx)
    fields = model.model_dump()
    method = "deterministic + spatial anchoring"

    # Schema filter: re-validate through the Pydantic model (drops any stray keys)
    fields = SCHEMAS[doc_type](**{k: fields.get(k) for k in SCHEMAS[doc_type].model_fields}).model_dump()

    if doc_type == "aadhaar" and fields.get("aadhaar_number"):
        # UIDAI: only the last 4 digits may be shown or kept - always masked
        fields["aadhaar_number"] = mask_aadhaar(fields["aadhaar_number"])

    filled_ratio = sum(1 for v in fields.values() if v) / max(len(fields), 1)
    key_ok = all(fields.get(k) for k in _KEY_FIELDS[doc_type])
    valid_ratio = (sum(v.ok for v in ctx.validations) / len(ctx.validations)) if ctx.validations else 0.5
    conf = (0.45 * filled_ratio + 0.25 * valid_ratio + 0.15 * (1.0 if key_ok else 0.0)
            + 0.15 * max(0.0, min(1.0, ocr_confidence)))

    return ExtractionResult(
        doc_type=doc_type,
        doc_type_label=DOC_TYPE_LABELS[doc_type],
        auto_detected=auto,
        fields=fields,
        validations=[v for v in ctx.validations if v.label],
        confidence=round(conf * 100, 1),
        method=method,
        warnings=ctx.warnings,
    )


# --------------------------------------------------------------------------- #
# Additional document types (passport, statements, salary slips, certificates,
# file-only uploads) - registered here so routing, exports and the UI see them
# --------------------------------------------------------------------------- #
from . import doc_extractors as _more  # noqa: E402

SCHEMAS.update(_more.OCR_SCHEMAS)
SCHEMAS.update({k: _more.FileOnlyFields for k in _more.FILE_ONLY_LABELS})
DOC_TYPE_LABELS.update(_more.OCR_LABELS)
DOC_TYPE_LABELS.update(_more.FILE_ONLY_LABELS)
FIELD_LABELS.update({k: v for k, v in _more.FIELD_LABELS.items() if k not in FIELD_LABELS})
FIELD_LABELS.setdefault("gender", "Gender")
EXTRACTORS.update(_more.EXTRACTORS)
_KEY_FIELDS.update(_more._KEY_FIELDS)
FILE_ONLY_TYPES = set(_more.FILE_ONLY_LABELS)
