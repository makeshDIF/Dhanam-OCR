"""Additional document types for loan files.

OCR needed      : Passport, Bank statement, Salary slip
OCR useful      : Utility bill, Property tax receipt, Form 16, ITR acknowledgement,
                  GST registration certificate, Certificate of incorporation
No OCR (files)  : Photograph, Signature, long legal documents (rent agreement, MOA,
                  AOA, partnership / LLP deeds, board resolution, trust deed, HUF
                  declaration, other) - kept as files for a person to review.

Every extractor is deterministic (labels + format validation, no LLM). It reads OCR
lines and fills a Pydantic schema; values that cannot be found stay empty rather
than guessed. The module registers itself into ``extractors`` on import.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal
from typing import Callable, Optional

from pydantic import BaseModel

from . import extractors as ex

# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


class PassportFields(BaseModel):
    passport_number: Optional[str] = None
    name: Optional[str] = None
    dob: Optional[str] = None
    gender: Optional[str] = None
    address: Optional[str] = None
    pin_code: Optional[str] = None
    date_of_issue: Optional[str] = None
    date_of_expiry: Optional[str] = None


class BankStatementFields(BaseModel):
    account_holder_name: Optional[str] = None
    account_number: Optional[str] = None
    ifsc_code: Optional[str] = None
    bank_name: Optional[str] = None
    statement_period: Optional[str] = None
    opening_balance: Optional[str] = None
    closing_balance: Optional[str] = None
    average_balance: Optional[str] = None
    salary_credits: Optional[str] = None


class SalarySlipFields(BaseModel):
    employer_name: Optional[str] = None
    employee_name: Optional[str] = None
    pay_month: Optional[str] = None
    gross_salary: Optional[str] = None
    total_deductions: Optional[str] = None
    net_salary: Optional[str] = None


class UtilityBillFields(BaseModel):
    bill_type: Optional[str] = None
    name: Optional[str] = None
    address: Optional[str] = None
    pin_code: Optional[str] = None
    consumer_number: Optional[str] = None
    bill_date: Optional[str] = None


class PropertyTaxFields(BaseModel):
    owner_name: Optional[str] = None
    property_address: Optional[str] = None
    assessment_number: Optional[str] = None
    tax_year: Optional[str] = None
    amount_paid: Optional[str] = None


class Form16Fields(BaseModel):
    employer_name: Optional[str] = None
    employer_tan: Optional[str] = None
    employee_name: Optional[str] = None
    employee_pan: Optional[str] = None
    assessment_year: Optional[str] = None
    gross_income: Optional[str] = None


class ITRAckFields(BaseModel):
    name: Optional[str] = None
    pan_number: Optional[str] = None
    assessment_year: Optional[str] = None
    total_income: Optional[str] = None
    acknowledgement_number: Optional[str] = None
    filing_date: Optional[str] = None


class GSTCertFields(BaseModel):
    gstin: Optional[str] = None
    legal_name: Optional[str] = None
    trade_name: Optional[str] = None
    address: Optional[str] = None
    pin_code: Optional[str] = None


class IncorporationFields(BaseModel):
    cin: Optional[str] = None
    company_name: Optional[str] = None
    date_of_incorporation: Optional[str] = None


class FileOnlyFields(BaseModel):
    """No OCR: the upload is kept as a file / image for a person to review."""

    document_type: Optional[str] = None
    file_name: Optional[str] = None
    file_type: Optional[str] = None
    pages: Optional[str] = None
    image_size: Optional[str] = None
    file_size: Optional[str] = None
    review_status: Optional[str] = None


OCR_SCHEMAS: dict[str, type[BaseModel]] = {
    "passport": PassportFields,
    "bank_statement": BankStatementFields,
    "salary_slip": SalarySlipFields,
    "utility_bill": UtilityBillFields,
    "property_tax": PropertyTaxFields,
    "form16": Form16Fields,
    "itr_ack": ITRAckFields,
    "gst_cert": GSTCertFields,
    "incorporation": IncorporationFields,
}

OCR_LABELS = {
    "passport": "Passport",
    "bank_statement": "Bank Statement",
    "salary_slip": "Salary Slip",
    "utility_bill": "Utility Bill",
    "property_tax": "Property Tax Receipt",
    "form16": "Form 16",
    "itr_ack": "ITR Acknowledgement",
    "gst_cert": "GST Registration Certificate",
    "incorporation": "Certificate of Incorporation",
}

# No-OCR documents: stored as files, reviewed by a person
FILE_ONLY_LABELS = {
    "photo": "Photograph",
    "signature": "Signature",
    "rent_agreement": "Rent Agreement",
    "moa": "Memorandum of Association (MOA)",
    "aoa": "Articles of Association (AOA)",
    "partnership_deed": "Partnership Deed",
    "llp_agreement": "LLP Agreement",
    "board_resolution": "Board Resolution",
    "trust_deed": "Trust Deed",
    "huf_declaration": "HUF Declaration",
    "other_file": "Other Document",
}

FIELD_LABELS = {
    "passport_number": "Passport Number",
    "gender": "Gender",
    "date_of_expiry": "Date of Expiry",
    "statement_period": "Statement Period",
    "opening_balance": "Opening Balance",
    "closing_balance": "Closing Balance",
    "average_balance": "Average Balance",
    "salary_credits": "Salary Credits",
    "employer_name": "Employer",
    "employee_name": "Employee Name",
    "pay_month": "Month",
    "gross_salary": "Gross Salary",
    "total_deductions": "Total Deductions",
    "net_salary": "Net Salary",
    "bill_type": "Bill Type",
    "consumer_number": "Consumer / Account No.",
    "bill_date": "Bill Date",
    "owner_name": "Owner Name",
    "property_address": "Property Address",
    "assessment_number": "Assessment Number",
    "tax_year": "Year",
    "amount_paid": "Amount Paid",
    "employer_tan": "TAN of Employer",
    "employee_pan": "PAN of Employee",
    "assessment_year": "Assessment Year",
    "gross_income": "Gross Income",
    "total_income": "Total Income",
    "acknowledgement_number": "Acknowledgement Number",
    "filing_date": "Filing Date",
    "legal_name": "Legal Name",
    "trade_name": "Trade Name",
    "cin": "CIN",
    "company_name": "Company Name",
    "date_of_incorporation": "Date of Incorporation",
    "file_name": "File Name",
    "file_type": "File Type",
    "pages": "Pages",
    "image_size": "Image Size",
    "file_size": "File Size",
    "review_status": "Review",
}

# rupee fields normalised to ₹1,23,456.00 on export
MONEY_FIELDS = {"opening_balance", "closing_balance", "average_balance", "gross_salary", "total_deductions",
                "net_salary", "amount_paid", "gross_income", "total_income"}

_KEY_FIELDS = {
    "passport": ["passport_number", "name"],
    "bank_statement": ["account_number"],
    "salary_slip": ["employee_name", "net_salary"],
    "utility_bill": ["name", "bill_date"],
    "property_tax": ["assessment_number"],
    "form16": ["employee_pan", "assessment_year"],
    "itr_ack": ["pan_number", "acknowledgement_number"],
    "gst_cert": ["gstin", "legal_name"],
    "incorporation": ["cin", "company_name"],
}

BILL_RECENT_DAYS = 90  # address proof bills must be recent (3 months)

# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #

# words that make up field labels; a run of them ending in ':' starts the next field even
# when OCR collapsed the column gap ('PRIYA SAMPLE Employee ID : E1024')
_LABEL_WORDS = ("employee|emp|id|code|no|number|designation|department|dept|date|of|joining|doj|dob|birth|pan|uan|"
                "pf|esi|bank|account|a/c|ac|ifsc|month|year|period|gender|sex|location|grade|branch|name|father|"
                "husband|mobile|phone|email|address|ward|zone|assessment|property|consumer|customer|meter|bill|due|"
                "tariff|category|type|days|paid|lop|status|mode|place|issue|expiry|nationality|trade|legal|"
                "constitution|registration|gstin|tan|cin|ack|acknowledgement|amount|total|net|gross")
_NEXT_LABEL = re.compile(r"\s+(?=(?:" + _LABEL_WORDS + r")\.?(?:\s+(?:" + _LABEL_WORDS + r")\.?){0,3}\s*[:：])", re.I)
_COLS = re.compile(r"\s{3,}")
_MONEY = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{2,3})+|\d+)(\.\d{1,2})?(?![\d,])")
_AY_RE = re.compile(r"((?:19|20)\d{2})\s*[-–/]\s*((?:19|20)?\d{2})(?!\d)")
TAN_RE = re.compile(r"(?<![A-Z0-9])([A-Z]{4}[0-9]{5}[A-Z])(?![A-Z0-9])")
CIN_RE = re.compile(r"(?<![A-Z0-9])([LU][0-9]{5}[A-Z]{2}[0-9]{4}[A-Z]{3}[0-9]{6})(?![A-Z0-9])")
_CIN_TYPES = {"PTC", "PLC", "OPC", "NPL", "GOI", "SGC", "FTC", "GAP", "GAT", "ULL", "ULT", "FLC"}


def _cut(s: str) -> str:
    """Value only: up to the next column / next 'Label:' on the same OCR line."""
    s = re.sub(r"^[\s:;\-–—/|.,]+", "", s or "")  # leading ': ' only - keep the column gaps for the split
    s = ex.clean_value(_COLS.split(s, maxsplit=1)[0])
    return ex.clean_value(_NEXT_LABEL.split(s, maxsplit=1)[0])


def labelled(lines: list[str], patterns: list[str], ok: Callable[[str], bool], lookahead: int = 2,
             exclude: Optional[re.Pattern] = None) -> Optional[str]:
    """Value right of the first matching label, else on the next lines."""
    for p in patterns:
        rx = re.compile(p, re.I)
        for i, line in enumerate(lines):
            m = rx.search(line)
            if not m or (exclude and exclude.search(line)):
                continue
            rest = _cut(line[m.end():])
            if rest and ok(rest):
                return rest
            # table header: 'PAN of the Deductor   TAN of the Deductor   PAN of the Employee'
            # -> the value is in the same column of the next line
            cols = [c for c in _COLS.split(line.strip()) if c]
            if len(cols) > 1 and i + 1 < len(lines):
                k = next((j for j, c in enumerate(cols) if rx.search(c)), None)
                below = [c for c in _COLS.split(lines[i + 1].strip()) if c]
                if k is not None and len(below) == len(cols) and ok(ex.clean_value(below[k])):
                    return ex.clean_value(below[k])
            for nxt in lines[i + 1:i + 1 + lookahead]:
                v = _cut(nxt)
                if v and ok(v):
                    return v
                if v and re.search(r"[:：]\s*$", nxt):  # the next line is another label
                    break
    return None


def labelled_date(lines: list[str], patterns: list[str], lookahead: int = 2) -> Optional[str]:
    for p in patterns:
        rx = re.compile(p, re.I)
        for i, line in enumerate(lines):
            m = rx.search(line)
            if not m:
                continue
            for cand in [line[m.end():]] + lines[i + 1:i + 1 + lookahead]:
                d = ex.first_date(cand)
                if d:
                    return d
    return None


def first_money(s: str) -> Optional[Decimal]:
    s = s or ""
    for _ in range(3):  # OCR 'o'/'O' for zero inside figures: '2,0oo.00'
        s = re.sub(r"(?<=[\d,.])[oO](?=[\doO,.]|\b)", "0", s)
    for m in _MONEY.finditer(s):
        digits = m.group(1).replace(",", "")
        if m.group(2) is None and len(digits) == 4 and digits.startswith(("19", "20")) and "," not in m.group(1):
            continue  # a bare year, not an amount
        try:
            v = Decimal(digits + (m.group(2) or ""))
        except Exception:  # noqa: BLE001
            continue
        if v >= 1:
            return v
    return None


def labelled_money(lines: list[str], patterns: list[str], lookahead: int = 1, last: bool = False) -> Optional[Decimal]:
    """First amount after a label (same line, else the next line). ``last``: use the
    final occurrence of the label (totals repeated in summaries)."""
    for p in patterns:
        rx = re.compile(p, re.I)
        hits = [i for i, l in enumerate(lines) if rx.search(l)]
        for i in (reversed(hits) if last else hits):
            m = rx.search(lines[i])
            for cand in [lines[i][m.end():]] + lines[i + 1:i + 1 + lookahead]:
                v = first_money(cand)
                if v is not None:
                    return v
    return None


def inr(v) -> Optional[str]:
    return ex.format_inr(v) if v is not None else None


def find_pans(lines: list[str]) -> list[str]:
    out = []
    for l in lines:
        for m in re.finditer(r"(?<![A-Z0-9])([A-Z]{5}[0-9]{4}[A-Z])(?![A-Z0-9])", l.upper()):
            if ex.is_valid_pan(m.group(1)) and m.group(1) not in out:
                out.append(m.group(1))
    return out


def assessment_year(text: str) -> Optional[str]:
    """'Assessment Year 2025-26' -> '2025-26' (consecutive years only)."""
    m = re.search(r"assessment\s*year\s*[:\-]?\s*" + _AY_RE.pattern, text, re.I) or _AY_RE.search(text)
    for mm in ([m] if m else []) + list(_AY_RE.finditer(text)):
        y1, y2 = int(mm.group(1)), mm.group(2)
        y2 = int(y2) if len(y2) == 4 else (y1 // 100) * 100 + int(y2)
        if y2 == y1 + 1:
            return f"{y1}-{str(y2)[-2:]}"
    return None


def _name_ok(v: str) -> bool:
    return ex.is_name_like(v)


def _entity_ok(v: str) -> bool:
    return ex.is_entity_like(v) and not re.search(r"\b(name|address|date|pan|tan|gstin)\b\s*[:：]?$", v, re.I)


def _with_pin(ctx, out, addr_field: str = "address"):
    addr = getattr(out, addr_field)
    pin = ex.find_pin(ctx.lines, addr) if addr else None
    if hasattr(out, "pin_code"):
        out.pin_code = pin
    if addr and pin and not ex.PIN_RE.search(addr):
        setattr(out, addr_field, f"{addr}, {pin}")


# --------------------------------------------------------------------------- #
# Passport (Indian; MRZ verified with ICAO 9303 check digits)
# --------------------------------------------------------------------------- #

def mrz_check(s: str) -> int:
    w = (7, 3, 1)
    total = 0
    for i, c in enumerate(s):
        v = int(c) if c.isdigit() else (ord(c) - 55 if c.isalpha() else 0)
        total += v * w[i % 3]
    return total % 10


def _mrz_date(yymmdd: str, future: bool) -> Optional[str]:
    if not re.fullmatch(r"\d{6}", yymmdd):
        return None
    yy, mm, dd = int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:])
    now = date.today().year % 100
    century = 2000 if (future or yy <= now) else 1900
    return ex._mk_date(dd, mm, century + yy)


def parse_mrz(lines: list[str]) -> Optional[dict]:
    """TD3 passport MRZ (2 x 44). -> {'number','surname','given','dob','sex','expiry','checks_ok'}."""
    rows = [re.sub(r"\s", "", l).upper().replace("«", "<<") for l in lines]
    l1 = next((r for r in rows if re.match(r"P[<A-Z][A-Z<]{3}", r) and "<<" in r and len(r) >= 30), None)
    l2, m = None, None
    for r in rows:
        m = re.search(r"([A-Z0-9<]{9})([0-9<])([A-Z<]{3})(\d{6})(\d)([MFX<])(\d{6})(\d)", r)
        if m:
            l2 = r
            break
    if not l2:
        return None
    num, num_cd, _nat, dob, dob_cd, sex, exp, exp_cd = m.groups()
    out = {"number": num.replace("<", ""), "dob": _mrz_date(dob, False), "expiry": _mrz_date(exp, True),
           "sex": {"M": "Male", "F": "Female", "X": "Transgender"}.get(sex),
           "checks_ok": (num_cd.isdigit() and mrz_check(num) == int(num_cd)) and mrz_check(dob) == int(dob_cd)
           and mrz_check(exp) == int(exp_cd)}
    if l1:
        body = l1[5:]
        sur, _, given = body.partition("<<")
        out["surname"] = sur.replace("<", " ").strip()
        out["given"] = re.sub(r"<+", " ", given).strip()
    return out


def extract_passport(ctx: ex.Ctx) -> PassportFields:
    lines, text = ctx.lines, ctx.text
    out = PassportFields()
    mrz = parse_mrz(lines)
    num = labelled(lines, [r"passport\s*no\.?", r"passport\s*number"],
                   lambda v: bool(re.fullmatch(r"[A-Z][0-9]{7}", v.replace(" ", "").upper())))
    if not num:
        m = re.search(r"(?<![A-Z0-9])([A-Z][0-9]{7})(?![A-Z0-9])", text.upper())
        num = m.group(1) if m else None
    num = num.replace(" ", "").upper() if num else None
    if mrz:
        if mrz["checks_ok"]:
            ctx.check("passport_number", True, "MRZ Check Digits Valid", "")
        else:
            ctx.check("passport_number", False, "", "MRZ Check Digits Failed - please verify")
        if mrz["number"] and (not num or mrz["checks_ok"]):
            if num and num != mrz["number"]:
                ctx.warnings.append(f"Printed passport no. {num} differs from the MRZ ({mrz['number']}); MRZ used.")
            num = mrz["number"]
    out.passport_number = num

    sur = labelled(lines, [r"\bsurname\b"], _name_ok)
    given = labelled(lines, [r"given\s*name\(?s?\)?"], _name_ok)
    if mrz and mrz.get("given") is not None and (mrz.get("surname") or mrz.get("given")):
        name = " ".join(p for p in (mrz.get("given"), mrz.get("surname")) if p)
    else:
        name = " ".join(p for p in (given, sur) if p)
    out.name = ex.tidy_name(name).upper() if name else None

    out.dob = (mrz or {}).get("dob") or labelled_date(lines, [r"date\s*of\s*birth", r"\bdob\b"])
    out.gender = (mrz or {}).get("sex") or _gender(text)
    out.date_of_issue = labelled_date(lines, [r"date\s*of\s*issue"])
    out.date_of_expiry = (mrz or {}).get("expiry") or labelled_date(lines, [r"date\s*of\s*expiry", r"expiry"])
    out.address = ex.extract_address(
        lines, extra_stop=re.compile(r"file\s*no|old\s*passport|passport\s*no|name\s*of\s*(father|mother|spouse)",
                                     re.I), relation_start=False)
    _with_pin(ctx, out)
    if out.date_of_expiry:
        exp = datetime.strptime(out.date_of_expiry, "%d/%m/%Y").date()
        ctx.check("date_of_expiry", exp >= date.today(), "Passport Valid (Not Expired)", "Passport Expired")
    if not out.address:
        ctx.warnings.append("Address is on the last page of the passport - upload it as the back side.")
    return out


def _gender(text: str) -> Optional[str]:
    if re.search(r"\b(female|महिला|स्त्री)\b|\bF\b(?=\s*$)", text, re.I | re.M):
        return "Female"
    if re.search(r"\btransgender\b", text, re.I):
        return "Transgender"
    if re.search(r"\b(male|पुरुष)\b", text, re.I):
        return "Male"
    return None


# --------------------------------------------------------------------------- #
# Bank statement
# --------------------------------------------------------------------------- #

_TXN_AMT = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{2,3})+|\d+)\.(\d{2})(?!\d)\s*(cr|dr)?", re.I)
_SALARY = re.compile(r"\b(sal(?:ary)?|payroll|salary\s*credit|sal\s*cr)\b", re.I)


def statement_transactions(lines: list[str]) -> list[dict]:
    """Rows that start with a date and carry money columns -> {date, amounts, balance, text}."""
    rows = []
    for l in lines:
        ds = ex.find_dates(l)
        if not ds or ds[0][0] > 3:
            continue
        amts = [(Decimal(m.group(1).replace(",", "") + "." + m.group(2)), (m.group(3) or "").lower())
                for m in _TXN_AMT.finditer(l)]
        if not amts:
            continue
        bal, side = amts[-1]
        rows.append({"date": ds[0][1], "amounts": [a for a, _ in amts], "balance": -bal if side == "dr" else bal,
                     "text": l})
    return rows


def extract_bank_statement(ctx: ex.Ctx) -> BankStatementFields:
    lines, text = ctx.lines, ctx.text
    out = BankStatementFields()
    out.account_number = ex._account_number(lines)
    out.ifsc_code = ex.find_ifsc(lines)
    name, _ = ex.find_bank_name(lines)
    out.bank_name = name or ex.IFSC_BANKS.get((out.ifsc_code or "")[:4])

    holder_ok = lambda v: (ex.is_entity_like(v) and not re.search(  # noqa: E731
        r"\b(bank|branch|nominee|statement|ifsc|micr|address)\b", v, re.I) and not re.search(r"\d{4}", v))
    holder = labelled(lines, [r"account\s*holder(?:'?s)?\s*name", r"a/?c\.?\s*(?:holder\s*)?name", r"customer\s*name",
                              r"account\s*name", r"(?<![a-z] )\bname\b"], holder_ok,
                      exclude=re.compile(r"(bank|branch|nominee)\s*name", re.I))
    if not holder:
        holder = next((l for l in lines[:25] if re.match(r"\s*(mr|mrs|ms|m/s|shri|smt)\.?\s+[a-z]", l, re.I)
                       and holder_ok(_cut(l))), None)
    out.account_holder_name = ex.tidy_name(_cut(holder)).upper() if holder else None

    m = re.search(r"(?:period|from|between)\s*:?\s*(.{6,22}?)\s+(?:to|till|-|–|and)\s+(.{6,22})", text, re.I)
    d1, d2 = (ex.first_date(m.group(1)), ex.first_date(m.group(2))) if m else (None, None)
    rows = statement_transactions(lines)
    if not (d1 and d2) and rows:
        d1, d2 = rows[0]["date"], rows[-1]["date"]
        ctx.warnings.append("Statement period taken from the first and last transaction dates.")
    out.statement_period = f"{d1} to {d2}" if d1 and d2 else None

    ob = labelled_money(lines, [r"opening\s*balance"])
    cb = labelled_money(lines, [r"closing\s*balance"], last=True)
    out.opening_balance, out.closing_balance = inr(ob), inr(cb)
    if len(rows) >= 3:
        avg = sum(r["balance"] for r in rows) / len(rows)
        out.average_balance = inr(avg.quantize(Decimal("0.01")))
        ctx.warnings.append(f"Average balance = mean of the balance after each of {len(rows)} transactions read "
                            "(not the bank's daily average) - please verify.")
    elif ob is not None and cb is not None:
        out.average_balance = inr(((ob + cb) / 2).quantize(Decimal("0.01")))
        ctx.warnings.append("Average balance estimated from opening and closing balance only.")

    sal = [r for r in rows if _SALARY.search(r["text"])]
    if sal:
        credits = [r["amounts"][-2] if len(r["amounts"]) >= 2 else r["amounts"][0] for r in sal]
        out.salary_credits = (f"{len(sal)} credit{'s' if len(sal) > 1 else ''}, total {inr(sum(credits))}; "
                              f"latest {inr(credits[-1])} on {sal[-1]['date']}")
    elif rows:
        out.salary_credits = "None found"

    if out.ifsc_code:
        ctx.check("ifsc_code", True, "IFSC Format Valid", "")
    if rows:
        ctx.check("", True, f"{len(rows)} Transactions Read", "")
    return out


# --------------------------------------------------------------------------- #
# Salary slip
# --------------------------------------------------------------------------- #

_MONTH_NAMES = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|" \
               r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"


def pay_month(text: str) -> Optional[str]:
    rx = re.compile(_MONTH_NAMES + r"[\s,\-'/.]*((?:19|20)\d{2}|'?\d{2})(?!\d)", re.I)
    ctx_rx = re.compile(r"(month|period|pay\s*slip|salary\s*slip|for\s+the)", re.I)
    best = None
    for m in rx.finditer(text):
        y = m.group(2).lstrip("'")
        year = int(y) if len(y) == 4 else 2000 + int(y)
        mon = ex._MONTHS[m.group(1)[:3].lower()]
        val = f"{datetime(year, mon, 1):%B %Y}"
        if ctx_rx.search(text[max(0, m.start() - 40):m.start()]):
            return val
        best = best or val
    if not best:
        m = re.search(r"(?:month|period)\s*[:\-]?\s*(\d{1,2})\s*[/\-]\s*((?:19|20)\d{2})", text, re.I)
        if m and 1 <= int(m.group(1)) <= 12:
            best = f"{datetime(int(m.group(2)), int(m.group(1)), 1):%B %Y}"
    return best


def extract_salary_slip(ctx: ex.Ctx) -> SalarySlipFields:
    lines, text = ctx.lines, ctx.text
    out = SalarySlipFields()
    emp = labelled(lines, [r"(?:company|employer|organi[sz]ation)\s*(?:name)?\s*[:：]"], _entity_ok)
    if not emp:
        emp = next((_cut(l) for l in lines[:6] if ex._COMPANY_HINT.search(l) and _entity_ok(_cut(l))), None)
    if not emp:
        emp = next((_cut(l) for l in lines[:3] if _entity_ok(_cut(l))
                    and not re.search(r"pay\s*slip|salary\s*slip|statement", l, re.I)), None)
    out.employer_name = emp
    name = labelled(lines, [r"employee\s*name", r"emp(?:loyee)?\.?\s*name", r"name\s*of\s*(?:the\s*)?employee",
                            r"(?<!company )(?<!father's )\bname\b"], _name_ok,
                    exclude=re.compile(r"(company|bank|father)'?s?\s*name", re.I))
    out.employee_name = ex.tidy_name(name).upper() if name else None
    out.pay_month = pay_month(text)
    gross = labelled_money(lines, [r"gross\s*(?:earnings|salary|pay|total|wages)", r"total\s*(?:earnings|gross)",
                                   r"\bgross\b"])
    ded = labelled_money(lines, [r"total\s*deductions?", r"deductions?\s*total"])
    net = labelled_money(lines, [r"net\s*(?:pay(?:able)?|salary|amount(?:\s*payable)?|take\s*home)",
                                 r"take\s*home(?:\s*pay)?", r"\bnet\b"])
    out.gross_salary, out.total_deductions, out.net_salary = inr(gross), inr(ded), inr(net)
    if gross is not None and net is not None:
        ok = net <= gross
        if ded is not None:
            ok = ok and abs(gross - ded - net) <= Decimal("1")
            ctx.check("net_salary", ok, "Gross − Deductions = Net", "Gross − Deductions ≠ Net - please verify")
        else:
            ctx.check("net_salary", ok, "Net ≤ Gross", "Net Salary Exceeds Gross - please verify")
    return out


# --------------------------------------------------------------------------- #
# Utility bill
# --------------------------------------------------------------------------- #

_BILL_TYPES = [
    ("Electricity", r"electric|tneb|tangedco|bescom|msedcl|kwh|discom|power\s*distribution|energy\s*charges"),
    ("Water", r"water\s*(supply|charges|board|tax)|metro\s*water"),
    ("Gas", r"\bgas\b|\blpg\b|\bpng\b|indane|bharat\s*gas|hp\s*gas"),
    ("Telephone / Broadband", r"broadband|telephone|landline|postpaid|mobile\s*bill|bsnl|airtel|jio|fiber|fibre"),
]


def extract_utility_bill(ctx: ex.Ctx) -> UtilityBillFields:
    lines, text = ctx.lines, ctx.text
    out = UtilityBillFields()
    out.bill_type = next((t for t, rx in _BILL_TYPES if re.search(rx, text, re.I)), None)
    name = labelled(lines, [r"consumer\s*name", r"customer\s*name", r"name\s*of\s*(?:the\s*)?consumer",
                            r"subscriber\s*name", r"bill\s*to", r"(?<![a-z] )\bname\b"], _name_ok,
                    exclude=re.compile(r"(bank|branch|company|father)\s*name", re.I))
    out.name = ex.tidy_name(name).upper() if name else None
    out.address = ex.extract_address(
        lines, label=re.compile(r"\b(?:service|supply|billing|installation|premises)?\s*address\b", re.I),
        extra_stop=re.compile(r"bill\s*date|due\s*date|consumer\s*no|meter|tariff|units|amount", re.I),
        relation_start=False, exclude=[out.name or ""])
    _with_pin(ctx, out)
    out.consumer_number = labelled(
        lines, [r"consumer\s*(?:no|number|id)\.?", r"service\s*(?:connection\s*)?(?:no|number)\.?", r"\bsc\s*no\.?",
                r"account\s*(?:no|number|id)\.?", r"customer\s*(?:id|no)\.?", r"ca\s*no\.?"],
        lambda v: bool(re.fullmatch(r"[A-Z0-9/\-]{4,20}", v.replace(" ", "").upper())) and bool(re.search(r"\d{3}", v)))
    out.bill_date = labelled_date(lines, [r"bill\s*(?:issue\s*)?date", r"date\s*of\s*bill", r"billing\s*date",
                                          r"invoice\s*date", r"bill\s*generated\s*on", r"\bbill\s*dt\b"]) \
        or labelled_date(lines, [r"(?<!due )(?<!due)\bdate\b"])
    if out.bill_date:
        age = (date.today() - datetime.strptime(out.bill_date, "%d/%m/%Y").date()).days
        ctx.check("bill_date", 0 <= age <= BILL_RECENT_DAYS, f"Bill Dated Within {BILL_RECENT_DAYS // 30} Months",
                  f"Bill Is {age} Days Old - Not Recent")
    return out


# --------------------------------------------------------------------------- #
# Property tax receipt
# --------------------------------------------------------------------------- #

def extract_property_tax(ctx: ex.Ctx) -> PropertyTaxFields:
    lines, text = ctx.lines, ctx.text
    out = PropertyTaxFields()
    owner = labelled(lines, [r"(?:name\s*of\s*(?:the\s*)?)?(?:owner|assessee|tax\s*payer)(?:'?s)?\s*(?:name)?",
                             r"(?<![a-z] )\bname\b"], _name_ok, exclude=re.compile(r"father|bank", re.I))
    out.owner_name = ex.tidy_name(owner).upper() if owner else None
    out.property_address = ex.extract_address(
        lines, label=re.compile(r"\b(?:property|premises|door)?\s*(?:address|location)\b", re.I),
        extra_stop=re.compile(r"assessment|ward|zone|year|amount|tax|receipt", re.I), relation_start=False,
        exclude=[out.owner_name or ""])
    out.assessment_number = labelled(
        lines, [r"assessment\s*(?:no|number|id)\.?", r"property\s*(?:id|no|number)\.?", r"\bpid\b", r"\bpin\s*no\b",
                r"bill\s*no\.?"],
        lambda v: bool(re.search(r"\d", v)) and 3 <= len(v.replace(" ", "")) <= 30
        and bool(re.fullmatch(r"[A-Za-z0-9/\-. ]+", v)))
    m = re.search(r"(?:year|period|half)[^\n]{0,30}?" + _AY_RE.pattern, text, re.I)
    if m:
        y2 = m.group(2)
        out.tax_year = f"{m.group(1)}-{y2[-2:]}"
        half = re.search(r"\b(first|second|1st|2nd|I{1,2})\s*half", text, re.I)
        if half:
            out.tax_year += f" ({half.group(1).upper()} half)"
    else:
        ay = assessment_year(text)
        out.tax_year = ay
    out.amount_paid = inr(labelled_money(lines, [r"amount\s*(?:paid|received|collected)", r"total\s*(?:amount|paid)",
                                                 r"\btotal\b"], last=True))
    return out


# --------------------------------------------------------------------------- #
# Form 16
# --------------------------------------------------------------------------- #

def extract_form16(ctx: ex.Ctx) -> Form16Fields:
    lines, text = ctx.lines, ctx.text
    out = Form16Fields()
    emp_rx = [r"name\s*and\s*address\s*of\s*the\s*employer", r"employer(?:'?s)?\s*name", r"name\s*of\s*(?:the\s*)?employer"]
    out.employer_name = labelled(lines, emp_rx, lambda v: _entity_ok(v) and not re.search(r"employee", v, re.I))
    ename = labelled(lines, [r"name\s*and\s*address\s*of\s*the\s*employee", r"name\s*of\s*(?:the\s*)?employee",
                             r"employee(?:'?s)?\s*name"], _name_ok, lookahead=3)
    if ename and out.employer_name and ename.upper() == out.employer_name.upper():
        ename = None
    # Part A prints employer and employee side by side: '<EMPLOYER>   <EMPLOYEE>'
    if not ename:
        for i, l in enumerate(lines):
            if re.search(emp_rx[0], l, re.I) and re.search(r"employee", l, re.I) and i + 1 < len(lines):
                parts = [p.strip() for p in re.split(r"\s{3,}", lines[i + 1]) if p.strip()]
                if len(parts) >= 2 and _name_ok(parts[1]):
                    ename = parts[1]
                    out.employer_name = out.employer_name or parts[0]
                break
    out.employee_name = ex.tidy_name(ename).upper() if ename else None
    tans = [m.group(1) for l in lines for m in TAN_RE.finditer(l.upper())]
    tan_lab = labelled(lines, [r"tan\s*of\s*(?:the\s*)?(?:deductor|employer)", r"\btan\b"],
                       lambda v: bool(TAN_RE.fullmatch(v.replace(" ", "").upper())))
    out.employer_tan = (tan_lab.replace(" ", "").upper() if tan_lab else None) or (tans[0] if tans else None)
    pans = find_pans(lines)
    lab_pan = labelled(lines, [r"pan\s*of\s*(?:the\s*)?employee"],
                       lambda v: ex.is_valid_pan(v.replace(" ", "").upper()), lookahead=3)
    individual = [p for p in pans if p[3] == "P"]
    out.employee_pan = (lab_pan.replace(" ", "").upper() if lab_pan else None) or (individual[0] if individual else None)
    if not out.employee_pan and pans:
        out.employee_pan = pans[-1]
        ctx.warnings.append("Employee PAN chosen by position (no individual 'P' PAN found) - please verify.")
    out.assessment_year = assessment_year(text)
    gross = labelled_money(lines, [r"gross\s*total\s*income", r"gross\s*salary", r"total\s*amount\s*of\s*salary",
                                   r"income\s*chargeable\s*under\s*the\s*head\s*.?salaries"], last=False)
    out.gross_income = inr(gross)
    if out.employee_pan:
        ctx.check("employee_pan", ex.is_valid_pan(out.employee_pan), "Employee PAN Format Valid", "PAN Invalid")
    if out.employer_tan:
        ctx.check("employer_tan", bool(TAN_RE.fullmatch(out.employer_tan)), "TAN Format Valid", "TAN Invalid")
    return out


# --------------------------------------------------------------------------- #
# ITR acknowledgement (ITR-V)
# --------------------------------------------------------------------------- #

def extract_itr_ack(ctx: ex.Ctx) -> ITRAckFields:
    lines, text = ctx.lines, ctx.text
    out = ITRAckFields()
    pan = labelled(lines, [r"\bpan\b"], lambda v: ex.is_valid_pan(v.replace(" ", "").upper()[:10]))
    pans = find_pans(lines)
    out.pan_number = (pan.replace(" ", "").upper()[:10] if pan else None) or (pans[0] if pans else None)
    name = labelled(lines, [r"\bname\b"], _entity_ok, exclude=re.compile(r"father|bank|form", re.I))
    out.name = ex.tidy_name(name).upper() if name else None
    out.assessment_year = assessment_year(text)
    ti = labelled_money(lines, [r"(?<!gross )(?<!gross)total\s*income", r"current\s*year\s*business\s*loss"])
    out.total_income = inr(ti) if ti is not None else (inr(Decimal(0)) if re.search(
        r"total\s*income\s*[:\-]?\s*0\b", text, re.I) else None)
    ack = labelled(lines, [r"acknowledge?ment\s*(?:no|number)\.?"], lambda v: bool(re.search(r"\d{12,16}", v)))
    m = re.search(r"\d{12,16}", ack or "") or re.search(r"(?<!\d)(\d{15})(?!\d)", text)
    out.acknowledgement_number = m.group(0) if m else None
    out.filing_date = labelled_date(lines, [r"(?:e-?)?fil(?:ed|ing)\s*(?:on|date)?", r"date\s*of\s*filing",
                                            r"submitted\s*on"])
    if out.pan_number:
        ctx.check("pan_number", ex.is_valid_pan(out.pan_number), "PAN Format Valid", "PAN Invalid")
    if out.acknowledgement_number:
        ctx.check("acknowledgement_number", len(out.acknowledgement_number) == 15, "Ack. No. Has 15 Digits",
                  "Ack. No. Length Unusual - please verify")
    return out


# --------------------------------------------------------------------------- #
# GST registration certificate (Form GST REG-06)
# --------------------------------------------------------------------------- #

def extract_gst_cert(ctx: ex.Ctx) -> GSTCertFields:
    lines = ctx.lines
    out = GSTCertFields()
    for line in lines:
        compact = re.sub(r"[^A-Z0-9]", "", line.upper())
        g = next((m.group(0) for m in ex.GSTIN_RE.finditer(compact) if ex.is_valid_gstin(m.group(0))), None)
        if g:
            out.gstin = g
            break
    if not out.gstin:
        raw = next((m.group(0) for l in lines for m in ex.GSTIN_RE.finditer(re.sub(r"[^A-Z0-9]", "", l.upper()))), None)
        if raw:
            out.gstin = raw
            ctx.warnings.append(f"GSTIN {raw} fails the checksum - a character may be misread.")
    not_label = lambda v: _entity_ok(v) and not re.search(r"trade\s*name|legal\s*name|if\s*any", v, re.I)  # noqa: E731
    out.legal_name = labelled(lines, [r"legal\s*name(?:\s*of\s*(?:the\s*)?business)?"], not_label)
    out.trade_name = labelled(lines, [r"trade\s*name(?:,?\s*if\s*any)?"], not_label)
    out.address = ex.extract_address(
        lines, label=re.compile(r"address\s*of\s*principal\s*place\s*of\s*business|principal\s*place\s*of\s*business|"
                                r"\baddress\b", re.I),
        extra_stop=re.compile(r"date\s*of\s*liability|period\s*of\s*validity|type\s*of\s*registration|"
                              r"particulars|approving\s*authority|constitution", re.I),
        relation_start=False)
    _with_pin(ctx, out)
    if out.gstin:
        ok = ex.is_valid_gstin(out.gstin)
        ctx.check("gstin", ok, "GSTIN Checksum Valid", "GSTIN Checksum Failed")
    return out


# --------------------------------------------------------------------------- #
# Certificate of incorporation
# --------------------------------------------------------------------------- #

_ORD = {w: i for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth "
    "fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split(), 1)}
_ORD.update({"twenty " + w: 20 + i for w, i in list(_ORD.items())[:9]})
_ORD.update({"thirtieth": 30, "thirty first": 31})


def _words_date(text: str) -> Optional[str]:
    """'this Fifteenth day of March Two thousand twenty one' / 'this 15th day of March 2021'."""
    t = re.sub(r"[\s\-]+", " ", text.lower())
    m = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s*day\s*of\s*" + _MONTH_NAMES + r",?\s*((?:19|20)\d{2})", t)
    if m:
        return ex._mk_date(int(m.group(1)), ex._MONTHS[m.group(2)[:3]], int(m.group(3)))
    m = re.search(r"((?:twenty|thirty) [a-z]+|[a-z]+) day of " + _MONTH_NAMES + r",? ((?:one|two) thousand(?: and)?(?: [a-z]+){0,3})", t)
    if m and m.group(1) in _ORD:
        year = ex.amount_from_words(m.group(3).replace(" and", ""))
        if year and 1900 <= year <= 2100:
            return ex._mk_date(_ORD[m.group(1)], ex._MONTHS[m.group(2)[:3]], year)
    return None


def extract_incorporation(ctx: ex.Ctx) -> IncorporationFields:
    lines, text = ctx.lines, ctx.text
    out = IncorporationFields()
    m = CIN_RE.search(text.upper()) or CIN_RE.search(re.sub(r"(?<=[A-Z0-9]) (?=[A-Z0-9])", "", text.upper()))
    out.cin = m.group(1) if m else None
    flat = re.sub(r"\s+", " ", text)
    m = re.search(r"certify\s+that\s+(.{3,120}?)\s+is\s+(?:this\s+day\s+)?incorporated", flat, re.I)
    name = m.group(1).strip(" ,.\"'") if m else None
    if not name:
        name = labelled(lines, [r"name\s*of\s*(?:the\s*)?company", r"company\s*name"], _entity_ok)
    if not name:
        name = next((_cut(l) for l in lines if re.search(r"\b(private\s*limited|limited|llp|pvt\.?\s*ltd)\b", l, re.I)
                     and _entity_ok(_cut(l)) and not re.search(r"companies\s*act|registrar", l, re.I)), None)
    out.company_name = re.sub(r"\s+", " ", name).upper() if name else None
    d = _words_date(flat)
    if not d:
        d = labelled_date(lines, [r"date\s*of\s*incorporation", r"incorporated\s*on", r"\bdated?\b"])
    out.date_of_incorporation = d
    if out.cin:
        ok = out.cin[12:15] in _CIN_TYPES
        ctx.check("cin", ok, "CIN Format Valid", "CIN Company-Type Code Unusual - please verify")
        if out.date_of_incorporation:
            same = out.cin[8:12] == out.date_of_incorporation[-4:]
            ctx.check("date_of_incorporation", same, "CIN Year Matches Incorporation Date",
                      "CIN Year ≠ Incorporation Year - please verify")
    return out


# --------------------------------------------------------------------------- #
# Aadhaar additions: DOB / YoB and gender (front side)
# --------------------------------------------------------------------------- #

def aadhaar_dob(lines: list[str]) -> Optional[str]:
    d = ex._dob(lines)
    if d:
        return d
    m = re.search(r"(?:year\s*of\s*birth|\byob\b)\s*[:\-/]?\s*((?:19|20)\d{2})", "\n".join(lines), re.I)
    return m.group(1) if m else None


aadhaar_gender = _gender

# --------------------------------------------------------------------------- #
# Auto-detection keywords (scores added to extractors.detect_doc_type)
# --------------------------------------------------------------------------- #

DETECT_KEYWORDS = {
    "passport": [("passport", 4), ("republicofindia", 2), ("placeofissue", 2), ("dateofexpiry", 2), ("fileno", 1),
                 ("nationality", 1)],
    "bank_statement": [("statementofaccount", 5), ("accountstatement", 5), ("openingbalance", 3),
                       ("closingbalance", 3), ("withdrawal", 2), ("deposit", 1), ("valuedate", 2), ("txndate", 2),
                       ("transactiondate", 2), ("chqrefno", 2), ("narration", 2), ("particulars", 1)],
    "salary_slip": [("payslip", 6), ("salaryslip", 6), ("paystub", 5), ("netpay", 3), ("grossearnings", 3),
                    ("grosssalary", 2), ("totaldeductions", 3), ("hra", 2), ("basic", 1), ("providentfund", 1),
                    ("employeename", 2), ("employeeid", 1), ("lop", 1)],
    "utility_bill": [("electricity", 3), ("consumerno", 3), ("consumernumber", 3), ("consumername", 3),
                     ("billdate", 2), ("duedate", 2), ("kwh", 3), ("meterno", 3), ("meterreading", 3),
                     ("unitsconsumed", 3), ("tangedco", 3), ("tneb", 3), ("tariff", 2), ("broadband", 2),
                     ("telephonebill", 3), ("waterbill", 3), ("gasbill", 3)],
    "property_tax": [("propertytax", 6), ("assessmentno", 3), ("assessmentnumber", 3), ("municipal", 2),
                     ("halfyear", 2), ("ward", 1), ("propertyid", 3), ("corporationof", 1)],
    "form16": [("formno16", 8), ("form16", 6), ("tanofthedeductor", 4), ("certificateundersection203", 6),
               ("traces", 1), ("panoftheemployee", 4), ("nameandaddressoftheemployer", 3)],
    "itr_ack": [("itrv", 6), ("returnofincome", 3), ("incometaxreturn", 3), ("acknowledgementnumber", 4),
                ("acknowledgmentnumber", 4), ("efiling", 2), ("verificationform", 2)],
    "gst_cert": [("formgstreg06", 8), ("gstreg06", 8), ("registrationcertificate", 4), ("legalname", 2),
                 ("tradename", 2), ("principalplaceofbusiness", 3), ("goodsandservicestax", 1),
                 ("dateofliability", 2), ("constitutionofbusiness", 2)],
    "incorporation": [("certificateofincorporation", 8), ("corporateidentitynumber", 4), ("registrarofcompanies", 3),
                      ("companiesact", 2), ("herebycertify", 1), ("isincorporated", 3)],
}
MIN_SCORE = 5


def detect_scores(compact: str, text: str) -> dict[str, float]:
    s = {k: float(sum(w for kw, w in kws if kw in compact)) for k, kws in DETECT_KEYWORDS.items()}
    if parse_mrz(text.splitlines()):
        s["passport"] += 5
    if CIN_RE.search(re.sub(r"\s", "", text.upper())):
        s["incorporation"] += 2
    if len(statement_transactions(text.splitlines())) >= 3:
        s["bank_statement"] += 3
    return s


EXTRACTORS = {
    "passport": extract_passport,
    "bank_statement": extract_bank_statement,
    "salary_slip": extract_salary_slip,
    "utility_bill": extract_utility_bill,
    "property_tax": extract_property_tax,
    "form16": extract_form16,
    "itr_ack": extract_itr_ack,
    "gst_cert": extract_gst_cert,
    "incorporation": extract_incorporation,
}


def file_only_fields(doc_type: str, filename: str, data: bytes, kind: str, pages: int,
                     image_size: Optional[tuple[int, int]]) -> dict:
    size = len(data)
    human = f"{size / 1024:.1f} KB" if size < 1024 * 1024 else f"{size / 1024 / 1024:.2f} MB"
    note = ("Kept as image - no OCR" if doc_type in ("photo", "signature")
            else "Kept as file - no OCR; to be reviewed by a person")
    return FileOnlyFields(document_type=FILE_ONLY_LABELS[doc_type], file_name=filename or None,
                          file_type=kind.upper(), pages=str(pages),
                          image_size=f"{image_size[0]} x {image_size[1]} px" if image_size else None,
                          file_size=human, review_status=note).model_dump()
