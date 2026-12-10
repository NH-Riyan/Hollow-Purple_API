"""Stateless request validation (Problem Statement §7, §8.4).

validate_event(body) returns None if the event is well-formed, otherwise an
error code string (MISSING_FIELD, INVALID_FIELD, UNKNOWN_TYPE).
Checks that need session state (UNKNOWN_SESSION, UNKNOWN_ACCOUNT, duplicates)
live in session.py.
"""
import re
from datetime import date, datetime

TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

SEGMENTS = {"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"}
AGE_BANDS = {"18-25", "26-35", "36-45", "46-59", "60+"}
RAILS = {"NPSB", "BEFTN", "RTGS", "INTERNAL"}
ENTRY_MODES = {"ONLINE", "POS"}
VERDICTS = {"FRAUD", "LEGIT"}

MONEY_IN = {"SALARY_CREDIT", "REMITTANCE_IN"}
MONEY_OUT = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
MONEY = MONEY_IN | MONEY_OUT

# Field kinds
STR, INT, POS_INT, NONNEG_INT, BOOL, TS, DATE_OR_NULL, OPT_STR, OBJ_ANY, LIST_ANY = (
    "str", "int", "pos_int", "nonneg_int", "bool", "ts", "date_or_null", "opt_str", "obj_any", "list_any",
)


def enum(values):
    return ("enum", frozenset(values))


def obj(spec):
    return ("obj", spec)


def list_of(spec):
    return ("list", spec)


CUSTOMER = obj({
    "id": STR,
    "segment": enum(SEGMENTS),
    "age_band": enum(AGE_BANDS),
    "account_age_days": NONNEG_INT,
    "last_active_days": NONNEG_INT,
    "avg_monthly_out": NONNEG_INT,
    "home_geo": STR,
})

ENVELOPE = {
    "session_id": STR,
    "seq": POS_INT,
    "type": STR,
    "ts": TS,
    "received_at": TS,
}

TYPE_FIELDS = {
    "ANALYST_VERDICT": {"ref_seq": INT, "verdict": enum(VERDICTS)},
    "BENEFICIARY_ADD": {
        "customer": CUSTOMER,
        "beneficiary": obj({"account_id": STR, "bank": STR, "name": STR}),
    },
    "BILL_PAY": {"customer": CUSTOMER, "account_id": STR, "amount": POS_INT, "biller_category": STR},
    "CARD_TXN": {
        "customer": CUSTOMER, "account_id": STR, "amount": POS_INT, "card_id": STR,
        "merchant": obj({"id": STR, "category": STR, "country": STR}),
        "entry_mode": enum(ENTRY_MODES),
    },
    "DEVICE_CHANGE": {"customer": CUSTOMER, "old_device_id": STR, "new_device_id": STR},
    "LOGIN": {"customer": CUSTOMER, "device_id": STR, "geo": STR, "success": BOOL},
    "MFS_CASHOUT": {
        "customer": CUSTOMER, "account_id": STR, "amount": POS_INT, "agent_id": STR,
        "geo": STR, "memo": OPT_STR,
    },
    "PASSWORD_RESET": {"customer": CUSTOMER, "device_id": STR, "method": STR},
    "REMITTANCE_IN": {"customer": CUSTOMER, "account_id": STR, "amount": POS_INT, "source_country": STR},
    "RULES_UPDATE": {"rules": OBJ_ANY},
    "SALARY_CREDIT": {"customer": CUSTOMER, "account_id": STR, "amount": POS_INT, "source": STR},
    "SESSION_END": {},
    "SESSION_START": {
        "config": obj({
            "night_start": TS,
            "night_end": TS,
            "hold_capacity_per_hour": NONNEG_INT,
            "gap_timeout_ms": NONNEG_INT,
            "accounts": list_of({"account_id": STR, "customer_id": STR, "balance": INT}),
            "rules": OBJ_ANY,
        }),
    },
    "SIM_SWAP": {"customer": CUSTOMER},
    "TRANSFER": {
        "customer": CUSTOMER, "account_id": STR, "amount": POS_INT, "rail": enum(RAILS),
        "device_id": STR, "geo": STR,
        "counterparty": obj({"account_id": STR, "bank": STR, "name": STR, "first_seen": DATE_OR_NULL}),
        "memo": OPT_STR,
    },
}


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def parse_ts(s):
    """Parse a contest timestamp to an aware datetime, or None if malformed."""
    if not isinstance(s, str) or not TS_RE.match(s):
        return None
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def parse_date(s):
    if not isinstance(s, str) or not DATE_RE.match(s):
        return None
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def _missing(value, spec):
    """First pass: any required field absent or null?"""
    for key, kind in spec.items():
        if kind == OPT_STR:
            continue
        if kind == DATE_OR_NULL:
            if key not in value:
                return True
            continue
        if key not in value or value[key] is None:
            return True
        v = value[key]
        if isinstance(kind, tuple) and kind[0] == "obj" and isinstance(v, dict):
            if _missing(v, kind[1]):
                return True
        if isinstance(kind, tuple) and kind[0] == "list" and isinstance(v, list):
            for item in v:
                if isinstance(item, dict) and _missing(item, kind[1]):
                    return True
    return False


def _valid_value(v, kind):
    if kind == STR:
        return isinstance(v, str)
    if kind == INT:
        return is_int(v)
    if kind == POS_INT:
        return is_int(v) and v > 0
    if kind == NONNEG_INT:
        return is_int(v) and v >= 0
    if kind == BOOL:
        return isinstance(v, bool)
    if kind == TS:
        return parse_ts(v) is not None
    if kind == DATE_OR_NULL:
        return v is None or parse_date(v) is not None
    if kind == OPT_STR:
        return v is None or isinstance(v, str)
    if kind == OBJ_ANY:
        return isinstance(v, dict)
    if kind == LIST_ANY:
        return isinstance(v, list)
    tag, arg = kind
    if tag == "enum":
        return isinstance(v, str) and v in arg
    if tag == "obj":
        return isinstance(v, dict) and _invalid(v, arg) is False
    if tag == "list":
        return isinstance(v, list) and all(isinstance(i, dict) and _invalid(i, arg) is False for i in v)
    return False


def _invalid(value, spec):
    for key, kind in spec.items():
        if key not in value:
            continue  # only optional fields reach here
        if not _valid_value(value[key], kind):
            return True
    return False


def validate_event(body):
    """Return None if valid, else an error code."""
    if _missing(body, ENVELOPE):
        return "MISSING_FIELD"
    if not isinstance(body["type"], str):
        return "INVALID_FIELD"
    spec = TYPE_FIELDS.get(body["type"])
    if spec is None:
        return "UNKNOWN_TYPE"
    if _missing(body, spec):
        return "MISSING_FIELD"
    if _invalid(body, ENVELOPE) or _invalid(body, spec):
        return "INVALID_FIELD"
    return None
