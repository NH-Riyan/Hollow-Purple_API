"""Rule evaluator (Rule Language §1.1-§1.4).

A compiled rule:
  {"id", "priority", "enabled", "when": condition,
   "then": {"decision", "reason", "freeze"}, "stop": bool}
condition:
  {"fact", "op", "value"} | {"all": [...]} | {"any": [...]} | {"not": cond}
"""
import unicodedata

MISSING = object()

SEVERITY = {"APPROVE": 1, "HOLD": 2, "DECLINE": 3}


def _jtype(v):
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "num"
    if isinstance(v, str):
        return "str"
    if v is None:
        return "null"
    return "other"


def _norm(s):
    return unicodedata.normalize("NFC", s).lower()


def eval_leaf(fact_value, op, value):
    if op == "is_missing":
        return fact_value is MISSING or fact_value is None
    if fact_value is MISSING or fact_value is None:
        return False
    ft = _jtype(fact_value)
    if op in ("eq", "neq"):
        if _jtype(value) != ft or ft in ("null", "other"):
            return False
        return (fact_value == value) if op == "eq" else (fact_value != value)
    if op in ("gt", "gte", "lt", "lte"):
        if ft != "num" or _jtype(value) != "num":
            return False
        if op == "gt":
            return fact_value > value
        if op == "gte":
            return fact_value >= value
        if op == "lt":
            return fact_value < value
        return fact_value <= value
    if op in ("in", "not_in"):
        if not isinstance(value, list) or ft in ("null", "other"):
            return False
        found = any(_jtype(e) == ft and e == fact_value for e in value)
        return found if op == "in" else not found
    if op == "contains_any":
        if ft != "str" or not isinstance(value, list):
            return False
        hay = _norm(fact_value)
        return any(isinstance(e, str) and _norm(e) in hay for e in value)
    return False


def eval_cond(cond, get_fact):
    if not isinstance(cond, dict):
        return False
    if "all" in cond:
        return all(eval_cond(c, get_fact) for c in cond["all"])
    if "any" in cond:
        return any(eval_cond(c, get_fact) for c in cond["any"])
    if "not" in cond:
        return not eval_cond(cond["not"], get_fact)
    if "fact" in cond:
        return eval_leaf(get_fact(cond["fact"]), cond.get("op"), cond.get("value"))
    return False


def cond_facts(cond, out):
    """Collect every fact name a condition reads."""
    if not isinstance(cond, dict):
        return out
    if "all" in cond:
        for c in cond["all"]:
            cond_facts(c, out)
    elif "any" in cond:
        for c in cond["any"]:
            cond_facts(c, out)
    elif "not" in cond:
        cond_facts(cond["not"], out)
    elif "fact" in cond and isinstance(cond["fact"], str):
        if cond["fact"] not in out:
            out.append(cond["fact"])
    return out


def ordered_rules(ruleset):
    rules = [r for r in ruleset.get("rules", []) if r.get("enabled", True)]
    return sorted(rules, key=lambda r: (r.get("priority", 0), r.get("id", "")))


def facts_read(ruleset):
    """Fact names (non event.*) read by enabled rules, in evaluation order."""
    out = []
    for r in ordered_rules(ruleset):
        cond_facts(r.get("when"), out)
    return [f for f in out if not f.startswith("event.")]


def evaluate(ruleset, get_fact):
    """Return (decision, reason_codes, matched_rule_ids, freeze)."""
    matched = []
    for r in ordered_rules(ruleset):
        if eval_cond(r.get("when"), get_fact):
            matched.append(r)
            if r.get("stop"):
                break
    if not matched:
        d = ruleset.get("default") or {"decision": "APPROVE", "reason": "NONE"}
        return d.get("decision", "APPROVE"), [d.get("reason", "NONE")], [], False

    decision = max((r["then"]["decision"] for r in matched), key=lambda d: SEVERITY.get(d, 0))
    # only rules that gave the winning decision contribute reasons (organiser clarification)
    reasons = []
    for r in matched:
        if r["then"]["decision"] != decision:
            continue
        reason = r["then"].get("reason", "NONE")
        if reason != "NONE" and reason not in reasons:
            reasons.append(reason)
    if not reasons:
        reasons = ["NONE"]
    freeze = decision == "DECLINE" and any(
        r["then"]["decision"] == "DECLINE" and r["then"].get("freeze") for r in matched
    )
    return decision, reasons, [r["id"] for r in matched], freeze
