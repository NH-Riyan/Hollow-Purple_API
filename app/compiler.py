"""English rule text -> compiled rule, using an LLM: Gemini or Claude (Rule Language §1.7, §1.8).

Each rule's text is compiled in its own API call; the calls of one ruleset run
in parallel and the whole ruleset must finish within COMPILE_BUDGET_S (it
counts towards the grader's 8 s limit). Results are cached by rule text, so a
text seen before compiles instantly and always gives the same answer.

Provider: NW_PROVIDER = gemini | anthropic (default: gemini when GEMINI_API_KEY
is set). Gemini model: NW_GEMINI_MODEL (default gemini-2.5-flash).
Claude: ANTHROPIC_API_KEY, NW_MODEL (default claude-opus-5-5), NW_EFFORT (low).
"""
import asyncio
import json
import logging
import os

import anthropic

from .features import KNOWN_FACTS

log = logging.getLogger("nightwatch")

# Provider: "gemini" or "anthropic". Default: gemini if GEMINI_API_KEY is set.
PROVIDER = os.environ.get("NW_PROVIDER") or ("gemini" if os.environ.get("GEMINI_API_KEY") else "anthropic")
MODEL = os.environ.get("NW_MODEL", "claude-opus-5-5")
GEMINI_MODEL = os.environ.get("NW_GEMINI_MODEL", "gemini-2.5-flash")
EFFORT = os.environ.get("NW_EFFORT", "low")
COMPILE_BUDGET_S = float(os.environ.get("NW_COMPILE_BUDGET_S", "6.5"))

DECISIONS = {"APPROVE", "HOLD", "DECLINE"}
REASONS = {"ACCOUNT_TAKEOVER", "MULE_ACTIVITY", "SOCIAL_ENGINEERING_SCAM", "CARD_TESTING",
           "DORMANT_REACTIVATION", "NONE"}
OPS = {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"}


class CompileError(Exception):
    pass


SYSTEM_PROMPT = r"""You translate one spoken fraud rule of Byte City Bank into an exact JSON rule. Output ONLY the JSON object, nothing else.

OUTPUT FORMAT
{"when": <condition>, "then": {"decision": "APPROVE"|"HOLD"|"DECLINE", "reason": <reason>, "freeze": true|false}, "stop": true|false}
condition = {"fact": <keyword>, "op": <op>, "value": <value>} | {"all": [condition, ...]} | {"any": [condition, ...]} | {"not": condition}
reason: ACCOUNT_TAKEOVER ("account takeover"), MULE_ACTIVITY ("mule activity"), SOCIAL_ENGINEERING_SCAM ("social engineering scam"), CARD_TESTING ("card testing"), DORMANT_REACTIVATION ("dormant reactivation"), NONE ("with no fraud reason").
freeze: true only if the text says "freeze the account". stop: true for "don't check any further rules", false for "keep checking the rest".

OPERATORS (how the desk says them)
gte: "X or more", "at least X". lte: "X or less", "no more than X". gt: "more than X". lt: "less than X".
eq: "is", "equals". neq: "is not equal to", "is something other than".
in: "is one of ...". not_in: "is none of ...". Keep every element in order, even a list of one.
contains_any: "contains any of these, ignoring case: ...". value is the list of quoted strings.
is_missing: "is missing or null" (value null).
not: "it is not the case that ..." wraps the whole group it covers.
Groups: "both A and B" / "all of these" / "three things" / "A, and B, and C" = all; "either A or B" / "any one of these" = any. Respect the grouping exactly as spoken.
"one of an empty list of values, which is never true" -> {"op":"in","value":[]}. "none of an empty list" -> not_in []. "all of an empty list of conditions ... always true" -> {"all": []}. "any of an empty list ... never true" -> {"any": []}.

VALUES
Numbers are integers exactly as written (JSON numbers). Booleans true/false. Quoted text values are strings kept EXACTLY (case, spaces, Bangla).
If the text names a type that differs ("the number 1", "the string \"7000\""), use that JSON type: "the number 1" -> 1, "the string \"7000\"" -> "7000".
Plain-word enum values map to the exact value: rails NPSB, BEFTN, RTGS, INTERNAL ("sent by RTGS" -> event.rail eq "RTGS"); segments STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY, GENERAL ("elderly customers" -> event.customer.segment eq "ELDERLY"); age bands "18-25","26-35","36-45","46-59","60+" ("aged 60 or more" -> event.customer.age_band eq "60+"); entry modes ONLINE, POS ("online" / "at a point of sale"); verdicts FRAUD, LEGIT; event types (keywords below).

KEYWORDS — use exactly these names.
Event fields (the current event): event.type, event.amount, event.account_id, event.customer.id, event.customer.segment, event.customer.age_band, event.customer.account_age_days, event.customer.last_active_days (days since last active before tonight), event.customer.avg_monthly_out, event.customer.home_geo, event.geo, event.device_id, event.rail, event.memo, event.counterparty.account_id, event.counterparty.bank, event.counterparty.name, event.counterparty.first_seen, event.agent_id, event.card_id, event.merchant.id, event.merchant.category, event.merchant.country, event.entry_mode, event.biller_category, event.source, event.source_country, event.success, event.old_device_id, event.new_device_id, event.method, event.beneficiary.account_id, event.beneficiary.bank, event.beneficiary.name, event.ref_seq, event.verdict.
Event type values: TRANSFER (transfer), MFS_CASHOUT (MFS cash-out), CARD_TXN (card payment), BILL_PAY (bill payment), SALARY_CREDIT, REMITTANCE_IN, LOGIN, DEVICE_CHANGE, SIM_SWAP, PASSWORD_RESET, BENEFICIARY_ADD, ANALYST_VERDICT.

Built-in facts:
account.balance — what the customer could still spend from the account just before this event.
txn.hour — hour on a Dhaka clock when the event happened, 0-23.
txn.geo_is_home — whether the place of the event is exactly the customer's usual city (boolean).
txn.amount_pct_of_monthly_avg — amount as a whole percentage of the customer's average monthly outgoing.
counterparty.is_new — a payee this customer has never paid before (boolean). "it's a transfer to a payee they have never paid before" -> {"fact":"counterparty.is_new","op":"eq","value":true} (no separate event.type leaf).
counterparty.first_seen_days — how many days ago the customer first paid this payee.
counterparty.confirmed_fraud — analysts have confirmed this payee as a fraudster (boolean).
counterparty.mins_since_beneficiary_add — full minutes since this customer last added this payee as a beneficiary.

Features ("outgoing payments" always means transfers, MFS cash-outs, card payments or bill payments; "earlier"/"before this one" means the current event is NOT counted unless stated):
f.agents_90m — number of different MFS agents among MFS cash-outs of the same account in the last 90 minutes, current one included.
f.bills_20m — number of earlier bill payments of the same account in the 20 minutes before.
f.card_30m / f.card_txn_15m / f.card_count_10m / f.card_cnt_5m — number of earlier card payments with the same card in the 30 / 15 / 10 / 5 minutes before.
f.card_max_120m — largest amount among card payments of the same card in the last 120 minutes, current one included.
f.card_max_30m — largest amount among earlier card payments of the same card in the 30 minutes before.
f.small_card_10m — number of earlier card payments of the same card of 100 Taka or less in the 10 minutes before.
f.cash_count_60m — number of earlier MFS cash-outs of the same CUSTOMER in the 60 minutes before.
f.cash_max_45m — largest amount among earlier MFS cash-outs of the same account in the 45 minutes before.
f.cashouts_10m — number of earlier MFS cash-outs of the same ACCOUNT in the 10 minutes before.
f.cp_senders_30m / f.senders_15m / f.senders_to_cp_60m — number of different sending accounts among transfers to the same payee account in the last 30 / 15 / 60 minutes, current one included.
f.payers_60m — number of different sending accounts among earlier transfers to the same payee account in the 60 minutes before (current NOT included).
f.cust_amt_60m — sum of amounts of earlier transfers or logins of the same customer in the 60 minutes before.
f.dev_big_60m — number of earlier transfers or MFS cash-outs from the same device of at least 10000 in the 60 minutes before.
f.dev_fail_30m — number of earlier failed logins on the same device in the 30 minutes before.
f.dev_people_60m — number of different customers among earlier logins or transfers on the same device in the 60 minutes before.
f.devices_60m — number of different devices among earlier logins of the same customer in the 60 minutes before.
f.failed_25m and f.failed_logins_20m / f.failed_logins_30m / f.failed_logins_45m / f.failed_logins_60m — number of earlier failed logins of the same customer in the 25 / 20 / 30 / 45 / 60 minutes before.
f.last_memo — memo of the latest earlier transfer of the same account.
f.last_out_memo — memo of the latest earlier transfer or MFS cash-out of the same account.
f.last_reset_method — method of the customer's latest earlier password reset.
f.mins_since_device_change, f.mins_since_fail (latest failed login), f.mins_since_login (latest successful login), f.mins_since_out (latest outgoing payment of the same account), f.mins_since_reset (latest password reset), f.mins_since_sim_swap (latest SIM swap) — whole minutes since then.
f.new_device — the new device of the customer's latest earlier device change.
f.out_count_10m / 15m / 20m / 25m / 30m and f.out_cnt_60m — number of earlier outgoing payments of the same account in the N minutes before.
f.out_sum_15m / 30m / 60m / 90m — sum of amounts of earlier outgoing payments of the same account in the N minutes before.
f.out_sum_30m_inc — same sum over the last 30 minutes, current one included.
f.out_new_sum_90m — sum of amounts of earlier transfers of the same account to never-paid-before payees in the 90 minutes before.
f.tr_max_60m — largest amount among earlier transfers of the same account in the 60 minutes before.

Pick the keyword whose meaning fits EXACTLY (kind of events, key: account vs customer vs card vs device vs payee, window, current included or not). Windowed features only exist for the windows listed. If the text mentions something no keyword defines (a risk score, an undefined window, etc.), use the fact name "undefined.<short_name>" — never approximate it with another keyword.
Translate literally: every part said, nothing added, no extra checks of your own.

EXAMPLE
Text: "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules."
Output: {"when":{"all":[{"fact":"f.mins_since_sim_swap","op":"lte","value":60},{"fact":"counterparty.is_new","op":"eq","value":true},{"any":[{"fact":"event.amount","op":"gte","value":50000},{"fact":"f.out_count_10m","op":"gte","value":1}]}]},"then":{"decision":"DECLINE","reason":"ACCOUNT_TAKEOVER","freeze":true},"stop":true}

Text: "If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest."
Output: {"when":{"all":[{"fact":"f.failed_logins_45m","op":"gte","value":2},{"fact":"f.mins_since_sim_swap","op":"lte","value":60}]},"then":{"decision":"HOLD","reason":"ACCOUNT_TAKEOVER","freeze":false},"stop":false}
"""

_client = None
_cache = {}   # rule text -> compiled {"when","then","stop"}


def _get_client():
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic(max_retries=1, timeout=COMPILE_BUDGET_S)
    return _client


def _check_cond(c, depth=0):
    if depth > 12 or not isinstance(c, dict):
        raise CompileError("bad condition")
    if "all" in c or "any" in c:
        key = "all" if "all" in c else "any"
        if not isinstance(c[key], list):
            raise CompileError("bad group")
        for x in c[key]:
            _check_cond(x, depth + 1)
        return
    if "not" in c:
        _check_cond(c["not"], depth + 1)
        return
    if not isinstance(c.get("fact"), str) or c.get("op") not in OPS:
        raise CompileError(f"bad leaf {c}")
    f = c["fact"]
    if not (f.startswith("event.") or f in KNOWN_FACTS or f.startswith("undefined.")):
        # an unknown name reads as missing, which is the defined behaviour
        log.warning("compiler produced unknown fact %s", f)
    if c["op"] in ("in", "not_in", "contains_any") and not isinstance(c.get("value"), list):
        raise CompileError("list operator needs a list")


def _check(rule):
    if not isinstance(rule, dict):
        raise CompileError("not an object")
    _check_cond(rule.get("when"))
    then = rule.get("then")
    if not isinstance(then, dict) or then.get("decision") not in DECISIONS or then.get("reason") not in REASONS:
        raise CompileError("bad outcome")
    then["freeze"] = bool(then.get("freeze")) and then["decision"] == "DECLINE"
    if not isinstance(rule.get("stop"), bool):
        raise CompileError("bad stop")
    return {"when": rule["when"], "then": then, "stop": rule["stop"]}


def _extract_json(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise CompileError("no JSON in reply")
    return json.loads(text[start:end + 1])


_gclient = None


async def _ask_gemini(user):
    global _gclient
    from google import genai
    from google.genai import types
    if _gclient is None:
        _gclient = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    resp = await _gclient.aio.models.generate_content(
        model=GEMINI_MODEL,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0,
            response_mime_type="application/json",
            max_output_tokens=4000,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    return resp.text or ""


async def _ask_claude(user):
    resp = await _get_client().messages.create(
        model=MODEL,
        max_tokens=4000,
        system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        output_config={"effort": EFFORT},
        messages=[{"role": "user", "content": user}],
    )
    if resp.stop_reason == "refusal":
        raise CompileError("model refused")
    return "".join(b.text for b in resp.content if b.type == "text")


async def compile_text(text):
    if text in _cache:
        return _cache[text]
    user = f"Text: {json.dumps(text, ensure_ascii=False)}\nOutput:"
    reply = await (_ask_gemini(user) if PROVIDER == "gemini" else _ask_claude(user))
    try:
        compiled = _check(_extract_json(reply))
    except (ValueError, CompileError) as e:
        raise CompileError(f"bad reply: {e}: {reply[:300]}")
    _cache[text] = compiled
    return compiled


async def compile_ruleset(ruleset):
    """Compile a ruleset JSON (Rule Language §1.1). Raises CompileError."""
    rules = ruleset.get("rules") or []
    default = ruleset.get("default") or {"decision": "APPROVE", "reason": "NONE"}

    async def one(r):
        if not r.get("enabled", True):
            return None  # disabled rules are skipped completely; no need to compile
        return await compile_text(r.get("text", ""))

    try:
        results = await asyncio.wait_for(asyncio.gather(*(one(r) for r in rules)), COMPILE_BUDGET_S)
    except CompileError:
        raise
    except asyncio.TimeoutError:
        raise CompileError("compile timed out")
    except Exception as e:  # API errors, missing credentials, anything else
        raise CompileError(f"{type(e).__name__}: {e}")

    compiled = []
    for r, c in zip(rules, results):
        if c is None:
            compiled.append({"id": r["id"], "priority": r.get("priority", 0), "enabled": False,
                             "when": {"any": []}, "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
                             "stop": False})
            continue
        compiled.append({"id": r["id"], "priority": r.get("priority", 0), "enabled": True, **c})
    return {"version": ruleset.get("version"), "default": default, "rules": compiled}
