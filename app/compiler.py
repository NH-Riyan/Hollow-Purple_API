"""English rule text -> compiled rule, using an LLM: Gemini or Claude (Rule Language §1.7, §1.8).

Each rule's text is compiled in its own API call; the calls of one ruleset run
in parallel and the whole ruleset must finish within COMPILE_BUDGET_S (it
counts towards the grader's 8 s limit). Results are cached by rule text, so a
text seen before compiles instantly and always gives the same answer.

Provider: NW_PROVIDER = gemini | anthropic (default: gemini when GEMINI_API_KEY
is set). Gemini models: NW_GEMINI_MODEL, comma-separated fallback list.
Claude: ANTHROPIC_API_KEY, NW_MODEL (default claude-opus-5-5), NW_EFFORT (low).
"""
import asyncio
import json
import re
import time
import logging
import os

import anthropic

from .features import KNOWN_FACTS

log = logging.getLogger("nightwatch")

# Provider: "gemini" or "anthropic". Default: gemini if GEMINI_API_KEY is set.
PROVIDER = os.environ.get("NW_PROVIDER") or ("gemini" if os.environ.get("GEMINI_API_KEY") else "anthropic")
MODEL = os.environ.get("NW_MODEL", "claude-opus-5-5")
# Tried in order. Free-tier limits are per model per day, so a model that
# reports its quota used up is skipped until the quota resets; a model that is
# only busy (503) is retried and, after a short head start, a backup is raced.
GEMINI_MODELS = [m.strip() for m in os.environ.get(
    "NW_GEMINI_MODEL",
    # flash-lite twice: the hedge is a second flash-lite request (the others are often busy/capped)
    "gemini-3.5-flash-lite,gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.6-flash,gemini-3.7-flash,gemini-3.5-flash",
).split(",") if m.strip()]
_exhausted = {}   # model -> monotonic time until which it is skipped
EFFORT = os.environ.get("NW_EFFORT", "low")
COMPILE_BUDGET_S = float(os.environ.get("NW_COMPILE_BUDGET_S", "7.0"))
HEDGE_S = float(os.environ.get("NW_HEDGE_S", "2.0"))
CALL_TIMEOUT_S = float(os.environ.get("NW_CALL_TIMEOUT_S", "3.5"))   # one API call; a hung call is retried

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
Structure: a condition is exactly one of {"all":[...]}, {"any":[...]}, {"not":{...}} or a leaf {"fact","op","value"} — never mix keys in one object. "X unless Y" means {"all":[X,{"not":Y}]}.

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
        if set(c) != {key} or not isinstance(c[key], list):
            raise CompileError("bad group")
        for x in c[key]:
            _check_cond(x, depth + 1)
        return
    if "not" in c:
        if set(c) != {"not"}:
            raise CompileError("'not' must be alone in its object")
        _check_cond(c["not"], depth + 1)
        return
    if (not isinstance(c.get("fact"), str) or not isinstance(c.get("op"), str) or c["op"] not in OPS
            or not set(c) <= {"fact", "op", "value"}):
        raise CompileError(f"bad leaf {c}")
    f = c["fact"]
    if not (f.startswith("event.") or f in KNOWN_FACTS or f.startswith("undefined.")):
        raise CompileError(f"unknown fact {f}; use a listed keyword or undefined.<name>")
    if c["op"] in ("in", "not_in", "contains_any") and not isinstance(c.get("value"), list):
        raise CompileError("list operator needs a list")


def _facts(c):
    if isinstance(c, dict):
        if "fact" in c:
            yield c["fact"]
        for k in ("all", "any"):
            for x in c.get(k) or []:
                yield from _facts(x)
        if "not" in c:
            yield from _facts(c["not"])


_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
          "forty": 40, "forty-five": 45, "sixty": 60, "ninety": 90, "a": 1, "an": 1}


def _window_numbers(text):
    """Every minute count the text can mean: plain numbers, number words,
    hours and days converted to minutes, "half an hour"."""
    low = text.lower()
    nums = {int(n) for n in re.findall(r"\d+", low)}
    nums |= {v for w, v in _WORDS.items() if len(w) > 2 and re.search(rf"\b{w}\b", low)}
    for n, unit in re.findall(r"\b(\d+|[a-z-]+)\s+(hours?|days?)\b", low):
        k = int(n) if n.isdigit() else _WORDS.get(n)
        if k:
            nums.add(k * (60 if unit.startswith("hour") else 1440))
    if re.search(r"\bhour\b", low):
        nums.add(60)
    if "half an hour" in low or "half hour" in low:
        nums.add(30)
    if re.search(r"\bday\b", low):
        nums.add(1440)
    return {str(n) for n in nums}


class _WindowMismatch(CompileError):
    pass


def _check(rule, text=""):
    if not isinstance(rule, dict) or not set(rule) <= {"when", "then", "stop"}:
        raise CompileError("output must be exactly {when, then, stop}")
    _check_cond(rule.get("when"))
    # a windowed keyword must use a window the text actually mentions
    nums = _window_numbers(text)
    for f in _facts(rule["when"]):
        for w in re.findall(r"_(\d+)m(?:_|$)", f):
            if text and w not in nums:
                raise _WindowMismatch(f"{f} uses a {w}-minute window the text never mentions",
                                      {"when": rule["when"], "then": rule.get("then"), "stop": rule.get("stop")})
    then = rule.get("then")
    if (not isinstance(then, dict) or not isinstance(then.get("decision"), str)
            or not isinstance(then.get("reason"), str)
            or then["decision"] not in DECISIONS or then["reason"] not in REASONS):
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


async def _ask_gemini(user, model):
    global _gclient
    from google import genai
    from google.genai import types
    if _gclient is None:
        _gclient = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    resp = await _gclient.aio.models.generate_content(
        model=model,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0,
            response_mime_type="application/json",
            max_output_tokens=4000,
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


async def _attempts(text, user, model, deadline, best):
    """Keep asking one model until it gives a valid rule or time runs out.
    A busy/rate-limited reply is retried after a short pause; a rejected reply
    is retried with the error fed back."""
    prompt, last = user, "no attempt"
    while time.monotonic() < deadline - 0.4:
        try:
            ask = _ask_gemini(prompt, model) if PROVIDER == "gemini" else _ask_claude(prompt)
            reply = await asyncio.wait_for(ask, min(CALL_TIMEOUT_S, deadline - time.monotonic()))
        except asyncio.TimeoutError:
            last = f"{model}: call timed out"
            log.warning("compile API call timed out: %s", model)
            continue
        except Exception as e:  # 503 overload / 429 rate limit / network
            last = f"{model}: {type(e).__name__}: {str(e)[:160]}"
            log.warning("compile API error: %s", last)
            if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e)[:40]:
                per_day = "PerDay" in str(e)
                _exhausted[model] = time.monotonic() + (1800 if per_day else 30)
                raise CompileError(last)
            code = getattr(e, "code", None) or getattr(e, "status_code", None)
            if (isinstance(code, int) and 400 <= code < 500 and code != 408) or isinstance(e, (TypeError, ValueError)):
                _exhausted[model] = time.monotonic() + 600   # won't succeed: bad model name, key, request
                raise CompileError(last)
            await asyncio.sleep(0.3)
            continue
        try:
            return _check(_extract_json(reply), text)
        except (ValueError, TypeError, CompileError) as e:
            msg = (e.args[0] if e.args else str(e)) if isinstance(e, CompileError) else f"invalid JSON: {e}"
            if isinstance(e, _WindowMismatch):
                try:
                    best.append(_check(e.args[1]))  # structurally fine; last resort
                except CompileError:
                    pass
            last = f"{model}: bad reply: {msg}: {reply[:200]}"
            log.warning("compile check failed, retrying: %s", last)
            prompt = (f"{user}\n\nYour previous output was rejected: {msg}\n"
                      f"Previous output: {reply[:1500]}\nGive the corrected JSON only.")
    raise CompileError(last)


_inflight = {}   # rule text -> task already compiling it


async def compile_text(text):
    """Compile one rule text; identical texts compiling at the same time share
    one compile (one set of API calls). Raises CompileError."""
    if text in _cache:
        return _cache[text]
    task = _inflight.get(text)
    if task is None or task.done():
        task = asyncio.create_task(_compile_text(text))
        _inflight[text] = task
        task.add_done_callback(lambda t, k=text: _inflight.pop(k, None) if _inflight.get(k) is t else None)
    return await asyncio.shield(task)


async def _compile_text(text):
    """The first usable model starts at once; if it has not answered after
    HEDGE_S (or gives up), the next usable model starts too. The first valid
    rule wins. Raises CompileError."""
    if text in _cache:
        return _cache[text]
    deadline = time.monotonic() + COMPILE_BUDGET_S - 0.3
    user = f"Text: {json.dumps(text, ensure_ascii=False)}\nOutput:"
    if PROVIDER == "gemini":
        now = time.monotonic()
        models = [m for m in GEMINI_MODELS if _exhausted.get(m, 0) < now] or GEMINI_MODELS[:1]
    else:
        models = [MODEL]
    best, errors, tasks = [], [], []
    queue = list(models)
    try:
        pending = set()
        next_start = time.monotonic()   # a second model may start after HEDGE_S
        while (queue or pending) and time.monotonic() < deadline:
            now = time.monotonic()
            if queue and len(pending) < 2 and (not pending or now >= next_start):
                t = asyncio.create_task(_attempts(text, user, queue.pop(0), deadline, best))
                tasks.append(t)
                pending.add(t)
                next_start = now + HEDGE_S
            if queue and len(pending) < 2:
                wait = max(0.05, next_start - time.monotonic())
            else:
                wait = max(0.05, deadline - time.monotonic())
            done, pending = await asyncio.wait(pending, timeout=wait, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if t.exception() is None:
                    _cache[text] = t.result()
                    return t.result()
                errors.append(str(t.exception()))
    finally:
        for t in tasks:
            t.cancel()
    if best:
        log.warning("using best-effort compile for %r", text[:80])
        _cache[text] = best[0]
        return best[0]
    raise CompileError("; ".join(errors) or "compile timed out")


_warming = set()


def _warm_later(texts):
    """After a failed compile (the 422 is already decided), keep compiling the
    texts in the background so the same text compiles instantly next time.
    Only fills the cache; never changes a response that was sent."""
    async def warm(text):
        try:
            for _ in range(4):
                if text in _cache:
                    return
                try:
                    await compile_text(text)
                    return
                except Exception:
                    await asyncio.sleep(3)
        finally:
            _warming.discard(text)
    for t in texts:
        if t not in _cache and t not in _warming:
            _warming.add(t)
            asyncio.create_task(warm(t))


def _check_ruleset(ruleset):
    if not isinstance(ruleset, dict):
        raise CompileError("ruleset must be an object")
    rules = ruleset.get("rules", [])
    if not isinstance(rules, list):
        raise CompileError("rules must be a list")
    for r in rules:
        if (not isinstance(r, dict) or not isinstance(r.get("id"), str)
                or not isinstance(r.get("text"), str) or not r["text"].strip()):
            raise CompileError("each rule needs a string id and a non-empty text")
        p = r.get("priority", 0)
        if isinstance(p, bool) or not isinstance(p, int):
            raise CompileError(f"rule {r['id']}: priority must be an integer")
        if not isinstance(r.get("enabled", True), bool):
            raise CompileError(f"rule {r['id']}: enabled must be true/false")
    d = ruleset.get("default", {"decision": "APPROVE", "reason": "NONE"})
    if (not isinstance(d, dict) or not isinstance(d.get("decision"), str) or not isinstance(d.get("reason"), str)
            or d["decision"] not in DECISIONS or d["reason"] not in REASONS):
        raise CompileError("bad default outcome")
    return rules, d


async def compile_ruleset(ruleset):
    """Compile a ruleset JSON (Rule Language §1.1). Raises CompileError."""
    rules, default = _check_ruleset(ruleset)
    tasks = [asyncio.create_task(compile_text(r["text"])) if r.get("enabled", True) else None for r in rules]
    live = [t for t in tasks if t is not None]
    try:
        if live:
            await asyncio.wait_for(asyncio.gather(*live), COMPILE_BUDGET_S)
    except Exception as e:
        for t in live:
            t.cancel()   # stop the other rules' API calls once one has failed
        _warm_later([r["text"] for r in rules if r.get("enabled", True)])
        if isinstance(e, CompileError):
            raise
        if isinstance(e, asyncio.TimeoutError):
            raise CompileError("compile timed out")
        raise CompileError(f"{type(e).__name__}: {e}")  # API errors, missing credentials, anything else
    results = [t.result() if t is not None else None for t in tasks]

    compiled = []
    for r, c in zip(rules, results):
        if c is None:
            compiled.append({"id": r["id"], "priority": r.get("priority", 0), "enabled": False,
                             "when": {"any": []}, "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
                             "stop": False})
            continue
        compiled.append({"id": r["id"], "priority": r.get("priority", 0), "enabled": True, **c})
    return {"version": ruleset.get("version"), "default": default, "rules": compiled}
