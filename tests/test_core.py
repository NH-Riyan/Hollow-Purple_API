"""Core engine tests with a fake compiler (compiled rules taken from Rule Language §1.7)."""
import asyncio, copy, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import httpx
import app.session as session

R_ATO_02 = {"id": "R-ATO-02", "priority": 10, "enabled": True,
    "when": {"all": [{"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                     {"fact": "counterparty.is_new", "op": "eq", "value": True},
                     {"any": [{"fact": "event.amount", "op": "gte", "value": 50000},
                              {"fact": "f.out_count_10m", "op": "gte", "value": 1}]}]},
    "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True}, "stop": True}
R_ATO_03 = {"id": "R-ATO-03", "priority": 20, "enabled": True,
    "when": {"all": [{"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                     {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}]},
    "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False}, "stop": False}

async def fake_compile(rs):
    ids = [r["id"] for r in rs["rules"]]
    rules = [r for r in (R_ATO_02, R_ATO_03) if r["id"] in ids]
    return {"version": rs["version"], "default": rs["default"], "rules": rules}

session.compile_ruleset = fake_compile
from app.main import app

NIGHT0 = json.loads((pathlib.Path(__file__).parent / "data" / "night0.json").read_text(encoding="utf-8"))
GRADED = ("decision", "reason_codes", "matched_rules", "actions", "balance_after", "facts")

def check(name, got_status, got, exp_status, exp):
    ok = got_status == exp_status
    if isinstance(exp, dict):
        for k in exp:
            if k == "explanation":
                continue
            if got.get(k) != exp[k]:
                ok = False
    print(("PASS" if ok else "FAIL"), name, got_status, got if not ok else "")
    return ok

async def main():
    tr = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=tr, base_url="http://t") as c:
        post = lambda ev: c.post("/decide", json=ev)
        res = []
        d = NIGHT0["deliveries"]
        # seq 1,2 in order; 4 then 3 (ooo); then 5,6,7
        for x in d[:2]:
            r = await post(x["event"]); res.append(check(f"seq{x['event']['seq']}", r.status_code, r.json(), x["status"], x["body"]))
        t4 = asyncio.create_task(post(d[3]["event"])); await asyncio.sleep(0.05)
        r3 = await post(d[2]["event"]); r4 = await t4
        res.append(check("seq3", r3.status_code, r3.json(), 200, d[2]["body"]))
        res.append(check("seq4", r4.status_code, r4.json(), 200, d[3]["body"]))
        for x in d[4:]:
            r = await post(x["event"]); res.append(check(f"seq{x['event']['seq']}", r.status_code, r.json(), x["status"], x["body"]))
        # duplicate of seq 6 -> identical response
        r = await post(d[5]["event"]); res.append(check("dup6", r.status_code, r.json(), 200, d[5]["body"]))
        # mismatch
        e = copy.deepcopy(d[5]["event"]); e["amount"] = 1
        r = await post(e); res.append(check("mismatch", r.status_code, r.json(), 409, {"error": "PAYLOAD_MISMATCH"}))
        # unknown session
        e = copy.deepcopy(d[1]["event"]); e["session_id"] = "NOPE"
        r = await post(e); res.append(check("unknown_session", r.status_code, r.json(), 400, {"error": "UNKNOWN_SESSION"}))
        r = await c.post("/decide", content=b"{bad"); res.append(check("malformed", r.status_code, r.json(), 400, {"error": "MALFORMED_JSON"}))

        # gap timeout + stale: new night, send seq1, then seq3 (seq2 lost)
        s1 = copy.deepcopy(d[0]["event"]); s1["session_id"] = "GAP"
        await post(s1)
        e3 = copy.deepcopy(d[1]["event"]); e3["session_id"] = "GAP"; e3["seq"] = 3; e3["ts"] = "2026-12-10T22:45:00+06:00"
        r = await post(e3); res.append(check("after_gap", r.status_code, r.json(), 200, {"decision": "ACK"}))
        e2 = copy.deepcopy(d[1]["event"]); e2["session_id"] = "GAP"; e2["seq"] = 2
        r = await post(e2); res.append(check("stale", r.status_code, r.json(), 409, {"error": "STALE_SEQ"}))

        # concurrency: 30 x 5000 withdrawals on an 80000 account -> exactly 16 approved
        s1 = copy.deepcopy(d[0]["event"]); s1["session_id"] = "RUSH"; s1["config"]["rules"]["rules"] = []
        await post(s1)
        evs = []
        for i in range(30):
            e = copy.deepcopy(d[5]["event"]); e["session_id"] = "RUSH"; e["seq"] = i + 2
            e["ts"] = f"2026-12-10T23:{i:02d}:00+06:00"; e["amount"] = 5000; e["counterparty"]["first_seen"] = "2025-01-01"
            evs.append(e)
        import random; random.shuffle(evs)
        rs = await asyncio.gather(*(post(e) for e in evs))
        approved = sum(1 for r in rs if r.json()["decision"] == "APPROVE")
        res.append(check(f"rush approved={approved}", 200, {}, 200, {}) if approved == 16 else check("rush", 0, {}, 200, {}))
        print(f"\n{sum(res)}/{len(res)} passed")

if __name__ == "__main__":
    asyncio.run(main())
