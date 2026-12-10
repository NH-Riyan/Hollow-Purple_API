"""Replay Night 0 against a running service and diff the graded fields.
Usage: python tests/replay.py https://your-service.example.com"""
import asyncio, json, pathlib, sys, uuid
import httpx

night = json.loads((pathlib.Path(__file__).parent / "data" / "night0.json").read_text(encoding="utf-8"))
GRADED = ("decision", "reason_codes", "matched_rules", "actions", "balance_after", "facts", "error")

async def main(base):
    sid = "REPLAY-" + uuid.uuid4().hex[:8]   # fresh session each run
    async with httpx.AsyncClient(base_url=base, timeout=10) as c:
        h = await c.get("/health"); print("health", h.status_code, h.text)
        dels = night["deliveries"]; i = 0; ok = 0
        while i < len(dels):
            wave = [dels[i]]
            if dels[i]["wave"] != "seq":   # send a whole out-of-order wave concurrently, in file order
                while i + len(wave) < len(dels) and dels[i + len(wave)]["wave"] == dels[i]["wave"]:
                    wave.append(dels[i + len(wave)])
            tasks = []
            for k, d in enumerate(wave):
                ev = dict(d["event"], session_id=sid)
                tasks.append(asyncio.create_task(c.post("/decide", json=ev)))
                await asyncio.sleep(0.05)
            for d, t in zip(wave, tasks):
                r = await t; body = r.json()
                bad = [k for k in GRADED if k in d["body"] and body.get(k) != d["body"][k]]
                good = r.status_code == d["status"] and not bad
                ok += good
                print("PASS" if good else "FAIL", "seq", d["event"]["seq"], r.status_code, "" if good else body)
            i += len(wave)
        print(f"{ok}/{len(dels)} deliveries correct")

asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"))
