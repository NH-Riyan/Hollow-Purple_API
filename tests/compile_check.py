"""Compile the Night 0 rule texts with the real compiler and compare with Rule Language §1.7.
Needs GEMINI_API_KEY (or ANTHROPIC_API_KEY).  Usage: python tests/compile_check.py"""
import asyncio, json, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import os
_env = pathlib.Path(__file__).resolve().parents[1] / ".env"   # local only, gitignored
if _env.exists():
    for line in _env.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))
from app.compiler import compile_text
from tests.test_core import R_ATO_02, R_ATO_03  # noqa: E402  (reference translations)

night = json.loads((pathlib.Path(__file__).parent / "data" / "night0.json").read_text(encoding="utf-8"))
texts = []
for d in night["deliveries"]:
    ev = d["event"]
    rs = ev.get("rules") or ev.get("config", {}).get("rules")
    if rs:
        texts += [(r["id"], r["text"]) for r in rs["rules"]]
ref = {"R-ATO-02": R_ATO_02, "R-ATO-03": R_ATO_03}

async def main():
    t0 = time.time()
    out = await asyncio.gather(*(compile_text(t) for _, t in texts))
    print(f"compiled {len(texts)} rules in {time.time()-t0:.1f}s")
    for (rid, _), c in zip(texts, out):
        exp = {k: ref[rid][k] for k in ("when", "then", "stop")}
        print("PASS" if c == exp else "FAIL", rid, "" if c == exp else json.dumps(c))
asyncio.run(main())
