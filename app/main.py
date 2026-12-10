"""Night Watch API: entry point (Problem Statement §5)."""
import json
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .session import handle_event
from .validate import validate_event

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("nightwatch")

app = FastAPI(title="Night Watch")


@app.get("/health")
async def health():
    return JSONResponse({"status": "ok"})


@app.post("/decide")
async def decide(request: Request):
    raw = await request.body()
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return JSONResponse({"error": "MALFORMED_JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"error": "MALFORMED_JSON"}, status_code=400)

    code = validate_event(body)
    if code is not None:
        return JSONResponse({"error": code}, status_code=400)

    try:
        status, resp = await handle_event(body)
    except Exception:
        log.exception("unhandled error")
        status, resp = 200, {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}
    return JSONResponse(resp, status_code=status)
