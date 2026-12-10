# Hollow Purple — Night Watch API

Real-time fraud rule engine for **Byte City AI Hackathon, Mission 01 (Night Watch)**, RUET CSE Fest 2K27.

The service receives a stream of banking events per simulated night, puts them back in order,
keeps balances/holds/freezes, turns the risk desk's English rules into exact rules, and returns
one decision per event.

## Endpoints
| Method | Path | |
|---|---|---|
| GET | `/health` | `{"status":"ok"}` |
| POST | `/decide` | one event in, one decision out (Problem Statement §7–§8) |

## How it works
| File | Responsibility |
|---|---|
| `app/main.py` | HTTP layer: JSON parsing, `MALFORMED_JSON`, error bodies |
| `app/validate.py` | Stateless validation → `MISSING_FIELD`, `INVALID_FIELD`, `UNKNOWN_TYPE` |
| `app/session.py` | Per-night state: seq ordering with a gap timeout, duplicates (`PAYLOAD_MISMATCH`, `STALE_SEQ`), ledger, holds, analyst verdicts, freezes, the 7-step decision pipeline |
| `app/features.py` | Every fact and feature of the keyword table, computed from the night's history |
| `app/rules.py` | Rule evaluator: `all`/`any`/`not`, strict operator typing, priority order, stop flag, default |
| `app/compiler.py` | English rule text → compiled rule with Gemini (default) or Claude; checked against the keyword table and cached by text |

Key behaviours:
- Events of one night are processed strictly in `seq` order. A request that arrives early stays open until
  its turn; a missing seq is given up after `gap_timeout_ms`, and a late copy then gets `409 STALE_SEQ`.
- A duplicate gets exactly the stored first response.
- A night is processed by one task at a time (per-night lock), so concurrent requests can never overdraw an account.
- When several rules match, the strictest decision wins (DECLINE > HOLD > APPROVE); `reason_codes` lists, in
  evaluation order, the reasons of the matched rules whose decision is the winning one.

## Run locally
```
pip install -r requirements.txt
export GEMINI_API_KEY=...           # needed to compile rule texts (or ANTHROPIC_API_KEY + NW_PROVIDER=anthropic)
uvicorn app.main:app --port 8000 --workers 1
```
Run with **one worker**: all state is in memory.

Optional env: `NW_PROVIDER` (`gemini`/`anthropic`), `NW_GEMINI_MODEL` (comma-separated fallback list, default starts with `gemini-3.5-flash-lite`), `NW_MODEL` (default `claude-opus-5-5`), `NW_EFFORT` (default `low`), `NW_COMPILE_BUDGET_S` (default 7.0), `NW_HEDGE_S` (default 2.5).

## Tests
```
python tests/test_core.py                      # engine + Night 0, no API key needed
python tests/compile_check.py                  # real compiler on Night 0 texts (needs key)
python tests/replay.py https://<deployed-url>  # replay Night 0 against a live service
```

## Deploy
Deployed on **Render** (`render.yaml`, Python runtime): https://hollow-purple-api.onrender.com. Set `GEMINI_API_KEY` as a secret.
`Procfile` and a `Dockerfile` are also included for other hosts.

## Tech stack
Python 3.12, FastAPI, uvicorn, Google Gen AI SDK, Anthropic Python SDK, httpx (tests). No database — in-memory state.

## AI tools used
- **Claude Code** (Anthropic) — coding assistant used to write this service.
- **Google Gemini API** (`gemini-3.5-flash-lite`, with other Gemini models as fallbacks) — used at runtime to translate English rule texts into rules (Claude API supported as an alternative). Each compiled rule is checked strictly; a rejected reply is retried with the error fed back, and results are cached by text.

## Credits
FastAPI, Starlette, uvicorn, Pydantic, Google Gen AI SDK, Anthropic Python SDK, httpx — all open-source.
