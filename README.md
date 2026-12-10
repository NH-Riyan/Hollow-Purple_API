# Hollow Purple — Night Watch API

Real-time fraud rule engine for the Byte City AI Hackathon (RUET CSE Fest 2K27), Mission 01.

## Run locally
```
pip install -r requirements.txt
uvicorn app.main:app --port 8000 --workers 1
```
Must run with **one worker**: all night state is kept in memory.

## AI tools used
- Claude Code (Anthropic) — coding assistant
