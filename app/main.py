"""Night Watch API: entry point."""
from fastapi import FastAPI
from fastapi.responses import JSONResponse

app = FastAPI(title="Night Watch")


@app.get("/health")
async def health():
    return JSONResponse({"status": "ok"})
