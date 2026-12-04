"""Authenticated Ollama-compatible bridge to local LangServe.
Expose ONLY this port (8765) via ngrok; LangServe remains local on 8000.
No credentials are committed to source code.
"""
import hmac
import os

import httpx
from fastapi import FastAPI, HTTPException, Request

app = FastAPI(title="Authenticated LangServe Gateway")
LANGSERVE_BASE = "http://127.0.0.1:8000"
BASE_MODEL = "llama3:latest"
PEFT_MODEL = "llama3-personal-fixed:latest"


def authorize(request: Request) -> None:
    token = os.getenv("GATEWAY_TOKEN", "")
    provided = request.headers.get("authorization", "")
    if not token or not hmac.compare_digest(provided, f"Bearer {token}"):
        raise HTTPException(status_code=401, detail="Unauthorized")


async def invoke_langserve(path: str, payload: dict) -> str:
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(f"{LANGSERVE_BASE}{path}/invoke", json={"input": payload})
            response.raise_for_status()
            result = response.json()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"LangServe returned HTTP {exc.response.status_code}") from exc
    except (httpx.RequestError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"LangServe unreachable or invalid response: {type(exc).__name__}") from exc
    output = result.get("output")
    if not isinstance(output, str):
        raise HTTPException(status_code=502, detail="Unexpected LangServe output format")
    return output


@app.post("/api/chat")
async def chat(request: Request):
    authorize(request)
    data = await request.json()
    if data.get("model") != BASE_MODEL:
        raise HTTPException(status_code=400, detail="Unsupported chat model")
    if data.get("stream") is True:
        raise HTTPException(status_code=400, detail="Streaming not supported in this demo bridge")
    output = await invoke_langserve("/llm", {
        "model": BASE_MODEL,
        "messages": data.get("messages", []),
        "options": data.get("options") or {},
    })
    return {"model": BASE_MODEL, "message": {"role": "assistant", "content": output}, "done": True}


@app.post("/api/generate")
async def generate(request: Request):
    authorize(request)
    data = await request.json()
    if data.get("model") != PEFT_MODEL:
        raise HTTPException(status_code=400, detail="Unsupported generation model")
    if data.get("stream") is True:
        raise HTTPException(status_code=400, detail="Streaming not supported in this demo bridge")
    output = await invoke_langserve("/peft", {
        "model": PEFT_MODEL,
        "prompt": data.get("prompt", ""),
        "options": data.get("options") or {},
    })
    return {"model": PEFT_MODEL, "response": output, "done": True}


@app.get("/api/tags")
async def tags(request: Request):
    authorize(request)
    return {"models": [{"name": BASE_MODEL}, {"name": PEFT_MODEL}]}
