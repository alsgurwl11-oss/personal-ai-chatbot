"""Private LangServe backend for the Streamlit/Ollama demonstration.
Run only on 127.0.0.1:8000; expose the authenticated gateway instead.
"""
from typing import Any

import ollama
from fastapi import FastAPI
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_ollama import ChatOllama
from langserve import add_routes
from pydantic import BaseModel, Field

BASE_MODEL = "llama3:latest"
PEFT_MODEL = "llama3-personal-fixed:latest"
OLLAMA_URL = "http://127.0.0.1:11434"

app = FastAPI(title="Personal Chatbot LangServe API", version="1.0.0")
client = ollama.Client(host=OLLAMA_URL, timeout=300)


class ChatInput(BaseModel):
    messages: list[dict[str, Any]] = Field(default_factory=list)
    model: str = BASE_MODEL
    options: dict[str, Any] = Field(default_factory=dict)


class GenerateInput(BaseModel):
    prompt: str
    model: str = PEFT_MODEL
    options: dict[str, Any] = Field(default_factory=dict)


def run_chat(data: dict[str, Any]) -> str:
    if hasattr(data, "model_dump"):
        data = data.model_dump()
    if data.get("model", BASE_MODEL) != BASE_MODEL:
        raise ValueError("Unsupported chat model")
    converted = []
    for message in data.get("messages", []):
        role = message.get("role")
        content = message.get("content", "")
        if not isinstance(content, str):
            raise ValueError("Only text messages are supported")
        if role == "system":
            converted.append(SystemMessage(content=content))
        elif role == "assistant":
            converted.append(AIMessage(content=content))
        elif role == "user":
            converted.append(HumanMessage(content=content))
        else:
            raise ValueError("Invalid message role")
    if not converted:
        raise ValueError("messages cannot be empty")
    requested_options = data.get("options") or {}
    opts = {k: v for k, v in requested_options.items() if k in {"temperature", "num_ctx", "num_predict", "stop"}}
    model = ChatOllama(model=BASE_MODEL, base_url=OLLAMA_URL, **opts)
    result = model.invoke(converted)
    return str(result.content)


def run_peft(data: dict[str, Any]) -> str:
    if hasattr(data, "model_dump"):
        data = data.model_dump()
    if data.get("model", PEFT_MODEL) != PEFT_MODEL:
        raise ValueError("Unsupported generation model")
    prompt = data.get("prompt", "")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt is required")
    requested_options = data.get("options") or {}
    opts = {k: v for k, v in requested_options.items() if k in {"temperature", "num_ctx", "num_predict", "stop"}}
    # Preserve native Ollama generate semantics for the Alpaca-formatted PEFT prompt.
    result = client.generate(model=PEFT_MODEL, prompt=prompt, options=opts)
    return str(result["response"])


add_routes(app, RunnableLambda(run_chat).with_types(input_type=ChatInput, output_type=str), path="/llm")
add_routes(app, RunnableLambda(run_peft).with_types(input_type=GenerateInput, output_type=str), path="/peft")


@app.get("/")
def root():
    return {"service": "LangServe", "routes": ["/docs", "/llm/invoke", "/peft/invoke"]}
