"""CPU fallback for the explainer LLM: a tiny OpenAI-compatible server.

vLLM needs an NVIDIA GPU. When there is none (a Codespace, a laptop, Colab on CPU),
run this instead. It answers the same /v1/chat/completions call the gateway already
makes, so the gateway does not change: point VLLM_URL at this server.

It is much slower than vLLM: it handles one request at a time and has no continuous
batching or paged KV cache. It is meant for demos, not load.

    python llm/cpu_server.py                     # from the repo root, serves on :8100

Settings (environment variables):
    LLM_MODEL          Hugging Face model id or local path (default Qwen/Qwen2.5-0.5B-Instruct)
    SERVED_MODEL_NAME  name clients send in "model" (default "explainer", same as the vLLM notebook)
    LLM_API_KEY        if set, requests must send "Authorization: Bearer <key>"
    LLM_PORT           port (default 8100)
"""
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager

import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
SERVED_NAME = os.getenv("SERVED_MODEL_NAME", "explainer")
API_KEY = os.getenv("LLM_API_KEY", "")
PORT = int(os.getenv("LLM_PORT", "8100"))

state: dict = {}
lock = threading.Lock()  # one generation at a time; CPU has no room for more


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = SERVED_NAME
    messages: list[Message]
    max_tokens: int = 120
    temperature: float = 0.2


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    print(f"Loading {MODEL_ID} on CPU (first run downloads it)...", flush=True)
    state["tokenizer"] = AutoTokenizer.from_pretrained(MODEL_ID)
    state["model"] = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).eval()
    print(f"Ready in {time.perf_counter() - t0:.1f} s. Serving '{SERVED_NAME}' on :{PORT}", flush=True)
    yield
    state.clear()


app = FastAPI(title="Explainer LLM (CPU fallback)", lifespan=lifespan)


def check_key(authorization: str | None):
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Missing or wrong API key")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID, "device": "cpu"}


@app.get("/v1/models")
def models(authorization: str | None = Header(default=None)):
    check_key(authorization)
    return {"object": "list", "data": [{"id": SERVED_NAME, "object": "model", "owned_by": "local"}]}


@app.post("/v1/chat/completions")
def chat(req: ChatRequest, authorization: str | None = Header(default=None)):
    """Same request and response shape as OpenAI and vLLM, for the fields the gateway uses."""
    check_key(authorization)
    if req.model != SERVED_NAME:
        raise HTTPException(status_code=404, detail=f"Unknown model '{req.model}'. Use '{SERVED_NAME}'.")
    tok, model = state["tokenizer"], state["model"]
    prompt = tok.apply_chat_template([m.model_dump() for m in req.messages],
                                     tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt")
    sampling = {"do_sample": True, "temperature": req.temperature} if req.temperature > 0 else {"do_sample": False}
    with lock, torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=req.max_tokens,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id, **sampling)
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    text = tok.decode(new_tokens, skip_special_tokens=True).strip()
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": SERVED_NAME,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "length" if len(new_tokens) >= req.max_tokens else "stop"}],
        "usage": {"prompt_tokens": int(inputs["input_ids"].shape[1]),
                  "completion_tokens": int(len(new_tokens)),
                  "total_tokens": int(inputs["input_ids"].shape[1] + len(new_tokens))},
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
