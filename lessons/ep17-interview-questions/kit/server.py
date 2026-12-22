"""
A tiny chat API for Q14 and Q15, built like Ep 14's backend but small enough to read in one go.

    POST /chat   {"prompt": "...", "max_new_tokens": 80, "stream": true}

The answer is written by our trained MiniGPT, one real token at a time:
  stream=false  one JSON reply when the whole answer is ready
  stream=true   Server-Sent Events (SSE): one "token" event per token, then "done"

Optional, for Q15 (each one is a piece of Ep 14 and Ep 16):
  api_keys      every request needs "Authorization: Bearer <key>" (401 without a valid key)
  limiter       Ep 16's UsageLimiter: requests per minute and answers at the same time, per key (429)
  one at a time like a single GPU, only one answer is generated at a time; the others wait in line
  guard         Ep 16's prompt-injection check: suspicious prompts are reported in the first event

serve(app) runs the API on this computer (127.0.0.1, a free port) in a background thread.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import socket
import threading
import time

import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .guard import find_injection
from .limits import LimitExceeded, UsageLimiter


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=400)
    max_new_tokens: int = Field(default=80, ge=1, le=300)
    stream: bool = True


def sse(event: str, data: dict) -> str:
    """One Server-Sent Event: plain text lines, ended by an empty line."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def key_name(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:10]


def create_app(model, tok, api_keys: list[str] | None = None, limiter: UsageLimiter | None = None,
               one_at_a_time: bool = False, seed: int = 2026) -> FastAPI:
    app = FastAPI(title="Ep 17 tiny chat API")
    gpu = threading.Lock()                     # stands in for the one GPU every request shares

    def check_key(authorization: str | None) -> str:
        if not api_keys:
            return "anyone"
        given = (authorization or "").removeprefix("Bearer ").strip()
        valid = False
        for key in api_keys:                   # compare_digest: no timing hints about the key
            valid |= hmac.compare_digest(given.encode(), key.encode())
        if not valid:
            raise HTTPException(status_code=401, detail="Missing or wrong API key.")
        return key_name(given)

    def tokens(prompt: str, n: int):
        """Write n tokens with our MiniGPT (temperature 0.8), yielding each piece of text as it comes."""
        generator = torch.Generator().manual_seed(seed)
        ids = tok.encode(prompt)
        with torch.no_grad():
            for _ in range(n):
                probs = torch.softmax(model(torch.tensor([ids[-model.config.context_length:]]))[0, -1] / 0.8, -1)
                ids.append(int(torch.multinomial(probs, 1, generator=generator)))
                yield tok.decode([ids[-1]])

    @app.post("/chat")
    def chat(body: ChatRequest, authorization: str | None = Header(default=None)):
        who = check_key(authorization)
        if limiter:
            try:
                limiter.start(who)
            except LimitExceeded as exc:
                return JSONResponse({"detail": exc.detail}, status_code=429,
                                    headers={"Retry-After": str(exc.retry_after)})
        flags = find_injection(body.prompt)
        arrived = time.perf_counter()

        def answer():
            count = 0
            context = gpu if one_at_a_time else contextlib.nullcontext()
            try:
                with context:
                    waited = time.perf_counter() - arrived
                    for piece in tokens(body.prompt, body.max_new_tokens):
                        count += 1
                        yield piece, waited
            finally:
                if limiter:
                    limiter.finish(who, count)

        if not body.stream:
            pieces = [piece for piece, _ in answer()]
            return {"text": "".join(pieces), "tokens": len(pieces), "injection_flags": flags}

        def events():
            yield sse("meta", {"injection_flags": flags})
            n = 0
            for piece, waited in answer():
                n += 1
                if n == 1:
                    yield sse("queue", {"waited_seconds": round(waited, 3)})
                yield sse("token", {"text": piece})
            yield sse("done", {"tokens": n})

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def serve(app: FastAPI):
    """Run the app with uvicorn in a background thread; yields the base address, stops it afterwards."""
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
