"""
DotNet Office AI: our own LLM API (Ep 14).

  GET  /health   is the server up, and which model and adapter it serves (no key needed)
  POST /chat     answer a conversation, streamed token by token with Server-Sent Events,
                 or as one JSON reply with "stream": false (needs an API key)
  GET  /usage    this key's use: requests in the last minute, open answers, tokens today (Ep 16)
  GET  /docs     the interactive API page FastAPI builds for us

How one request flows:
  API key check -> validate the JSON -> limits for this key (Ep 16) -> prompt-injection checks (Ep 16)
  -> add OUR system prompt -> trim old messages to fit the context window -> generate
  -> send each new piece of text the moment it exists -> count the tokens against the key's budget.

Run:  python run_server.py            (reads its settings from environment variables, see settings.py)
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from .engine import Engine, GenParams, StreamStats, create_engine
from .guard import check_messages
from .history import PromptTooLong, Trimmed, trim_history
from .limits import LimitExceeded, UsageLimiter
from .schemas import ChatReply, ChatRequest
from .security import require_api_key
from .settings import Settings, project

log = logging.getLogger("dotnet_office_api")


def sse(event: str, data: dict) -> str:
    """One Server-Sent Event. SSE is plain text over a normal HTTP response:
         event: token
         data: {"text": " Hello"}
         (empty line = end of this event)
    We send JSON in the data line, so spaces and newlines inside the text travel safely."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(settings: Settings | None = None, engine: Engine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # runs ONCE when the server starts: load the model before the first request arrives
        app.state.settings = settings or Settings.from_env()
        if not app.state.settings.api_keys:
            log.warning("LLM_API_KEYS is empty: every /chat request will get 503 until you set it.")
        app.state.engine = engine or await run_in_threadpool(create_engine, app.state.settings)
        app.state.queue = asyncio.Lock()      # one answer at a time on one GPU; others wait their turn
        s = app.state.settings
        app.state.limiter = UsageLimiter(s.rate_per_minute, s.max_streams_per_key, s.daily_tokens)
        log.warning("Model ready: %s", app.state.engine.info)
        yield
        # runs once when the server stops (nothing to clean up: the process frees the GPU memory)

    app = FastAPI(title="DotNet Office AI API", version="1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware,
                       allow_origins=(settings or Settings.from_env()).cors_origins,
                       allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"])

    @app.exception_handler(LimitExceeded)
    async def over_the_limit(request: Request, exc: LimitExceeded):
        # 429 = Too Many Requests. Retry-After tells a polite client how many seconds to wait.
        return JSONResponse({"detail": exc.detail}, status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                            headers={"Retry-After": str(exc.retry_after)})

    @app.get("/health")
    async def health(request: Request) -> dict:
        s: Settings = request.app.state.settings
        return {"status": "ok", **request.app.state.engine.info,
                "max_context_tokens": s.max_context_tokens, "api_keys_configured": len(s.api_keys) > 0,
                "limits": {"requests_per_minute": s.rate_per_minute, "streams_per_key": s.max_streams_per_key,
                           "daily_tokens": s.daily_tokens, "injection_policy": s.injection_policy}}

    @app.get("/usage")
    async def usage(request: Request, key: str = Depends(require_api_key)) -> dict:
        return {"key_id": key, **request.app.state.limiter.report(key)}

    @asynccontextmanager
    async def gpu_turn(app_state, eng: Engine):
        """HF engine: one answer at a time (a queue). vLLM: no queue, it batches the chats itself."""
        if eng.concurrent:
            yield
        else:
            async with app_state.queue:
                yield

    @app.post("/chat", responses={200: {"content": {"text/event-stream": {}}}})
    async def chat(body: ChatRequest, request: Request, key: str = Depends(require_api_key)):
        s: Settings = request.app.state.settings
        eng: Engine = request.app.state.engine
        limiter: UsageLimiter = request.app.state.limiter
        max_new = min(body.max_new_tokens, s.max_new_tokens)
        params = GenParams(max_new_tokens=max_new, temperature=body.temperature, top_p=body.top_p,
                           top_k=project.CHAT.top_k)

        # 1. prompt-injection basics: break fake chat-template markers, look for obvious attacks
        history, flagged = check_messages([m.model_dump() for m in body.messages])
        if flagged:
            log.warning("possible prompt injection from key %s: %s", key, flagged)
            if s.injection_policy == "block":
                raise HTTPException(status.HTTP_400_BAD_REQUEST,
                                    f"This message looks like a prompt-injection attempt ({', '.join(flagged)}).")

        # 2. our system prompt first, then as much recent history as fits, with room left for the answer
        try:
            trimmed: Trimmed = await run_in_threadpool(
                trim_history, s.system_prompt, history, eng.count_tokens, s.max_context_tokens - max_new)
        except PromptTooLong as exc:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, str(exc)) from exc

        # 3. this key's limits: requests per minute, answers at once, tokens today (429 if over)
        limiter.start(key)

        # 4a. one JSON reply
        if not body.stream:
            stop, stats = threading.Event(), StreamStats()
            try:
                async with gpu_turn(request.app.state, eng):
                    text = await run_in_threadpool(lambda: "".join(eng.stream(trimmed.messages, params, stop, stats)))
            finally:
                limiter.finish(key, trimmed.prompt_tokens + stats.new_tokens)
            return ChatReply(reply=text.strip(), prompt_tokens=trimmed.prompt_tokens, new_tokens=stats.new_tokens,
                             dropped_messages=trimmed.dropped, seconds=stats.as_dict()["seconds"],
                             finish_reason=stats.finish_reason, flagged=flagged)

        # 4b. Server-Sent Events: each piece of the answer goes out the moment it exists
        async def events():
            stop, stats = threading.Event(), StreamStats()
            try:
                yield sse("meta", {"prompt_tokens": trimmed.prompt_tokens, "dropped_messages": trimmed.dropped,
                                   "max_new_tokens": max_new, "flagged": flagged})
                async with gpu_turn(request.app.state, eng):
                    stats.started = time.perf_counter()
                    async for piece in iterate_in_threadpool(eng.stream(trimmed.messages, params, stop, stats)):
                        yield sse("token", {"text": piece})
                yield sse("done", stats.as_dict())
            except Exception as exc:          # the HTTP status (200) is already sent, so report it as an event
                log.exception("generation failed")
                yield sse("error", {"detail": str(exc)})
            finally:
                stop.set()     # the client closed the connection (or we finished): stop using the GPU
                limiter.finish(key, trimmed.prompt_tokens + stats.new_tokens)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


app = create_app()
