"""
The model behind the API, loaded ONCE when the server starts and shared by every request.

Loading Qwen3-4B takes about a minute and several GB of GPU memory. If we loaded it per request,
every chat would wait a minute and the GPU would run out of memory after two users. So the server
loads it at start-up (see lifespan in main.py) and keeps it in memory.

Three engines with the same methods:
  HFEngine    the real model in this process: the base model from the Hub + our LoRA adapter from Ep 13.
              One answer at a time, so other users wait in a queue.
  VLLMEngine  (Ep 16) the same model served by vLLM in its own process. vLLM answers many chats at
              once (continuous batching) and manages the KV cache in pages, so this engine is concurrent.
  FakeEngine  answers with fixed text, word by word: for a laptop without a GPU and for the tests

HFEngine lives in hf_engine.py (Ep 16 moved it there): it is the only engine that needs PyTorch and
Transformers, so the API's Docker image for vLLM and fake mode stays small (no PyTorch inside).
`from app.engine import HFEngine` still works: it loads hf_engine.py only when HFEngine is used.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator

from .settings import Settings


@dataclass
class GenParams:
    max_new_tokens: int
    temperature: float        # 0 = greedy (always the most likely token)
    top_p: float
    top_k: int = 20


@dataclass
class StreamStats:
    """Filled in while an answer streams; sent to the client in the final 'done' event."""
    new_tokens: int = 0
    started: float = field(default_factory=time.perf_counter)
    first_token_at: float | None = None
    ended: float | None = None
    finish_reason: str = "stop"      # stop | length | cancelled

    def as_dict(self) -> dict:
        end = self.ended or time.perf_counter()
        first = (self.first_token_at or end) - self.started
        decode = end - (self.first_token_at or end)
        tps = (self.new_tokens - 1) / decode if self.new_tokens > 1 and decode > 0 else 0.0
        return {"new_tokens": self.new_tokens, "first_token_seconds": round(first, 3),
                "seconds": round(end - self.started, 3), "tokens_per_second": round(tps, 1),
                "finish_reason": self.finish_reason}


class Engine:
    name = "base"
    info: dict = {}
    concurrent = False        # True = the engine can answer several chats at the same time (vLLM)

    def count_tokens(self, messages: list[dict]) -> int:
        raise NotImplementedError

    def stream(self, messages: list[dict], params: GenParams, stop: threading.Event,
               stats: StreamStats) -> Iterator[str]:
        """Yield the answer piece by piece. Setting `stop` ends the generation early."""
        raise NotImplementedError


# ---------------------------------------------------------------------------------------------
# The fake engine: no model, no GPU
# ---------------------------------------------------------------------------------------------
class FakeEngine(Engine):
    name = "fake"

    def __init__(self, delay: float = 0.0, concurrent: bool = False):
        self.delay = delay
        self.concurrent = concurrent      # True: pretend to be vLLM (answers overlap), for local load tests
        self.info = {"engine": "fake", "model": "none (fixed text)", "adapter": None, "concurrent": concurrent}

    def count_tokens(self, messages: list[dict]) -> int:
        # a rough stand-in for a tokenizer: one token per word, plus 4 for each message's role markers
        return sum(len(m["content"].split()) + 4 for m in messages) + 3

    def stream(self, messages, params, stop, stats):
        question = messages[-1]["content"].strip().replace("\n", " ")
        words = ("This is the fake engine, so no model wrote this answer. You asked: "
                 f"{question[:200]} The real model streams its answer like this, one piece at a time.").split()
        for i, word in enumerate(words):
            if stop.is_set():
                stats.finish_reason = "cancelled"
                break
            if i >= params.max_new_tokens:
                stats.finish_reason = "length"
                break
            if self.delay:
                time.sleep(self.delay)
            if stats.first_token_at is None:
                stats.first_token_at = time.perf_counter()
            stats.new_tokens += 1
            yield word if i == 0 else " " + word
        stats.ended = time.perf_counter()


# ---------------------------------------------------------------------------------------------
# Ep 16: the model served by vLLM, in its own process (serve_vllm.sh, or the vllm container)
# ---------------------------------------------------------------------------------------------
class VLLMEngine(Engine):
    """Talks to vLLM's OpenAI-style HTTP server. Our API keeps its own jobs: OUR API keys, OUR limits,
    OUR system prompt and history trimming. vLLM does one job: generate tokens fast, for many chats at once.
    vLLM's own key (LLM_VLLM_API_KEY) never leaves the server: users only ever get keys for our API."""

    name = "vllm"
    concurrent = True

    def __init__(self, settings: Settings, client=None):
        import httpx
        headers = {"Authorization": f"Bearer {settings.vllm_api_key}"} if settings.vllm_api_key else {}
        self.client = client or httpx.Client(base_url=settings.vllm_url, headers=headers,
                                             timeout=httpx.Timeout(10.0, read=300.0))
        self.model = settings.vllm_model
        start = time.perf_counter()
        models = self._wait_until_ready(settings.vllm_wait_seconds)
        served = {m["id"]: m for m in models}
        if self.model not in served:
            raise SystemExit(f"vLLM serves {sorted(served)}, not '{self.model}'. Check --lora-modules in "
                             "serve_vllm.sh and LLM_VLLM_MODEL.")
        self.info = {"engine": "vllm", "model": served[self.model].get("parent") or self.model,
                     "adapter": self.model, "server": settings.vllm_url, "concurrent": True,
                     "context_length": served[self.model].get("max_model_len"),
                     "wait_seconds": round(time.perf_counter() - start, 1)}

    def _wait_until_ready(self, seconds: int) -> list[dict]:
        """vLLM needs a few minutes to load the model. Ask /v1/models every 5 s until it answers."""
        deadline = time.monotonic() + seconds
        while True:
            try:
                r = self.client.get("/v1/models")
                if r.status_code == 200:
                    return r.json()["data"]
                if r.status_code == 401:
                    raise SystemExit("vLLM refused our key: LLM_VLLM_API_KEY must match its --api-key.")
            except SystemExit:
                raise
            except Exception:
                pass
            if time.monotonic() > deadline:
                raise SystemExit(f"vLLM did not answer within {seconds} s at {self.client.base_url}.")
            time.sleep(5)

    def count_tokens(self, messages: list[dict]) -> int:
        """vLLM applies the chat template and counts, so we count exactly what it will read."""
        r = self.client.post("/tokenize", json={"model": self.model, "messages": messages,
                                                "add_generation_prompt": True})
        r.raise_for_status()
        return int(r.json()["count"])

    def stream(self, messages, params, stop, stats):
        body = {"model": self.model, "messages": messages, "max_tokens": params.max_new_tokens,
                "stream": True, "stream_options": {"include_usage": True}}
        if params.temperature > 0:
            body.update(temperature=params.temperature, top_p=params.top_p, top_k=params.top_k)
        else:
            body.update(temperature=0.0)
        stats.started = time.perf_counter()
        with self.client.stream("POST", "/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                raise RuntimeError(f"vLLM answered {r.status_code}: {r.read().decode()[:300]}")
            # vLLM streams Server-Sent Events too: lines "data: {json}", and "data: [DONE]" at the end
            for line in r.iter_lines():
                if stop.is_set():
                    stats.finish_reason = "cancelled"
                    break                  # leaving the 'with' closes the connection, and vLLM stops this answer
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    stats.new_tokens = int(chunk["usage"]["completion_tokens"])   # the exact count, at the end
                for choice in chunk.get("choices", []):
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        if stats.first_token_at is None:
                            stats.first_token_at = time.perf_counter()
                        stats.new_tokens += 1      # one token per chunk; replaced by the usage count above
                        yield text
                    if choice.get("finish_reason") in ("stop", "length"):
                        stats.finish_reason = choice["finish_reason"]
        stats.ended = time.perf_counter()


def create_engine(settings: Settings) -> Engine:
    import os
    if settings.engine == "fake":
        return FakeEngine(delay=settings.fake_delay, concurrent=os.environ.get("LLM_FAKE_CONCURRENT") == "1")
    if settings.engine == "hf":
        from .hf_engine import HFEngine
        return HFEngine(settings)
    if settings.engine == "vllm":
        return VLLMEngine(settings)
    raise SystemExit(f"Unknown LLM_ENGINE '{settings.engine}': use 'hf', 'vllm' or 'fake'.")


def __getattr__(name: str):
    """Load the PyTorch engine only when someone asks for it (see the note at the top)."""
    if name in ("HFEngine", "CountingStreamer", "pick_precision"):
        from . import hf_engine
        return getattr(hf_engine, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
