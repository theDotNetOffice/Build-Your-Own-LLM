"""
Rate and usage limits, copied unchanged from Ep 16 (chat-app/backend/app/limits.py).

One GPU is shared by every user. Without limits, one script in a loop can take all of it, and a
leaked key can run up your bill all night. So every API key gets three limits:

  1. requests per minute     LLM_RATE_PER_MINUTE      (default 30)    a sliding window of the last 60 s
  2. answers at the same time LLM_MAX_STREAMS_PER_KEY  (default 2)     open streams per key
  3. tokens per day          LLM_DAILY_TOKENS         (default 200000) prompt + answer tokens, reset at midnight UTC

Over a limit, the API answers 429 Too Many Requests with a Retry-After header (seconds), so a
well-written client knows when to try again. 0 switches a limit off.

The counts live in this process's memory: simple and fast, and right for one API server. With several
API servers behind a load balancer they would have to share the counts (for example in Redis).
"""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone


class LimitExceeded(Exception):
    def __init__(self, detail: str, retry_after: int):
        super().__init__(detail)
        self.detail = detail
        self.retry_after = max(1, retry_after)


@dataclass
class KeyUsage:
    recent: deque = field(default_factory=deque)     # times of the requests in the last 60 seconds
    streams: list = field(default_factory=list)      # start times of the answers still running
    day: str = ""
    tokens_today: int = 0


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _seconds_to_midnight() -> int:
    now = datetime.now(timezone.utc)
    return int((24 * 3600) - (now.hour * 3600 + now.minute * 60 + now.second))


STREAM_TIMEOUT = 600      # an answer "running" for 10 minutes is a lost connection: stop counting it


class UsageLimiter:
    def __init__(self, per_minute: int, max_streams: int, daily_tokens: int, clock=time.monotonic):
        self.per_minute = per_minute
        self.max_streams = max_streams
        self.daily_tokens = daily_tokens
        self.clock = clock
        self.lock = threading.Lock()
        self.usage: dict[str, KeyUsage] = defaultdict(KeyUsage)

    def _get(self, key_id: str) -> KeyUsage:
        u = self.usage[key_id]
        if u.day != _today():               # a new day: the daily budget starts again
            u.day, u.tokens_today = _today(), 0
        return u

    def start(self, key_id: str) -> None:
        """Call before a request runs. Raises LimitExceeded, or counts the request and one open stream."""
        with self.lock:
            u = self._get(key_id)
            now = self.clock()
            while u.recent and now - u.recent[0] >= 60:     # forget requests older than 60 seconds
                u.recent.popleft()
            u.streams = [t for t in u.streams if now - t < STREAM_TIMEOUT]
            if self.daily_tokens and u.tokens_today >= self.daily_tokens:
                raise LimitExceeded(f"Daily limit reached: {u.tokens_today:,} of {self.daily_tokens:,} tokens "
                                    "used today. It resets at midnight UTC.", _seconds_to_midnight())
            if self.per_minute and len(u.recent) >= self.per_minute:
                wait = math.ceil(60 - (now - u.recent[0]))
                raise LimitExceeded(f"Too many requests: {self.per_minute} per minute for this key. "
                                    f"Try again in {wait} s.", wait)
            if self.max_streams and len(u.streams) >= self.max_streams:
                raise LimitExceeded(f"This key already has {len(u.streams)} answers running "
                                    f"(the limit is {self.max_streams}). Wait for one to finish.", 2)
            u.recent.append(now)
            u.streams.append(now)

    def finish(self, key_id: str, tokens: int) -> None:
        """Call when the answer is done (or was cancelled): count its tokens, free its stream."""
        with self.lock:
            u = self._get(key_id)
            if u.streams:
                u.streams.pop(0)
            u.tokens_today += max(0, tokens)

    def report(self, key_id: str) -> dict:
        with self.lock:
            u = self._get(key_id)
            now = self.clock()
            recent = sum(1 for t in u.recent if now - t < 60)
            return {"requests_last_minute": recent, "requests_per_minute_limit": self.per_minute,
                    "open_streams": len(u.streams), "max_streams": self.max_streams,
                    "tokens_today": u.tokens_today, "daily_token_limit": self.daily_tokens}
