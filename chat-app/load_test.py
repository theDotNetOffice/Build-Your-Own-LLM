"""
Ep 16: how fast is our API when several people use it at the same time?

It plays N users who chat at the same moment (every user sends its questions one after another),
for several values of N, and measures what each user feels and what the server delivers:

  time to first token   how long a user stares at an empty answer        (lower is better)
  tokens per second     how fast ONE answer streams in, for that user    (higher is better)
  throughput            new tokens per second for ALL users together     (higher is better)
  chats per minute      the number we turn into a cost per 1,000 chats   (cost_calc.py)

Run it against a running server (Ep 14's run_server.py, or Docker), from VS Code, PyCharm or a terminal:
    python load_test.py --users 1,4,8 --label vllm
Settings: LLM_API_URL (default http://127.0.0.1:8000) and LLM_API_KEY, the key the server accepts.
The report is printed and saved in outputs/ep16_load_test_<label>.md and .json.
Give the key high enough limits (LLM_RATE_PER_MINUTE, LLM_MAX_STREAMS_PER_KEY on the server), or the
test measures our rate limiter instead of the model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import httpx

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# questions like the ones our users ask (Project 2 topics); every user goes through them in turn
QUESTIONS = [
    "What is a record in C#, and when should I use one?",
    "Explain dependency injection in ASP.NET Core in simple words.",
    "What is the difference between IEnumerable and IQueryable?",
    "How does an Angular signal differ from an RxJS Observable?",
    "What does a SQL index do, and when can it slow things down?",
    "What is middleware in ASP.NET Core?",
    "Explain async and await in C# with a short example.",
    "What is a KV cache in a language model?",
    "When should I use a message queue in a system design?",
    "What is the difference between a clustered and a non-clustered index?",
]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    k = (len(values) - 1) * p / 100
    low, high = int(k), min(int(k) + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (k - low)


async def one_chat(client: httpx.AsyncClient, question: str, max_new: int, temperature: float) -> dict:
    """Send one question, read the stream, and time it from the user's side."""
    body = {"messages": [{"role": "user", "content": question}], "max_new_tokens": max_new,
            "temperature": temperature}
    start = time.perf_counter()
    first = None
    done: dict = {}
    pieces = 0
    async with client.stream("POST", "/chat", json=body) as r:
        if r.status_code != 200:
            await r.aread()
            return {"status": r.status_code, "seconds": time.perf_counter() - start}
        event = None
        async for line in r.aiter_lines():
            if line.startswith("event: "):
                event = line[7:].strip()
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event == "token":
                    pieces += 1
                    if first is None:
                        first = time.perf_counter() - start
                elif event == "done":
                    done = data
                elif event == "error":
                    return {"status": "error", "detail": data.get("detail"), "seconds": time.perf_counter() - start}
    total = time.perf_counter() - start
    tokens = int(done.get("new_tokens", pieces))
    stream_time = total - (first or total)
    return {"status": 200, "first_token": first or total, "seconds": total, "new_tokens": tokens,
            "tokens_per_second": (tokens - 1) / stream_time if tokens > 1 and stream_time > 0 else 0.0}


async def one_level(url: str, key: str, users: int, chats_per_user: int, max_new: int, temperature: float) -> dict:
    limits = httpx.Limits(max_connections=users + 2)
    timeout = httpx.Timeout(30.0, read=600.0)
    async with httpx.AsyncClient(base_url=url, headers={"Authorization": f"Bearer {key}"},
                                 limits=limits, timeout=timeout) as client:
        async def user(n: int) -> list[dict]:
            out = []
            for i in range(chats_per_user):
                out.append(await one_chat(client, QUESTIONS[(n * chats_per_user + i) % len(QUESTIONS)],
                                          max_new, temperature))
            return out

        start = time.perf_counter()
        results = [r for rs in await asyncio.gather(*(user(n) for n in range(users))) for r in rs]
        wall = time.perf_counter() - start
    ok = [r for r in results if r["status"] == 200]
    tokens = sum(r["new_tokens"] for r in ok)
    return {
        "users": users, "chats": len(results), "ok": len(ok),
        "refused_429": sum(1 for r in results if r["status"] == 429),
        "errors": sum(1 for r in results if r["status"] not in (200, 429)),
        "wall_seconds": round(wall, 2),
        "first_token_p50": round(percentile([r["first_token"] for r in ok], 50), 3),
        "first_token_p95": round(percentile([r["first_token"] for r in ok], 95), 3),
        "chat_seconds_p50": round(percentile([r["seconds"] for r in ok], 50), 2),
        "chat_seconds_p95": round(percentile([r["seconds"] for r in ok], 95), 2),
        "tokens_per_second_per_user": round(statistics.median([r["tokens_per_second"] for r in ok]), 1) if ok else 0,
        "throughput_tokens_per_second": round(tokens / wall, 1),
        "chats_per_minute": round(60 * len(ok) / wall, 1),
        "new_tokens_per_chat": round(tokens / len(ok), 1) if ok else 0,
    }


def report(label: str, health: dict, levels: list[dict], settings: dict) -> str:
    lines = [f"# Ep 16 load test: {label}", "",
             f"- server: engine {health.get('engine')}, model {health.get('model')}, adapter {health.get('adapter')}, "
             f"answers at the same time: {'yes' if health.get('concurrent') else 'no, one at a time'}",
             f"- every user asks {settings['chats_per_user']} questions in a row, at most "
             f"{settings['max_new_tokens']} new tokens each, temperature {settings['temperature']}", "",
             "| users | chats ok | time to first token p50 / p95 (s) | one answer, tokens/s | "
             "all users, tokens/s | chats per minute | refused (429) |",
             "|---|---|---|---|---|---|---|"]
    for lv in levels:
        lines.append(f"| {lv['users']} | {lv['ok']} of {lv['chats']} | {lv['first_token_p50']} / {lv['first_token_p95']} "
                     f"| {lv['tokens_per_second_per_user']} | {lv['throughput_tokens_per_second']} | "
                     f"{lv['chats_per_minute']} | {lv['refused_429']} |")
    lines += ["", "How to read it: more users should raise 'all users, tokens/s'. If it stays flat while the time to "
              "first token grows, the users are waiting in a queue (one answer at a time)."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ep 16: load test for our LLM API")
    parser.add_argument("--url", default=os.environ.get("LLM_API_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--users", default="1,4,8", help="comma-separated numbers of users at the same time")
    parser.add_argument("--chats-per-user", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--label", default="test")
    args = parser.parse_args()
    key = os.environ.get("LLM_API_KEY", "")
    if not key:
        raise SystemExit("Set LLM_API_KEY to a key the server accepts (the same value as in its LLM_API_KEYS).")

    health = httpx.get(f"{args.url}/health", timeout=30).json()
    print(f"Server: {health.get('engine')} / {health.get('model')} / concurrent: {health.get('concurrent')}")
    levels = []
    for users in [int(u) for u in args.users.split(",")]:
        print(f"... {users} user(s) at the same time", flush=True)
        levels.append(asyncio.run(one_level(args.url, key, users, args.chats_per_user,
                                            args.max_new_tokens, args.temperature)))
        print("   ", levels[-1], flush=True)

    settings = {"chats_per_user": args.chats_per_user, "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature}
    text = report(args.label, health, levels, settings)
    print("\n" + text)
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / f"ep16_load_test_{args.label}.md").write_text(text, encoding="utf-8")
    (OUTPUT_DIR / f"ep16_load_test_{args.label}.json").write_text(
        json.dumps({"label": args.label, "health": health, "settings": settings, "levels": levels}, indent=2),
        encoding="utf-8")
    print(f"Saved outputs/ep16_load_test_{args.label}.md and .json")


if __name__ == "__main__":
    main()
