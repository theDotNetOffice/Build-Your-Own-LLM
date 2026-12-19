"""
A small Python client for our API (Ep 14): it prints the answer as it streams in.

  python client.py "What is dependency injection in ASP.NET Core?"
  python client.py --chat            (a conversation: the client sends the whole history every time)

Settings:  LLM_API_URL (default http://127.0.0.1:8000) and LLM_API_KEY (the key the server accepts).
Writes:    outputs/client_last_chat.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Iterator

import httpx

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def read_sse(lines: Iterator[str]) -> Iterator[tuple[str, dict]]:
    """Turn the text stream into (event, data) pairs. An empty line ends each event."""
    event, data = "message", []
    for line in lines:
        if line == "":
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "message", []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())


def stream_chat(client: httpx.Client, messages: list[dict], show: bool = True, **options) -> dict:
    """Send the conversation, print each piece as it arrives, return the answer and the numbers."""
    result = {"reply": "", "events": 0, "first_piece_seconds": None}
    start = time.perf_counter()
    with client.stream("POST", "/chat", json={"messages": messages, "stream": True, **options}) as response:
        if response.status_code != 200:
            response.read()
            raise SystemExit(f"HTTP {response.status_code}: {response.json().get('detail')}")
        for event, data in read_sse(response.iter_lines()):
            if event == "meta":
                result["meta"] = data
            elif event == "token":
                if result["first_piece_seconds"] is None:
                    result["first_piece_seconds"] = round(time.perf_counter() - start, 3)
                result["events"] += 1
                result["reply"] += data["text"]
                if show:
                    print(data["text"], end="", flush=True)
            elif event == "done":
                result["done"] = data
            elif event == "error":
                raise SystemExit(f"\nserver error: {data['detail']}")
    if show:
        print()
    result["reply"] = result["reply"].strip()
    return result


def make_client(url: str | None = None, key: str | None = None) -> httpx.Client:
    url = url or os.environ.get("LLM_API_URL", "http://127.0.0.1:8000")
    key = key or os.environ.get("LLM_API_KEY", "")
    if not key:
        raise SystemExit("Set LLM_API_KEY to a key the server accepts.")
    return httpx.Client(base_url=url, headers={"Authorization": f"Bearer {key}"}, timeout=httpx.Timeout(300.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream an answer from the DotNet Office AI API.")
    parser.add_argument("question", nargs="?", default="In two sentences, what is ASP.NET Core middleware?")
    parser.add_argument("--chat", action="store_true", help="keep asking; type an empty line to stop")
    args = parser.parse_args()

    messages: list[dict] = []
    with make_client() as client:
        question = args.question
        while question:
            messages.append({"role": "user", "content": question})
            if len(messages) == 1:
                print(f"You: {question}")
            print("AI:  ", end="", flush=True)
            result = stream_chat(client, messages)
            messages.append({"role": "assistant", "content": result["reply"]})
            d, m = result.get("done", {}), result.get("meta", {})
            print(f"[{m.get('prompt_tokens')} prompt tokens, {d.get('new_tokens')} new tokens, first text after "
                  f"{result['first_piece_seconds']} s, {d.get('tokens_per_second')} tokens/s, "
                  f"{m.get('dropped_messages')} old messages left out]\n")
            question = input("You: ").strip() if args.chat else ""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "client_last_chat.json").write_text(json.dumps(messages, indent=2, ensure_ascii=False),
                                                      encoding="utf-8")
    print(f"Saved: {OUTPUT_DIR / 'client_last_chat.json'}")


if __name__ == "__main__":
    main()
