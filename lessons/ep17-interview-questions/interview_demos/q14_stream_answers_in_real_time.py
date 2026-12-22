"""
Q14. How do you stream answers in real time?

Demo: we start a small chat API on this computer (FastAPI, like Ep 14) whose answers are written by our
MiniGPT one real token at a time. We ask for the same answer twice: as one JSON reply, and as a stream
of Server-Sent Events, and time both from the client's side. Then we print the raw stream.

Run it:  python interview_demos/q14_stream_answers_in_real_time.py
The report is printed and saved in outputs/q14_stream_answers_in_real_time.txt.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402

from kit.common import Report, get_team_model  # noqa: E402
from kit.server import create_app, serve  # noqa: E402

QUESTION = "How do you stream answers in real time?"
ANSWER = ("The model writes one token at a time anyway, so the server sends each token as soon as it exists "
          "instead of waiting for the whole answer. The usual way is Server-Sent Events: one normal HTTP "
          "response that stays open, with the content type text/event-stream, where each event is a few "
          "lines of text such as 'data: {\"text\": \"Hello\"}' followed by an empty line. The client reads "
          "and shows each event as it arrives. The total time is the same; the time to the first word drops "
          "from the whole answer to one token. Handle a client that hangs up by stopping the generation.")
ONE_LINE = ("Stream with Server-Sent Events: send each token as an event over one open HTTP response, so time to "
            "first token is one step instead of the whole answer; the total time does not change.")
PROMPT = "Wednesday stand-up."
NEW_TOKENS = 150
EP14_T4 = {"json_seconds": 3.903, "first_text_seconds": 0.067}   # Ep 14, Qwen3-4B on the Colab T4 (real run)


def read_stream(client: httpx.Client, url: str) -> dict:
    start = time.perf_counter()
    first, raw, text, events = None, [], [], 0
    with client.stream("POST", f"{url}/chat", json={"prompt": PROMPT, "max_new_tokens": NEW_TOKENS,
                                                     "stream": True}) as response:
        event = None
        for line in response.iter_lines():
            if len(raw) < 9:
                raw.append(line)
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: ") and event == "token":
                if first is None:
                    first = time.perf_counter() - start
                text.append(json.loads(line[6:])["text"])
                events += 1
    return {"first": first, "total": time.perf_counter() - start, "events": events,
            "text": "".join(text), "raw": raw, "content_type": response.headers["content-type"]}


def run(log=print) -> dict:
    model, tok, _ = get_team_model(log)
    app = create_app(model, tok)
    with serve(app) as url, httpx.Client(timeout=60) as client:
        log(f"   our API is running at {url} (only this computer can reach it)")
        client.post(f"{url}/chat", json={"prompt": PROMPT, "max_new_tokens": 4, "stream": False})   # warm-up
        start = time.perf_counter()
        whole = client.post(f"{url}/chat", json={"prompt": PROMPT, "max_new_tokens": NEW_TOKENS,
                                                 "stream": False}).json()
        json_seconds = time.perf_counter() - start
        streamed = read_stream(client, url)
    log(f"   the same request, {NEW_TOKENS} new tokens:")
    log(f"      one JSON reply: the user sees nothing for {json_seconds * 1000:7.1f} ms, then all of it")
    log(f"      streamed (SSE): first token after      {streamed['first'] * 1000:7.1f} ms, "
        f"all {streamed['events']} tokens after {streamed['total'] * 1000:.1f} ms")
    log(f"      the first word arrives {json_seconds / streamed['first']:.0f} times sooner; the total stays about the same")
    log(f"      same answer both ways: {whole['text'] == streamed['text']}")
    log("")
    log(f"   the raw stream (content type {streamed['content_type']!r}), first lines:")
    for line in streamed["raw"]:
        log(f"      | {line}")
    log("")
    log(f"   on a real model every wait is longer: in Ep 14, Qwen3-4B on the Colab T4 took "
        f"{EP14_T4['json_seconds']} s for the JSON reply,")
    log(f"   and the stream showed its first text after {EP14_T4['first_text_seconds']} s")
    return {"json_seconds": json_seconds, "first": streamed["first"], "total": streamed["total"],
            "same": whole["text"] == streamed["text"], "events": streamed["events"]}


def main() -> None:
    report = Report("q14_stream_answers_in_real_time", 14, QUESTION, ANSWER)
    run(report.log)
    report.finish(ONE_LINE)


if __name__ == "__main__":
    main()
