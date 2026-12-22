"""
Q1. How does an LLM generate text?

Demo: our MiniGPT writes the end of a stand-up note one token at a time, and we print what it
sees and what it picks at every step.

Run it from VS Code, PyCharm or a terminal (this lesson's folder or this one):
    python interview_demos/q01_how_llm_generates_text.py
The report is printed and saved in outputs/q01_how_llm_generates_text.txt.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from kit.common import Report, get_team_model, show  # noqa: E402

QUESTION = "How does an LLM generate text?"
ANSWER = ("One token at a time. The model reads all the tokens so far and gives a probability to every "
          "token in its vocabulary for what comes next. We pick one (the most likely, or a random pick "
          "weighted by the probabilities), add it to the text, and run the model again. It stops at an "
          "end token or a length limit. It never plans the whole sentence first.")
ONE_LINE = ("An LLM predicts a probability for every possible next token, picks one, appends it and repeats, "
            "so a 100-token answer is 100 passes through the model.")
PROMPT = "Tuesday stand-up. Priya will test the order service on"
NEW_TOKENS = 12


def run(log=print) -> dict:
    model, tok, _ = get_team_model(log)
    ids = tok.encode(PROMPT)
    log(f"   prompt: {PROMPT!r}")
    log(f"   as tokens ({len(ids)}): {' '.join(show(tok, i) for i in ids)}")
    log("")
    log("   step  tokens read  top 3 guesses for the next token                  picked")
    picked = []
    for step in range(1, NEW_TOKENS + 1):
        probs = model.next_token_probs(ids)                  # one full pass through the model
        top_p, top_i = torch.topk(probs, 3)
        guesses = ", ".join(f"{show(tok, int(i))!r} {float(p):.2f}" for p, i in zip(top_p, top_i))
        choice = int(top_i[0])                               # greedy: take the most likely token
        ids.append(choice)
        picked.append(choice)
        log(f"   {step:>4}  {len(ids) - 1:>11}  {guesses:<50} {show(tok, choice)!r}")
        if show(tok, choice) == "\\n":                       # the newline ends a day of notes
            break
    log("")
    log(f"   result: {tok.decode(ids)!r}")
    log(f"   {len(picked)} new tokens = {len(picked)} passes through the model; each pass read the whole text again")
    return {"picked": [show(tok, i) for i in picked], "passes": len(picked), "text": tok.decode(ids)}


def main() -> None:
    report = Report("q01_how_llm_generates_text", 1, QUESTION, ANSWER)
    run(report.log)
    report.finish(ONE_LINE)


if __name__ == "__main__":
    main()
