"""
Q7. What do temperature and Top-P change?

Demo: the same prompt to our MiniGPT with different settings. We print the next-token probabilities each
setting produces, then write 30 endings per setting and count how many are different and how many are
sentences the model never saw in training.

Run it:  python interview_demos/q07_temperature_and_top_p.py
The report is printed and saved in outputs/q07_temperature_and_top_p.txt.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kit.common import SEED, TRAIN_DAYS, Report, get_team_model, show  # noqa: E402

QUESTION = "What do temperature and Top-P change?"
ANSWER = ("They change how the next token is picked, not what the model knows. Temperature divides the "
          "scores before softmax: below 1 the top token gets even more likely, above 1 the probabilities "
          "flatten and unlikely tokens get picked more often. Top-P keeps only the smallest set of top "
          "tokens whose probabilities add up to P, and picks among those, so the long tail of strange "
          "tokens is cut off. Low temperature for facts and code, higher for ideas; Top-P around 0.9 is a "
          "common guard rail.")
ONE_LINE = ("Temperature sharpens or flattens the next-token probabilities, and Top-P cuts off the unlikely "
            "tail; together they trade predictability for variety.")
PROMPT = "Friday stand-up."
SETTINGS = [("greedy (always the top token)", 0.0, 1.0), ("temperature 0.5", 0.5, 1.0),
            ("temperature 1.0", 1.0, 1.0), ("temperature 1.5", 1.5, 1.0),
            ("temperature 1.5, Top-P 0.9", 1.5, 0.9)]
SAMPLES = 30
NEW_TOKENS = 14


def next_probs(scores: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """The probabilities we actually pick from, after temperature and Top-P."""
    if temperature == 0:                                         # greedy: all weight on the top token
        probs = torch.zeros_like(scores)
        probs[scores.argmax()] = 1.0
        return probs
    probs = F.softmax(scores / temperature, dim=-1)
    if top_p < 1.0:
        sorted_p, order = torch.sort(probs, descending=True)
        before = torch.cumsum(sorted_p, dim=0) - sorted_p        # probability of the tokens ranked above
        sorted_p[before >= top_p] = 0.0                          # keep the top tokens until P is reached
        probs = torch.zeros_like(probs).scatter(0, order, sorted_p)
        probs = probs / probs.sum()
    return probs


@torch.no_grad()
def write(model, tok, temperature: float, top_p: float, generator: torch.Generator) -> str:
    ids = tok.encode(PROMPT)
    start = len(ids)
    for _ in range(NEW_TOKENS):
        scores = model(torch.tensor([ids[-model.config.context_length:]]))[0, -1]
        ids.append(int(torch.multinomial(next_probs(scores, temperature, top_p), 1, generator=generator)))
    return tok.decode(ids[start:])


def first_sentence(text: str) -> str:
    return text.strip().split(".")[0].strip() + "."


def run(log=print) -> dict:
    model, tok, days = get_team_model(log)
    training_text = "\n".join(days[:TRAIN_DAYS])
    with torch.no_grad():
        scores = model(torch.tensor([tok.encode(PROMPT)]))[0, -1]
    log(f"   prompt: {PROMPT!r}; the top 4 next tokens and how many tokens can still be picked")
    for name, temperature, top_p in SETTINGS:
        probs = next_probs(scores, temperature, top_p)
        p, i = torch.topk(probs, 4)
        live = int((probs > 1e-4).sum())
        shown = ", ".join(f"{show(tok, int(t))!r} {float(v):.2f}" for v, t in zip(p, i) if float(v) >= 0.005)
        log(f"      {name:<30} {shown:<55} ({live} token{'s' if live > 1 else ''} with a real chance)")
    log("")
    log(f"   {SAMPLES} endings per setting ({NEW_TOKENS} tokens each, fixed seed)")
    results = {}
    for name, temperature, top_p in SETTINGS:
        gen = torch.Generator().manual_seed(SEED)
        texts = [write(model, tok, temperature, top_p, gen) for _ in range(SAMPLES)]
        firsts = [first_sentence(t) for t in texts]
        unseen = sum(f not in training_text for f in firsts)
        results[name] = {"different": len(set(texts)), "unseen": unseen}
        log(f"      {name:<30} {len(set(texts)):>2} different, first sentence never in training: {unseen:>2} of {SAMPLES}")
        log(f"         e.g. {texts[0]!r}")
    log("")
    log("   higher temperature: more variety, and more sentences the training data never had (some odd, some wrong);")
    log("   Top-P 0.9 at the same temperature removes the unlikely tail and pulls it back")
    return results


def main() -> None:
    report = Report("q07_temperature_and_top_p", 7, QUESTION, ANSWER)
    run(report.log)
    report.finish(ONE_LINE)


if __name__ == "__main__":
    main()
