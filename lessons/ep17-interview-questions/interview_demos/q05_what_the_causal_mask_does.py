"""
Q5. What does the causal mask do?

Demo: we train the same MiniGPT twice for the same number of steps, once with the causal mask and once
without it. Without the mask the training loss drops close to zero, because every position can read the
token it is supposed to predict. Then we check both models the fair way, the way generation works, where
each prediction sees only the tokens before it.

Run it:  python interview_demos/q05_what_the_causal_mask_does.py   (about a minute on a laptop CPU)
The report is printed and saved in outputs/q05_what_the_causal_mask_does.txt.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kit.common import (SEED, Report, get_tokenizer, load_days, random_windows, team_config,  # noqa: E402
                        team_data)
from kit.model import MiniGPT  # noqa: E402

QUESTION = "What does the causal mask do?"
ANSWER = ("In training we predict every position of a text at once, for speed. The causal mask stops each "
          "position from looking at the tokens after it, so position 5 cannot read token 6, the very token "
          "it must predict. Without the mask the model learns to copy the next token: the training loss "
          "looks wonderful, but at generation time the next token does not exist yet, so the skill it "
          "learned, copying, no longer works.")
ONE_LINE = ("The causal mask hides future tokens during training, so the model learns to predict instead of "
            "copying, which matches generation, where the future does not exist yet.")
STEPS = 600
LEARNING_RATE = 0.003
PROMPT = "Monday stand-up. Ravi"


def train(model: MiniGPT, stream: torch.Tensor, log) -> list[float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    picker = torch.Generator().manual_seed(SEED)
    losses = []
    model.train()
    for step in range(1, STEPS + 1):
        x, y = random_windows(stream, picker)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step % 200 == 0:
            log(f"      step {step}: training loss {sum(losses[-50:]) / 50:.3f}")
    model.eval()
    return losses


@torch.no_grad()
def fair_loss(model: MiniGPT, days: list[torch.Tensor]) -> tuple[float, float]:
    """Each prediction sees ONLY the tokens before it, exactly as during generation.
    Returns the loss and the share of next tokens it guessed right."""
    total, right, count = 0.0, 0, 0
    for ids in days:
        for t in range(1, len(ids)):
            scores = model(ids[:t].unsqueeze(0))[0, -1]          # the text up to position t-1, nothing after
            total += float(F.cross_entropy(scores.unsqueeze(0), ids[t:t + 1]))
            right += int(scores.argmax() == ids[t])
            count += 1
    return total / count, right / count


@torch.no_grad()
def window_loss(model: MiniGPT, days: list[torch.Tensor]) -> float:
    """The usual training-style check: the whole day in one pass, every position predicted at once."""
    total, count = 0.0, 0
    for ids in days:
        scores = model(ids[:-1].unsqueeze(0))[0]
        total += float(F.cross_entropy(scores, ids[1:], reduction="sum"))
        count += len(ids) - 1
    return total / count


@torch.no_grad()
def greedy(model: MiniGPT, tok, prompt: str, n: int = 16) -> str:
    ids = tok.encode(prompt)
    for _ in range(n):
        ids.append(int(model(torch.tensor([ids]))[0, -1].argmax()))
    return tok.decode(ids)


def run(log=print) -> dict:
    days = load_days()
    tok = get_tokenizer(days)
    stream, val_days = team_data(tok, days)
    results = {}
    for causal in (True, False):
        name = "with the causal mask" if causal else "WITHOUT the mask"
        log(f"   MiniGPT {name}, {STEPS} steps")
        torch.manual_seed(SEED)
        model = MiniGPT(team_config(tok, causal=causal))
        losses = train(model, stream, log)
        fair, accuracy = fair_loss(model, val_days)
        results[causal] = {"train": sum(losses[-50:]) / 50, "window": window_loss(model, val_days),
                           "fair": fair, "accuracy": accuracy, "text": greedy(model, tok, PROMPT)}
    log("")
    log("                          training loss   same check, whole day at once   fair check: past only")
    for causal, label in ((True, "with mask"), (False, "without mask")):
        r = results[causal]
        log(f"   {label:<14} {r['train']:>16.3f}   {r['window']:>29.3f}   {r['fair']:>10.3f} "
            f"({r['accuracy']:.0%} right)")
    log("")
    for causal, label in ((True, "with mask"), (False, "without mask")):
        log(f"   writes ({label}): {results[causal]['text']!r}")
    log("")
    yes, no = results[True], results[False]
    log(f"   without the mask the training loss is {yes['train'] / no['train']:.0f} times LOWER, because each "
        "position can see its answer;")
    log(f"   in the fair check that answer is not there yet: its loss is {no['fair'] / yes['fair']:.1f} times "
        f"HIGHER and it guesses {no['accuracy']:.0%} right instead of {yes['accuracy']:.0%}")
    log("   a loss that looks too good to be true often means the model can see the answer")
    return results


def main() -> None:
    report = Report("q05_what_the_causal_mask_does", 5, QUESTION, ANSWER)
    run(report.log)
    report.finish(ONE_LINE)


if __name__ == "__main__":
    main()
