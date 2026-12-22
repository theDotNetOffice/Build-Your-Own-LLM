"""
Q4. Why do we divide by the square root of d in attention?

Demo: random queries and keys of growing size d. We measure how big the raw scores get, what softmax
does with them with and without the division, and how much learning signal (gradient) gets through.

Run it:  python interview_demos/q04_why_divide_by_sqrt_d.py
The report is printed and saved in outputs/q04_why_divide_by_sqrt_d.txt.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kit.common import SEED, Report  # noqa: E402

QUESTION = "Why do we divide by the square root of d in attention?"
ANSWER = ("A score is the dot product of a query and a key, a sum of d products. If the numbers have "
          "spread 1, the sum has spread of about the square root of d, so the scores grow with the head "
          "size. Big scores push softmax to put almost all its weight on one key, and then its gradient is "
          "almost zero, so training stalls. Dividing by the square root of d brings the spread back to "
          "about 1, whatever the head size.")
ONE_LINE = ("Dot products grow like the square root of d; dividing by it keeps the scores near spread 1, so "
            "softmax stays soft and the gradients stay useful as heads get bigger.")
SIZES = [4, 16, 64, 256]
KEYS = 16            # each query looks at 16 keys
TRIALS = 2000        # random queries per size


def measure(d: int, scaled: bool, generator: torch.Generator) -> dict:
    q = torch.randn(TRIALS, 1, d, generator=generator)
    k = torch.randn(TRIALS, KEYS, d, generator=generator)
    scores = (q @ k.transpose(1, 2)).squeeze(1)                 # (TRIALS, KEYS)
    if scaled:
        scores = scores / math.sqrt(d)
    scores.requires_grad_(True)
    weights = F.softmax(scores, dim=-1)
    # learning signal: how much the output weights move when the scores move (a fixed random target)
    target = torch.randn(TRIALS, KEYS, generator=generator)
    (weights * target).sum().backward()
    return {"score_spread": float(scores.detach().std()),
            "top_weight": float(weights.detach().max(dim=-1).values.mean()),
            "near_one_hot": float((weights.detach().max(dim=-1).values > 0.95).float().mean()),
            "gradient": float(scores.grad.abs().mean())}


def run(log=print) -> dict:
    gen = torch.Generator().manual_seed(SEED)
    log(f"   random queries and keys (numbers with spread 1); each query scores {KEYS} keys; {TRIALS} trials")
    log("")
    log("      d   divided?  score spread  biggest weight  rows > 0.95  gradient size")
    results = {}
    for d in SIZES:
        for scaled in (False, True):
            r = measure(d, scaled, gen)
            results[(d, scaled)] = r
            log(f"   {d:>4}   {'yes' if scaled else 'no ':<8}  {r['score_spread']:>12.2f}  {r['top_weight']:>14.2f}"
                f"  {r['near_one_hot']:>10.0%}  {r['gradient']:>13.4f}")
    log("")
    no, yes = results[(256, False)], results[(256, True)]
    log(f"   at d = 256 without the division the scores spread {no['score_spread']:.1f} (about sqrt(256) = 16),")
    log(f"   {no['near_one_hot']:.0%} of rows put over 95% of their weight on ONE key, and the gradient is "
        f"{yes['gradient'] / no['gradient']:.0f} times smaller than with the division")
    log("   with the division the spread stays about 1 for every d: the same softmax behaviour at any head size")
    log("   (our MiniGPT heads have d = 8; Qwen3-4B's heads have d = 128)")
    return results


def main() -> None:
    report = Report("q04_why_divide_by_sqrt_d", 4, QUESTION, ANSWER)
    run(report.log)
    report.finish(ONE_LINE)


if __name__ == "__main__":
    main()
