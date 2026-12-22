"""
Q12. What is a KV cache, and why is it faster?

Demo: greedy generation with and without the KV cache, on two models:
  1. our trained MiniGPT: the two ways must give exactly the same text
  2. a bigger MiniGPT (6 layers, 384 wide, about 11 million parameters) with random weights:
     speed does not depend on what the weights learned, only on the work per token
We time both, count how many token positions each way pushes through the model, and measure the cache.

Run it:  python interview_demos/q12_kv_cache.py   (about 10 seconds on a laptop CPU)
The report is printed and saved in outputs/q12_kv_cache.txt.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from kit.common import SEED, Report, get_team_model  # noqa: E402
from kit.model import (GPTConfig, MiniGPT, count_parameters, generate_greedy_with_cache,  # noqa: E402
                       generate_greedy_without_cache)
from kit.sizes import kv_bytes_per_token  # noqa: E402

QUESTION = "What is a KV cache, and why is it faster?"
ANSWER = ("When a model writes token 101, attention needs the keys and values of tokens 1 to 100. Those never "
          "change, because each token only looks back, yet without a cache the model works them out again on "
          "every step. The KV cache keeps every layer's keys and values, so each new step only runs the one "
          "new token through the model and lets its query look at the stored keys. The output is exactly the "
          "same; the work per new token stops growing with the length of the text. The price is memory: the "
          "cache grows with every token and every user.")
ONE_LINE = ("The KV cache stores the keys and values of tokens already processed, so each new token needs one "
            "position's work instead of the whole text again: same output, much faster, paid for in memory.")
PROMPT = "Monday stand-up. Priya fixed the login service."
BIG = dict(context_length=256, embed_dim=384, num_heads=6, num_layers=6, dropout=0.0)
BIG_NEW = 200


def timed(fn, *args) -> tuple[object, float]:
    start = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - start


def run(log=print) -> dict:
    torch.manual_seed(SEED)
    model, tok, _ = get_team_model(log)
    prompt = tok.encode(PROMPT)
    n_new = model.config.context_length - len(prompt)
    plain = generate_greedy_without_cache(model, prompt, n_new)
    cached, cache = generate_greedy_with_cache(model, prompt, n_new)
    log(f"   1. our trained MiniGPT, {n_new} new tokens after a {len(prompt)}-token prompt")
    log(f"      same tokens with and without the cache: {plain == cached}")
    log(f"      text: {tok.decode(cached[len(prompt):len(prompt) + 24])!r} ...")
    log("")

    big = MiniGPT(GPTConfig(vocab_size=tok.vocab_size, **BIG))
    big.eval()
    big_prompt = prompt[:16]
    log(f"   2. a bigger MiniGPT: {count_parameters(big):,} parameters, 6 layers x 6 heads, 384 wide "
        "(random weights)")
    log(f"      writing {BIG_NEW} tokens after a {len(big_prompt)}-token prompt, on this computer's CPU")
    with torch.no_grad():
        plain_big, t_plain = timed(generate_greedy_without_cache, big, big_prompt, BIG_NEW)
        (cached_big, big_cache), t_cached = timed(generate_greedy_with_cache, big, big_prompt, BIG_NEW)
    p, n = len(big_prompt), BIG_NEW
    passes_plain = sum(p + i for i in range(n))          # every step reruns the whole text so far
    passes_cached = p + (n - 1)                          # the prompt once, then one token per step
    log(f"      without cache: {t_plain:6.2f} s  ({n / t_plain:6.1f} tokens/s)  token positions computed: {passes_plain:,}")
    log(f"      with cache:    {t_cached:6.2f} s  ({n / t_cached:6.1f} tokens/s)  token positions computed: {passes_cached:,}")
    log(f"      {t_plain / t_cached:.1f} times faster, same tokens: {plain_big == cached_big}")
    log(f"      the cache holds {big_cache.length} tokens and takes {big_cache.bytes() / 1024:,.0f} KB "
        f"(6 layers x 384 numbers x key and value x 4 bytes = {6 * 384 * 2 * 4 / 1024:.0f} KB per token)")
    log("")
    log(f"   for Qwen3-4B the cache is {kv_bytes_per_token() / 1024:.0f} KB per token in bf16 "
        "(Q11): a 4,096-token chat keeps 0.6 GB per user")
    log("   (on a GPU the gap is different: Ep 16's notebook measures it on the T4; the rule stays the same)")
    return {"same_small": plain == cached, "same_big": plain_big == cached_big,
            "speedup": t_plain / t_cached, "passes": (passes_plain, passes_cached), "cache_kb": big_cache.bytes() / 1024}


def main() -> None:
    report = Report("q12_kv_cache", 12, QUESTION, ANSWER)
    run(report.log)
    report.finish(ONE_LINE)


if __name__ == "__main__":
    main()
