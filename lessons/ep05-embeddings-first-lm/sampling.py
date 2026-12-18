"""
Ep 5: choosing the next token, part 2 of the code.

Run first_lm.py once first (it trains and saves the model), then:
    python sampling.py

In the order of the video:
  1. Temperature: sharpen or flatten the probabilities
  2. Top-K: keep only the K most likely tokens
  3. Top-P: keep the smallest set of tokens that covers P of the probability
  4. One common mistake: temperature 0
  5. The same prompt, six ways to choose: greedy, temperatures, Top-K, Top-P

Results are printed and also saved to outputs/sampling_report.txt.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

import first_lm

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
SEED = 2026
DEMO_TOKEN = " Priya"
PROMPT = "Tuesday stand-up."


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Divide the scores by the temperature. Below 1 sharpens, above 1 flattens."""
    return logits / temperature


def keep_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k highest scores. Every other token gets minus infinity, so softmax gives it 0."""
    kth_best = torch.topk(logits, k).values[-1]
    return logits.masked_fill(logits < kth_best, float("-inf"))


def keep_top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Keep the most likely tokens until their probabilities add up to at least p."""
    probs = F.softmax(logits, dim=-1)
    sorted_probs, order = torch.sort(probs, descending=True)
    total_before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs   # sum of the tokens ranked above
    drop_sorted = total_before >= p                                    # already covered p without this one
    drop = torch.zeros_like(drop_sorted).scatter(0, order, drop_sorted)
    return logits.masked_fill(drop, float("-inf"))


def choose_next_token(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                      top_p: float | None = None, generator: torch.Generator | None = None) -> int:
    """Scores for every token in, one chosen token ID out."""
    if temperature == 0:
        return int(torch.argmax(logits))           # greedy: always the single most likely token
    logits = apply_temperature(logits, temperature)
    if top_k is not None:
        logits = keep_top_k(logits, top_k)
    if top_p is not None:
        logits = keep_top_p(logits, top_p)
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator))


def generate_text(model, tok, prompt: str, n_new: int, seed: int = SEED, **settings) -> str:
    """Autoregressive generation: choose a token, append it, feed it back in, repeat."""
    generator = torch.Generator().manual_seed(seed)
    ids = tok.encode(prompt)
    with torch.no_grad():
        for _ in range(n_new):
            logits = model(torch.tensor([ids[-1]]))[0]
            ids.append(choose_next_token(logits, generator=generator, **settings))
    return tok.decode(ids)


def describe(tok, logits: torch.Tensor, n: int = 8) -> str:
    probs = F.softmax(logits, dim=-1)
    top = torch.topk(probs, n)
    return ", ".join(f"{tok.piece(i)} {p:.2f}" for p, i in zip(top.values.tolist(), top.indices.tolist())
                     if p > 0)


def main() -> list[str]:
    if not (OUT_DIR / "first_lm.pt").exists():
        raise SystemExit("Run first_lm.py first: it trains the model and saves outputs/first_lm.pt")
    model, tok = first_lm.load_model()
    token_id = tok.encode(DEMO_TOKEN)[0]
    with torch.no_grad():
        logits = model(torch.tensor([token_id]))[0]

    out = ["Ep 5: temperature, Top-K and Top-P", ""]
    out.append(f"1. Temperature: the next token after {tok.show(token_id)}")
    for t in (0.5, 1.0, 1.5):
        out.append(f"   temperature {t}: {describe(tok, apply_temperature(logits, t))}")
    out.append("")

    out.append("2. Top-K")
    for k in (3, 5):
        kept = keep_top_k(logits, k)
        out.append(f"   top_k={k}: {describe(tok, kept)}")
    out.append("")

    out.append("3. Top-P")
    for p in (0.5, 0.9):
        kept = keep_top_p(logits, p)
        n_kept = int(torch.isfinite(kept).sum())
        out.append(f"   top_p={p}: keeps {n_kept} tokens: {describe(tok, kept)}")
    out.append("")

    out.append("4. Common mistake: temperature 0")
    broken = F.softmax(logits / 0.0, dim=-1)
    out.append(f"   softmax(logits / 0) has {int(torch.isnan(broken).sum())} NaN values out of {len(broken)}")
    out.append(f"   so choose_next_token treats 0 as greedy: picks {tok.show(choose_next_token(logits, 0))}")
    out.append("")

    out.append(f"5. Same prompt {PROMPT!r}, 30 new tokens, seed {SEED}")
    settings = [
        ("greedy (temperature 0)", dict(temperature=0)),
        ("temperature 1.0", dict(temperature=1.0)),
        ("temperature 0.5", dict(temperature=0.5)),
        ("temperature 1.5", dict(temperature=1.5)),
        ("temperature 0.8, top_k=3", dict(temperature=0.8, top_k=3)),
        ("temperature 0.8, top_p=0.9", dict(temperature=0.8, top_p=0.9)),
    ]
    for label, kwargs in settings:
        text = generate_text(model, tok, PROMPT, 30, **kwargs)
        out.append(f"   {label}:")
        out.append(f"      {text!r}")
    out.append("")

    report = "\n".join(out)
    print(report)
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "sampling_report.txt").write_text(report + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
