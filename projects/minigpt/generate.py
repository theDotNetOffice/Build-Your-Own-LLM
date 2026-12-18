"""
Ep 9: write stories with the trained MiniGPT.

Run it from VS Code, PyCharm or a terminal (after train.py):
    python generate.py --preset sample                      # the sampling experiments
    python generate.py                                      # the same with MiniGPT-S
    python generate.py --prompt "Tom found a red box" --temperature 0.8 --top-k 40
With no --prompt it runs the sampling experiments: one prompt, the same seed, seven settings.
The report is printed and also saved in outputs/generate_<preset>.txt.

How one new token is chosen (the same idea as Ep 5, now on the real model):
  scores for every token -> divide by the temperature -> keep only the top K (optional)
  -> keep only the smallest group that covers top_p of the probability (optional)
  -> softmax -> draw one token. Temperature 0 means "always take the most likely token".
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from config import ACTIVE_PRESET, CHECKPOINT_DIR, OUTPUT_DIR, PRESETS, get_preset
from data import load_meta, load_tokenizer
from model import MiniGPT
from train import model_from_checkpoint, pick_device


def next_token_probs(scores: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                     top_p: float | None = None) -> torch.Tensor:
    """scores: (vocab_size,) for the last position -> probabilities (vocab_size,) to draw from."""
    scores = scores.float()
    if temperature <= 0:                                   # greedy: all the probability on the top token
        probs = torch.zeros_like(scores)
        probs[scores.argmax()] = 1.0
        return probs
    scores = scores / temperature                          # < 1 sharper, > 1 flatter
    if top_k is not None and top_k < scores.numel():
        kth_best = torch.topk(scores, top_k).values[-1]
        scores = scores.masked_fill(scores < kth_best, float("-inf"))
    probs = F.softmax(scores, dim=-1)
    if top_p is not None and top_p < 1.0:
        sorted_probs, order = torch.sort(probs, descending=True)
        before = torch.cumsum(sorted_probs, dim=0) - sorted_probs    # probability of the tokens above
        sorted_probs[before >= top_p] = 0.0                          # keep a token only while we are under top_p
        probs = torch.zeros_like(probs).scatter(0, order, sorted_probs)
        probs = probs / probs.sum()
    return probs


@torch.no_grad()
def generate(model: MiniGPT, ids: list[int], max_new: int, temperature: float = 1.0,
             top_k: int | None = None, top_p: float | None = None, end_id: int | None = None,
             generator: torch.Generator | None = None) -> tuple[list[int], bool]:
    """Add up to max_new tokens. Stops early at end_id (the <|end|> token).
    Returns (all ids, whether the model chose to end the story itself)."""
    model.eval()
    device = next(model.parameters()).device
    ids = list(ids)
    for _ in range(max_new):
        window = torch.tensor([ids[-model.config.context_length:]], device=device)
        probs = next_token_probs(model(window)[0, -1].cpu(), temperature, top_k, top_p)
        new_id = int(torch.multinomial(probs, 1, generator=generator))
        if new_id == end_id:
            return ids, True
        ids.append(new_id)
    return ids, False


EXPERIMENTS = [
    ("greedy (temperature 0)", dict(temperature=0.0)),
    ("temperature 0.5", dict(temperature=0.5)),
    ("temperature 1.0", dict(temperature=1.0)),
    ("temperature 1.5", dict(temperature=1.5)),
    ("temperature 1.0, top-k 10", dict(temperature=1.0, top_k=10)),
    ("temperature 1.0, top-p 0.9", dict(temperature=1.0, top_p=0.9)),
    ("our default: temperature 0.8, top-k 40, top-p 0.95", dict(temperature=0.8, top_k=40, top_p=0.95)),
]
DEFAULT_PROMPT = "Once upon a time, a little robot"


def repeated_share(text: str, n: int = 3) -> float:
    """Share of word triples that already appeared earlier in the text (0 = no repeats)."""
    words = text.lower().split()
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Ep 9: write stories with MiniGPT")
    parser.add_argument("--preset", default=ACTIVE_PRESET, choices=sorted(PRESETS))
    parser.add_argument("--checkpoint", type=Path, default=None, help="default: checkpoints/<preset>/best.pt")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--tokens", type=int, default=None, help="most new tokens (default: 200, sample: 80)")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    preset = get_preset(args.preset)
    device = pick_device()
    checkpoint = args.checkpoint or CHECKPOINT_DIR / preset.name / "best.pt"
    model, state = model_from_checkpoint(checkpoint, device, preset.processed_dir)
    tok = load_tokenizer(preset)
    end_id = load_meta(preset)["end_id"]
    max_new = args.tokens or (80 if preset.name == "sample" else 200)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(line: str = "") -> None:
        print(line, flush=True)
        lines.append(line)

    log(f"Ep 9: generating with MiniGPT (preset: {preset.name})")
    log(f"   checkpoint: {checkpoint.name}, saved at step {state['step']:,}, "
        f"validation loss {state['best_val']:.4f}   device: {device}")

    if args.prompt is None:
        runs = EXPERIMENTS
        prompt = DEFAULT_PROMPT
        log(f"\nSampling experiments: prompt {prompt!r}, seed {args.seed} for every run, "
            f"at most {max_new} new tokens\n")
    else:
        runs = [("your settings", dict(temperature=args.temperature, top_k=args.top_k or None,
                                       top_p=args.top_p))]
        prompt = args.prompt
    for name, settings in runs:
        gen = torch.Generator().manual_seed(args.seed)
        ids, ended = generate(model, tok.encode(prompt), max_new, end_id=end_id, generator=gen, **settings)
        text = tok.decode(ids)
        log(f"--- {name} ---")
        log(text)
        log(f"   [{len(ids) - len(tok.encode(prompt))} new tokens; "
            f"{'the model ended the story itself' if ended else 'stopped at the token limit'}; "
            f"repeated word triples: {100 * repeated_share(text):.0f}%]\n")

    report = OUTPUT_DIR / f"generate_{preset.name}.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report saved to outputs/{report.name}")


if __name__ == "__main__":
    main()
