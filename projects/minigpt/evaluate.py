"""
Ep 9: how good is the trained MiniGPT? Two kinds of answer.

1. Numbers: the loss and perplexity on the WHOLE validation set (stories the model never trained on),
   next to two simple baselines: an even guess over every token, and a model that only knows how
   often each token appears (a unigram model).
2. A sample review: five fixed prompts, the same settings and seed every time, a few automatic
   checks per story, and a short form for YOU to fill in after reading them. Numbers alone cannot
   tell you whether a story makes sense.

Run it from VS Code, PyCharm or a terminal (after train.py):
    python evaluate.py --preset sample
    python evaluate.py
The report is printed and saved in outputs/evaluate_<preset>.txt, and the review form in
outputs/sample_review_<preset>.md.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from config import ACTIVE_PRESET, CHECKPOINT_DIR, OUTPUT_DIR, PRESETS, Preset, get_preset
from data import load_meta, load_tokenizer
from generate import generate, repeated_share
from model import MiniGPT
from train import model_from_checkpoint, pick_device

REVIEW_PROMPTS = [
    "Once upon a time, a little robot",
    "Mia found a small key under her bed.",
    "The dog and the cat wanted the same ball.",
    "It was raining, so Ben stayed inside and",
    "Lily was sad because",
]
REVIEW_SETTINGS = dict(temperature=0.8, top_k=40, top_p=0.95)


@torch.no_grad()
def validation_loss(model: MiniGPT, val_path: Path, batch_size: int = 32,
                    max_batches: int | None = None) -> tuple[float, int]:
    """Average next-token loss over the validation file, read in order in windows of
    context_length tokens (no random picks, so the number is the same every time)."""
    model.eval()
    device = next(model.parameters()).device
    tokens = np.memmap(val_path, dtype=np.uint16, mode="r")
    t = model.config.context_length
    n_windows = (len(tokens) - 1) // t
    if max_batches is not None:
        n_windows = min(n_windows, max_batches * batch_size)
    total_loss, total_tokens = 0.0, 0
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8
                               else torch.float16) if device.type == "cuda" else torch.autocast("cpu", enabled=False))
    for first in range(0, n_windows, batch_size):
        starts = range(first * t, min(first + batch_size, n_windows) * t, t)
        rows = np.stack([tokens[s:s + t + 1] for s in starts]).astype(np.int64)
        both = torch.from_numpy(rows).to(device)
        x, y = both[:, :-1], both[:, 1:]
        with autocast:
            scores = model(x)
        loss = F.cross_entropy(scores.float().reshape(-1, scores.shape[-1]), y.reshape(-1), reduction="sum")
        total_loss += loss.item()
        total_tokens += y.numel()
    return total_loss / total_tokens, total_tokens


def unigram_loss(train_path: Path, val_path: Path, vocab_size: int, chunk: int = 50_000_000) -> float:
    """The loss of a model that ignores the context and always predicts how often each token
    appears in the training data (add-one smoothing, so no token has probability zero)."""
    train = np.memmap(train_path, dtype=np.uint16, mode="r")
    counts = np.ones(vocab_size, dtype=np.int64)
    for start in range(0, len(train), chunk):
        counts += np.bincount(train[start:start + chunk], minlength=vocab_size)
    log_probs = np.log(counts / counts.sum())
    val = np.memmap(val_path, dtype=np.uint16, mode="r")
    return float(-log_probs[val[1:]].mean())


def sample_review(model: MiniGPT, tok, end_id: int, max_new: int, seed: int = 11) -> list[dict]:
    stories = []
    for i, prompt in enumerate(REVIEW_PROMPTS):
        gen = torch.Generator().manual_seed(seed + i)
        ids, ended = generate(model, tok.encode(prompt), max_new, end_id=end_id, generator=gen, **REVIEW_SETTINGS)
        text = tok.decode(ids)
        stories.append({"prompt": prompt, "text": text, "ended": ended, "words": len(text.split()),
                        "repeats": repeated_share(text)})
    return stories


def review_form(preset: Preset, stories: list[dict]) -> str:
    out = [f"# MiniGPT sample review ({preset.name})", "",
           f"Settings: temperature {REVIEW_SETTINGS['temperature']}, top-k {REVIEW_SETTINGS['top_k']}, "
           f"top-p {REVIEW_SETTINGS['top_p']}, fixed seeds. Read each story, then give each question "
           "a mark: 2 = yes, 1 = partly, 0 = no.", ""]
    for i, s in enumerate(stories, 1):
        out += [f"## Story {i}", "", f"> {s['text']}".replace("\n", "\n> "), "",
                f"Automatic checks: {s['words']} words, "
                f"{'ended by itself' if s['ended'] else 'stopped at the token limit'}, "
                f"{100 * s['repeats']:.0f}% repeated word triples.", "",
                "| Question | Mark (0, 1, 2) |", "|---|---|",
                "| Is every sentence correct English? | |",
                "| Does it continue the prompt (same people, same problem)? | |",
                "| Do the events follow each other, with no sudden jumps? | |",
                "| Does it reach an ending? | |", ""]
    out += ["## Total", "", "Add up the marks (40 is the most). Write down what goes wrong most often: "
            "that is what to fix with more data, more training or a bigger model.", ""]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ep 9: evaluate MiniGPT")
    parser.add_argument("--preset", default=ACTIVE_PRESET, choices=sorted(PRESETS))
    parser.add_argument("--checkpoint", type=Path, default=None, help="default: checkpoints/<preset>/best.pt")
    parser.add_argument("--max-batches", type=int, default=None, help="use only part of the validation set")
    args = parser.parse_args()
    preset = get_preset(args.preset)
    device = pick_device()
    checkpoint = args.checkpoint or CHECKPOINT_DIR / preset.name / "best.pt"
    model, state = model_from_checkpoint(checkpoint, device, preset.processed_dir)
    meta = load_meta(preset)
    tok = load_tokenizer(preset)
    folder = preset.processed_dir

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(line: str = "") -> None:
        print(line, flush=True)
        lines.append(line)

    log(f"Ep 9: evaluating MiniGPT (preset: {preset.name})")
    log(f"   checkpoint: {checkpoint.name}, saved at step {state['step']:,}   device: {device}\n")

    log("1. Loss and perplexity on the whole validation set")
    t0 = time.time()
    val_loss, n_tokens = validation_loss(model, folder / "val.bin", max_batches=args.max_batches)
    log(f"   MiniGPT:         loss {val_loss:.4f}   perplexity {math.exp(val_loss):8.2f}   "
        f"({n_tokens:,} predictions, {time.time() - t0:.1f} s)")
    uni = unigram_loss(folder / "train.bin", folder / "val.bin", meta["vocab_size"])
    log(f"   unigram model:   loss {uni:.4f}   perplexity {math.exp(uni):8.2f}   "
        f"(knows only how often each token appears)")
    even = math.log(meta["vocab_size"])
    log(f"   even guess:      loss {even:.4f}   perplexity {meta['vocab_size']:8,}   "
        f"(every token equally likely)")
    log(f"   perplexity {math.exp(val_loss):.2f} means: at each step the model is about as unsure as "
        f"if it had to pick evenly between {math.exp(val_loss):.1f} tokens.")
    log("   (each window starts with no context, so its first tokens are hard; the number is a little "
        "worse than the model's best)")

    log("\n2. Sample review: five fixed prompts")
    max_new = 80 if preset.name == "sample" else 250
    stories = sample_review(model, tok, meta["end_id"], max_new)
    for i, s in enumerate(stories, 1):
        log(f"\n--- story {i} ---")
        log(s["text"])
        log(f"   [{s['words']} words; {'ended by itself' if s['ended'] else 'stopped at the token limit'}; "
            f"repeated word triples: {100 * s['repeats']:.0f}%]")
    ended = sum(s["ended"] for s in stories)
    log(f"\n   ended by itself: {ended} of {len(stories)}   average length: "
        f"{sum(s['words'] for s in stories) / len(stories):.0f} words   average repeated triples: "
        f"{100 * sum(s['repeats'] for s in stories) / len(stories):.0f}%")

    form = OUTPUT_DIR / f"sample_review_{preset.name}.md"
    form.write_text(review_form(preset, stories), encoding="utf-8")
    report = OUTPUT_DIR / f"evaluate_{preset.name}.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport saved to outputs/{report.name}; review form: outputs/{form.name}")


if __name__ == "__main__":
    main()
