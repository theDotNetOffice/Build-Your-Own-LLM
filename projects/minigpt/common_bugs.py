"""
Ep 9: six common training bugs, each one made on purpose so you can see its symptom.

Every demo uses the small sample preset and a short run on the CPU, so the whole file takes
well under a minute. For each bug: the mistake, what you see, and the fix.

    python common_bugs.py

The report is printed and also saved in outputs/common_bugs.txt.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from config import OUTPUT_DIR, get_preset
from data import TokenBatcher, load_meta, load_tokenizer
from generate import generate
from model import MiniGPT
from tokenizer import BPETokenizer

PRESET = get_preset("sample")
STEPS = 150


def batchers() -> tuple[TokenBatcher, TokenBatcher]:
    folder = PRESET.processed_dir
    ctx, bs = PRESET.model.context_length, PRESET.batch_size
    return (TokenBatcher(folder / "train.bin", ctx, bs, seed=1),
            TokenBatcher(folder / "val.bin", ctx, bs, seed=2))


@torch.no_grad()
def val_loss(model: MiniGPT, n: int = 20) -> float:
    """The CORRECT measurement: eval mode, no gradients, targets moved one token on, fixed batches."""
    model.eval()
    _, val = batchers()
    total = sum(model(*val.get_batch())[1].item() for _ in range(n)) / n
    model.train()
    return total


def short_run(lr: float = 3e-3, shift_targets: bool = True, zero_grad: bool = True,
              clip: bool = True, warmup: bool = True, steps: int = STEPS) -> tuple[MiniGPT, float]:
    """A small training run with switches for the mistakes. Returns the model and its last loss."""
    torch.manual_seed(0)
    model = MiniGPT(PRESET.model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    train, _ = batchers()
    loss = torch.tensor(float("nan"))
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr * min(1.0, (step + 1) / 20) if warmup else lr
        x, y = train.get_batch()
        if not shift_targets:
            y = x                                     # BUG 1: the answer is the input itself
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            return model, float("nan")
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if zero_grad:
            optimizer.zero_grad(set_to_none=True)     # BUG 2 is leaving this line out
    return model, loss.item()


def main() -> None:
    if not (PRESET.processed_dir / "meta.json").exists():
        raise SystemExit("Run first:  python prepare_data.py --preset sample")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(line: str = "") -> None:
        print(line, flush=True)
        lines.append(line)

    log(f"Ep 9: six common training bugs (sample preset, {STEPS} steps per run, CPU)\n")
    good, good_train = short_run()
    good_val = val_loss(good)
    log(f"The correct run: training loss {good_train:.3f}   validation loss {good_val:.3f}\n")

    log("Bug 1: targets not moved one token on (y = x)")
    bad, bad_train = short_run(shift_targets=False)
    log(f"   training loss {bad_train:.3f}  <- far too good: the model only copies the token it can already see")
    log(f"   real validation loss {val_loss(bad):.3f}  (the correct run: {good_val:.3f})")
    log("   fix: y is x moved one position to the right. A training loss near zero is a warning, not a win.\n")

    log("Bug 2: forgetting optimizer.zero_grad()")
    bad, bad_train = short_run(zero_grad=False)
    log(f"   training loss {bad_train:.3f}   validation loss {val_loss(bad):.3f}   (correct run: {good_val:.3f})")
    log("   PyTorch ADDS new gradients to the old ones, so every update also repeats all the earlier ones.")
    log("   fix: clear the gradients once per step, after optimizer.step().\n")

    log("Bug 3: learning rate 100 times too high, with no warmup and no clipping")
    bad, bad_train = short_run(lr=0.3, clip=False, warmup=False)
    shown = "nan (the run broke)" if math.isnan(bad_train) else f"{bad_train:.3f}"
    log(f"   training loss after {STEPS} steps: {shown}   (correct run: {good_train:.3f}; "
        f"an even guess is ln(512) = {math.log(512):.3f})")
    log("   one huge step throws the weights far away, and the run never recovers.")
    log("   fix: a sensible learning rate, warmup at the start, and gradient clipping.\n")

    log("Bug 4: measuring the loss in training mode (dropout still on)")
    _, val = batchers()
    x, y = val.get_batch()
    good.train()
    with torch.no_grad():
        a, b = good(x, y)[1].item(), good(x, y)[1].item()
    good.eval()
    with torch.no_grad():
        c, d = good(x, y)[1].item(), good(x, y)[1].item()
    good.train()
    log(f"   the same batch twice in train mode: {a:.4f} and {b:.4f}   <- the number changes")
    log(f"   the same batch twice in eval mode:  {c:.4f} and {d:.4f}   <- the same number")
    log("   fix: model.eval() and torch.no_grad() to measure, model.train() before training again.\n")

    log("Bug 5: generating past the context length")
    tok = load_tokenizer(PRESET)
    meta = load_meta(PRESET)
    long_prompt = tok.encode("Mia had a red ball. " * 20)
    log(f"   the prompt is {len(long_prompt)} tokens; the model's context is {PRESET.model.context_length}")
    try:
        with torch.no_grad():
            good(torch.tensor([long_prompt]))
        log("   no error?")
    except ValueError as err:
        log(f"   sending all of it: ValueError: {err}")
    ids, _ = generate(good, long_prompt, 5, temperature=0.0, end_id=meta["end_id"])
    log(f"   generate() feeds only the last {PRESET.model.context_length} tokens each step: "
        f"{len(ids) - len(long_prompt)} new tokens, no error")
    log("   fix: crop the input to the last context_length tokens before every forward pass.\n")

    log("Bug 6: decoding with a different tokenizer")
    other = BPETokenizer(list(tok.special_tokens))
    other.train((PRESET.processed_dir / "val_clean.txt").read_text(encoding="utf-8"),
                PRESET.model.vocab_size, log=lambda *a: None)
    gen = torch.Generator().manual_seed(3)
    ids, _ = generate(good, tok.encode("Once upon a time"), 25, temperature=0.8, end_id=meta["end_id"],
                      generator=gen)
    log(f"   the right tokenizer:  {tok.decode(ids)!r}")
    log(f"   another tokenizer with the same size ({other.vocab_size} tokens): {other.decode(ids)!r}")
    log("   no error at all, because the IDs still fit; the text is simply wrong.")
    log("   fix: keep the tokenizer with the model. train.py saves a fingerprint of tokenizer.json in")
    log("   every checkpoint, and generate.py and evaluate.py refuse a tokenizer that does not match.")

    report = OUTPUT_DIR / "common_bugs.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport saved to outputs/{report.name}")


if __name__ == "__main__":
    main()
