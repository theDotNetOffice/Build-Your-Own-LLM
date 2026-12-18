"""
Ep 8: the data pipeline that feeds MiniGPT during training.

prepare_data.py saved every token ID in data/processed/<preset>/train.bin and val.bin.
TokenBatcher reads those files and hands out batches:

    x: (batch_size, context_length)   windows of token IDs, each starting at a random place
    y: (batch_size, context_length)   the same windows moved one token to the right,
                                      so y[i, t] is the token that comes after x[i, t]

The files are opened with numpy.memmap: the operating system reads only the parts we use,
so a file bigger than your RAM still works.

Run it to look at one real batch:
    python data.py                    (after:  python prepare_data.py)
    python data.py --preset sample
The report is printed and also saved in outputs/data_<preset>.txt.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from config import OUTPUT_DIR, Preset, preset_from_command_line
from tokenizer import BPETokenizer


class TokenBatcher:
    """Random training windows from one long file of token IDs."""

    def __init__(self, bin_path: str | Path, context_length: int, batch_size: int,
                 device: str | torch.device = "cpu", seed: int | None = None):
        self.tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
        if len(self.tokens) <= context_length:
            raise ValueError(f"{bin_path} has only {len(self.tokens)} tokens; "
                             f"a window needs {context_length + 1}")
        self.context_length = context_length
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

    def __len__(self) -> int:
        return len(self.tokens)

    def windows_per_pass(self) -> int:
        """How many batches it takes to see about every token once."""
        return len(self.tokens) // (self.batch_size * self.context_length)

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.context_length
        starts = torch.randint(0, len(self.tokens) - t - 1, (self.batch_size,), generator=self.generator)
        # Read t + 1 tokens per window; x is the first t, y is the last t.
        rows = np.stack([self.tokens[s:s + t + 1] for s in starts.tolist()]).astype(np.int64)
        both = torch.from_numpy(rows)
        x, y = both[:, :-1], both[:, 1:]
        if self.device.type == "cuda":
            # Pinned memory lets the copy to the GPU run while the GPU is still busy.
            return (x.pin_memory().to(self.device, non_blocking=True),
                    y.pin_memory().to(self.device, non_blocking=True))
        return x.to(self.device), y.to(self.device)


def load_meta(preset: Preset, processed_dir: Path | None = None) -> dict:
    folder = Path(processed_dir or preset.processed_dir)
    meta_file = folder / "meta.json"
    if not meta_file.exists():
        raise FileNotFoundError(f"{meta_file} not found. Run first:  python prepare_data.py --preset {preset.name}")
    return json.loads(meta_file.read_text(encoding="utf-8"))


def load_tokenizer(preset: Preset, processed_dir: Path | None = None) -> BPETokenizer:
    return BPETokenizer.load(Path(processed_dir or preset.processed_dir) / "tokenizer.json")


def make_batchers(preset: Preset, device: str | torch.device = "cpu",
                  processed_dir: Path | None = None) -> tuple[TokenBatcher, TokenBatcher]:
    """The training and validation batchers for a preset, with the preset's sizes."""
    folder = Path(processed_dir or preset.processed_dir)
    meta = load_meta(preset, folder)
    if meta["vocab_size"] != preset.model.vocab_size:
        raise ValueError(f"the data was prepared with {meta['vocab_size']} tokens but the model expects "
                         f"{preset.model.vocab_size}; run prepare_data.py again")
    ctx, bs = preset.model.context_length, preset.batch_size
    return (TokenBatcher(folder / "train.bin", ctx, bs, device, seed=preset.seed),
            TokenBatcher(folder / "val.bin", ctx, bs, device, seed=preset.seed + 1))


def run(preset: Preset, processed_dir: Path | None = None, log=print) -> dict:
    meta = load_meta(preset, processed_dir)
    tok = load_tokenizer(preset, processed_dir)
    train, val = make_batchers(preset, processed_dir=processed_dir)

    log(f"Ep 8: the data pipeline (preset: {preset.name})\n")
    log("1. The token files")
    log(f"   train.bin: {len(train):,} tokens   val.bin: {len(val):,} tokens   (uint16, 2 bytes each)")
    log(f"   vocabulary: {meta['vocab_size']:,} tokens; <|end|> = {meta['end_id']} marks the end of each story")

    log(f"\n2. One batch: batch_size = {preset.batch_size}, context_length = {preset.model.context_length}")
    x, y = train.get_batch()
    log(f"   x: {tuple(x.shape)} {x.dtype}   y: {tuple(y.shape)} {y.dtype}")
    log(f"   y is x moved one token to the right: {torch.equal(x[:, 1:], y[:, :-1])}")
    log("   row 0, the first 8 positions: input token -> the token the model must predict")
    for t in range(8):
        log(f"      {tok.piece(int(x[0, t])):>12} -> {tok.piece(int(y[0, t]))}")
    log(f"   one window has {preset.model.context_length} positions, so one batch is "
        f"{preset.batch_size} x {preset.model.context_length} = {x.numel():,} next-token predictions")

    log("\n3. Row 0 as text")
    text = tok.decode(x[0].tolist()).replace("\n", "\\n")
    log(f"   {text[:300]}{'...' if len(text) > 300 else ''}")
    log("   (a window can start in the middle of a story and run into the next one; <|end|> sits between)")

    log("\n4. Checks")
    again = TokenBatcher(train.tokens.filename, preset.model.context_length, preset.batch_size, seed=preset.seed)
    log(f"   same seed gives the same first batch: {torch.equal(again.get_batch()[0], x)}")
    log(f"   every ID is smaller than the vocabulary: {int(x.max()) < meta['vocab_size']}")
    log(f"   batches to see about every training token once: {train.windows_per_pass():,}")
    log(f"   validation batches the same way: {val.windows_per_pass():,}")
    return {"train_tokens": len(train), "val_tokens": len(val), "x_shape": tuple(x.shape)}


def main() -> None:
    preset = preset_from_command_line("Ep 8: look at one batch from the data pipeline")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(line: str = "") -> None:
        print(line)
        lines.append(line)

    run(preset, log=log)
    report = OUTPUT_DIR / f"data_{preset.name}.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport saved to outputs/{report.name}")


if __name__ == "__main__":
    main()
