"""
Ep 9: train MiniGPT.

Run it from VS Code, PyCharm or a terminal (after prepare_data.py):
    python train.py --preset sample       # about a minute on any laptop, no GPU needed
    python train.py                       # MiniGPT-S on TinyStories: needs a GPU (see the Colab notebook)
    python train.py --resume              # carry on from the last checkpoint after a stop

What happens in every step, in the order of the video:
  1. Learning rate   warmup (a straight climb), then a cosine curve down to min_lr
  2. One batch       x and y from data.py, y is x moved one token on
  3. Forward         under autocast: bf16 or fp16 on a GPU (mixed precision), fp32 on a CPU
  4. Backward        with a GradScaler for fp16, so tiny gradients do not round to zero
  5. Clip            if all gradients together are longer than grad_clip, scale them down
  6. Update          AdamW, then clear the gradients
Every eval_every steps: measure train and validation loss, save checkpoints/<preset>/last.pt,
and best.pt when the validation loss is the lowest so far.

Results go to outputs/: train_<preset>.txt (the log), train_history_<preset>.csv (the numbers)
and loss_curves_<preset>.png (the plot).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from config import ACTIVE_PRESET, CHECKPOINT_DIR, OUTPUT_DIR, PRESETS, GPTConfig, Preset, TrainSettings, get_preset
from data import TokenBatcher, load_meta, make_batchers
from model import MiniGPT, count_parameters


# ---------------------------------------------------------------------------
# 1. The learning-rate schedule
# ---------------------------------------------------------------------------
def lr_at(step: int, s: TrainSettings) -> float:
    """Warmup: climb in a straight line from almost 0 to learning_rate.
    Then a cosine curve: fall smoothly from learning_rate to min_lr at max_steps."""
    if step < s.warmup_steps:
        return s.learning_rate * (step + 1) / s.warmup_steps
    if step >= s.max_steps:
        return s.min_lr
    progress = (step - s.warmup_steps) / max(1, s.max_steps - s.warmup_steps)   # 0 -> 1
    return s.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (s.learning_rate - s.min_lr)


# ---------------------------------------------------------------------------
# 2. The optimizer: weight decay on matrices only
# ---------------------------------------------------------------------------
def make_optimizer(model: MiniGPT, s: TrainSettings) -> torch.optim.AdamW:
    """Weight decay pulls weights a little towards zero at every step. That helps big weight
    matrices and embeddings, but it would only hurt biases and LayerNorm, so they get none."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": s.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=s.learning_rate, betas=(s.beta1, s.beta2))


# ---------------------------------------------------------------------------
# 3. Mixed precision: which number format the forward pass uses
# ---------------------------------------------------------------------------
def precision_for(device: torch.device, choice: str) -> tuple[torch.dtype | None, bool]:
    """Returns (autocast dtype or None, use a GradScaler).
    bf16 has the same range as fp32, so it needs no scaler; it needs a newer GPU (Ampere or later).
    fp16 works on older GPUs such as the T4, but small gradients can round to zero, so it uses a scaler."""
    if device.type != "cuda" or choice == "off":
        return None, False
    if choice == "auto":
        choice = "bf16" if torch.cuda.get_device_capability(device)[0] >= 8 else "fp16"
    if choice == "bf16":
        return torch.bfloat16, False
    if choice == "fp16":
        return torch.float16, True
    raise ValueError(f"mixed_precision must be auto, bf16, fp16 or off, not {choice!r}")


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 4. Measuring the loss (no learning, no dropout)
# ---------------------------------------------------------------------------
@torch.no_grad()
def estimate_loss(model: MiniGPT, batchers: dict, n_batches: int, autocast, seed: int = 0) -> dict[str, float]:
    """The average loss over n_batches batches from each split.
    model.eval() switches dropout off; torch.no_grad() keeps no history for backward.
    Each split starts from the same seed every time, so every evaluation measures the SAME
    batches: the curve then shows the model changing, not the batches changing."""
    model.eval()
    result = {}
    for i, (name, batcher) in enumerate(batchers.items()):
        batcher.generator.manual_seed(seed + i)
        total = 0.0
        for _ in range(n_batches):
            x, y = batcher.get_batch()
            with autocast():
                _, loss = model(x, y)
            total += loss.item()
        result[name] = total / n_batches
    model.train()
    return result


# ---------------------------------------------------------------------------
# 5. Checkpoints: everything needed to carry on exactly where we stopped
# ---------------------------------------------------------------------------
def tokenizer_fingerprint(processed_dir: Path) -> str:
    """A short ID of tokenizer.json. A model only makes sense with the tokenizer it was trained with."""
    return hashlib.sha256((Path(processed_dir) / "tokenizer.json").read_bytes()).hexdigest()[:12]


def save_checkpoint(path: Path, state: dict) -> None:
    """Write to a temporary file first, then rename it. If the session dies while saving,
    the old checkpoint is still whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Train first:  python train.py")
    return torch.load(path, map_location=device, weights_only=False)


def model_from_checkpoint(path: Path, device: torch.device | str = "cpu",
                          processed_dir: Path | None = None) -> tuple[MiniGPT, dict]:
    """Rebuild the model from a checkpoint. If processed_dir is given, check that its tokenizer
    is the one the model was trained with."""
    state = load_checkpoint(path, device)
    if processed_dir is not None:
        now = tokenizer_fingerprint(processed_dir)
        if now != state["tokenizer"]:
            raise ValueError(f"{path.name} was trained with tokenizer {state['tokenizer']}, but "
                             f"{Path(processed_dir).name}/tokenizer.json is {now}. Train again after "
                             f"prepare_data.py, or use the tokenizer that came with the model.")
    model = MiniGPT(GPTConfig(**state["config"])).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state


# ---------------------------------------------------------------------------
# 6. The training loop
# ---------------------------------------------------------------------------
def train(preset: Preset, processed_dir: Path | None = None, checkpoint_dir: Path | None = None,
          resume: bool = False, max_steps: int | None = None, stop_after: int | None = None,
          device: torch.device | None = None, log=print) -> dict:
    s = preset.train
    if max_steps is not None:
        s = TrainSettings(**{**asdict(s), "max_steps": max_steps})
    device = device or pick_device()
    processed_dir = Path(processed_dir or preset.processed_dir)
    checkpoint_dir = Path(checkpoint_dir or CHECKPOINT_DIR / preset.name)
    meta = load_meta(preset, processed_dir)
    amp_dtype, use_scaler = precision_for(device, s.mixed_precision)

    torch.manual_seed(preset.seed)
    model = MiniGPT(preset.model).to(device)
    optimizer = make_optimizer(model, s)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    train_batches, val_batches = make_batchers(preset, device=device, processed_dir=processed_dir)
    # Evaluation gets its own reader of train.bin, so measuring never changes the training batches.
    eval_batches = {"train": TokenBatcher(processed_dir / "train.bin", preset.model.context_length,
                                          preset.batch_size, device),
                    "val": val_batches}

    def autocast():
        return torch.autocast("cuda", dtype=amp_dtype) if amp_dtype else nullcontext()

    start_step, best_val, history = 0, float("inf"), []
    if resume:
        state = load_checkpoint(checkpoint_dir / "last.pt", device)
        if state["tokenizer"] != tokenizer_fingerprint(processed_dir):
            raise ValueError("this checkpoint was trained with another tokenizer; run without --resume")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_step, best_val, history = state["step"], state["best_val"], state["history"]
        # The random number generators too, so the next batches and dropout are the ones an
        # unbroken run would have used.
        torch.set_rng_state(state["rng"]["torch"])
        if device.type == "cuda" and state["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state(state["rng"]["cuda"], device)
        train_batches.generator.set_state(state["rng"]["train_batches"])

    params = count_parameters(model)["total"]
    tokens_per_step = preset.batch_size * preset.model.context_length
    log(f"Ep 9: training MiniGPT (preset: {preset.name})\n")
    log(f"   model: {params:,} parameters   device: {device}"
        f"{' (' + torch.cuda.get_device_name(device) + ')' if device.type == 'cuda' else ''}"
        f"   precision: {str(amp_dtype).replace('torch.', '') if amp_dtype else 'fp32'}"
        f"{' + GradScaler' if use_scaler else ''}")
    log(f"   data: {meta['train']['tokens']:,} training tokens, {meta['val']['tokens']:,} validation tokens")
    log(f"   each step: {preset.batch_size} x {preset.model.context_length} = {tokens_per_step:,} tokens; "
        f"{s.max_steps:,} steps = {s.max_steps * tokens_per_step:,} tokens "
        f"({s.max_steps * tokens_per_step / meta['train']['tokens']:.2f} passes over the training data)")
    log(f"   learning rate: warmup {s.warmup_steps} steps to {s.learning_rate:g}, cosine down to {s.min_lr:g}; "
        f"weight decay {s.weight_decay}; clip at {s.grad_clip}")
    if resume:
        log(f"   RESUMED from {checkpoint_dir.name}/last.pt at step {start_step:,} "
            f"(best validation loss so far {best_val:.4f})")
    log(f"\n{'step':>7} {'loss':>8} {'lr':>10} {'grad norm':>10} {'ms/step':>8} {'tokens/s':>10}")

    model.train()
    window_start, window_steps, window_loss = time.time(), 0, 0.0
    run_start, last_step = time.time(), start_step
    stopped_early = False
    for step in range(start_step, s.max_steps):
        # 1. learning rate for this step
        lr = lr_at(step, s)
        for group in optimizer.param_groups:
            group["lr"] = lr
        # 2-3. one batch, forward pass
        x, y = train_batches.get_batch()
        with autocast():
            _, loss = model(x, y)
        if not torch.isfinite(loss):
            log(f"\nSTOP: the loss became {loss.item()} at step {step}. The learning rate is probably too "
                f"high, or fp16 overflowed. Lower learning_rate or use --resume from the last good checkpoint.")
            stopped_early = True
            break
        # 4. backward (the scaler multiplies the loss first when fp16 needs it)
        scaler.scale(loss).backward()
        # 5. clip: undo the scaling first, so the clip sees the real gradient sizes
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), s.grad_clip)
        # 6. update, then clear the gradients for the next step
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        window_loss += loss.item()
        window_steps += 1
        done = step + 1
        last_step = done
        if done % s.log_every == 0 or done == s.max_steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = 1000 * (time.time() - window_start) / window_steps
            log(f"{done:>7,} {window_loss / window_steps:>8.4f} {lr:>10.2e} {grad_norm.item():>10.3f} "
                f"{ms:>8.1f} {tokens_per_step / (ms / 1000):>10,.0f}")
            if done == s.log_every and not resume:
                total = s.max_steps * ms / 1000
                when = f"{total / 60:.0f} minutes" if total >= 120 else f"{total:.0f} seconds"
                log(f"        (at this speed all {s.max_steps:,} steps take about {when}, not counting evaluations)")
            window_start, window_steps, window_loss = time.time(), 0, 0.0

        if done % s.eval_every == 0 or done == s.max_steps or done == stop_after:
            losses = estimate_loss(model, eval_batches, s.eval_batches, autocast, seed=preset.seed + 100)
            is_best = losses["val"] < best_val
            best_val = min(best_val, losses["val"])
            history.append({"step": done, "lr": lr, "train_loss": losses["train"], "val_loss": losses["val"],
                            "minutes": (time.time() - run_start) / 60})
            log(f"   eval at step {done:,}: train loss {losses['train']:.4f}   val loss {losses['val']:.4f}"
                f"   perplexity {math.exp(losses['val']):.2f}{'   (best so far, saved best.pt)' if is_best else ''}")
            state = {
                "step": done, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "best_val": best_val, "history": history,
                "config": asdict(preset.model), "preset": preset.name,
                "tokenizer": tokenizer_fingerprint(processed_dir),
                "rng": {"torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                        "train_batches": train_batches.generator.get_state()},
            }
            save_checkpoint(checkpoint_dir / "last.pt", state)
            if is_best:
                save_checkpoint(checkpoint_dir / "best.pt",
                                {k: state[k] for k in ("step", "model", "config", "preset", "tokenizer",
                                                       "best_val", "history")})
            window_start = time.time()     # do not count the evaluation in the speed
        if stop_after is not None and done >= stop_after and done < s.max_steps:
            log(f"\nStopped after step {done:,} as asked (--stop-after). Carry on with:  python train.py --resume")
            stopped_early = True
            break

    minutes = (time.time() - run_start) / 60
    log(f"\nTraining time this run: {minutes:.1f} minutes ({last_step - start_step:,} steps)")
    if history:
        first, last = history[0], history[-1]
        best = min(history, key=lambda h: h["val_loss"])
        log(f"   first eval (step {first['step']:,}): train {first['train_loss']:.4f}, val {first['val_loss']:.4f}")
        log(f"   last eval  (step {last['step']:,}): train {last['train_loss']:.4f}, val {last['val_loss']:.4f}, "
            f"gap {last['val_loss'] - last['train_loss']:+.4f}")
        log(f"   best val loss {best['val_loss']:.4f} at step {best['step']:,} (perplexity {math.exp(best['val_loss']):.2f})"
            f"  -> {checkpoint_dir.name}/best.pt")
    return {"history": history, "best_val": best_val, "steps": last_step, "stopped_early": stopped_early,
            "model": model, "checkpoint_dir": checkpoint_dir, "minutes": minutes, "settings": s}


# ---------------------------------------------------------------------------
# 7. Reading the run: the loss curves
# ---------------------------------------------------------------------------
def save_history(history: list[dict], csv_path: Path, png_path: Path, title: str,
                 settings: TrainSettings) -> None:
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "lr", "train_loss", "val_loss", "minutes"])
        writer.writeheader()
        writer.writerows(history)
    import matplotlib
    matplotlib.use("Agg")                  # draw to a file, no window needed
    import matplotlib.pyplot as plt
    steps = [h["step"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(steps, [h["train_loss"] for h in history], marker="o", markersize=3, label="training loss")
    ax1.plot(steps, [h["val_loss"] for h in history], marker="o", markersize=3, label="validation loss")
    ax1.set_xlabel("step")
    ax1.set_ylabel("loss (cross-entropy)")
    ax1.set_title(title)
    ax1.grid(alpha=0.3)
    ax1.legend()
    every_step = range(settings.max_steps)
    ax2.plot(list(every_step), [lr_at(step, settings) for step in every_step], color="tab:green")
    ax2.set_xlabel("step")
    ax2.set_ylabel("learning rate")
    ax2.set_title("learning rate: warmup, then cosine")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ep 9: train MiniGPT")
    parser.add_argument("--preset", default=ACTIVE_PRESET, choices=sorted(PRESETS))
    parser.add_argument("--resume", action="store_true", help="carry on from checkpoints/<preset>/last.pt")
    parser.add_argument("--max-steps", type=int, default=None, help="change the number of steps")
    parser.add_argument("--stop-after", type=int, default=None, help="stop after this step (to try --resume)")
    parser.add_argument("--checkpoint-dir", type=Path, default=None,
                        help="where to keep checkpoints (on Colab: a Google Drive folder)")
    args = parser.parse_args()
    preset = get_preset(args.preset)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = OUTPUT_DIR / f"train_{preset.name}.txt"
    mode = "a" if args.resume and report.exists() else "w"
    with open(report, mode, encoding="utf-8") as out:
        if mode == "a":
            out.write("\n" + "=" * 70 + "\n")

        def log(line: str = "") -> None:
            print(line, flush=True)
            out.write(line + "\n")
            out.flush()

        result = train(preset, checkpoint_dir=args.checkpoint_dir, resume=args.resume,
                       max_steps=args.max_steps, stop_after=args.stop_after, log=log)
        if result["history"]:
            save_history(result["history"], OUTPUT_DIR / f"train_history_{preset.name}.csv",
                         OUTPUT_DIR / f"loss_curves_{preset.name}.png", f"MiniGPT training ({preset.name})",
                         result["settings"])
            log(f"\nSaved outputs/{report.name}, outputs/train_history_{preset.name}.csv "
                f"and outputs/loss_curves_{preset.name}.png")


if __name__ == "__main__":
    main()
