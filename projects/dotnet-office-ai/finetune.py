"""
Ep 13: fine-tune Qwen3-4B-Instruct on our own dataset with LoRA and QLoRA, using Hugging Face PEFT and TRL.

What it does, step by step:
  1. read the Ep 12 training files (token ids + labels with -100 on the prompt)
  2. load the base model in 4 bits (QLoRA): about 2.5 GB of weights instead of 8 GB
  3. add LoRA adapters with PEFT and count the trainable parameters (under 1% of the model)
  4. measure the eval loss on our validation split BEFORE training
  5. train with TRL's SFTTrainer: loss every few steps, eval loss on the validation split
  6. save only the adapter (megabytes, not gigabytes) and draw the loss curves
  7. a first look: the same two questions answered with the adapter switched off and on

Hardware: Colab (a T4 with 16 GB is enough for QLoRA at 1,024 tokens). About 20 to 30 minutes on a T4.
Run:      python data/build_dataset.py && python prepare_sft.py     (Ep 12, if data/processed/ is empty)
          python finetune.py                                          (QLoRA on a GPU, adapter name v1)
          python finetune.py --name v2                                (after fixing the data: a second run)
Writes:   adapters/<name>/                 the LoRA adapter (adapter_model.safetensors + adapter_config.json)
          outputs/finetune_<name>.txt      the report
          outputs/finetune_<name>_log.json every logged loss and eval loss
          outputs/finetune_<name>_loss.png the loss curves
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

import config
from hf_inference import build_messages, chat

# Two questions for a first look after training. They are NOT in the 50 held-out test questions.
FIRST_LOOK = [
    "In one sentence, what is ASP.NET Core?",
    "Explain the difference between a process and a thread to a junior developer.",
]


# ---------------------------------------------------------------------------------------------
# 1. The training data from Ep 12
# ---------------------------------------------------------------------------------------------
def load_sft(path: Path):
    """Load sft_train.jsonl or sft_valid.jsonl. We keep only what the trainer needs: the token ids and the
    labels (-100 on every prompt token). TRL sees the input_ids column and uses our labels as they are."""
    from datasets import load_dataset

    if not path.exists():
        raise SystemExit(f"{path} is missing. Run  python data/build_dataset.py  and  python prepare_sft.py  first.")
    ds = load_dataset("json", data_files=str(path), split="train")
    return ds.select_columns(["input_ids", "labels"])


def data_summary(ds) -> dict:
    lengths = [len(x) for x in ds["input_ids"]]
    trained = sum(sum(1 for t in lab if t != config.IGNORE_INDEX) for lab in ds["labels"])
    return {"examples": len(lengths), "tokens": sum(lengths), "trained_tokens": trained, "longest": max(lengths)}


# ---------------------------------------------------------------------------------------------
# 2. The base model, in 4 bits on a GPU (QLoRA)
# ---------------------------------------------------------------------------------------------
def pick_mode(requested: str = "auto") -> str:
    """qlora = 4-bit base + LoRA (any NVIDIA GPU, our T4 plan). lora = 16-bit base + LoRA (needs about 24 GB).
    cpu = 32-bit, only for the tiny test model."""
    if requested != "auto":
        return requested
    return "qlora" if torch.cuda.is_available() else "cpu"


def half_dtype() -> torch.dtype:
    """bf16 on Ampere or newer (compute capability 8+). The T4 is 7.5, so it uses fp16."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def load_base(model_id: str, mode: str):
    """Load the tokenizer and the frozen base model. Returns (tokenizer, model, seconds)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    start = time.perf_counter()
    if mode == "qlora":
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(
            load_in_4bit=True,                   # store each weight in 4 bits
            bnb_4bit_quant_type="nf4",           # NormalFloat4: 16 levels placed for bell-shaped weights (Ep 10)
            bnb_4bit_use_double_quant=True,      # also store the scale of every block in 8 bits: saves ~0.4 bit/weight
            bnb_4bit_compute_dtype=half_dtype(), # weights are unpacked to 16 bits for each matrix multiply
        )
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quant, device_map={"": 0},
                                                     dtype=half_dtype())
    elif mode == "lora":
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=half_dtype(), device_map={"": 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    return tokenizer, model, time.perf_counter() - start


def gpu_gb() -> float:
    return torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0


# ---------------------------------------------------------------------------------------------
# 3. LoRA adapters with PEFT
# ---------------------------------------------------------------------------------------------
def add_lora(model, mode: str, lora: config.LoraSettings = config.LORA):
    """Freeze the base model and add LoRA matrices A and B to every target layer."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if mode == "qlora":
        # Keeps the small non-quantized parts (norms) in fp32 for stable training,
        # and turns on gradient checkpointing: recompute activations instead of storing them all.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_config = LoraConfig(
        r=lora.r,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        target_modules=list(lora.target_modules),
        bias="none",              # do not train any bias
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, peft_config), peft_config


def count_parameters(model) -> tuple[int, int]:
    """(trainable, total). A 4-bit weight is packed two per byte, so bitsandbytes reports half the count:
    we count the real number of weights from each 4-bit tensor's original shape."""
    trainable = total = 0
    for p in model.parameters():
        n = p.numel()
        quant_state = getattr(p, "quant_state", None)
        if quant_state is not None and getattr(quant_state, "shape", None) is not None:
            n = math.prod(quant_state.shape)
        total += n
        if p.requires_grad:
            trainable += n
    return trainable, total


def lora_shapes(model, layer_name: str = "q_proj") -> str:
    """The shapes of A and B in the first target layer, for the report."""
    for name, module in model.named_modules():
        if name.endswith(layer_name) and hasattr(module, "lora_A"):
            a = module.lora_A["default"].weight
            b = module.lora_B["default"].weight
            return (f"{layer_name}: base weight {module.base_layer.out_features} x {module.base_layer.in_features} "
                    f"(frozen), A {tuple(a.shape)}, B {tuple(b.shape)}")
    return ""


# ---------------------------------------------------------------------------------------------
# 4 and 5. Train with TRL
# ---------------------------------------------------------------------------------------------
def make_trainer(model, tokenizer, train_ds, valid_ds, out_dir: Path, mode: str,
                 train: config.TrainSettings = config.TRAIN, max_steps: int = -1):
    from trl import SFTConfig, SFTTrainer

    on_gpu = mode != "cpu"
    half = half_dtype()
    args = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=train.epochs,
        max_steps=max_steps,
        per_device_train_batch_size=train.batch_size,
        per_device_eval_batch_size=train.batch_size,
        gradient_accumulation_steps=train.grad_accum,
        learning_rate=train.learning_rate,
        lr_scheduler_type=train.scheduler,
        warmup_steps=train.warmup_steps,
        weight_decay=train.weight_decay,
        max_grad_norm=train.max_grad_norm,
        optim="paged_adamw_8bit" if mode == "qlora" else "adamw_torch",   # 8-bit optimizer states on the GPU
        fp16=on_gpu and half == torch.float16,
        bf16=on_gpu and half == torch.bfloat16,
        activation_checkpointing=on_gpu,      # also called gradient checkpointing: recompute, do not store
        activation_checkpointing_kwargs={"use_reentrant": False},
        max_length=config.SFT_MAX_TOKENS,      # Ep 12 already dropped longer examples, so nothing is cut
        logging_steps=train.logging_steps,
        eval_strategy="steps",
        eval_steps=train.eval_steps,
        save_strategy="no",                   # we save the adapter ourselves at the end
        report_to="none",
        seed=train.seed,
        data_seed=train.seed,
        dataloader_pin_memory=on_gpu,
        use_cpu=not on_gpu,
    )
    return SFTTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=valid_ds,
                      processing_class=tokenizer)


def loss_history(log_history: list[dict]) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Split the trainer's log into (step, training loss) and (step, eval loss)."""
    train = [(h["step"], h["loss"]) for h in log_history if "loss" in h]
    evals = [(h["step"], h["eval_loss"]) for h in log_history if "eval_loss" in h]
    return train, evals


def plot_losses(train: list, evals: list, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    if train:
        ax.plot(*zip(*train), label="training loss (answers only)", color="#3b82f6")
    if evals:
        ax.plot(*zip(*evals), "o-", label="eval loss (validation split)", color="#f59e0b")
    ax.set_xlabel("step (16 examples per step)")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 6. Save only the adapter
# ---------------------------------------------------------------------------------------------
def save_adapter(model, folder: Path) -> list[tuple[str, int]]:
    """save_pretrained on a PEFT model writes ONLY the LoRA weights and their config, not the base model."""
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder)
    return sorted((p.name, p.stat().st_size) for p in folder.iterdir() if p.is_file())


def mb(n_bytes: int) -> str:
    return f"{n_bytes / 1e6:.1f} MB"


# ---------------------------------------------------------------------------------------------
# 7. First look: adapter off vs on, same model in memory
# ---------------------------------------------------------------------------------------------
def first_look(model, tokenizer, questions: list[str], max_new_tokens: int) -> list[dict]:
    model.eval()
    model.config.use_cache = True     # training switched the cache off (gradient checkpointing)
    settings = config.GenerationSettings(max_new_tokens=max_new_tokens, do_sample=False)
    rows = []
    for q in questions:
        with model.disable_adapter():                 # the base model: LoRA switched off
            before = chat(tokenizer, model, build_messages(q), settings)
        after = chat(tokenizer, model, build_messages(q), settings)   # LoRA switched on
        rows.append({"question": q, "before": before.text, "after": after.text,
                     "before_words": len(before.text.split()), "after_words": len(after.text.split())})
    return rows


# ---------------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the base model with LoRA / QLoRA (PEFT + TRL).")
    parser.add_argument("--model", default=config.MODEL_ID, help="Hub id or local folder")
    parser.add_argument("--name", default="v1", help="adapter name: adapters/<name>/")
    parser.add_argument("--mode", default="auto", choices=["auto", "qlora", "lora", "cpu"])
    parser.add_argument("--data", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--epochs", type=float, default=config.TRAIN.epochs)
    parser.add_argument("--max-steps", type=int, default=-1, help="stop after N steps (a quick test)")
    parser.add_argument("--first-look-tokens", type=int, default=200)
    args = parser.parse_args()

    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    started = time.perf_counter()
    mode = pick_mode(args.mode)
    if mode == "cpu" and Path(args.model).name.lower().startswith("qwen3-4b"):
        raise SystemExit("Fine-tuning the 4B model needs an NVIDIA GPU. Use a Colab T4 runtime.")
    out_dir = config.ADAPTER_DIR / args.name
    train_settings = config.TrainSettings(**{**config.TRAIN.__dict__, "epochs": args.epochs})

    say(f"Ep 13: fine-tune {args.model} with {'QLoRA (4-bit base + LoRA)' if mode == 'qlora' else mode.upper()}"
        f", adapter '{args.name}'")
    say()

    say("1. Training data (from Ep 12)")
    train_ds, valid_ds = load_sft(args.data / "sft_train.jsonl"), load_sft(args.data / "sft_valid.jsonl")
    for title, ds in (("train", train_ds), ("validation", valid_ds)):
        s = data_summary(ds)
        say(f"   {title:10}: {s['examples']} examples, {s['tokens']:,} tokens, {s['trained_tokens']:,} answer tokens "
            f"trained on, longest {s['longest']}")
    say()

    say("2. Load the base model")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        say(f"   GPU: {props.name}, {props.total_memory / 1e9:.1f} GB, compute capability "
            f"{props.major}.{props.minor} -> {str(half_dtype()).replace('torch.', '')}")
    tokenizer, model, load_s = load_base(args.model, mode)
    say(f"   loaded in {load_s:.0f} s" + (f", GPU memory used by the 4-bit weights: {gpu_gb():.2f} GB"
                                          if mode == "qlora" else ""))
    say()

    say("3. Add LoRA adapters (PEFT)")
    model, peft_config = add_lora(model, mode)
    trainable, total = count_parameters(model)
    say(f"   rank r = {peft_config.r}, alpha = {peft_config.lora_alpha} (scale alpha / r = "
        f"{peft_config.lora_alpha / peft_config.r:g}), dropout = {peft_config.lora_dropout}")
    say(f"   target modules: {', '.join(sorted(peft_config.target_modules))}")
    shapes = lora_shapes(model)
    if shapes:
        say(f"   example layer -> {shapes}")
    say(f"   trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")
    say()

    t = train_settings
    steps_per_epoch = math.ceil(len(train_ds) / (t.batch_size * t.grad_accum))
    say("4. Before training")
    trainer = make_trainer(model, tokenizer, train_ds, valid_ds, out_dir, mode, train_settings, args.max_steps)
    eval_before = trainer.evaluate()["eval_loss"]
    say(f"   eval loss on the validation split, before any training: {eval_before:.4f} "
        f"(perplexity {math.exp(eval_before):.2f})")
    say()

    say(f"5. Train (TRL SFTTrainer): {t.epochs:g} epochs, {t.batch_size} x {t.grad_accum} = "
        f"{t.batch_size * t.grad_accum} examples per step, about {steps_per_epoch} steps per epoch, "
        f"learning rate {t.learning_rate:g} ({t.scheduler}, {t.warmup_steps} warmup steps)")
    train_start = time.perf_counter()
    result = trainer.train()
    train_s = time.perf_counter() - train_start
    train_curve, eval_curve = loss_history(trainer.state.log_history)
    eval_after = trainer.evaluate()["eval_loss"]
    eval_curve = [(0, eval_before)] + [p for p in eval_curve if p[0] != trainer.state.global_step]
    eval_curve.append((trainer.state.global_step, eval_after))
    for step, loss in train_curve:
        evals_here = [e for s, e in eval_curve if s == step]
        say(f"   step {step:3}: training loss {loss:.4f}" + (f"   eval loss {evals_here[0]:.4f}" if evals_here else ""))
    best_step, best_eval = min(eval_curve, key=lambda p: p[1])
    say(f"   steps: {trainer.state.global_step}, time: {train_s / 60:.1f} min, "
        f"average training loss: {result.training_loss:.4f}")
    say(f"   eval loss: {eval_before:.4f} before -> {eval_after:.4f} after (perplexity "
        f"{math.exp(eval_before):.2f} -> {math.exp(eval_after):.2f}); lowest {best_eval:.4f} at step {best_step}")
    if eval_after > best_eval + 0.02:
        say("   note: the eval loss went up again at the end: the adapter started to memorise the training answers")
    if torch.cuda.is_available():
        say(f"   peak GPU memory during training: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    say()

    say("6. Save the adapter")
    files = save_adapter(model, out_dir)
    adapter_bytes = sum(size for _, size in files)
    for name, size in files:
        say(f"   {out_dir.name}/{name:28} {mb(size):>10}")
    say(f"   total {mb(adapter_bytes)}; the base model in 16 bits is about {total * 2 / 1e9:.1f} GB "
        f"({total * 2 / adapter_bytes:.0f} times bigger)")
    say()

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.OUTPUT_DIR / f"finetune_{args.name}_log.json"
    plot_path = config.OUTPUT_DIR / f"finetune_{args.name}_loss.png"
    plot_losses(train_curve, eval_curve, plot_path, f"Ep 13: LoRA fine-tune '{args.name}' on {len(train_ds)} examples")

    say(f"7. First look: adapter off (base) vs on (fine-tuned), greedy, max {args.first_look_tokens} new tokens")
    looks = first_look(model, tokenizer, FIRST_LOOK, args.first_look_tokens)
    for row in looks:
        say(f"   Q: {row['question']}")
        say(f"   BEFORE ({row['before_words']} words):")
        for r in row["before"].splitlines():
            say("     | " + r)
        say(f"   AFTER ({row['after_words']} words):")
        for r in row["after"].splitlines():
            say("     | " + r)
        say()

    summary = {
        "run": {"name": args.name, "model_id": args.model, "mode": mode,
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
                "precision": str(half_dtype()).replace("torch.", "") if mode != "cpu" else "fp32"},
        "lora": {"r": peft_config.r, "alpha": peft_config.lora_alpha, "dropout": peft_config.lora_dropout,
                 "target_modules": sorted(peft_config.target_modules)},
        "train_settings": train_settings.__dict__,
        "trainable_parameters": trainable, "total_parameters": total,
        "steps": trainer.state.global_step, "train_minutes": train_s / 60,
        "eval_loss_before": eval_before, "eval_loss_after": eval_after,
        "best_eval_loss": best_eval, "best_eval_step": best_step, "average_training_loss": result.training_loss,
        "adapter_bytes": adapter_bytes,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0,
        "train_curve": train_curve, "eval_curve": eval_curve, "first_look": looks,
    }
    log_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = config.OUTPUT_DIR / f"finetune_{args.name}.txt"
    say(f"Total time: {(time.perf_counter() - started) / 60:.1f} min")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for path in (out_dir, report, log_path, plot_path):
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
