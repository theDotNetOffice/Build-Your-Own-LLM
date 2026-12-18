"""
Ep 10: LoRA, added by hand to our MiniGPT, and QLoRA on a 4-bit copy of it.

Run it from VS Code, PyCharm or a terminal:
    python lora_from_scratch.py               # about five minutes on a 4-core laptop CPU
(It prepares the sample data and trains the Ep 9 sample model first if they are missing.)
It always uses the sample preset, so every number comes from a real run on a CPU.
The report is printed and also saved in outputs/lora_from_scratch.txt.

The idea in one line: keep the big weight matrix W frozen, and learn a small change
    W + (alpha / r) x B @ A        A: r x in_features,  B: out_features x r
B starts at zero, so at step 0 the model is exactly the base model.

What the script does, in the order of the video:
  1. Count: trainable parameters with and without LoRA, for MiniGPT-S and for each rank
  2. The base model: the Ep 9 story model (trained here first if best.pt is missing)
  3. Before:   ask the base model questions in a chat format it has never seen
  4. LoRA:     freeze everything, wrap every Linear layer, train only A and B
               (plus the embedding rows of the few tokens the story model never saw)
  5. Full fine-tuning on the same data, to compare
  6. Merge:    fold B @ A into W, so the fine-tuned model is exactly as fast as before
  7. QLoRA:    the same LoRA, trained on a base model stored in 4 bits
  8. Repeat:   the three recipes from two more random starts, because one run can be lucky
"""

from __future__ import annotations

import copy
import io
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from config import CHECKPOINT_DIR, OUTPUT_DIR, SAMPLE_DIR, TrainSettings, get_preset
from data import load_meta, load_tokenizer
from evaluate import validation_loss
from generate import generate
from model import MiniGPT
from quantize import Linear4bit
from train import lr_at, model_from_checkpoint

# Which layers get LoRA: in every block, each head's query, key and value layers, the attention
# mixing layer and both feed-forward layers. Every Linear layer, like the "all linear" setting
# we use for the big model in Ep 13.
TARGETS = ("query", "key", "value", "attention.mix", "feed_forward.net.0", "feed_forward.net.2")
RANK, ALPHA = 16, 32
STEPS = 1500
SEEDS = (10, 11, 12)    # section 8 repeats the runs from these random starts


# ---------------------------------------------------------------------------
# 1. The LoRA layer
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """A frozen Linear layer plus a small trainable change: base(x) + scale x (x @ A^T @ B^T)."""

    def __init__(self, base: nn.Module, rank: int = RANK, alpha: float = ALPHA, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)                  # the original weights never change
        self.rank, self.scale = rank, alpha / rank
        # A gets small random numbers; B starts at zero, so B @ A = 0 and nothing changes at step 0.
        self.lora_a = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Two thin multiplications: in_features -> rank -> out_features.
        return self.base(x) + (self.dropout(x) @ self.lora_a.T @ self.lora_b.T) * self.scale

    def merged(self) -> nn.Linear:
        """One ordinary Linear layer with W' = W + scale x B @ A: no extra work at inference."""
        w = self.base.weight.detach().float()
        layer = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            layer.weight.copy_(w + self.scale * self.lora_b @ self.lora_a)
            if self.base.bias is not None:
                layer.bias.copy_(self.base.bias)
        return layer


def replace_layer(model: nn.Module, name: str, new: nn.Module) -> None:
    """Swap the sub-module at a dotted name such as 'blocks.0.feed_forward.net.2'."""
    parent_name, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent_name), child, new)


def add_lora(model: MiniGPT, rank: int = RANK, alpha: float = ALPHA, targets=TARGETS,
             quantize_base: bool = False, seed: int = 10) -> list[str]:
    """Freeze the whole model, then wrap every target Linear layer in a LoRALinear.
    With quantize_base=True the frozen base layers are first stored in 4 bits (QLoRA).
    The seed fixes the random A matrices, so every run (and every method) starts the same."""
    torch.manual_seed(seed)
    for p in model.parameters():
        p.requires_grad_(False)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.endswith(targets)]
    for name in names:
        base = model.get_submodule(name)
        replace_layer(model, name, LoRALinear(Linear4bit(base) if quantize_base else base, rank, alpha))
    return names


def merge_lora(model: MiniGPT) -> MiniGPT:
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            replace_layer(model, name, module.merged())
    return model


def train_new_token_rows(model: MiniGPT, token_ids: list[int]) -> int:
    """Let only these rows of the token embedding learn. Every other row gets a zero gradient,
    so AdamW never moves it. The output layer shares this table (weight tying), so the model
    can also learn to PREDICT these tokens. Returns how many numbers can now change."""
    weight = model.token_embedding.weight
    weight.requires_grad_(True)
    mask = torch.zeros(weight.shape[0], 1)
    mask[token_ids] = 1.0
    weight.register_hook(lambda grad: grad * mask)
    weight.open_rows = len(token_ids)
    return len(token_ids) * weight.shape[1]


def trainable(model: nn.Module) -> int:
    """Numbers that training can change. A masked embedding counts only its open rows."""
    n = 0
    for p in model.parameters():
        if p.requires_grad:
            hooks = getattr(p, "_backward_hooks", None) or {}
            n += p.numel() if not hooks else getattr(p, "open_rows", 0) * p.shape[1]
    return n


def total(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def lora_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """The adapter: only the A and B matrices. This is the file you share."""
    return {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}


def saved_size(obj) -> int:
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return buffer.getbuffer().nbytes


# ---------------------------------------------------------------------------
# 2. The tiny instruction dataset
# ---------------------------------------------------------------------------
def load_examples(file: Path) -> list[str]:
    text = file.read_text(encoding="utf-8")
    return [e.strip("\n") for e in text.split("<|endoftext|>") if e.strip()]


def encode_examples(examples: list[str], tok, end_id: int) -> torch.Tensor:
    """Every example becomes its token IDs + <|end|>, all in one long row, like the stories."""
    ids: list[int] = []
    for e in examples:
        ids += tok.encode(e, allow_special=False) + [end_id]
    return torch.tensor(ids, dtype=torch.long)


def split_prompt(example: str) -> tuple[str, str]:
    """'User: ...\\nAssistant: answer' -> ('User: ...\\nAssistant:', ' answer')"""
    prompt, answer = example.split("\nAssistant:")
    return prompt + "\nAssistant:", answer


@torch.no_grad()
def ask(model: MiniGPT, tok, end_id: int, prompt: str, max_new: int = 24) -> tuple[str, bool]:
    """Greedy answer to one prompt, cut at the first new line. Returns (answer, ended by itself)."""
    ids, ended = generate(model, tok.encode(prompt, allow_special=False), max_new, temperature=0.0,
                          end_id=end_id)
    answer = tok.decode(ids)[len(prompt):]
    return answer.split("\n")[0], ended


def exact_answers(model: MiniGPT, tok, end_id: int, examples: list[str]) -> int:
    """How many validation questions get exactly the right answer, and then stop."""
    right = 0
    for e in examples:
        prompt, answer = split_prompt(e)
        got, ended = ask(model, tok, end_id, prompt)
        right += int(got.strip() == answer.strip() and ended)
    return right


@torch.no_grad()
def loss_on(model: MiniGPT, ids: torch.Tensor) -> float:
    """Average next-token loss over ids, read in order in windows of the context length."""
    model.eval()
    t = model.config.context_length
    n = (len(ids) - 1) // t
    x = torch.stack([ids[i * t:i * t + t] for i in range(n)])
    y = torch.stack([ids[i * t + 1:i * t + t + 1] for i in range(n)])
    _, loss = model(x, y)
    return loss.item()


# ---------------------------------------------------------------------------
# 3. Fine-tuning: the Ep 9 loop, but only the trainable parameters get updated
# ---------------------------------------------------------------------------
def finetune(model: MiniGPT, ids: torch.Tensor, steps: int, learning_rate: float, batch_size: int = 16,
             seed: int = 10, log=print) -> float:
    s = TrainSettings(max_steps=steps, warmup_steps=steps // 10, learning_rate=learning_rate,
                      min_lr=learning_rate / 10)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, betas=(s.beta1, s.beta2), weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    t = model.config.context_length
    model.train()
    start = time.time()
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, s)
        starts = torch.randint(0, len(ids) - t - 1, (batch_size,), generator=gen)
        x = torch.stack([ids[i:i + t] for i in starts.tolist()])
        y = torch.stack([ids[i + 1:i + t + 1] for i in starts.tolist()])
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, s.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if (step + 1) % (steps // 4) == 0:
            log(f"      step {step + 1:>4}   loss {loss.item():.4f}")
    model.eval()
    return time.time() - start


# ---------------------------------------------------------------------------
# 4. The report
# ---------------------------------------------------------------------------
def count_table(config, log=print) -> None:
    """Trainable parameters per layer and in total, for every rank, without training anything."""
    model = MiniGPT(config)
    full = total(model)
    d, ff = config.embed_dim, 4 * config.embed_dim
    head = config.embed_dim // config.num_heads
    layers = [("attention mixing layer", d, d), ("feed-forward up", d, ff), ("feed-forward down", ff, d),
              ("one head's query, key or value layer", d, head)]
    log(f"   one {d} x {d} layer has {d * d:,} weights. LoRA with rank {RANK} trains "
        f"{RANK} x ({d} + {d}) = {RANK * 2 * d:,} ({100 * RANK * 2 * d / (d * d):.2f}%)")
    log(f"   {'layer':<40}{'weights':>11}{f'LoRA r={RANK}':>11}{'share':>9}")
    for name, n_in, n_out in layers:
        lora = RANK * (n_in + n_out)
        log(f"   {name:<40}{n_in * n_out:>11,}{lora:>11,}{100 * lora / (n_in * n_out):>8.1f}%")
    log(f"\n   {'rank':>6}{'trainable':>13}{'share of all':>15}")
    for r in (1, 2, 4, 8, 16, 64):
        m = copy.deepcopy(model)
        add_lora(m, rank=r, alpha=2 * r)
        log(f"   {r:>6}{trainable(m):>13,}{100 * trainable(m) / full:>14.2f}%")
    log(f"   full fine-tuning trains all {full:,} parameters (100%)")


def unseen_tokens(preset, ids: torch.Tensor) -> list[int]:
    """Tokens in the chat data that never appear in the story training data."""
    counts = np.bincount(np.memmap(preset.processed_dir / "train.bin", dtype=np.uint16, mode="r"),
                         minlength=preset.model.vocab_size)
    return sorted({i for i in ids.tolist() if counts[i] == 0})


def run(log=print) -> dict:
    preset = get_preset("sample")
    results: dict = {}

    log("Ep 10: LoRA and QLoRA by hand on MiniGPT\n")
    log(f"1. How many parameters does LoRA train? MiniGPT-S (the TinyStories model), rank {RANK}, alpha {ALPHA},")
    log(f"   on every Linear layer in each of the 6 blocks: {', '.join(TARGETS)}")
    count_table(get_preset("tinystories").model, log)

    log("\n2. The base model: the sample story model from Ep 9")
    ckpt = CHECKPOINT_DIR / preset.name / "best.pt"
    if not (preset.processed_dir / "meta.json").exists():
        log("   the sample data is not prepared yet, so we run prepare_data.py for it first")
        from prepare_data import run as prepare
        prepare(preset, log=lambda *a, **k: None)
    if not ckpt.exists():
        log("   best.pt not found, so we train it first (the Ep 9 run, about a quarter of a minute)")
        from train import train
        train(preset, device=torch.device("cpu"), log=lambda *a, **k: None)
    meta = load_meta(preset)
    base, state = model_from_checkpoint(ckpt, "cpu", preset.processed_dir)
    base.requires_grad_(False)                       # the base model itself is never trained
    tok = load_tokenizer(preset)
    end_id = meta["end_id"]
    log(f"   checkpoints/{preset.name}/best.pt: {total(base):,} parameters, trained for {state['step']} steps "
        f"on stories, validation loss {state['best_val']:.4f}")

    train_ex = load_examples(SAMPLE_DIR / "assistant-train.txt")
    valid_ex = load_examples(SAMPLE_DIR / "assistant-valid.txt")
    train_ids = encode_examples(train_ex, tok, end_id)
    valid_ids = encode_examples(valid_ex, tok, end_id)
    lengths = [len(tok.encode(e, allow_special=False)) + 1 for e in train_ex]
    log(f"   instruction data: {len(train_ex)} training and {len(valid_ex)} validation examples, "
        f"{len(train_ids):,} + {len(valid_ids):,} tokens, {min(lengths)} to {max(lengths)} tokens each")
    log(f"   one example:  {train_ex[0]!r}")
    new_tokens = unseen_tokens(preset, train_ids)
    log(f"   {len(new_tokens)} of its tokens never appear in the stories, so their embedding rows were never "
        f"trained: {[tok.decode([i]) for i in new_tokens]}")

    story_val = preset.processed_dir / "val.bin"
    tests = ["User: Nina has a green hat. What does Nina have?\nAssistant:",
             "User: Omar went to the zoo with Pixel. Who went with Omar?\nAssistant:",
             "User: Kiwi found a shiny key in the kitchen. Where was it?\nAssistant:"]

    def measure(model: MiniGPT) -> dict:
        return {"chat_loss": loss_on(model, valid_ids),
                "story_loss": validation_loss(model, story_val)[0],
                "right": exact_answers(model, tok, end_id, valid_ex),
                "trainable": trainable(model)}

    def report(name: str, model: MiniGPT) -> dict:
        r = measure(model)
        log(f"   {name}: chat validation loss {r['chat_loss']:.4f}   story validation loss {r['story_loss']:.4f}"
            f"   right answers {r['right']}/{len(valid_ex)}")
        return r

    def show_answers(model: MiniGPT) -> None:
        for prompt in tests:
            got, ended = ask(model, tok, end_id, prompt)
            log(f"      {prompt.splitlines()[0]}")
            log(f"      Assistant:{got!r}{'   [stopped by itself]' if ended else '   [did not stop]'}")

    log("\n3. Before fine-tuning: the base model only continues text")
    results["base"] = report("base model", base)
    log("   three questions; the names Nina and Omar, a green hat and the zoo are not in the training data:")
    show_answers(base)

    log(f"\n4. LoRA: rank {RANK}, alpha {ALPHA}, on every Linear layer, {STEPS} steps of 16 x 64 tokens")
    lora_only = copy.deepcopy(base)
    names = add_lora(lora_only)
    x = valid_ids[:preset.model.context_length][None]
    with torch.no_grad():
        same = (lora_only(x) - base(x)).abs().max().item()
    log(f"   wrapped {len(names)} layers, for example {names[0]} and {names[-1]}")
    log(f"   at step 0, B = 0, so the LoRA model gives the same scores as the base model: "
        f"largest difference {same:.1e}")
    log(f"   4a. LoRA only: {trainable(lora_only):,} of {total(lora_only):,} parameters trainable, learning rate 0.005")
    seconds = finetune(lora_only, train_ids, steps=STEPS, learning_rate=5e-3, log=log)
    results["lora_only"] = report(f"LoRA only ({seconds:.0f} s)", lora_only)
    log("   the chat loss stays high: LoRA changes what the layers DO with a token's vector, but the")
    log("   vectors of the never-seen tokens are still random, and the output layer shares them, so the")
    log("   model still cannot predict ':', '?' or the new line.")

    lora = copy.deepcopy(base)
    add_lora(lora)
    rows = train_new_token_rows(lora, new_tokens)
    log(f"   4b. LoRA + the {len(new_tokens)} new token rows ({rows:,} numbers): "
        f"{trainable(lora):,} trainable, learning rate 0.005")
    frozen = {n: p.detach().clone() for n, p in lora.named_parameters()}
    seconds = finetune(lora, train_ids, steps=STEPS, learning_rate=5e-3, log=log)
    results["lora"] = report(f"LoRA + new token rows ({seconds:.0f} s)", lora)
    changed = [n for n, p in lora.named_parameters()
               if "lora_" not in n and n != "token_embedding.weight" and not torch.equal(p, frozen[n])]
    old_rows = [i for i in range(preset.model.vocab_size) if i not in new_tokens]
    rows_same = torch.equal(lora.token_embedding.weight[old_rows], frozen["token_embedding.weight"][old_rows])
    log(f"   base weights changed: {len(changed)}; the other {len(old_rows)} embedding rows unchanged: {rows_same}")
    show_answers(lora)

    log(f"\n5. Full fine-tuning: the same data and steps, all {total(base):,} parameters trainable, learning rate 0.002")
    full = copy.deepcopy(base)
    for p in full.parameters():
        p.requires_grad_(True)
    seconds = finetune(full, train_ids, steps=STEPS, learning_rate=2e-3, log=log)
    results["full"] = report(f"fully fine-tuned model ({seconds:.0f} s)", full)
    show_answers(full)
    adapter = lora_state(lora)
    adapter["token_rows"] = lora.token_embedding.weight.detach()[new_tokens].clone()
    adapter_bytes, model_bytes = saved_size(adapter), saved_size(full.state_dict())
    results.update(adapter_bytes=adapter_bytes, model_bytes=model_bytes)
    log(f"   what you save and share: the LoRA adapter is {adapter_bytes / 1024:.1f} KB; "
        f"the fully fine-tuned model is {model_bytes / 1024:.1f} KB ({model_bytes / adapter_bytes:.1f} times bigger)")
    folder = CHECKPOINT_DIR / preset.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"rank": RANK, "alpha": ALPHA, "targets": TARGETS, "new_tokens": new_tokens, **adapter},
               folder / "lora_adapter.pt")
    log(f"   saved the adapter as checkpoints/{preset.name}/lora_adapter.pt")

    log("\n6. Merge: fold scale x B @ A into W")
    merged = merge_lora(copy.deepcopy(lora))
    with torch.no_grad():
        diff = (merged(x) - lora(x)).abs().max().item()
    left = sum(isinstance(m, LoRALinear) for m in merged.modules())
    log(f"   merged model: {total(merged):,} parameters, {left} LoRA layers left; "
        f"largest difference from the LoRA model {diff:.1e}")
    results["merge_diff"] = diff

    log("\n7. QLoRA: the same LoRA, on a base whose Linear layers are stored in 4 bits (nf4-style)")
    qlora = copy.deepcopy(base)
    add_lora(qlora, quantize_base=True)
    q_layers = [m.base for m in qlora.modules() if isinstance(m, LoRALinear)]
    fp32_bytes = sum(m.in_features * m.out_features * 4 for m in q_layers)
    q_bytes = sum(m.packed.numel() + m.scales.numel() * 4 for m in q_layers)
    results.update(q_fp32_bytes=fp32_bytes, q_bytes=q_bytes)
    log(f"   the {len(q_layers)} frozen weight matrices: {fp32_bytes / 1024:.1f} KB in fp32 -> "
        f"{q_bytes / 1024:.1f} KB in 4 bits with their scales ({fp32_bytes / q_bytes:.1f} times smaller)")
    results["q_before"] = report("4-bit base, before training", qlora)
    train_new_token_rows(qlora, new_tokens)
    log(f"   training {trainable(qlora):,} parameters (the same LoRA + new token rows), learning rate 0.005")
    seconds = finetune(qlora, train_ids, steps=STEPS, learning_rate=5e-3, log=log)
    results["qlora"] = report(f"QLoRA model ({seconds:.0f} s)", qlora)
    show_answers(qlora)

    log(f"\n8. Is one run enough? The same three recipes again, from {len(SEEDS) - 1} other random starts")
    log("   (the seed sets the random A matrices and the order of the training batches)")
    recipes = {"lora": ("LoRA + new token rows", 5e-3), "full": ("full fine-tuning", 2e-3),
               "qlora": ("QLoRA (4-bit base)", 5e-3)}
    for key in recipes:
        results[key]["runs"] = [results[key]["right"]]
        results[key]["chat_runs"] = [results[key]["chat_loss"]]
    for seed in SEEDS[1:]:
        for key, (label, lr) in recipes.items():
            model = copy.deepcopy(base)
            if key == "full":
                model.requires_grad_(True)
            else:
                add_lora(model, quantize_base=(key == "qlora"), seed=seed)
                train_new_token_rows(model, new_tokens)
            finetune(model, train_ids, steps=STEPS, learning_rate=lr, seed=seed, log=lambda *a: None)
            r = measure(model)
            results[key]["runs"].append(r["right"])
            results[key]["chat_runs"].append(r["chat_loss"])
            log(f"   seed {seed}  {label:<24} chat loss {r['chat_loss']:.4f}   right answers {r['right']}/{len(valid_ex)}")

    log(f"\nSummary (the same {len(valid_ex)} validation questions for every model; "
        f"right answers for seeds {', '.join(map(str, SEEDS))})")
    log(f"   {'model':<24}{'trainable':>11}{'chat loss':>11}{'story loss':>12}   {'right answers':<14}{'average':>8}")
    for key, label in [("base", "base (no fine-tuning)"), ("lora_only", "LoRA only"),
                       ("lora", "LoRA + new token rows"), ("full", "full fine-tuning"),
                       ("qlora", "QLoRA (4-bit base)")]:
        r = results[key]
        runs = r.get("runs", [r["right"]])
        chat = sum(r.get("chat_runs", [r["chat_loss"]])) / len(runs)
        r["average_right"] = sum(runs) / len(runs)
        log(f"   {label:<24}{r['trainable']:>11,}{chat:>11.4f}{r['story_loss']:>12.4f}   "
            f"{', '.join(map(str, runs)):<14}{r['average_right']:>8.1f}")
    log("   chat loss is the average over the runs; story loss is from the first run (seed 10)")
    return results


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(line: str = "") -> None:
        print(line)
        lines.append(line)

    run(log)
    out = OUTPUT_DIR / "lora_from_scratch.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
