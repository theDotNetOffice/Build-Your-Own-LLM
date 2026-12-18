"""
Ep 10: how much memory does a model need? Number formats and the memory maths for a 4B model.

Run it:  python memory_calc.py
It needs no GPU and no download, and finishes in a few seconds. The report is also written to
outputs/memory_calc.txt.

What it shows, in order:
  1. the number formats: fp32, bf16, fp16, int8, int4 and our nf4-style 4-bit format,
     how many bytes each weight takes, and what one weight looks like after the round trip
  2. the real error of each format on MiniGPT weights (measured here, not quoted)
  3. how many parameters Qwen3-4B has, counted from the numbers in its config.json
  4. memory for its weights in each format
  5. memory to TRAIN it: full fine-tuning, LoRA and QLoRA
  6. the same sums for our own MiniGPT-S

GB here means 1,000,000,000 bytes (decimal), the way GPU makers print memory sizes.
Training memory also needs room for activations (the numbers each layer keeps for the backward
pass). That depends on batch size and sequence length, so it is NOT included below; in Ep 13 we
measure the real peak on a GPU.
"""

from __future__ import annotations

import io
from pathlib import Path

import torch

from config import CHECKPOINT_DIR, OUTPUT_DIR, get_preset
from model import MiniGPT
from quantize import BLOCK, LEVELS, error_report, round_trip

GB = 1e9

# Qwen3-4B-Instruct-2507, copied from its config.json (the numbers that decide the size)
QWEN3_4B = {
    "vocab_size": 151_936,
    "hidden_size": 2560,
    "intermediate_size": 9728,     # the feed-forward layer's inner size
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,      # 8 key/value heads shared by the 32 query heads
    "head_dim": 128,
    "tie_word_embeddings": True,   # the output layer reuses the embedding table, like our MiniGPT
}

# bytes per stored weight
FORMAT_BYTES = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "int8 (+ one fp32 scale per 64)": 1 + 4 / BLOCK,
    "4-bit (+ one fp32 scale per 64)": 0.5 + 4 / BLOCK,
    # QLoRA also stores the scales in 8 bits, with one fp32 number per 256 scales
    "4-bit, scales also compressed": 0.5 + 1 / BLOCK + 4 / (BLOCK * 256),
}

LORA_RANK = 16
ADAM_FULL = 16     # bytes per trained parameter: bf16 weight 2 + bf16 gradient 2
                   # + fp32 master copy 4 + Adam's two running averages 4 + 4


def qwen_counts(cfg: dict = QWEN3_4B) -> dict[str, int]:
    """Count every parameter from the config. Qwen3 has no biases in its Linear layers and uses
    RMSNorm (one number per channel) before attention, before the MLP, and on each query and key head."""
    d, ff, hd = cfg["hidden_size"], cfg["intermediate_size"], cfg["head_dim"]
    q_out = cfg["num_attention_heads"] * hd              # 4096
    kv_out = cfg["num_key_value_heads"] * hd             # 1024
    per_layer = {
        "query": d * q_out,
        "key": d * kv_out,
        "value": d * kv_out,
        "attention output": q_out * d,
        "MLP gate": d * ff,
        "MLP up": d * ff,
        "MLP down": ff * d,
    }
    norms = 2 * d + 2 * hd                               # two RMSNorms + query and key norms
    linear = sum(per_layer.values()) * cfg["num_hidden_layers"]
    embedding = cfg["vocab_size"] * d
    output = 0 if cfg["tie_word_embeddings"] else embedding
    total = embedding + output + linear + norms * cfg["num_hidden_layers"] + d   # + final norm
    return {"per_layer": per_layer, "linear": linear, "embedding": embedding, "total": total,
            "norms": norms * cfg["num_hidden_layers"] + d}


def lora_count(cfg: dict = QWEN3_4B, rank: int = LORA_RANK) -> int:
    """LoRA on every Linear layer in every block: rank x (inputs + outputs) for each."""
    d, ff, hd = cfg["hidden_size"], cfg["intermediate_size"], cfg["head_dim"]
    q_out = cfg["num_attention_heads"] * hd
    kv_out = cfg["num_key_value_heads"] * hd
    shapes = [(d, q_out), (d, kv_out), (d, kv_out), (q_out, d), (d, ff), (d, ff), (ff, d)]
    return sum(rank * (i + o) for i, o in shapes) * cfg["num_hidden_layers"]


def training_memory(total: int, linear: int, embedding: int, adapter: int) -> dict[str, dict[str, float]]:
    """Bytes for weights + gradients + optimizer, without activations."""
    four_bit = FORMAT_BYTES["4-bit, scales also compressed"]
    return {
        "full fine-tuning (bf16 + AdamW)": {
            "model weights": total * 2,
            "gradients, fp32 copy, Adam": total * (ADAM_FULL - 2),
        },
        "LoRA (frozen bf16 base)": {
            "model weights": total * 2,
            "gradients, fp32 copy, Adam": adapter * ADAM_FULL,
        },
        "QLoRA (frozen 4-bit base)": {
            "model weights": linear * four_bit + (total - linear) * 2,   # embedding + norms stay bf16
            "gradients, fp32 copy, Adam": adapter * ADAM_FULL,
        },
    }


def show_value(value: float, fmt: str) -> float:
    """What one weight becomes after it is stored in a format and read back."""
    if fmt in ("fp32", "bf16", "fp16"):
        return torch.tensor([value]).to(getattr(torch, {"fp32": "float32", "bf16": "bfloat16",
                                                        "fp16": "float16"}[fmt])).float().item()
    # for the block formats we put the value in a block whose largest weight is 0.25
    block = torch.zeros(BLOCK)
    block[0], block[1] = value, 0.25
    return round_trip(block, fmt)[0].item()


def sample_weights() -> tuple[str, torch.Tensor]:
    """Real trained weights if the sample model exists, else MiniGPT-S at its starting values."""
    path = CHECKPOINT_DIR / "sample" / "best.pt"
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=False)["model"]
        names = [k for k, v in state.items() if v.dim() == 2 and "token_embedding" not in k
                 and "position" not in k and "to_scores" not in k]
        weights = torch.cat([state[k].float().flatten() for k in names])
        weights = weights[: len(weights) // BLOCK * BLOCK]
        return f"the trained sample model ({len(names)} weight matrices, {len(weights):,} weights)", weights
    torch.manual_seed(10)
    model = MiniGPT(get_preset("tinystories").model)
    w = model.blocks[0].feed_forward.net[0].weight.detach().flatten()
    return f"MiniGPT-S block 0 feed-forward layer at its starting values ({len(w):,} weights)", w


def run(log=print) -> dict:
    results = {}
    log("Ep 10: memory maths, from number formats to a 4B model")
    log("GB = 1,000,000,000 bytes. Activations are not included (see Ep 13).")

    log("\n1. Number formats: what one weight costs, and what 0.1234567 becomes")
    log(f"   {'format':37} {'bytes/weight':>12} {'0.1234567 ->':>14}")
    for fmt, short in [("fp32", "fp32"), ("bf16", "bf16"), ("fp16", "fp16"),
                       ("int8 (+ one fp32 scale per 64)", "int8"),
                       ("4-bit (+ one fp32 scale per 64)", "int4"),
                       ("4-bit (+ one fp32 scale per 64)", "nf4-style")]:
        label = fmt if short in ("fp32", "bf16", "fp16") else f"{short} ({fmt.split('(')[1][:-1]})"
        value = show_value(0.1234567, short)
        results[f"value_{short}"] = value
        log(f"   {label:37} {FORMAT_BYTES[fmt]:12.4f} {value:14.7f}")
    log("   (for int8, int4 and nf4-style the 0.1234567 sits in a block whose largest weight is 0.25)")
    log(f"   int8 has {len(LEVELS['int8'])} levels, int4 {len(LEVELS['int4'])}, nf4-style {len(LEVELS['nf4-style'])}.")
    log("   nf4-style levels: " + " ".join(f"{x:+.2f}" for x in LEVELS["nf4-style"].tolist()))

    name, weights = sample_weights()
    errors = error_report(weights)
    results["errors"] = errors
    log(f"\n2. Measured error on {name}")
    log("   average error as a share of the average weight size:")
    for fmt, err in errors.items():
        log(f"   {fmt:10} {err * 100:7.2f}%")

    counts = qwen_counts()
    adapter = lora_count()
    results.update(qwen_total=counts["total"], qwen_linear=counts["linear"],
                   qwen_embedding=counts["embedding"], qwen_lora=adapter)
    log("\n3. Qwen3-4B, counted from its config.json")
    layers = QWEN3_4B["num_hidden_layers"]
    for part, n in counts["per_layer"].items():
        log(f"   {part:20} {n:>14,}  per layer")
    log(f"   {'one layer (Linear)':20} {sum(counts['per_layer'].values()):>14,}  x {layers} layers = {counts['linear']:,}")
    log(f"   {'embedding table':20} {counts['embedding']:>14,}  ({QWEN3_4B['vocab_size']:,} tokens x {QWEN3_4B['hidden_size']}, shared with the output layer)")
    log(f"   {'all the norms':20} {counts['norms']:>14,}")
    log(f"   {'total':20} {counts['total']:>14,}  (about {counts['total'] / 1e9:.2f} billion)")

    log("\n4. Memory just to hold the weights, if every weight is stored in that format")
    weight_gb = {}
    for fmt, bytes_ in FORMAT_BYTES.items():
        gb = counts["total"] * bytes_ / GB
        weight_gb[fmt] = gb
        log(f"   {fmt:34} {gb:7.2f} GB")
    results["weight_gb"] = weight_gb

    log(f"\n5. Memory to train it (LoRA rank {LORA_RANK} on all 7 Linear layers of all {layers} blocks)")
    log(f"   LoRA trains {adapter:,} parameters, {adapter / counts['total'] * 100:.2f}% of the model;"
        f" the saved adapter in bf16 is {adapter * 2 / 1e6:.0f} MB")
    mem = training_memory(counts["total"], counts["linear"], counts["embedding"], adapter)
    results["train_gb"] = {}
    for method, parts in mem.items():
        total = sum(parts.values()) / GB
        results["train_gb"][method] = total
        detail = " + ".join(f"{k} {v / GB:.2f}" for k, v in parts.items())
        log(f"   {method:32} {total:7.2f} GB  ({detail})")
    log("   a free Colab T4 GPU has 16 GB. Full fine-tuning does not fit; LoRA and QLoRA leave room")
    log("   for activations, QLoRA the most.")

    mini = get_preset("tinystories").model
    mini_total = sum(p.numel() for p in MiniGPT(mini).parameters())
    results["mini_total"] = mini_total
    log(f"\n6. Our MiniGPT-S for comparison: {mini_total:,} parameters")
    log(f"   fp32 weights {mini_total * 4 / 1e6:.1f} MB; full fine-tuning with AdamW about"
        f" {mini_total * ADAM_FULL / 1e6:.0f} MB")
    log(f"   Qwen3-4B is {counts['total'] / mini_total:.0f} times bigger.")
    return results


def main() -> None:
    buffer = io.StringIO()

    def log(line: str = "") -> None:
        print(line)
        buffer.write(line + "\n")

    run(log)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "memory_calc.txt"
    path.write_text(buffer.getvalue(), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
