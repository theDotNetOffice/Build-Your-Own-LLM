"""
Q11. How much GPU memory does a 4B model need?

Demo: a memory calculator for Qwen3-4B (the model of Project 2), worked out from its config.json:
the weights in each number format, the KV cache for users and context, and training with full
fine-tuning, LoRA and QLoRA. We also measure bytes per weight on our own MiniGPT, to check the rule.

Run it:  python interview_demos/q11_gpu_memory_for_a_4b_model.py
The report is printed and saved in outputs/q11_gpu_memory_for_a_4b_model.txt.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from kit.common import Report, get_team_model  # noqa: E402
from kit.sizes import ADAM_BYTES, BYTES_PER_WEIGHT, GB, kv_bytes_per_token, lora_count, qwen_counts  # noqa: E402

QUESTION = "How much GPU memory does a 4B model need?"
ANSWER = ("Start from parameters times bytes per parameter. Four billion parameters take about 16 GB in "
          "fp32, 8 GB in bf16 or fp16, 4 to 5 GB in 8-bit and 2.5 to 3 GB in 4-bit, because the embedding table usually stays in 16 bits. To serve it, add "
          "the KV cache, which grows with context length and the number of users, plus some working memory. "
          "To train it fully you also need gradients and optimizer state, about 16 bytes per parameter, so "
          "over 60 GB. LoRA trains less than 1% of the parameters, and QLoRA also keeps the frozen base in "
          "4 bits, which is how we trained it on a 16 GB T4.")
ONE_LINE = ("Memory is parameters times bytes each: a 4B model is about 8 GB in fp16 and under 3 GB in 4-bit, "
            "plus the KV cache for serving, while full training needs about 16 bytes per parameter; LoRA and "
            "QLoRA bring that down to a single 16 GB GPU.")
GPUS = {"T4 (free Colab)": 16, "RTX 4090": 24, "L4": 24, "A100 40GB": 40}
OVERHEAD = 1.15       # rule of thumb: about 15% extra for the framework, temporary tensors and fragmentation


def fits(gb: float) -> str:
    return ", ".join(name for name, size in GPUS.items() if gb * OVERHEAD <= size) or "none of these"


def measured_bytes_per_weight(model) -> dict[str, float]:
    """Save MiniGPT's weights in fp32 and bf16 and divide the file size by the number of weights."""
    n = sum(p.numel() for p in model.parameters())
    out = {}
    for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        buffer = io.BytesIO()
        torch.save({k: v.to(dtype) for k, v in model.state_dict().items()}, buffer)
        out[name] = buffer.tell() / n
    return out


def run(log=print) -> dict:
    model, _, _ = get_team_model(log)
    measured = measured_bytes_per_weight(model)
    log(f"   check on our MiniGPT's saved file: {measured['fp32']:.2f} bytes per weight in fp32, "
        f"{measured['bf16']:.2f} in bf16 (file headers add a little)")
    log("")
    counts = qwen_counts()
    total = counts["total"]
    log(f"   Qwen3-4B: {total:,} parameters ({counts['linear']:,} in Linear layers, "
        f"{counts['embedding']:,} in the embedding table)")
    log("   1. Weights only")
    weights = {}
    for fmt, b in BYTES_PER_WEIGHT.items():
        if fmt in ("int8", "4-bit"):      # the embedding table and norms usually stay in bf16
            gb = (counts["linear"] * b + (total - counts["linear"]) * 2) / GB
        else:
            gb = total * b / GB
        weights[fmt] = gb
        log(f"      {fmt:<12} {gb:6.2f} GB   fits (with ~15% extra): {fits(gb)}")
    log("")
    per_token = kv_bytes_per_token()
    log(f"   2. Serving: the KV cache is {per_token / 1024:.0f} KB per token in bf16 "
        "(36 layers x 8 key/value heads x 128 numbers x key and value x 2 bytes)")
    for users, context in ((1, 4096), (8, 4096), (8, 32768)):
        cache = users * context * per_token / GB
        need = weights["bf16 / fp16"] + cache
        log(f"      {users} user(s) x {context:>6,} tokens: cache {cache:5.2f} GB + bf16 weights "
            f"{weights['bf16 / fp16']:.2f} GB = {need:5.2f} GB  -> fits: {fits(need)}")
    log("")
    adapter = lora_count(16)
    plans = {
        "full fine-tuning (bf16 + AdamW)": total * ADAM_BYTES / GB,
        "LoRA rank 16 (bf16 base)": (total * 2 + adapter * ADAM_BYTES) / GB,
        "QLoRA rank 16 (4-bit base)": (weights["4-bit"] * GB + adapter * ADAM_BYTES) / GB,
    }
    log("   3. Training (weights + gradients + optimizer; activations come on top and depend on batch and length)")
    for name, gb in plans.items():
        log(f"      {name:<34} {gb:6.2f} GB   fits: {fits(gb)}")
    log("   activations come on top of these numbers and grow with batch size and sequence length;")
    log("   that is why Ep 13 used QLoRA on the free 16 GB T4, with sequences of at most 1,024 tokens")
    return {"total": total, "weights": weights, "kv_per_token": per_token, "plans": plans, "measured": measured}


def main() -> None:
    report = Report("q11_gpu_memory_for_a_4b_model", 11, QUESTION, ANSWER)
    run(report.log)
    report.finish(ONE_LINE)


if __name__ == "__main__":
    main()
