"""
Q10. Why does LoRA need so little memory?

Demo: we add LoRA by hand to our trained MiniGPT (the same idea as Ep 10), count the parameters that
train, check that nothing changes at step 0, run one training step and measure what the optimizer keeps
in memory, with and without LoRA. Then the same count for Qwen3-4B, the model we fine-tuned in Ep 13.

Run it:  python interview_demos/q10_why_lora_needs_little_memory.py
The report is printed and saved in outputs/q10_why_lora_needs_little_memory.txt.
"""

from __future__ import annotations

import copy
import io
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch import nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kit.common import SEED, Report, get_team_model, random_windows, team_data  # noqa: E402
from kit.sizes import ADAM_BYTES, GB, lora_count, qwen_counts  # noqa: E402

QUESTION = "Why does LoRA need so little memory?"
ANSWER = ("LoRA freezes all the original weights and learns a small change for some weight matrices, written "
          "as two thin matrices: B times A, with a small rank r. A 2560 by 4096 matrix has about 10 million "
          "numbers; with rank 16 its change needs 16 times (2560 plus 4096), about 106 thousand. Memory "
          "during training is mostly gradients and optimizer state, and those are kept only for the "
          "parameters that train. So you train well under 1% of the parameters, and the saved adapter is "
          "megabytes instead of gigabytes.")
ONE_LINE = ("LoRA trains a low-rank update B times A instead of the full weight matrix, so gradients, optimizer "
            "state and the saved adapter cover under 1% of the parameters; the frozen base just sits in memory.")
RANK, ALPHA = 4, 8
EP13_ADAPTER_MB = 132.2      # Ep 13, the real adapter file (rank 16, every Linear layer, fp32)
EP13_MODEL_GB = 8.11         # Ep 14, the real fp16 model in GPU memory


class LoRALinear(nn.Module):
    """A frozen Linear layer plus a small trainable change: base(x) + scale * x A^T B^T."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))   # zero: no change at step 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a.T @ self.lora_b.T) * self.scale


def add_lora(model: nn.Module, rank: int, alpha: float) -> int:
    """Freeze everything, then wrap every Linear layer inside the blocks. Returns how many were wrapped."""
    for p in model.parameters():
        p.requires_grad_(False)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.startswith("blocks.")]
    for name in names:
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, LoRALinear(model.get_submodule(name), rank, alpha))
    return len(names)


def optimizer_bytes(optimizer: torch.optim.Optimizer) -> int:
    return sum(t.numel() * t.element_size() for state in optimizer.state.values()
               for t in state.values() if torch.is_tensor(t) and t.dim() > 0)


def one_step(model: nn.Module, stream: torch.Tensor) -> tuple[int, int]:
    """One AdamW step on a batch. Returns (bytes of gradients, bytes of optimizer state)."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)
    x, y = random_windows(stream, torch.Generator().manual_seed(SEED))
    F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
    optimizer.step()
    grads = sum(p.grad.numel() * p.grad.element_size() for p in trainable)
    return grads, optimizer_bytes(optimizer)


def saved_bytes(state: dict) -> int:
    buffer = io.BytesIO()
    torch.save(state, buffer)
    return buffer.tell()


def run(log=print) -> dict:
    model, tok, days = get_team_model(log)
    stream, _ = team_data(tok, days)
    full = copy.deepcopy(model).train()
    lora = copy.deepcopy(model)
    torch.manual_seed(SEED)
    wrapped = add_lora(lora, RANK, ALPHA)
    lora.train()
    total = sum(p.numel() for p in lora.parameters())
    trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    log(f"   our MiniGPT: LoRA rank {RANK} on all {wrapped} Linear layers inside the blocks")
    log(f"      parameters: {total - trainable:,} frozen + {trainable:,} trainable "
        f"({trainable / (total - trainable):.1%} of the model)")
    ids = torch.tensor([tok.encode("Monday stand-up. Priya fixed the login service.")])
    with torch.no_grad():
        diff = float((model(ids) - lora.eval()(ids)).abs().max())
    lora.train()
    log(f"      before training, largest change in the outputs: {diff}  (B starts at zero)")
    g_full, o_full = one_step(full, stream)
    g_lora, o_lora = one_step(lora, stream)
    log("      after one AdamW step, measured:")
    log(f"         full fine-tuning: gradients {g_full / 1024:7.1f} KB, optimizer state {o_full / 1024:7.1f} KB")
    log(f"         LoRA:             gradients {g_lora / 1024:7.1f} KB, optimizer state {o_lora / 1024:7.1f} KB")
    adapter = {k: v for k, v in lora.state_dict().items() if "lora_" in k}
    log(f"      saved file: whole model {saved_bytes(model.state_dict()) / 1024:.0f} KB, "
        f"LoRA adapter only {saved_bytes(adapter) / 1024:.0f} KB")
    log("")

    counts = qwen_counts()
    adapter_16 = lora_count(16)
    log("   Qwen3-4B (counted from its config.json), LoRA rank 16 on every Linear layer, as in Ep 13")
    log(f"      parameters: {counts['total']:,}; LoRA trains {adapter_16:,} ({adapter_16 / counts['total']:.2%})")
    log(f"      gradients + fp32 copy + Adam at {ADAM_BYTES} bytes per trained parameter:")
    log(f"         full fine-tuning {counts['total'] * ADAM_BYTES / GB:6.1f} GB   LoRA {adapter_16 * ADAM_BYTES / GB:5.2f} GB")
    log(f"      adapter file at 4 bytes a number: {adapter_16 * 4 / 1e6:.1f} MB "
        f"(Ep 13's real adapter file: {EP13_ADAPTER_MB} MB; the fp16 model on the GPU in Ep 14: {EP13_MODEL_GB} GB)")
    log("      the share falls as models grow: rank 4 is big next to our 32-wide layers (12%), rank 16 is")
    log("      tiny next to Qwen's 2560-wide layers (under 1%)")
    log("      the frozen base still has to be in memory: QLoRA stores it in 4 bits to save that too (Q11)")
    return {"trainable": trainable, "total": total, "diff": diff, "opt_full": o_full, "opt_lora": o_lora,
            "qwen_adapter": adapter_16, "qwen_total": counts["total"]}


def main() -> None:
    report = Report("q10_why_lora_needs_little_memory", 10, QUESTION, ANSWER)
    run(report.log)
    report.finish(ONE_LINE)


if __name__ == "__main__":
    main()
