"""
Ep 10: number formats and quantization, written by hand so you can see every step.

Used by memory_calc.py (to measure the error of each format on real MiniGPT weights) and by
lora_from_scratch.py (QLoRA: LoRA trained on top of a 4-bit base model).

Quantizing means storing each weight with fewer bits. We cut a weight matrix into blocks of
64 numbers. For each block we keep ONE full-size number, the scale (the largest absolute value
in the block), and for every weight only a small code: which of a few fixed levels between
-1 and 1 is closest to weight / scale. To use the weight again: level[code] x scale.

  int8      255 evenly spaced levels  -> 1 byte per weight
  int4      15 evenly spaced levels   -> half a byte per weight
  nf4-style 16 levels placed by the bell curve, where most weights are -> half a byte per weight
            (the idea behind NF4, the 4-bit format QLoRA uses; our levels are our own)
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

BLOCK = 64   # weights per block: one scale for every 64 weights


def even_levels(bits: int) -> torch.Tensor:
    """Evenly spaced levels from -1 to 1 with a level at exactly 0: 255 for int8, 15 for int4."""
    top = 2 ** (bits - 1) - 1                      # 127 for 8 bits, 7 for 4 bits
    return torch.arange(-top, top + 1, dtype=torch.float32) / top


def bell_curve_levels(n: int = 16) -> torch.Tensor:
    """n levels placed where a bell-shaped (normal) set of weights is most crowded.
    Level i is the point that has (i + 0.5) / n of a normal distribution below it,
    then everything is divided by the largest so the levels run from -1 to 1."""
    normal = torch.distributions.Normal(0.0, 1.0)
    probs = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    levels = normal.icdf(probs)
    return (levels / levels.abs().max()).float()


LEVELS = {"int8": even_levels(8), "int4": even_levels(4), "nf4-style": bell_curve_levels(16)}
BITS = {"int8": 8, "int4": 4, "nf4-style": 4}


def quantize(weight: torch.Tensor, levels: torch.Tensor, block: int = BLOCK) -> tuple[torch.Tensor, torch.Tensor]:
    """weight (any shape, numel divisible by block) -> (codes as uint8, one scale per block)."""
    blocks = weight.detach().float().reshape(-1, block)
    scales = blocks.abs().amax(dim=1).clamp(min=1e-12)          # the largest |w| in each block
    scaled = blocks / scales[:, None]                           # now every value is in [-1, 1]
    codes = (scaled[..., None] - levels).abs().argmin(dim=-1)   # the nearest level
    return codes.to(torch.uint8), scales


def dequantize(codes: torch.Tensor, scales: torch.Tensor, levels: torch.Tensor, shape) -> torch.Tensor:
    codes = codes.long().reshape(len(scales), -1)                 # one row per block
    return (levels[codes] * scales[:, None]).reshape(shape)


def round_trip(weight: torch.Tensor, fmt: str) -> torch.Tensor:
    """The weight after storing it in fmt and reading it back."""
    if fmt == "fp32":
        return weight.float()
    if fmt in ("bf16", "fp16"):
        return weight.to(getattr(torch, "bfloat16" if fmt == "bf16" else "float16")).float()
    codes, scales = quantize(weight, LEVELS[fmt])
    return dequantize(codes, scales, LEVELS[fmt], weight.shape)


def pack_4bit(codes: torch.Tensor) -> torch.Tensor:
    """Two 4-bit codes in one byte: the first in the low half, the second in the high half."""
    codes = codes.reshape(-1, 2)
    return (codes[:, 0] | (codes[:, 1] << 4)).to(torch.uint8)


def unpack_4bit(packed: torch.Tensor) -> torch.Tensor:
    return torch.stack([packed & 0x0F, packed >> 4], dim=1).reshape(-1)


class Linear4bit(nn.Module):
    """A frozen Linear layer whose weight is stored in 4 bits (nf4-style), plus one fp32 scale
    per 64 weights. Every forward pass unpacks the weight to fp32 for the maths, then throws
    the fp32 copy away: memory holds only the small version."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        codes, scales = quantize(linear.weight, LEVELS["nf4-style"])
        self.register_buffer("packed", pack_4bit(codes))
        self.register_buffer("scales", scales)
        self.register_buffer("levels", LEVELS["nf4-style"].clone())
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())

    @property
    def weight(self) -> torch.Tensor:
        return dequantize(unpack_4bit(self.packed), self.scales, self.levels,
                          (self.out_features, self.in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

    def stored_bytes(self) -> int:
        return sum(b.numel() * b.element_size() for b in (self.packed, self.scales)) + \
            (0 if self.bias is None else self.bias.numel() * self.bias.element_size())


def bytes_per_weight(fmt: str, block: int = BLOCK, scale_bytes: int = 4) -> float:
    """Average bytes per weight, counting the scales too."""
    if fmt == "fp32":
        return 4.0
    if fmt in ("bf16", "fp16"):
        return 2.0
    return BITS[fmt] / 8 + scale_bytes / block


def error_report(weight: torch.Tensor, formats=("bf16", "int8", "int4", "nf4-style")) -> dict[str, float]:
    """Average absolute error of each format, as a share of the average absolute weight."""
    size = weight.abs().mean().item()
    return {fmt: (round_trip(weight, fmt) - weight).abs().mean().item() / size for fmt in formats}


if __name__ == "__main__":
    print("int4 levels:      ", [round(v, 3) for v in LEVELS["int4"].tolist()])
    print("nf4-style levels: ", [round(v, 3) for v in LEVELS["nf4-style"].tolist()])
    print("(run memory_calc.py for the full report)")
