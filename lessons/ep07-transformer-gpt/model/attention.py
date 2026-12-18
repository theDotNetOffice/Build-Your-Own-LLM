"""
Ep 6: one self-attention head, written from scratch.

Three small pieces, used by attention_demo.py and train_attention.py:
  causal_mask()   which positions each position is allowed to look at
  attention()     scaled dot-product attention: scores, softmax, weighted sum
  AttentionHead   an nn.Module that makes the queries, keys and values itself

We reuse AttentionHead in Ep 7, where several heads run side by side.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def causal_mask(length: int) -> torch.Tensor:
    """True where a position may look: itself and every position before it.

    For length 4 this is the lower triangle:
        [[T, F, F, F],
         [T, T, F, F],
         [T, T, T, F],
         [T, T, T, T]]
    """
    return torch.tril(torch.ones(length, length, dtype=torch.bool))


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Scaled dot-product attention.

    q, k: (..., T, d_k)   one query and one key per position
    v:    (..., T, d_v)   one value per position
    mask: (T, T) of True/False, or None to let every position see every other
    Returns the output (..., T, d_v) and the attention weights (..., T, T).
    """
    d_k = q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)          # how well each query matches each key
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))        # a hidden position gets weight 0 after softmax
    weights = F.softmax(scores, dim=-1)                          # every row adds up to 1
    return weights @ v, weights                                  # each output is a weighted mix of values


class AttentionHead(nn.Module):
    """One self-attention head: every token makes a query, a key and a value from its own vector."""

    def __init__(self, embed_dim: int, head_size: int, context_length: int, causal: bool = True):
        super().__init__()
        self.query = nn.Linear(embed_dim, head_size, bias=False)   # what this token is looking for
        self.key = nn.Linear(embed_dim, head_size, bias=False)     # what this token offers to be found by
        self.value = nn.Linear(embed_dim, head_size, bias=False)   # what this token hands over when picked
        self.causal = causal
        # A buffer moves with the model to the GPU and is not trained.
        self.register_buffer("mask", causal_mask(context_length), persistent=False)
        self.last_weights: torch.Tensor | None = None              # kept so we can look at them

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, T, embed_dim) -> q, k, v: (batch, T, head_size)
        length = x.shape[1]
        q, k, v = self.query(x), self.key(x), self.value(x)
        mask = self.mask[:length, :length] if self.causal else None
        out, weights = attention(q, k, v, mask)
        self.last_weights = weights.detach()
        return out                                                  # (batch, T, head_size)
