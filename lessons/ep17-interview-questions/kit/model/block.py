"""
Ep 7: the Transformer block, built from the attention head we wrote in Ep 6.

Three pieces, then the block that joins them:
  MultiHeadAttention   several AttentionHeads side by side, joined and mixed
  FeedForward          a small two-layer network that works on each token alone
  TransformerBlock     LayerNorm -> attention -> add back, LayerNorm -> feed-forward -> add back

The same block is used by MiniGPT (causal=True, it may only look back)
and by the BERT-style encoder in bert_vs_gpt.py (causal=False, it looks both ways).
"""

from __future__ import annotations

import torch
from torch import nn

from .attention import AttentionHead


class MultiHeadAttention(nn.Module):
    """num_heads attention heads, each with its own query, key and value layers.

    Each head works on a smaller size (embed_dim // num_heads), so 4 heads cost about
    the same as one big head, but each can learn to look for something different.
    """

    def __init__(self, embed_dim: int, num_heads: int, context_length: int, causal: bool = True,
                 dropout: float = 0.0):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must divide evenly by num_heads")
        head_size = embed_dim // num_heads
        self.heads = nn.ModuleList(
            AttentionHead(embed_dim, head_size, context_length, causal) for _ in range(num_heads)
        )
        self.mix = nn.Linear(embed_dim, embed_dim)   # lets what the heads found be combined
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, T, embed_dim) -> each head: (batch, T, head_size)
        found = torch.cat([head(x) for head in self.heads], dim=-1)   # (batch, T, embed_dim) again
        return self.dropout(self.mix(found))


class FeedForward(nn.Module):
    """Per-token thinking: widen to 4 x embed_dim, GELU, then back to embed_dim.

    Attention moves information BETWEEN tokens. This layer works on each token by itself,
    using what attention just brought in.
    """

    def __init__(self, embed_dim: int, hidden_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_mult * embed_dim),
            nn.GELU(),                                   # a smooth "keep positives, shrink negatives"
            nn.Linear(hidden_mult * embed_dim, embed_dim),
            nn.Dropout(dropout),                         # training only: switch off a few numbers at random
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """One Transformer block (pre-LayerNorm, as in GPT models):

        x = x + attention(LayerNorm(x))      tokens look at each other
        x = x + feed_forward(LayerNorm(x))   each token thinks about what it found

    The "x +" parts are the residual connections: the block only adds a change,
    so the token's own vector always gets through.
    """

    def __init__(self, embed_dim: int, num_heads: int, context_length: int, causal: bool = True,
                 dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadAttention(embed_dim, num_heads, context_length, causal, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.feed_forward = FeedForward(embed_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x                                         # same shape in and out: (batch, T, embed_dim)
