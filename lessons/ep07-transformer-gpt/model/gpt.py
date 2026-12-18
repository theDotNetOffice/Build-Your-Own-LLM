"""
Ep 7: the full GPT model, MiniGPT.

    token IDs
      -> token embedding + position embedding        (what the token is, and where it is)
      -> TransformerBlock x num_layers               (look at earlier tokens, then think)
      -> final LayerNorm
      -> output layer                                (a score for every token in the vocabulary)

In Ep 8 this file moves into the MiniGPT project and we train a bigger one.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .block import TransformerBlock


@dataclass
class GPTConfig:
    """Every size setting in one place, so a bigger model is only a change of numbers."""
    vocab_size: int = 512
    context_length: int = 64
    embed_dim: int = 32
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.0      # 0.1 to 0.2 for small data; 0 when generating (model.eval() turns it off)


class MiniGPT(nn.Module):
    """A decoder-only Transformer: it reads tokens left to right and predicts the next one."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.embed_dim)
        self.blocks = nn.ModuleList(
            TransformerBlock(config.embed_dim, config.num_heads, config.context_length, causal=True,
                             dropout=config.dropout)
            for _ in range(config.num_layers)
        )
        self.final_norm = nn.LayerNorm(config.embed_dim)
        self.to_scores = nn.Linear(config.embed_dim, config.vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # ids: (batch, T) -> scores: (batch, T, vocab_size), one row of scores per position
        length = ids.shape[1]
        if length > self.config.context_length:
            raise ValueError(f"at most {self.config.context_length} tokens fit in the context")
        positions = torch.arange(length, device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        return self.to_scores(self.final_norm(x))

    @torch.no_grad()
    def generate(self, ids: list[int], n_new: int, temperature: float = 1.0,
                 generator: torch.Generator | None = None) -> list[int]:
        """Add n_new tokens, one at a time. The model always reads the last context_length tokens."""
        was_training = self.training
        self.eval()
        ids = list(ids)
        for _ in range(n_new):
            window = torch.tensor([ids[-self.config.context_length:]])
            scores = self(window)[0, -1] / temperature
            probs = F.softmax(scores, dim=-1)
            ids.append(int(torch.multinomial(probs, 1, generator=generator)))
        self.train(was_training)
        return ids


def count_parameters(model: MiniGPT) -> dict[str, int]:
    """How many numbers the model learns, part by part."""
    def size(module: nn.Module) -> int:
        return sum(p.numel() for p in module.parameters())

    parts = {
        "token embedding": size(model.token_embedding),
        "position embedding": size(model.position_embedding),
    }
    for i, block in enumerate(model.blocks, start=1):
        parts[f"block {i}: attention"] = size(block.attention)
        parts[f"block {i}: feed-forward"] = size(block.feed_forward)
        parts[f"block {i}: 2 LayerNorms"] = size(block.norm1) + size(block.norm2)
    parts["final LayerNorm"] = size(model.final_norm)
    parts["output layer"] = size(model.to_scores)
    parts["total"] = size(model)
    return parts
