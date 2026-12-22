"""
MiniGPT from Ep 7, with one extra setting for Ep 17.

    token IDs
      -> token embedding + position embedding        (what the token is, and where it is)
      -> TransformerBlock x num_layers               (look at other tokens, then think)
      -> final LayerNorm
      -> output layer                                (a score for every token in the vocabulary)

New here: GPTConfig.causal. True (the normal GPT) lets every token look only back.
False removes the causal mask, which Q5 uses to show what goes wrong.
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
    dropout: float = 0.0
    causal: bool = True       # Ep 17, Q5: False removes the causal mask


class MiniGPT(nn.Module):
    """A decoder-only Transformer: it reads tokens left to right and predicts the next one."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.embed_dim)
        self.blocks = nn.ModuleList(
            TransformerBlock(config.embed_dim, config.num_heads, config.context_length,
                             causal=config.causal, dropout=config.dropout)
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
    def next_token_probs(self, ids: list[int]) -> torch.Tensor:
        """Probabilities for the next token after ids (the model reads the last context_length tokens)."""
        window = torch.tensor([ids[-self.config.context_length:]])
        return F.softmax(self(window)[0, -1], dim=-1)


def count_parameters(model: MiniGPT) -> int:
    return sum(p.numel() for p in model.parameters())
