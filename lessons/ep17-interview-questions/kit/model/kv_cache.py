"""
The KV cache (Ep 16), written for Ep 7's MiniGPT.

Without a cache, every new token runs the WHOLE text through the model again, so the keys and values
of the old tokens are worked out again and again, though they never change (each token only looks back).
With a cache we keep each layer's and each head's keys and values, and for a new token we only work out
its own query, key and value, then let its query look at all the stored keys.

Same numbers, much less work. Both greedy loops below must give exactly the same tokens.
"""

from __future__ import annotations

import torch


from .attention import attention, causal_mask
from .gpt import MiniGPT


class KVCache:
    """keys[layer][head] and values[layer][head]: (1, tokens so far, head_size) each."""

    def __init__(self, num_layers: int, num_heads: int):
        self.keys = [[None] * num_heads for _ in range(num_layers)]
        self.values = [[None] * num_heads for _ in range(num_layers)]

    @property
    def length(self) -> int:
        first = self.keys[0][0]
        return 0 if first is None else first.shape[1]

    def add(self, layer: int, head: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store the new keys and values after the old ones, and return all of them."""
        if self.keys[layer][head] is not None:
            k = torch.cat([self.keys[layer][head], k], dim=1)
            v = torch.cat([self.values[layer][head], v], dim=1)
        self.keys[layer][head], self.values[layer][head] = k, v
        return k, v

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for row in self.keys + self.values for t in row if t is not None)


@torch.no_grad()
def forward_with_cache(model: MiniGPT, new_ids: torch.Tensor, cache: KVCache) -> torch.Tensor:
    """Run only the NEW tokens through the model; they look at the cached tokens and at each other."""
    start, n_new = cache.length, new_ids.shape[1]
    positions = torch.arange(start, start + n_new)
    x = model.token_embedding(new_ids) + model.position_embedding(positions)
    # new token i (at position start + i) may look at every cached token and at new tokens 0..i
    mask = causal_mask(start + n_new)[start:]
    for layer, block in enumerate(model.blocks):
        h = block.norm1(x)
        outs = []
        for head_no, head in enumerate(block.attention.heads):
            k, v = cache.add(layer, head_no, head.key(h), head.value(h))
            out, _ = attention(head.query(h), k, v, mask)
            outs.append(out)
        x = x + block.attention.dropout(block.attention.mix(torch.cat(outs, dim=-1)))
        x = x + block.feed_forward(block.norm2(x))
    return model.to_scores(model.final_norm(x))


@torch.no_grad()
def generate_greedy_without_cache(model: MiniGPT, ids: list[int], n_new: int) -> list[int]:
    """Every step runs the whole text again (up to the context length)."""
    model.eval()
    ids = list(ids)
    for _ in range(n_new):
        window = torch.tensor([ids[-model.config.context_length:]])
        ids.append(int(model(window)[0, -1].argmax()))
    return ids


@torch.no_grad()
def generate_greedy_with_cache(model: MiniGPT, ids: list[int], n_new: int) -> tuple[list[int], KVCache]:
    """The prompt goes through once; after that, one token per step. (Prompt + n_new must fit the context.)"""
    model.eval()
    if len(ids) + n_new > model.config.context_length:
        raise ValueError("this simple cache does not slide: prompt + new tokens must fit the context length")
    cache = KVCache(len(model.blocks), len(model.blocks[0].attention.heads))
    ids = list(ids)
    scores = forward_with_cache(model, torch.tensor([ids]), cache)
    for step in range(n_new):
        ids.append(int(scores[0, -1].argmax()))
        if step < n_new - 1:
            scores = forward_with_cache(model, torch.tensor([[ids[-1]]]), cache)
    return ids, cache


