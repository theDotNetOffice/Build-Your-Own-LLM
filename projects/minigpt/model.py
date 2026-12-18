"""
Ep 8: the MiniGPT model, moved into the project in one file.

The parts are the ones we wrote in Part B of the course:
  AttentionHead        Ep 6   one head: queries, keys, values and the causal mask
  MultiHeadAttention   Ep 7   several heads side by side, then a mixing layer
  FeedForward          Ep 7   per-token thinking: widen 4x, GELU, back
  TransformerBlock     Ep 7   LayerNorm -> attention -> add back, LayerNorm -> feed-forward -> add back
  MiniGPT              Ep 7   embeddings -> blocks -> final LayerNorm -> scores for every token

Three things are new in Ep 8, because this model is about 400 times bigger:
  1. weight tying     the output layer uses the same weights as the token embedding
  2. our own init     small random weights, and smaller still on the layers that add into the residual path
  3. fast attention   PyTorch's fused attention does the same maths as our Ep 6 code, faster

Run it to test the model on one real batch (after prepare_data.py):
    python model.py
    python model.py --preset sample
The report is printed and also saved in outputs/model_<preset>.txt.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from config import GPTConfig, OUTPUT_DIR, Preset, preset_from_command_line


# ---------------------------------------------------------------------------
# From Ep 6: one attention head
# ---------------------------------------------------------------------------
def causal_mask(length: int) -> torch.Tensor:
    """True where a position may look: itself and every position before it."""
    return torch.tril(torch.ones(length, length, dtype=torch.bool))


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Scaled dot-product attention, exactly as we wrote it in Ep 6."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return weights @ v, weights


class AttentionHead(nn.Module):
    """One self-attention head. fast=True uses PyTorch's fused attention (same result, less memory);
    fast=False uses our own attention() and keeps the weights so we can look at them."""

    def __init__(self, embed_dim: int, head_size: int, context_length: int, causal: bool = True,
                 fast: bool = True):
        super().__init__()
        self.query = nn.Linear(embed_dim, head_size, bias=False)
        self.key = nn.Linear(embed_dim, head_size, bias=False)
        self.value = nn.Linear(embed_dim, head_size, bias=False)
        self.causal = causal
        self.fast = fast
        self.register_buffer("mask", causal_mask(context_length), persistent=False)
        self.last_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.query(x), self.key(x), self.value(x)
        if self.fast:
            return F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        length = x.shape[1]
        out, weights = attention(q, k, v, self.mask[:length, :length] if self.causal else None)
        self.last_weights = weights.detach()
        return out


# ---------------------------------------------------------------------------
# From Ep 7: the Transformer block
# ---------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, context_length: int, dropout: float = 0.0):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must divide evenly by num_heads")
        head_size = embed_dim // num_heads
        self.heads = nn.ModuleList(
            AttentionHead(embed_dim, head_size, context_length) for _ in range(num_heads))
        self.mix = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.mix(torch.cat([head(x) for head in self.heads], dim=-1)))


class FeedForward(nn.Module):
    def __init__(self, embed_dim: int, hidden_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_mult * embed_dim),
            nn.GELU(),
            nn.Linear(hidden_mult * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, context_length: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadAttention(embed_dim, num_heads, context_length, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.feed_forward = FeedForward(embed_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x

    def residual_layers(self) -> list[nn.Linear]:
        """The two layers whose output is ADDED into the residual path."""
        return [self.attention.mix, self.feed_forward.net[2]]


# ---------------------------------------------------------------------------
# MiniGPT
# ---------------------------------------------------------------------------
class MiniGPT(nn.Module):
    """A decoder-only Transformer: it reads tokens left to right and predicts the next one."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.embed_dim)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config.embed_dim, config.num_heads, config.context_length, config.dropout)
            for _ in range(config.num_layers))
        self.final_norm = nn.LayerNorm(config.embed_dim)
        self.to_scores = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        self.init_weights()
        if config.tie_weights:
            # 1. Weight tying: one table of token vectors, used at the start AND at the end.
            #    Both have the shape (vocab_size, embed_dim), so they can be the same tensor.
            self.to_scores.weight = self.token_embedding.weight

    def init_weights(self) -> None:
        """2. Our init: every Linear and Embedding weight from a normal distribution with std 0.02,
        biases 0. The layers that add into the residual path get a smaller std, because each
        block adds two changes and a deep stack would otherwise grow its numbers layer by layer."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        residual_std = 0.02 / math.sqrt(2 * self.config.num_layers)
        for block in self.blocks:
            for layer in block.residual_layers():
                nn.init.normal_(layer.weight, mean=0.0, std=residual_std)

    def set_fast_attention(self, fast: bool) -> None:
        for module in self.modules():
            if isinstance(module, AttentionHead):
                module.fast = fast

    def forward(self, ids: torch.Tensor, targets: torch.Tensor | None = None):
        """ids: (batch, T) -> scores: (batch, T, vocab_size).
        With targets (batch, T), also return the average next-token loss."""
        length = ids.shape[1]
        if length > self.config.context_length:
            raise ValueError(f"at most {self.config.context_length} tokens fit in the context")
        positions = torch.arange(length, device=ids.device)
        x = self.drop(self.token_embedding(ids) + self.position_embedding(positions))
        for block in self.blocks:
            x = block(x)
        scores = self.to_scores(self.final_norm(x))
        if targets is None:
            return scores
        loss = F.cross_entropy(scores.reshape(-1, scores.shape[-1]), targets.reshape(-1))
        return scores, loss

    @torch.no_grad()
    def generate(self, ids: list[int], n_new: int, temperature: float = 1.0,
                 generator: torch.Generator | None = None) -> list[int]:
        """Add n_new tokens, one at a time (Ep 9 adds Top-K and Top-P)."""
        was_training = self.training
        self.eval()
        device = self.token_embedding.weight.device
        ids = list(ids)
        for _ in range(n_new):
            window = torch.tensor([ids[-self.config.context_length:]], device=device)
            probs = F.softmax(self(window)[0, -1].float().cpu() / temperature, dim=-1)
            ids.append(int(torch.multinomial(probs, 1, generator=generator)))
        self.train(was_training)
        return ids


def count_parameters(model: MiniGPT) -> dict[str, int]:
    """Learned numbers, part by part. A shared (tied) tensor is counted once."""
    def size(module: nn.Module) -> int:
        return sum(p.numel() for p in module.parameters())

    parts = {"token embedding": size(model.token_embedding),
             "position embedding": size(model.position_embedding)}
    per_block = size(model.blocks[0])
    parts[f"{len(model.blocks)} blocks x {per_block:,}"] = per_block * len(model.blocks)
    parts["final LayerNorm"] = size(model.final_norm)
    tied = model.to_scores.weight is model.token_embedding.weight
    parts["output layer" + (" (tied: shares the token embedding)" if tied else "")] = \
        0 if tied else size(model.to_scores)
    parts["total"] = sum(p.numel() for p in model.parameters())    # parameters() lists a shared tensor once
    return parts


# ---------------------------------------------------------------------------
# The forward-pass test (python model.py)
# ---------------------------------------------------------------------------
def run(preset: Preset, processed_dir: Path | None = None, log=print) -> dict:
    from data import load_tokenizer, make_batchers   # only needed for this test

    config = preset.model
    torch.manual_seed(preset.seed)
    model = MiniGPT(config)
    log(f"Ep 8: MiniGPT forward-pass test (preset: {preset.name})\n")
    log("1. The model")
    log(f"   {config}")
    parts = count_parameters(model)
    for name, n in parts.items():
        log(f"   {name:<48}{n:>12,}")
    log(f"   = {parts['total'] / 1e6:.2f} million parameters")

    log("\n2. Weight tying")
    log(f"   output layer and token embedding are the same tensor: "
        f"{model.to_scores.weight is model.token_embedding.weight}")
    untied = parts["total"] + config.vocab_size * config.embed_dim
    log(f"   without tying the model would have {untied:,} parameters; tying saves "
        f"{config.vocab_size * config.embed_dim:,} ({100 * config.vocab_size * config.embed_dim / untied:.1f}%)")

    log("\n3. Our init (measured standard deviation of the weights)")
    log(f"   token embedding:                  {model.token_embedding.weight.std():.4f}   (asked for 0.02)")
    log(f"   block 1 query layer, head 1:      {model.blocks[0].attention.heads[0].query.weight.std():.4f}")
    log(f"   block 1 mixing layer (residual):  {model.blocks[0].attention.mix.weight.std():.4f}   "
        f"(asked for 0.02 / sqrt(2 x {config.num_layers}) = {0.02 / math.sqrt(2 * config.num_layers):.4f})")

    log("\n4. One real batch through the untrained model")
    folder = Path(processed_dir or preset.processed_dir)
    if not (folder / "meta.json").exists():
        log(f"   no prepared data yet. Run first:  python prepare_data.py --preset {preset.name}")
        return {"parameters": parts["total"]}
    tok = load_tokenizer(preset, processed_dir)
    train, _ = make_batchers(preset, processed_dir=processed_dir)
    x, y = train.get_batch()
    model.eval()                                   # no dropout for this test
    start = time.time()
    with torch.no_grad():
        scores, loss = model(x, y)
    seconds = time.time() - start
    log(f"   ids {tuple(x.shape)} -> scores {tuple(scores.shape)}  (batch, positions, vocabulary)")
    log(f"   loss: {loss.item():.3f}   a model that spreads its guess evenly over {config.vocab_size:,} tokens: "
        f"ln({config.vocab_size:,}) = {math.log(config.vocab_size):.3f}")
    probs = F.softmax(scores[0, -1], dim=-1)
    log(f"   largest probability for the last position: {probs.max():.5f}   (1 / {config.vocab_size:,} = "
        f"{1 / config.vocab_size:.5f})")
    log(f"   one forward pass took {seconds:.2f} s on the CPU ({x.numel():,} tokens)")

    log("\n5. Checks")
    model.set_fast_attention(False)
    with torch.no_grad():
        slow = model(x)
    model.set_fast_attention(True)
    diff = (slow - scores).abs().max().item()
    log(f"   fast attention equals our Ep 6 attention: {diff < 1e-4}   (largest difference {diff:.1e})")
    changed = x.clone()
    changed[:, -1] = (changed[:, -1] + 1) % config.vocab_size
    with torch.no_grad():
        after = model(changed)
    same_before = torch.allclose(after[:, :-1], scores[:, :-1], atol=1e-5)
    log(f"   changing the LAST token leaves every earlier position's scores the same: {same_before}")
    model.train()
    _, train_loss = model(x, y)
    train_loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None]
    log(f"   after loss.backward(), every parameter has a gradient: {not no_grad}")

    log("\n6. What the untrained model writes")
    prompt = "Once upon a time"
    gen = torch.Generator().manual_seed(preset.seed)
    out_ids = model.generate(tok.encode(prompt), n_new=20, generator=gen)
    log(f"   {tok.decode(out_ids)!r}")
    log("   random tokens: the architecture works, it just has not learned anything yet. That is Ep 9.")
    return {"parameters": parts["total"], "loss": loss.item(), "ln_vocab": math.log(config.vocab_size),
            "fast_equals_slow": diff < 1e-4, "causal": same_before}


def main() -> None:
    preset = preset_from_command_line("Ep 8: test MiniGPT on one real batch")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(line: str = "") -> None:
        print(line)
        lines.append(line)

    run(preset, log=log)
    report = OUTPUT_DIR / f"model_{preset.name}.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport saved to outputs/{report.name}")


if __name__ == "__main__":
    main()
