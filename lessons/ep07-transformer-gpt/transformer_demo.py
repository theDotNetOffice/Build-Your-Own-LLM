"""
Ep 7: the Transformer and GPT architecture, part 1 of the code.

Run it from VS Code, PyCharm or a terminal:
    python transformer_demo.py

In the order of the video:
  1. Multi-head attention: four small heads instead of one big one
  2. The feed-forward layer: each token thinks on its own
  3. Residual connections: why deep stacks still learn
  4. LayerNorm: keeping every token's numbers in a steady range
  5. One token's journey through MiniGPT, with every shape printed
  6. Counting the parameters, and the same code at bigger sizes
  7. Where BERT fits: the same block, with or without the causal mask

Nothing is trained here, so it runs in a few seconds.
Results are printed and also saved in outputs/transformer_demo_report.txt.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from model import FeedForward, GPTConfig, MiniGPT, MultiHeadAttention, TransformerBlock, count_parameters
from tokenizer import BPETokenizer

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "team_log.txt"
OUT_DIR = HERE / "outputs"
VOCAB_SIZE = 512          # same tokenizer settings as Ep 5 and Ep 6
TRAIN_DAYS = 180
SEED = 2026
SENTENCE = "Monday stand-up. Priya fixed the login service"
DEEP_LAYERS = 24          # for the residual demo


def build_tokenizer() -> BPETokenizer:
    """Our Ep 4 tokenizer, trained on the same 180 days as in Ep 5 and Ep 6."""
    days = DATA_FILE.read_text(encoding="utf-8").strip().splitlines()
    tok = BPETokenizer()
    tok.train("\n".join(days[:TRAIN_DAYS]) + "\n", vocab_size=VOCAB_SIZE)
    return tok


def fmt(values, digits: int = 2) -> str:
    """A list of numbers as short text, for example [0.12, 0.50]."""
    return "[" + ", ".join(f"{v:.{digits}f}" for v in values) + "]"


def shape(t: torch.Tensor) -> str:
    return "(" + ", ".join(str(n) for n in t.shape) + ")"


def size(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


# ---------------------------------------------------------------------------
# 3. Residual connections: how much learning signal reaches the first layer?
# ---------------------------------------------------------------------------
def first_layer_gradient(use_residual: bool, embed_dim: int = 32) -> tuple[float, float]:
    """A stack of DEEP_LAYERS feed-forward layers, with or without 'x = x + layer(x)'.
    Returns the size of the gradient on the FIRST layer's weights, and on the LAST layer's."""
    torch.manual_seed(SEED)
    layers = nn.ModuleList(FeedForward(embed_dim) for _ in range(DEEP_LAYERS))
    x = torch.randn(8, 10, embed_dim)
    for layer in layers:
        x = x + layer(x) if use_residual else layer(x)
    loss = x.pow(2).mean()                       # any loss will do: we only want to see the gradient flow
    loss.backward()
    first = layers[0].net[0].weight.grad.norm().item()
    last = layers[-1].net[0].weight.grad.norm().item()
    return first, last


def main() -> list[str]:
    out = ["Ep 7: the Transformer and GPT architecture, worked through with real numbers", ""]
    OUT_DIR.mkdir(exist_ok=True)
    tok = build_tokenizer()
    ids = torch.tensor([tok.encode(SENTENCE)])
    labels = [tok.piece(i) for i in ids[0].tolist()]
    length = len(labels)

    # 1. Multi-head attention --------------------------------------------------------
    torch.manual_seed(SEED)
    embed = nn.Embedding(tok.vocab_size, 32)
    x = embed(ids)
    mha = MultiHeadAttention(embed_dim=32, num_heads=4, context_length=64)
    out.append("1. Multi-head attention: 4 heads of size 8 instead of 1 head of size 32")
    out.append(f"   sentence: {SENTENCE!r} -> {length} tokens: {labels}")
    out.append(f"   input x: {shape(x)}  (batch, tokens, embed_dim)")
    pieces = [head(x) for head in mha.heads]
    for i, p in enumerate(pieces, start=1):
        out.append(f"   head {i}: {shape(p)}")
    joined = torch.cat(pieces, dim=-1)
    out.append(f"   joined side by side: {shape(joined)}; after the mixing layer: {shape(mha.mix(joined))}")
    service = labels.index("·service")
    for i, head in enumerate(mha.heads, start=1):
        row = head.last_weights[0, service, :service + 1]
        best = int(row.argmax())
        out.append(f"   head {i}, row '·service': looks most at '{labels[best]}' ({float(row[best]):.2f})")
    out.append("   (untrained: the heads look at different places only by chance; training gives each a job)")
    one_big = 3 * 32 * 32
    out.append(f"   parameters: 1 head of size 32 = {one_big:,}; 4 heads of size 8 = "
               f"{sum(size(h) for h in mha.heads):,} + mixing layer {size(mha.mix):,} = {size(mha):,}")
    out.append("")

    # 2. Feed-forward ------------------------------------------------------------------
    torch.manual_seed(SEED)
    ff = FeedForward(32)
    hidden = ff.net[1](ff.net[0](x))
    out.append("2. The feed-forward layer: 32 -> 128 -> 32 for every token")
    out.append(f"   {shape(x)} -> widen {shape(hidden)} -> back {shape(ff(x))}")
    sample = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
    out.append(f"   GELU on {fmt(sample.tolist(), 1)}")
    out.append(f"        -> {fmt(nn.functional.gelu(sample).tolist())}")
    pos = labels.index("·Priya")
    changed = x.clone()
    changed[0, pos] = torch.randn(32)
    out.append(f"   change only token {pos} ('·Priya') -> which tokens' outputs change?")
    for name, layer in (("feed-forward    ", ff), ("causal attention", mha)):
        moved = (layer(x)[0] - layer(changed)[0]).abs().amax(dim=-1)
        out.append(f"      {name}: " + " ".join("yes" if m > 1e-6 else "no" for m in moved.tolist())
                   + f"   (tokens 0 to {length - 1})")
    out.append("   feed-forward works on each token alone; attention passes the change to the tokens after it")
    out.append(f"   parameters: 32 x 128 + 128 + 128 x 32 + 32 = {size(ff):,}")
    out.append("")

    # 3. Residual connections -----------------------------------------------------------
    out.append(f"3. Residual connections: a stack of {DEEP_LAYERS} feed-forward layers, one backward pass")
    for use_residual, name in ((False, "without residuals  x = layer(x)    "),
                               (True, "with residuals     x = x + layer(x)")):
        first, last = first_layer_gradient(use_residual)
        out.append(f"   {name}: gradient on layer 1 {first:.2e}, on layer {DEEP_LAYERS} {last:.2e}")
    out.append("   without the shortcut, almost no learning signal reaches the first layers")
    out.append("")

    # 4. LayerNorm ---------------------------------------------------------------------
    torch.manual_seed(SEED)
    vec = torch.randn(8) * 3 + 2
    mean, std = vec.mean(), vec.std(unbiased=False)
    by_hand = (vec - mean) / torch.sqrt(vec.var(unbiased=False) + 1e-5)
    ln = nn.LayerNorm(8)
    out.append("4. LayerNorm on one token's vector (8 numbers to keep it short)")
    out.append(f"   before: {fmt(vec.tolist())}  mean {mean:.2f}, spread {std:.2f}")
    out.append(f"   after:  {fmt(by_hand.tolist())}  mean {by_hand.mean():.2f}, spread {by_hand.std(unbiased=False):.2f}")
    out.append(f"   nn.LayerNorm gives the same numbers: {torch.allclose(ln(vec), by_hand, atol=1e-6)}")
    out.append(f"   it also learns a scale and a shift per number: {size(ln)} parameters for 8 numbers")
    out.append("")

    # 5. One token's journey -------------------------------------------------------------
    torch.manual_seed(SEED)
    config = GPTConfig(vocab_size=tok.vocab_size)
    model = MiniGPT(config)
    model.eval()
    out.append("5. One token's journey through MiniGPT (untrained), following '·service'")
    out.append(f"   config: {config}")
    with torch.no_grad():
        steps = [("token IDs", ids)]
        tokens = model.token_embedding(ids)
        steps.append(("token embedding", tokens))
        h = tokens + model.position_embedding(torch.arange(length))
        steps.append(("+ position embedding", h))
        for i, block in enumerate(model.blocks, start=1):
            a = h + block.attention(block.norm1(h))
            steps.append((f"block {i}: after attention + residual", a))
            h = a + block.feed_forward(block.norm2(a))
            steps.append((f"block {i}: after feed-forward + residual", h))
        normed = model.final_norm(h)
        steps.append(("final LayerNorm", normed))
        scores = model.to_scores(normed)
        steps.append(("output layer: scores", scores))
    for name, t in steps:
        if t.dim() == 2:
            out.append(f"   {name:<38} {shape(t):<14} '·service' = id {int(t[0, service])}")
        else:
            out.append(f"   {name:<38} {shape(t):<14} '·service' starts {fmt(t[0, service, :3].tolist())}")
    with torch.no_grad():
        same = torch.allclose(model(ids), scores, atol=1e-6)
    out.append(f"   same as calling model(ids): {same}")
    probs = torch.softmax(scores[0, service], dim=-1)
    top = torch.topk(probs, 3)
    out.append("   untrained guesses after '·service': "
               + ", ".join(f"'{tok.piece(int(i))}' {float(p):.4f}" for p, i in zip(top.values, top.indices))
               + f"  (1 / {tok.vocab_size} = {1 / tok.vocab_size:.4f})")
    out.append("")

    # 6. Parameter count -----------------------------------------------------------------
    out.append("6. Counting the parameters of this MiniGPT")
    parts = count_parameters(model)
    for name, n in parts.items():
        out.append(f"   {name:<28} {n:>9,}")
    d, v, c, layers = config.embed_dim, config.vocab_size, config.context_length, config.num_layers
    per_block = 4 * d * d + 2 * d * (4 * d) + (4 * d) + d + d + 4 * d   # attention + feed-forward + 2 LayerNorms
    formula = v * d + c * d + layers * per_block + 2 * d + d * v + v
    out.append(f"   by formula: {formula:,}  (matches: {formula == parts['total']})")
    out.append("   the same code with bigger settings (counted without using any memory):")
    sizes = [("our MiniGPT today", config),
             ("6 layers, 384 wide", GPTConfig(vocab_size=8192, context_length=256, embed_dim=384, num_heads=6, num_layers=6)),
             ("GPT-2 small settings", GPTConfig(vocab_size=50257, context_length=1024, embed_dim=768, num_heads=12, num_layers=12))]
    for name, cfg in sizes:
        with torch.device("meta"):
            big = MiniGPT(cfg)
        n = count_parameters(big)["total"]
        out.append(f"   {name:<22} vocab {cfg.vocab_size:>6,}, context {cfg.context_length:>5}, {cfg.num_layers:>2} layers, "
                   f"{cfg.num_heads:>2} heads, width {cfg.embed_dim:>3}: {n:>12,} parameters")
    output_layer = size(big.to_scores)
    out.append(f"   of those, the output layer alone is {output_layer:,}; sharing it with the token embedding "
               f"(weight tying, Ep 8) leaves {n - output_layer:,}")
    out.append("")

    # 7. BERT vs GPT -------------------------------------------------------------------------
    out.append("7. Where BERT fits: the same block, causal=True (GPT, decoder) or causal=False (BERT, encoder)")
    short = ids[:, -5:]
    short_labels = labels[-5:]
    x5 = embed(short)
    for causal, name in ((True, "decoder (GPT)"), (False, "encoder (BERT)")):
        torch.manual_seed(SEED)
        block = TransformerBlock(32, 4, 64, causal=causal)
        with torch.no_grad():
            block(x5)
        weights = block.attention.heads[0].last_weights[0]
        out.append(f"   {name}: head 1 weights, row = token that looks, column = token it looks at")
        out.append("      " + " " * 9 + "".join(f"{s:>9}" for s in short_labels))
        for label, row in zip(short_labels, weights.tolist()):
            out.append(f"      {label:>9}" + "".join(f"{w:>9.2f}" for w in row))
    out.append("")

    report = "\n".join(out)
    print(report)
    (OUT_DIR / "transformer_demo_report.txt").write_text(report + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
