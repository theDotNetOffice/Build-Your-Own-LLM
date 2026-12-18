"""
Ep 6: attention explained with real numbers, part 1 of the code.

Run it from VS Code, PyCharm or a terminal:
    python attention_demo.py

In the order of the video:
  1. Why RNNs struggled: an early word fades out of a running memory
  2. Query, key and value with library cards, worked out by hand
  3. Why we divide by the square root of d
  4. One self-attention head on a real sentence: shapes and the attention matrix
  5. The causal mask: no peeking at later tokens, and a test that proves it

Nothing is trained here, so it runs in about a second.
Results are printed and also saved in outputs/attention_demo_report.txt.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from model import AttentionHead, attention, causal_mask
from tokenizer import BPETokenizer

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "team_log.txt"
OUT_DIR = HERE / "outputs"
VOCAB_SIZE = 512          # same tokenizer settings as Ep 5
TRAIN_DAYS = 180
EMBED_DIM = 16
HEAD_SIZE = 16
SEED = 2026
SENTENCE = " Priya fixed the login service"


def build_tokenizer() -> BPETokenizer:
    """Our Ep 4 tokenizer, trained on the same 180 days as in Ep 5."""
    days = DATA_FILE.read_text(encoding="utf-8").strip().splitlines()
    tok = BPETokenizer()
    tok.train("\n".join(days[:TRAIN_DAYS]) + "\n", vocab_size=VOCAB_SIZE)
    return tok


def fmt(values, digits: int = 2) -> str:
    """A list of numbers as short text, for example [0.12, 0.50]."""
    return "[" + ", ".join(f"{v:.{digits}f}" for v in values) + "]"


def matrix_lines(weights: torch.Tensor, labels: list[str], indent: str = "   ") -> list[str]:
    """An attention matrix as a small table: one row per query, one column per key."""
    width = max(len(s) for s in labels) + 1
    lines = [indent + " " * width + "".join(f"{s:>9}" for s in labels)]
    for label, row in zip(labels, weights.tolist()):
        lines.append(indent + f"{label:>{width}}" + "".join(f"{v:>9.2f}" for v in row))
    return lines


# ---------------------------------------------------------------------------
# 1. Why RNNs struggled
# ---------------------------------------------------------------------------
def first_token_share(length: int, keep: float = 0.5) -> float:
    """A running memory: memory = keep * memory + (1 - keep) * new_token.
    How much of the FIRST token is still in the memory after `length` tokens?"""
    return (1 - keep) * keep ** (length - 1)


# ---------------------------------------------------------------------------
# 2. Library cards: hand-made queries, keys and values
# ---------------------------------------------------------------------------
# Two numbers per vector: [is about a service, is about a person]
CARD_WORDS = ["Priya", "fixed", "the", "login", "service"]
CARD_KEYS = torch.tensor([[0.0, 2.0],     # Priya:   a person
                          [0.5, 0.5],     # fixed:   a little of both
                          [0.0, 0.0],     # the:     nothing to offer
                          [2.0, 0.0],     # login:   a service name
                          [1.0, 0.0]])    # service: about services, but not which one
CARD_VALUES = torch.tensor([[0.0, 1.0],
                            [0.2, 0.2],
                            [0.0, 0.0],
                            [1.0, 0.0],
                            [0.5, 0.0]])
CARD_QUERY = torch.tensor([[2.0, 0.0]])   # "service" asks: which service am I?


def main() -> list[str]:
    out = ["Ep 6: attention explained with real numbers", ""]
    OUT_DIR.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_grad_enabled(False)          # nothing is trained in this script

    # 1. Why RNNs struggled -----------------------------------------------------
    out.append("1. Why RNNs struggled: one running memory, updated one token at a time")
    for length in (2, 5, 10, 20):
        out.append(f"   after {length:>2} tokens, share of the first token left in the memory: "
                   f"{first_token_share(length):.6f}")
    out.append("   steps that must run one after another for 20 tokens: RNN 20, attention 1 (one matrix multiply)")
    out.append("")

    # 2. Q, K, V by hand ----------------------------------------------------------
    d_k = CARD_KEYS.shape[1]
    raw = CARD_QUERY @ CARD_KEYS.T
    scaled = raw / math.sqrt(d_k)
    weights = F.softmax(scaled, dim=-1)
    mixed = weights @ CARD_VALUES
    out.append("2. Query, key and value with library cards (hand-made numbers, d_k = 2)")
    out.append(f"   query of 'service' (what it looks for): {fmt(CARD_QUERY[0], 1)}")
    for word, key, value in zip(CARD_WORDS, CARD_KEYS, CARD_VALUES):
        out.append(f"   {word:>8}: key {fmt(key, 1)}  value {fmt(value, 1)}")
    out.append(f"   scores q.k:               {fmt(raw[0])}")
    out.append(f"   divided by sqrt(2) = {math.sqrt(d_k):.3f}: {fmt(scaled[0])}")
    out.append(f"   softmax (weights):        {fmt(weights[0])}  sum {float(weights.sum()):.2f}")
    out.append(f"   output = weights x values: {fmt(mixed[0], 3)}")
    same, _ = attention(CARD_QUERY, CARD_KEYS, CARD_VALUES)
    out.append(f"   our attention() function gives the same output: {torch.allclose(same, mixed)}")
    out.append("")

    # 3. Why divide by sqrt(d) ----------------------------------------------------
    out.append("3. Why divide by sqrt(d): random queries and keys, 8 keys each, 2,000 tries")
    gen = torch.Generator().manual_seed(SEED)
    for d in (2, 16, 64, 512):
        q = torch.randn(2000, 1, d, generator=gen)
        k = torch.randn(2000, 8, d, generator=gen)
        dots = (q @ k.transpose(-2, -1)).squeeze(1)
        top_raw = F.softmax(dots, dim=-1).max(dim=-1).values.mean()
        top_scaled = F.softmax(dots / math.sqrt(d), dim=-1).max(dim=-1).values.mean()
        out.append(f"   d = {d:>3}: spread of scores {float(dots.std()):6.2f} -> after / sqrt(d) "
                   f"{float((dots / math.sqrt(d)).std()):.2f};  biggest weight: "
                   f"not scaled {float(top_raw):.2f}, scaled {float(top_scaled):.2f}")
    out.append("")

    # 4. One self-attention head ----------------------------------------------------
    tok = build_tokenizer()
    ids = torch.tensor([tok.encode(SENTENCE)])                   # (1, 5)
    labels = tok.pieces(SENTENCE)
    table = nn.Embedding(tok.vocab_size, EMBED_DIM)              # random, untrained token vectors
    x = table(ids)                                               # (1, 5, 16)
    head = AttentionHead(EMBED_DIM, HEAD_SIZE, context_length=8, causal=False)
    q, k, v = head.query(x), head.key(x), head.value(x)
    no_mask_out = head(x)
    out.append("4. One self-attention head (untrained, random numbers)")
    out.append(f"   {labels} -> ids {ids[0].tolist()}")
    out.append(f"   x {tuple(x.shape)} -> q {tuple(q.shape)}, k {tuple(k.shape)}, v {tuple(v.shape)}")
    out.append(f"   scores q @ k^T: {tuple((q @ k.transpose(-2, -1)).shape)} -> output {tuple(no_mask_out.shape)}")
    out.append(f"   parameters in the head: 3 x {EMBED_DIM} x {HEAD_SIZE} = "
               f"{sum(p.numel() for p in head.parameters()):,}")
    out.append("   attention matrix (row = the token that looks, column = the token it looks at):")
    out.extend(matrix_lines(head.last_weights[0], labels))
    out.append(f"   every row adds up to 1: {torch.allclose(head.last_weights.sum(-1), torch.ones(1, 5))}")
    out.append("")

    # 5. The causal mask --------------------------------------------------------------
    head.causal = True
    masked_out = head(x)
    out.append("5. The causal mask: a token may look at itself and earlier tokens only")
    out.append("   mask (1 = may look):")
    for label, row in zip(labels, causal_mask(len(labels)).int().tolist()):
        out.append(f"   {label:>9}  {row}")
    scores = q @ k.transpose(-2, -1) / math.sqrt(HEAD_SIZE)
    hidden = scores[0].masked_fill(~causal_mask(len(labels)), float("-inf"))
    out.append(f"   row for '·fixed' before the mask: {fmt(scores[0, 1])}")
    out.append(f"   row for '·fixed' after the mask:  [{', '.join(f'{s:.2f}' for s in hidden[1].tolist())}]")
    out.append("   attention matrix with the mask:")
    out.extend(matrix_lines(head.last_weights[0], labels))

    # The test: change the LAST token and see which outputs change.
    changed_text = " Priya fixed the login build"
    x2 = table(torch.tensor([tok.encode(changed_text)]))
    masked_diff = (head(x2) - masked_out)[0, :-1].abs().max()
    head.causal = False
    open_diff = (head(x2) - no_mask_out)[0, :-1].abs().max()
    head.causal = True
    out.append(f"   change the last token: {tok.pieces(changed_text)[-1]!r} instead of {labels[-1]!r}")
    out.append(f"   biggest change in the outputs of the first 4 tokens: with mask {float(masked_diff):.6f}, "
               f"without mask {float(open_diff):.6f}")
    built_in = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out.append(f"   our masked head matches PyTorch's built-in attention: "
               f"{torch.allclose(built_in, masked_out, atol=1e-6)}")
    out.append("")
    torch.set_grad_enabled(True)

    report = "\n".join(out)
    print(report)
    (OUT_DIR / "attention_demo_report.txt").write_text(report + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
