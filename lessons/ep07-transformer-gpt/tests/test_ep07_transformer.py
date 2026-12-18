"""Tests for Ep 7: multi-head attention, the Transformer block, MiniGPT and the encoder. Run with:  pytest"""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from torch import nn
import torch.nn.functional as F

LESSON = Path(__file__).resolve().parents[1]
# Other lessons also have folders called "model" and "tokenizer": make sure we import this lesson's.
for name in [m for m in sys.modules if m.split(".")[0] in ("model", "tokenizer", "train_gpt")]:
    if not str(getattr(sys.modules[name], "__file__", "")).startswith(str(LESSON)):
        del sys.modules[name]
sys.path.insert(0, str(LESSON))
import bert_vs_gpt  # noqa: E402
import train_gpt  # noqa: E402
from model import (FeedForward, GPTConfig, MiniGPT, MultiHeadAttention,  # noqa: E402
                   TransformerBlock, count_parameters)

_spec = importlib.util.spec_from_file_location("ep07_make_team_log", LESSON / "data" / "make_team_log.py")
_generator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_generator)

SMALL = GPTConfig(vocab_size=50, context_length=16, embed_dim=16, num_heads=4, num_layers=2)


def test_team_log_matches_its_generator():
    assert (LESSON / "data" / "team_log.txt").read_text(encoding="utf-8") == _generator.make_text()


def test_multi_head_shapes_and_parameter_count():
    mha = MultiHeadAttention(embed_dim=32, num_heads=4, context_length=64)
    out = mha(torch.randn(2, 10, 32))
    assert out.shape == (2, 10, 32)
    assert all(head.query.out_features == 8 for head in mha.heads)
    assert sum(p.numel() for p in mha.parameters()) == 3 * 32 * 32 + 32 * 32 + 32   # 4,128
    with pytest.raises(ValueError):
        MultiHeadAttention(embed_dim=30, num_heads=4, context_length=64)


def test_feed_forward_works_on_each_token_alone():
    torch.manual_seed(0)
    ff = FeedForward(16)
    x = torch.randn(1, 6, 16)
    changed = x.clone()
    changed[0, 2] = torch.randn(16)
    moved = (ff(x)[0] - ff(changed)[0]).abs().amax(dim=-1)
    assert moved[2] > 0
    assert torch.all(moved[torch.arange(6) != 2] == 0)


def test_block_keeps_the_shape_and_is_causal():
    """Change only the last token: no earlier output of a causal block may change."""
    torch.manual_seed(0)
    block = TransformerBlock(16, 4, context_length=8, causal=True)
    x = torch.randn(1, 8, 16)
    changed = x.clone()
    changed[0, -1] = torch.randn(16)
    assert block(x).shape == x.shape
    assert torch.equal(block(x)[0, :-1], block(changed)[0, :-1])
    encoder = TransformerBlock(16, 4, context_length=8, causal=False)
    assert not torch.allclose(encoder(x)[0, :-1], encoder(changed)[0, :-1])


def test_residual_connection_keeps_the_input():
    """If the attention and feed-forward layers output zeros, the block must return its input unchanged."""
    block = TransformerBlock(16, 4, context_length=8)
    for layer in (block.attention.mix, block.feed_forward.net[2]):
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
    x = torch.randn(1, 8, 16)
    assert torch.equal(block(x), x)


def test_minigpt_shapes_and_context_limit():
    torch.manual_seed(0)
    model = MiniGPT(SMALL)
    assert model(torch.randint(0, 50, (3, 16))).shape == (3, 16, 50)
    with pytest.raises(ValueError):
        model(torch.randint(0, 50, (1, 17)))
    ids = model.generate([1, 2, 3], 20, generator=torch.Generator().manual_seed(0))
    assert len(ids) == 23 and all(0 <= i < 50 for i in ids)


def test_parameter_count_matches_the_formula():
    model = MiniGPT(GPTConfig(vocab_size=440))
    parts = count_parameters(model)
    d, v, c = 32, 440, 64
    per_block = (3 * d * d + d * d + d) + (d * 4 * d + 4 * d + 4 * d * d + d) + 4 * d
    assert parts["total"] == v * d + c * d + 2 * per_block + 2 * d + d * v + v == 55_928
    assert parts["total"] == sum(n for k, n in parts.items() if k != "total")


def test_dropout_is_off_after_eval():
    torch.manual_seed(0)
    model = MiniGPT(GPTConfig(vocab_size=50, context_length=16, embed_dim=16, num_heads=4, num_layers=2,
                              dropout=0.5))
    ids = torch.randint(0, 50, (1, 16))
    model.eval()
    assert torch.equal(model(ids), model(ids))
    model.train()
    assert not torch.equal(model(ids), model(ids))


@pytest.fixture(scope="module")
def tok():
    return train_gpt.build_tokenizer(train_gpt.load_days())


def test_minigpt_learns_the_team_log(tok):
    torch.manual_seed(0)
    model = MiniGPT(GPTConfig(vocab_size=tok.vocab_size))
    days = [train_gpt.encode_day(tok, d) for d in train_gpt.load_days()[:10]]
    before = train_gpt.day_loss(model, days)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(100):
        loss = sum(F.cross_entropy(model(d[:-1].unsqueeze(0))[0], d[1:]) for d in days)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert train_gpt.day_loss(model, days) < before / 2


def test_masked_word_model_and_the_word_after_a_name(tok):
    model = bert_vs_gpt.MaskedWordModel(tok.vocab_size, causal=False)
    assert model.token_embedding.num_embeddings == tok.vocab_size + 1     # the extra [MASK] token
    days = [train_gpt.encode_day(tok, d)[:-1] for d in train_gpt.load_days()[180:]]
    spots = bert_vs_gpt.word_after_name_spots(tok, days)
    names = {tok.encode(" " + n)[0] for n in bert_vs_gpt.NAMES}
    assert len(spots) == 59
    assert all(int(days[d][pos - 1]) in names for d, pos in spots)
    x, hidden = bert_vs_gpt.hide_tokens(days[0], model.mask_id, torch.Generator().manual_seed(0))
    assert torch.all(x[hidden] == model.mask_id) and torch.equal(x[~hidden], days[0][~hidden])
