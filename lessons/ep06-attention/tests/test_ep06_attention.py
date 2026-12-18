"""Tests for Ep 6: attention, the causal mask and a one-head language model. Run with:  pytest"""
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

LESSON = Path(__file__).resolve().parents[1]
# Other lessons also have folders called "model" and "tokenizer": make sure we import this lesson's.
for name in [m for m in sys.modules if m.split(".")[0] in ("model", "tokenizer")]:
    if not str(getattr(sys.modules[name], "__file__", "")).startswith(str(LESSON)):
        del sys.modules[name]
sys.path.insert(0, str(LESSON))
import attention_demo  # noqa: E402
import train_attention  # noqa: E402
from model import AttentionHead, attention, causal_mask  # noqa: E402

_spec = importlib.util.spec_from_file_location("ep06_make_team_log", LESSON / "data" / "make_team_log.py")
_generator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_generator)


def test_team_log_matches_its_generator():
    assert (LESSON / "data" / "team_log.txt").read_text(encoding="utf-8") == _generator.make_text()


def test_causal_mask_is_the_lower_triangle():
    mask = causal_mask(4)
    assert mask.tolist() == [[True, False, False, False],
                             [True, True, False, False],
                             [True, True, True, False],
                             [True, True, True, True]]


def test_library_card_numbers_worked_out_by_hand():
    out, weights = attention(attention_demo.CARD_QUERY, attention_demo.CARD_KEYS, attention_demo.CARD_VALUES)
    scores = torch.tensor([0.0, 1.0, 0.0, 4.0, 2.0]) / math.sqrt(2)
    expected = torch.exp(scores) / torch.exp(scores).sum()
    assert torch.allclose(weights[0], expected)
    assert torch.isclose(weights.sum(), torch.tensor(1.0))
    assert int(weights.argmax()) == attention_demo.CARD_WORDS.index("login")
    assert torch.allclose(out, weights @ attention_demo.CARD_VALUES)


def test_masked_weights_are_zero_above_the_diagonal():
    torch.manual_seed(0)
    head = AttentionHead(8, 8, context_length=6)
    head(torch.randn(2, 6, 8))
    upper = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    assert torch.all(head.last_weights[:, upper] == 0)
    assert torch.allclose(head.last_weights.sum(-1), torch.ones(2, 6))


def test_causal_head_never_looks_at_later_tokens():
    """Change only the last token: with the mask, every earlier output must stay exactly the same."""
    torch.manual_seed(0)
    head = AttentionHead(8, 8, context_length=6)
    x = torch.randn(1, 6, 8)
    changed = x.clone()
    changed[0, -1] = torch.randn(8)
    assert torch.equal(head(x)[0, :-1], head(changed)[0, :-1])
    head.causal = False                        # without the mask the same change leaks backwards
    assert not torch.allclose(head(x)[0, :-1], head(changed)[0, :-1])


def test_matches_pytorch_built_in_attention():
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 2, 5, 4).unbind(0)
    ours, _ = attention(q, k, v, causal_mask(5))
    assert torch.allclose(ours, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-6)


@pytest.fixture(scope="module")
def tok():
    return train_attention.build_tokenizer(train_attention.load_days())


def test_attention_lm_shapes_and_learning(tok):
    torch.manual_seed(0)
    model = train_attention.AttentionLM(tok.vocab_size)
    days = [train_attention.encode_day(tok, d) for d in train_attention.load_days()[:10]]
    assert model(days[0][:-1].unsqueeze(0)).shape == (1, len(days[0]) - 1, tok.vocab_size)
    before = train_attention.day_loss(model, days)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(100):
        loss = sum(F.cross_entropy(model(d[:-1].unsqueeze(0))[0], d[1:]) for d in days)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert train_attention.day_loss(model, days) < before / 2
