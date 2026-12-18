"""Tests for Ep 5: embeddings, our first language model and sampling. Run with:  pytest"""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

LESSON = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LESSON))
import first_lm  # noqa: E402
import sampling  # noqa: E402

# Load the data generator by its path ("data" is a folder name in other lessons too)
_spec = importlib.util.spec_from_file_location("ep05_make_team_log", LESSON / "data" / "make_team_log.py")
_generator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_generator)
make_text = _generator.make_text


@pytest.fixture(scope="module")
def tok():
    return first_lm.build_tokenizer(first_lm.load_days())


def test_team_log_matches_its_generator():
    assert (LESSON / "data" / "team_log.txt").read_text(encoding="utf-8") == make_text()


def test_next_token_pairs_shift_by_one():
    x, y = first_lm.next_token_pairs(torch.tensor([7, 8, 9, 10]))
    assert x.tolist() == [7, 8, 9] and y.tolist() == [8, 9, 10]


def test_embedding_lookup_is_one_hot_times_table():
    table = torch.nn.Embedding(10, 4)
    ids = torch.tensor([3, 0, 3])
    assert torch.allclose(table(ids), F.one_hot(ids, 10).float() @ table.weight)


def test_count_model_rows_are_probabilities(tok):
    ids = first_lm.encode_days(tok, first_lm.load_days()[:5])
    counts = first_lm.CountModel(tok.vocab_size, smoothing=0.01).fit(*first_lm.next_token_pairs(ids))
    assert torch.isclose(counts.probabilities(ids[0].item()).sum(), torch.tensor(1.0))


def test_first_lm_shapes_and_learning(tok):
    torch.manual_seed(0)
    model = first_lm.FirstLM(tok.vocab_size)
    ids = first_lm.encode_days(tok, first_lm.load_days()[:20])
    x, y = first_lm.next_token_pairs(ids)
    assert model(x[:5]).shape == (5, tok.vocab_size)
    before = first_lm.evaluate(model, x, y)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(200):
        loss = F.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert first_lm.evaluate(model, x, y) < before / 2


def test_top_k_and_top_p_keep_the_right_tokens():
    logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    assert torch.isfinite(sampling.keep_top_k(logits, 2)).tolist() == [True, True, False, False]
    assert torch.isfinite(sampling.keep_top_p(logits, 0.8)).tolist() == [True, True, False, False]
    assert torch.isfinite(sampling.keep_top_p(logits, 0.81)).tolist() == [True, True, True, False]


def test_low_temperature_sharpens_and_zero_is_greedy():
    logits = torch.tensor([2.0, 1.0, 0.0])
    cold = F.softmax(sampling.apply_temperature(logits, 0.5), dim=-1)
    hot = F.softmax(sampling.apply_temperature(logits, 2.0), dim=-1)
    assert cold[0] > F.softmax(logits, dim=-1)[0] > hot[0]
    assert sampling.choose_next_token(logits, temperature=0) == 0


def test_generation_is_repeatable_with_a_seed(tok):
    torch.manual_seed(0)
    model = first_lm.FirstLM(tok.vocab_size)
    a = sampling.generate_text(model, tok, "Monday stand-up.", 10, seed=5, temperature=1.0)
    b = sampling.generate_text(model, tok, "Monday stand-up.", 10, seed=5, temperature=1.0)
    assert a == b and a.startswith("Monday stand-up.")
