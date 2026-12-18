"""Tests for Ep 4: our BPE tokenizer. Run with:  pytest"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizer import BPETokenizer, count_pairs, merge_pair  # noqa: E402

NOTES = (Path(__file__).resolve().parents[1] / "data" / "office_notes.txt").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def trained():
    tok = BPETokenizer()
    tok.train(NOTES, vocab_size=512)
    return tok


def test_count_and_merge_pairs():
    assert count_pairs([5, 6, 5, 6]) == {(5, 6): 2, (6, 5): 1}
    assert merge_pair([5, 6, 5, 6, 7], (5, 6), 300) == [300, 300, 7]


def test_toy_merges_are_learned_in_order():
    toy = BPETokenizer(special_tokens=[])
    history = toy.train("deploy deploys deployed redeploy deploying", vocab_size=262)
    assert len(history) == 6
    assert toy.vocab[261] == b" deploy"
    assert toy.pieces(" deploys") == ["·deploy", "s"]


def test_vocab_size_and_special_token_ids(trained):
    assert trained.vocab_size == 512
    assert len(trained.merges) == 253
    assert trained.special_tokens == {"<|pad|>": 509, "<|start|>": 510, "<|end|>": 511}


def test_round_trip_on_all_notes_and_any_language(trained):
    assert trained.decode(trained.encode(NOTES)) == NOTES
    for text in ["Kubernetes", "नमस्ते", "Build passed 👍", "  two  spaces\n", ""]:
        assert trained.decode(trained.encode(text)) == text


def test_bpe_makes_the_text_shorter(trained):
    assert len(trained.encode(NOTES)) < len(NOTES.encode("utf-8")) / 2


def test_special_tokens_are_one_id_each(trained):
    ids = trained.encode("<|start|>Release notes<|end|>")
    assert ids[0] == 510 and ids[-1] == 511
    assert 510 not in trained.encode("<|start|>", allow_special=False)


def test_merges_never_cross_a_word_boundary(trained):
    for token_id in trained.merges.values():
        piece = trained.vocab[token_id].decode("utf-8", errors="ignore")
        assert " " not in piece[1:], f"token {piece!r} joins two words"


def test_save_and_load_give_the_same_ids(trained, tmp_path):
    path = tmp_path / "bpe.json"
    trained.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.encode(NOTES) == trained.encode(NOTES)
    assert loaded.special_tokens == trained.special_tokens


def test_training_is_repeatable():
    a, b = BPETokenizer(), BPETokenizer()
    assert a.train(NOTES, 400) == b.train(NOTES, 400)


def test_fit_to_context_pads_and_cuts(trained):
    pad = trained.special_tokens["<|pad|>"]
    assert trained.fit_to_context([1, 2, 3], 5) == [1, 2, 3, pad, pad]
    assert trained.fit_to_context(list(range(10)), 4) == [0, 1, 2, 3]
