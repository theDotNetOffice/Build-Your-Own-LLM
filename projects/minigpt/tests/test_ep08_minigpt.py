"""Tests for Ep 8: the MiniGPT data pipeline and model (sample preset, a few seconds). Run with:  pytest"""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT = Path(__file__).resolve().parents[1]
# The lessons also have modules called "model", "tokenizer" and "data": make sure we import the project's.
for name in [m for m in sys.modules if m.split(".")[0] in ("model", "tokenizer", "data", "config",
                                                            "prepare_data")]:
    if not str(getattr(sys.modules[name], "__file__", "") or "").startswith(str(PROJECT)):
        del sys.modules[name]
sys.path.insert(0, str(PROJECT))
import config  # noqa: E402
import data  # noqa: E402
import model as model_module  # noqa: E402
import prepare_data  # noqa: E402
from model import MiniGPT, count_parameters  # noqa: E402

_spec = importlib.util.spec_from_file_location("ep08_make_sample", PROJECT / "data" / "make_sample_stories.py")
_generator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_generator)

SAMPLE = config.get_preset("sample")


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    folder = tmp_path_factory.mktemp("processed")
    meta = prepare_data.run(SAMPLE, processed_dir=folder, log=lambda *a: None)
    return folder, meta


def test_sample_files_match_their_generator():
    train, valid = _generator.make_files()
    assert (PROJECT / "data" / "sample" / "stories-train.txt").read_text(encoding="utf-8") == train
    assert (PROJECT / "data" / "sample" / "stories-valid.txt").read_text(encoding="utf-8") == valid


def test_clean_story_rules():
    long_tail = " and the sun was warm and bright all day long in the town by the sea"
    story, what = prepare_data.clean_story("\u201cHi,\u201d said Mia \u2014  it\u2019s fun." + long_tail, 20)
    assert story == '"Hi," said Mia - it\'s fun.' + long_tail and what == "changed"
    assert prepare_data.clean_story("   \n ", 20) == (None, "empty")
    assert prepare_data.clean_story("The end.", 20) == (None, "too short")
    assert prepare_data.clean_story("A caf\u00c3\u00a9" + long_tail, 5) == (None, "odd characters")
    story, _ = prepare_data.clean_story("Line one" + long_tail + "\n\n\n\nLine two.", 5)
    assert "\n\n\n" not in story and story.endswith("\n\nLine two.")


def test_story_key_ignores_capitals_and_spacing():
    assert prepare_data.story_key("Mia had  a ball.") == prepare_data.story_key("MIA HAD A BALL.  ")
    assert prepare_data.story_key("Mia had a ball.") != prepare_data.story_key("Mia had a kite.")


def test_iter_stories_handles_a_separator_cut_between_blocks(tmp_path):
    text = "".join(f"Story number {i}.\n<|endoftext|>\n" for i in range(50))
    path = tmp_path / "s.txt"
    path.write_text(text, encoding="utf-8")
    stories = [s.strip() for s in prepare_data.iter_stories(path, block_size=7)]
    assert stories == [f"Story number {i}." for i in range(50)]


def test_pipeline_counts_and_no_leak_between_splits(prepared):
    folder, meta = prepared
    clean = meta["cleaning"]
    assert clean["train"]["kept"] == 600 and clean["train"]["duplicate"] == 34
    assert clean["train"]["odd characters"] == 3 and clean["train"]["too short"] == 3
    assert clean["val"]["kept"] == 60 and clean["val"]["also in training"] == 4
    train_keys = {prepare_data.story_key(s) for s in prepare_data.iter_stories(folder / "train_clean.txt")
                  if s.strip()}
    val_keys = {prepare_data.story_key(s) for s in prepare_data.iter_stories(folder / "val_clean.txt")
                if s.strip()}
    assert len(train_keys) == 600 and len(val_keys) == 60 and not (train_keys & val_keys)


def test_token_files_decode_back_to_the_clean_stories(prepared):
    folder, meta = prepared
    tok = data.load_tokenizer(SAMPLE, folder)
    ids = np.fromfile(folder / "train.bin", dtype=np.uint16).tolist()
    assert len(ids) == meta["train"]["tokens"] and max(ids) < tok.vocab_size == 512
    stories, current = [], []
    for i in ids:
        if i == meta["end_id"]:
            stories.append(tok.decode(current))
            current = []
        else:
            current.append(i)
    expected = [s.strip("\n") for s in prepare_data.iter_stories(folder / "train_clean.txt") if s.strip()]
    assert stories == expected and current == []


def test_fast_encoder_matches_the_tokenizer(prepared):
    folder, _ = prepared
    tok = data.load_tokenizer(SAMPLE, folder)
    encoder = prepare_data.FastEncoder(tok)
    text = (folder / "val_clean.txt").read_text(encoding="utf-8").replace("<|endoftext|>", "")
    assert encoder.encode(text) == tok.encode(text) and encoder.encode(text) == tok.encode(text)


def test_token_batcher(prepared):
    folder, _ = prepared
    train, val = data.make_batchers(SAMPLE, processed_dir=folder)
    x, y = train.get_batch()
    assert x.shape == y.shape == (16, 64) and x.dtype == torch.long
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert int(x.max()) < 512 and int(x.min()) >= 0
    again = data.TokenBatcher(folder / "train.bin", 64, 16, seed=SAMPLE.seed)
    assert torch.equal(again.get_batch()[0], x)
    assert len(val) < len(train)


def test_vocab_mismatch_is_caught(prepared):
    folder, _ = prepared
    wrong = config.Preset(name="x", data=SAMPLE.data, model=config.GPTConfig(vocab_size=4096))
    with pytest.raises(ValueError):
        data.make_batchers(wrong, processed_dir=folder)


def test_parameter_count_and_weight_tying():
    preset = config.get_preset("tinystories")
    c = preset.model
    with torch.device("meta"):                       # shapes only, no memory
        model = MiniGPT(c)
    e = c.embed_dim
    expected = c.vocab_size * e + c.context_length * e + c.num_layers * (12 * e * e + 10 * e) + 2 * e
    assert count_parameters(model)["total"] == expected == 21_134_336
    assert model.to_scores.weight is model.token_embedding.weight
    assert preset.model.vocab_size == preset.data.vocab_size


def test_forward_shapes_loss_and_init():
    torch.manual_seed(0)
    model = MiniGPT(SAMPLE.model).eval()
    ids, targets = torch.randint(0, 512, (4, 64)), torch.randint(0, 512, (4, 64))
    scores, loss = model(ids, targets)
    assert scores.shape == (4, 64, 512)
    assert abs(loss.item() - math.log(512)) < 0.1          # an untrained model guesses evenly
    assert abs(model.token_embedding.weight.std().item() - 0.02) < 0.002
    assert abs(model.blocks[0].attention.mix.weight.std().item() - 0.01) < 0.002
    with pytest.raises(ValueError):
        model(torch.zeros(1, 65, dtype=torch.long))


def test_fast_attention_equals_ep6_attention_and_is_causal():
    torch.manual_seed(1)
    model = MiniGPT(SAMPLE.model).eval()
    ids = torch.randint(0, 512, (2, 30))
    with torch.no_grad():
        fast = model(ids)
        model.set_fast_attention(False)
        slow = model(ids)
        changed = ids.clone()
        changed[:, 20] = (changed[:, 20] + 7) % 512
        after = model(changed)
    assert torch.allclose(fast, slow, atol=1e-5)
    assert torch.allclose(after[:, :20], slow[:, :20], atol=1e-6)
    assert not torch.allclose(after[:, 20:], slow[:, 20:])


def test_generate_and_backward():
    torch.manual_seed(2)
    model = MiniGPT(SAMPLE.model)
    out = model.generate([1, 2, 3], n_new=70, generator=torch.Generator().manual_seed(0))
    assert len(out) == 73 and all(0 <= i < 512 for i in out) and model.training
    ids = torch.randint(0, 512, (2, 64))
    _, loss = model(ids, ids)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
    assert isinstance(model_module.AttentionHead, type)
