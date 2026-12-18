"""Tests for Ep 9: training, generation and evaluation (sample preset, a few seconds). Run with:  pytest"""
import math
import sys
from pathlib import Path

import pytest
import torch

PROJECT = Path(__file__).resolve().parents[1]
# The lessons also have modules with these names: make sure we import the project's.
for name in [m for m in sys.modules if m.split(".")[0] in ("model", "tokenizer", "data", "config", "prepare_data",
                                                            "train", "generate", "evaluate")]:
    if not str(getattr(sys.modules[name], "__file__", "") or "").startswith(str(PROJECT)):
        del sys.modules[name]
sys.path.insert(0, str(PROJECT))
import config  # noqa: E402
import evaluate  # noqa: E402
import generate  # noqa: E402
import prepare_data  # noqa: E402
import train  # noqa: E402
from model import MiniGPT  # noqa: E402

SAMPLE = config.get_preset("sample")
QUIET = lambda *a, **k: None  # noqa: E731


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    folder = tmp_path_factory.mktemp("processed")
    meta = prepare_data.run(SAMPLE, processed_dir=folder, log=QUIET)
    return folder, meta


def test_learning_rate_schedule():
    s = config.TrainSettings(max_steps=1000, warmup_steps=100, learning_rate=1e-3, min_lr=1e-4)
    assert train.lr_at(0, s) == pytest.approx(1e-5)
    assert train.lr_at(99, s) == pytest.approx(1e-3)                    # warmup ends at the top
    assert train.lr_at(550, s) == pytest.approx((1e-3 + 1e-4) / 2)      # halfway down the cosine
    assert train.lr_at(1000, s) == pytest.approx(1e-4)
    after = [train.lr_at(step, s) for step in range(100, 1001)]
    assert all(a >= b for a, b in zip(after, after[1:]))                # only goes down after warmup


def test_weight_decay_only_on_matrices():
    model = MiniGPT(SAMPLE.model)
    opt = train.make_optimizer(model, SAMPLE.train)
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == SAMPLE.train.weight_decay and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"]) and all(p.dim() == 1 for p in no_decay["params"])
    assert sum(p.numel() for g in opt.param_groups for p in g["params"]) == \
        sum(p.numel() for p in model.parameters())


def test_cpu_trains_in_fp32():
    assert train.precision_for(torch.device("cpu"), "auto") == (None, False)


def test_short_training_run_learns_and_saves(prepared, tmp_path):
    folder, _ = prepared
    result = train.train(SAMPLE, processed_dir=folder, checkpoint_dir=tmp_path, max_steps=200,
                         device=torch.device("cpu"), log=QUIET)
    history = result["history"]
    assert [h["step"] for h in history] == [100, 200]
    assert history[-1]["val_loss"] < history[0]["val_loss"] < math.log(512)
    assert (tmp_path / "last.pt").exists() and (tmp_path / "best.pt").exists()
    model, state = train.model_from_checkpoint(tmp_path / "best.pt", processed_dir=folder)
    assert state["step"] == 200 and isinstance(model, MiniGPT) and not model.training


def test_resume_gives_the_same_model_as_one_unbroken_run(prepared, tmp_path):
    folder, _ = prepared
    run = dict(processed_dir=folder, max_steps=60, device=torch.device("cpu"), log=QUIET)
    whole = train.train(SAMPLE, checkpoint_dir=tmp_path / "a", **run)
    first = train.train(SAMPLE, checkpoint_dir=tmp_path / "b", stop_after=25, **run)
    assert first["stopped_early"] and first["steps"] == 25
    second = train.train(SAMPLE, checkpoint_dir=tmp_path / "b", resume=True, **run)
    assert second["steps"] == 60
    for (name, a), (_, b) in zip(whole["model"].state_dict().items(), second["model"].state_dict().items()):
        assert torch.equal(a, b), name


def test_wrong_tokenizer_is_refused(prepared, tmp_path):
    folder, _ = prepared
    train.train(SAMPLE, processed_dir=folder, checkpoint_dir=tmp_path, max_steps=10,
                device=torch.device("cpu"), log=QUIET)
    other = tmp_path / "other"
    other.mkdir()
    (other / "tokenizer.json").write_text((folder / "tokenizer.json").read_text(encoding="utf-8") + " ",
                                          encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer"):
        train.model_from_checkpoint(tmp_path / "best.pt", processed_dir=other)


def test_sampling_filters():
    scores = torch.tensor([4.0, 3.0, 2.0, 1.0, 0.0])
    greedy = generate.next_token_probs(scores, temperature=0)
    assert greedy.tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert (generate.next_token_probs(scores, top_k=2) > 0).sum() == 2
    cold, hot = generate.next_token_probs(scores, 0.5), generate.next_token_probs(scores, 2.0)
    assert cold.max() > generate.next_token_probs(scores).max() > hot.max()
    probs = torch.softmax(scores, dim=0)                    # 0.636, 0.234, 0.086, ...
    kept = generate.next_token_probs(scores, top_p=0.8)     # 0.636 < 0.8, so the 2nd is needed too
    assert (kept > 0).tolist() == [True, True, False, False, False]
    assert kept[0] == pytest.approx(probs[0] / (probs[0] + probs[1]))
    assert generate.next_token_probs(scores, top_p=0.5).tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]


class FavouriteToken(MiniGPT):
    """A stand-in model that always scores one token highest (and checks the window size)."""
    favourite = 5

    def forward(self, ids, targets=None):
        assert ids.shape[1] <= self.config.context_length
        scores = torch.zeros(ids.shape[0], ids.shape[1], self.config.vocab_size)
        scores[..., self.favourite] = 10.0
        return scores


def test_generate_stops_at_the_end_token_and_crops_the_context():
    model = FavouriteToken(SAMPLE.model)
    ids, ended = generate.generate(model, [1] * 100, 20, temperature=0, end_id=5)
    assert ended and ids == [1] * 100                # 100 tokens > context 64: cropped, no error
    ids, ended = generate.generate(model, [1, 2], 20, temperature=0, end_id=None)
    assert not ended and ids == [1, 2] + [5] * 20


def test_evaluation_numbers(prepared, tmp_path):
    folder, meta = prepared
    torch.manual_seed(0)
    model = MiniGPT(SAMPLE.model)
    loss, n = evaluate.validation_loss(model, folder / "val.bin")
    assert n == (meta["val"]["tokens"] - 1) // 64 * 64
    assert loss == pytest.approx(math.log(512), abs=0.1)          # untrained: about an even guess
    assert evaluate.validation_loss(model, folder / "val.bin")[0] == loss   # same windows every time
    unigram = evaluate.unigram_loss(folder / "train.bin", folder / "val.bin", 512)
    assert 3.0 < unigram < math.log(512)
    assert generate.repeated_share("a b c a b c") == pytest.approx(1 / 4)
