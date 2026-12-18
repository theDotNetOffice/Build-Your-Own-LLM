"""Tests for Ep 3: tiny_net.py and train_tiny_net.py. Run with:  pytest"""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tiny_net as tn  # noqa: E402
import train_tiny_net as trainer  # noqa: E402


def test_dataset_loads_600_builds_with_4_features():
    features, labels = tn.load_build_runs()
    assert features.shape == (600, 4) and labels.shape == (600,)
    assert set(labels.unique().tolist()) == {0.0, 1.0}
    ds = tn.BuildRunsDataset(features, labels)
    x, y = ds[0]
    assert len(ds) == 600 and x.shape == (4,) and y.shape == ()


def test_tinynet_output_shape_and_parameter_count():
    model = tn.TinyNet()
    scores = model(torch.zeros(5, 4))
    assert scores.shape == (5,)
    assert tn.count_parameters(model) == 4 * 16 + 16 + 16 * 1 + 1   # 97


def test_autograd_matches_the_ep02_gradient():
    w = torch.tensor(1.0, requires_grad=True)
    ((w * 4.0 - 12.0) ** 2).backward()
    assert w.grad.item() == pytest.approx(-64.0)


def test_shape_error_is_raised_and_squeeze_fixes_it():
    loss_fn = nn.BCEWithLogitsLoss()
    with pytest.raises(ValueError):
        loss_fn(torch.zeros(4, 1), torch.ones(4))
    assert loss_fn(torch.zeros(4, 1).squeeze(-1), torch.ones(4)).item() == pytest.approx(0.6931, abs=1e-4)


def test_split_has_no_overlap_and_right_sizes():
    features, labels = tn.load_build_runs()
    order = torch.arange(600).float()
    sets = trainer.split_data(order.unsqueeze(1), labels)
    ids = [set(x.squeeze(1).tolist()) for x, _ in sets.values()]
    assert [len(s) for s in ids] == [420, 90, 90]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_short_training_run_learns_and_reloads(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "OUTPUTS", tmp_path)
    results, _ = trainer.run(epochs=15, overfit_epochs=30, save_files=False)
    history = results["history"]
    assert history["train_loss"][-1] < history["train_loss"][0]
    assert results["test_accuracy"] > results["always_fail_accuracy"]
    assert results["reload_matches"] is True
    safe, risky = results["new_build_pass_chance"]
    assert safe > 0.5 > risky
