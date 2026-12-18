"""Tests for Ep 2: math_basics.py. Run with:  pytest"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import math_basics as mb  # noqa: E402


def test_dot_product_by_hand():
    assert mb.dot([1, 2, 3], [4, 5, 6]) == 32          # 4 + 10 + 18


def test_similar_words_score_higher():
    result = mb.vector_demo()
    assert result["build"]["cosine"] > result["deploy"]["cosine"] > result["lunch"]["cosine"]


def test_loop_matmul_matches_numpy():
    a = np.arange(6.0).reshape(2, 3)
    b = np.arange(12.0).reshape(3, 4)
    assert np.allclose(mb.matmul_with_loops(a, b), a @ b)


def test_shape_mismatch_is_caught_and_fixed():
    result = mb.shape_demo()
    assert "mismatch" in result["error"]
    assert result["fixed_with_transpose"] == [2, 2]


def test_softmax_sums_to_one_and_keeps_order():
    probs = mb.softmax(mb.SCORES)
    assert abs(probs.sum() - 1.0) < 1e-12
    assert list(np.argsort(-probs)) == [0, 1, 2, 3]


def test_stable_softmax_survives_big_scores():
    probs = mb.softmax(np.array([1000.0, 0.0]))
    assert not np.isnan(probs).any() and probs[0] == 1.0


def test_cross_entropy_is_small_when_confident_and_right():
    probs = np.array([0.9, 0.1])
    assert mb.cross_entropy(probs, 0) < mb.cross_entropy(probs, 1)
    assert abs(mb.cross_entropy(probs, 0) - (-np.log(0.9))) < 1e-12


def test_gradient_formula_matches_measured_slope():
    for w in [0.0, 1.0, 2.5, 4.0]:
        result = mb.slope_demo(w)
        assert abs(result["formula"] - result["numeric"]) < 1e-3


def test_descent_by_hand_moves_towards_three():
    history = mb.descent_by_hand(steps=50)
    assert history[1]["new_w"] == 2.0752                # same numbers as in the video
    assert abs(history[-1]["new_w"] - 3.0) < 1e-3       # 12 minutes / 4 pages


def test_numpy_descent_finds_the_exact_line():
    fit = mb.fit_line(mb.PAGES, mb.MINUTES)
    exact_w, exact_b = mb.exact_line(mb.PAGES, mb.MINUTES)
    assert abs(fit["w"] - exact_w) < 1e-2 and abs(fit["b"] - exact_b) < 1e-2
    assert fit["losses"][-1] < fit["losses"][0]


def test_too_big_learning_rate_blows_up():
    losses = mb.fit_line(mb.PAGES, mb.MINUTES, lr=0.1, steps=10)["losses"]
    assert losses[-1] > losses[0] * 1000


def test_next_token_model_learns_the_frequencies():
    result = mb.train_next_token(np.array([6.0, 3.0, 1.0, 0.0]), steps=2000)
    assert np.allclose(result["probs"][:3], [0.6, 0.3, 0.1], atol=0.01)
    assert result["losses"][-1] < result["losses"][0]


def test_main_writes_all_output_files(tmp_path, capsys):
    assert mb.main(["--out-dir", str(tmp_path)]) == 0
    assert "7b." in (tmp_path / "math_basics_report.txt").read_text(encoding="utf-8")
    data = json.loads((tmp_path / "math_basics_results.json").read_text(encoding="utf-8"))
    assert data["matmul"]["same_as_loops"] is True
    assert (tmp_path / "loss_curves.png").stat().st_size > 1000
    assert "Saved" in capsys.readouterr().out
