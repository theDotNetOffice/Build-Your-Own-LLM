"""Ep 17 tests: quick checks of the demos' building blocks (a few seconds, no training run)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

LESSON = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LESSON))

from kit.common import Report, wrap  # noqa: E402
from kit.limits import LimitExceeded, UsageLimiter  # noqa: E402
from kit.model import (GPTConfig, MiniGPT, generate_greedy_with_cache,  # noqa: E402
                       generate_greedy_without_cache)
from kit.sizes import kv_bytes_per_token, lora_count, qwen_counts  # noqa: E402


def demo(name: str):
    path = LESSON / "interview_demos" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"ep17_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_demo_has_a_question_an_answer_and_a_one_liner():
    demos = sorted((LESSON / "interview_demos").glob("q[0-9][0-9]_*.py"))
    assert len(demos) == 15
    for path in demos:
        module = demo(path.stem)
        assert module.QUESTION.endswith("?") and len(module.ANSWER) > 100 and module.ONE_LINE
        assert callable(module.run) and callable(module.main)


def test_no_links_in_the_lesson_files():
    """The lesson goes into the Udemy code ZIP, which must hold no links (local test addresses are fine)."""
    web, secure = "http" + "://", "https" + "://"
    for path in LESSON.rglob("*"):
        if path.is_file() and path.suffix in {".py", ".md", ".txt"} and "outputs" not in path.parts:
            text = path.read_text(encoding="utf-8").replace(web + "127.0.0.1", "")
            assert web not in text and secure not in text, path


def test_kv_cache_gives_the_same_tokens():
    torch.manual_seed(0)
    model = MiniGPT(GPTConfig(vocab_size=50, context_length=40, embed_dim=24, num_heads=3, num_layers=2))
    prompt = [1, 5, 9, 3]
    plain = generate_greedy_without_cache(model, prompt, 30)
    cached, cache = generate_greedy_with_cache(model, prompt, 30)
    assert plain == cached
    assert cache.length == len(prompt) + 29
    assert cache.bytes() == 2 * 2 * 24 * cache.length * 4      # layers x (key, value) x width x tokens x 4 bytes


def test_causal_off_lets_a_position_see_the_future():
    torch.manual_seed(0)
    for causal, changes in ((True, False), (False, True)):
        model = MiniGPT(GPTConfig(vocab_size=20, context_length=8, embed_dim=16, num_heads=2, num_layers=1,
                                  causal=causal)).eval()
        a = model(torch.tensor([[1, 2, 3, 4]]))[0, 1]
        b = model(torch.tensor([[1, 2, 7, 4]]))[0, 1]          # only a LATER token differs
        assert (not torch.allclose(a, b)) == changes


def test_qwen_sizes_match_ep10_and_ep13():
    counts = qwen_counts()
    assert counts["total"] == 4_022_468_096                     # Ep 10's count
    assert round(lora_count(16) * 4 / 1e6, 1) == 132.1          # Ep 13's adapter file was 132.2 MB
    assert kv_bytes_per_token() == 144 * 1024                   # Ep 16: 144 KB per token in bf16


def test_scaling_keeps_score_spread_near_one():
    q04 = demo("q04_why_divide_by_sqrt_d")
    gen = torch.Generator().manual_seed(1)
    raw = q04.measure(256, False, gen)
    scaled = q04.measure(256, True, gen)
    assert 14 < raw["score_spread"] < 18 and 0.9 < scaled["score_spread"] < 1.1
    assert scaled["gradient"] > 3 * raw["gradient"]


def test_top_p_keeps_the_smallest_set_that_reaches_p():
    q07 = demo("q07_temperature_and_top_p")
    scores = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    probs = q07.next_probs(scores, 1.0, 0.7)
    assert torch.allclose(probs, torch.tensor([0.625, 0.375, 0.0, 0.0]))
    assert q07.next_probs(scores, 0.0, 1.0).tolist() == [1.0, 0.0, 0.0, 0.0]


def test_rag_finds_the_staging_section():
    q09 = demo("q09_finetuning_vs_rag_vs_prompting")
    chunks = q09.sections(q09.HANDBOOK.read_text(encoding="utf-8"))
    scores = q09.tfidf_scores(q09.USER_QUESTION, chunks)
    assert chunks[max(range(len(chunks)), key=scores.__getitem__)][0] == "Staging environment"
    assert q09.choose(True, True, True, False) == "RAG + fine-tuning"


def test_hallucination_checks_reproduce_the_ep13_report():
    q13 = demo("q13_hallucinations")
    result = q13.run(log=lambda *_: None)
    invented = {name: c["invented"] for name, c in result["probes"].items()}
    assert invented == {"base model": 1, "after v1": 9, "after v2": 4}
    assert result["claims"] == {"base model": 14, "after v1": 7, "after v2": 2}


def test_rate_limit_refuses_the_eleventh_request():
    clock = [0.0]
    limiter = UsageLimiter(per_minute=10, max_streams=0, daily_tokens=0, clock=lambda: clock[0])
    for _ in range(10):
        limiter.start("k")
        limiter.finish("k", 5)
    try:
        limiter.start("k")
        raise AssertionError("the 11th request should be refused")
    except LimitExceeded as exc:
        assert exc.retry_after == 60
    clock[0] = 61.0
    limiter.start("k")                                         # a minute later it is allowed again


def test_report_wraps_and_saves(tmp_path, monkeypatch):
    import kit.common as common
    monkeypatch.setattr(common, "OUTPUT_DIR", tmp_path)
    report = Report("q99_test", 99, "Is this a test?", "Yes. " * 40)
    path = report.finish("It is.")
    text = path.read_text(encoding="utf-8")
    assert "Say this in the interview:" in text and "Q99" in text
    assert all(len(line) <= 96 for line in wrap("word " * 100, 96))
