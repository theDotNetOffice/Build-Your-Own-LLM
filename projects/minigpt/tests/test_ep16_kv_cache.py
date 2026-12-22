"""Tests for Ep 16: the KV cache in MiniGPT (CPU, a few seconds). Run with:  pytest"""
import sys
from pathlib import Path

import pytest
import torch

PROJECT = Path(__file__).resolve().parents[1]
# The lessons also have modules with these names: make sure we import the project's.
for name in [m for m in sys.modules if m.split(".")[0] in ("model", "tokenizer", "data", "config", "prepare_data",
                                                            "train", "generate", "evaluate", "kv_cache")]:
    if not str(getattr(sys.modules[name], "__file__", "") or "").startswith(str(PROJECT)):
        del sys.modules[name]
sys.path.insert(0, str(PROJECT))
import config  # noqa: E402
import kv_cache  # noqa: E402
from model import MiniGPT  # noqa: E402

SAMPLE = config.get_preset("sample").model


@pytest.fixture()
def model() -> MiniGPT:
    torch.manual_seed(0)
    return MiniGPT(SAMPLE).eval()


def test_prefill_gives_the_same_scores_as_the_normal_forward_pass(model):
    ids = torch.randint(0, SAMPLE.vocab_size, (1, 20))
    cache = kv_cache.KVCache(SAMPLE.num_layers, SAMPLE.num_heads)
    with torch.no_grad():
        assert torch.allclose(kv_cache.forward_with_cache(model, ids, cache), model(ids), atol=1e-5)
    assert cache.length == 20


def test_one_token_at_a_time_gives_the_same_scores_as_the_whole_text(model):
    ids = torch.randint(0, SAMPLE.vocab_size, (1, 30))
    cache = kv_cache.KVCache(SAMPLE.num_layers, SAMPLE.num_heads)
    with torch.no_grad():
        full = model(ids)
        kv_cache.forward_with_cache(model, ids[:, :10], cache)
        for i in range(10, 30):
            step = kv_cache.forward_with_cache(model, ids[:, i:i + 1], cache)
            assert torch.allclose(step[0, 0], full[0, i], atol=1e-5)


def test_greedy_text_is_identical_with_and_without_the_cache(model):
    prompt = [5, 17, 99, 3]
    plain = kv_cache.generate_without_cache(model, prompt, 40)
    cached, cache = kv_cache.generate_with_cache(model, prompt, 40)
    assert plain == cached
    assert cache.length == len(prompt) + 40 - 1          # the last new token is never fed back in


def test_cache_memory_is_two_x_layers_x_tokens_x_embed_dim(model):
    _, cache = kv_cache.generate_with_cache(model, [1, 2, 3], 10)
    assert cache.bytes() == 2 * SAMPLE.num_layers * cache.length * SAMPLE.embed_dim * 4


def test_full_cache_raises(model):
    cache = kv_cache.KVCache(SAMPLE.num_layers, SAMPLE.num_heads)
    kv_cache.forward_with_cache(model, torch.zeros(1, SAMPLE.context_length, dtype=torch.long), cache)
    with pytest.raises(ValueError, match="cache is full"):
        kv_cache.forward_with_cache(model, torch.zeros(1, 1, dtype=torch.long), cache)


def test_token_passes_and_qwen_memory_maths():
    assert kv_cache.token_passes(prompt=10, n_new=3) == (10 + 11 + 12, 12)
    assert kv_cache.kv_bytes_per_token(**kv_cache.QWEN3_4B) == 147_456     # 144 KB per token


def test_run_writes_a_report_and_finds_the_same_text():
    result = kv_cache.run("sample", "cpu", n_new=20, repeats=1, log=lambda *_: None)
    assert result["identical"] is True
    assert result["token_passes"]["with"] < result["token_passes"]["without"]
