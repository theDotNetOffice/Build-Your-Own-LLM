"""Tests for Ep 10: LoRA, QLoRA, quantization and the memory maths (CPU, a few seconds). Run with:  pytest"""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[1]
# The lessons also have modules with these names: make sure we import the project's.
for name in [m for m in sys.modules if m.split(".")[0] in ("model", "tokenizer", "data", "config", "prepare_data",
                                                            "train", "generate", "evaluate", "quantize",
                                                            "lora_from_scratch", "memory_calc")]:
    if not str(getattr(sys.modules[name], "__file__", "") or "").startswith(str(PROJECT)):
        del sys.modules[name]
sys.path.insert(0, str(PROJECT))
import config  # noqa: E402
import lora_from_scratch as lora  # noqa: E402
import memory_calc  # noqa: E402
import quantize  # noqa: E402
from model import MiniGPT  # noqa: E402

SAMPLE = config.get_preset("sample").model


def small_model(seed: int = 0) -> MiniGPT:
    torch.manual_seed(seed)
    return MiniGPT(SAMPLE).eval()


def test_same_seed_gives_the_same_adapter():
    a, b = small_model(), small_model()
    lora.add_lora(a, seed=11)
    lora.add_lora(b, seed=11)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_lora_layer_starts_as_the_base_layer_and_counts_rank_times_in_plus_out():
    torch.manual_seed(0)
    base = nn.Linear(64, 256)
    layer = lora.LoRALinear(base, rank=8, alpha=16)
    x = torch.randn(3, 64)
    assert torch.equal(layer(x), base(x))                         # B = 0 at the start
    trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
    assert trainable == 8 * (64 + 256)
    assert layer.scale == 2.0


def test_add_lora_freezes_the_model_and_wraps_every_target():
    model = small_model()
    names = lora.add_lora(model, rank=8, alpha=16)
    # 2 blocks x (4 heads x query, key, value + mix + 2 feed-forward layers) = 30
    assert len(names) == 30
    d, head, ff = 64, 16, 256
    per_block = 4 * 3 * 8 * (d + head) + 8 * (d + d) + 8 * (d + ff) + 8 * (ff + d)
    assert lora.trainable(model) == 2 * per_block == 27_648
    assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)


def test_new_token_rows_are_the_only_embedding_rows_that_move():
    model = small_model()
    lora.add_lora(model, rank=8, alpha=16)
    before = model.token_embedding.weight.detach().clone()
    extra = lora.train_new_token_rows(model, [3, 7])
    assert extra == 2 * 64 and lora.trainable(model) == 27_648 + 128
    ids = torch.randint(0, SAMPLE.vocab_size, (400,))
    lora.finetune(model, ids, steps=8, learning_rate=1e-2, batch_size=4, log=lambda *a: None)
    changed = (model.token_embedding.weight - before).abs().sum(dim=1) > 0
    assert set(changed.nonzero().flatten().tolist()) <= {3, 7}
    assert changed[3] or changed[7]


def test_training_changes_only_a_and_b_and_merge_gives_the_same_scores():
    model = small_model()
    frozen = {n: p.detach().clone() for n, p in model.named_parameters()}
    lora.add_lora(model)
    ids = torch.randint(0, SAMPLE.vocab_size, (400,))
    lora.finetune(model, ids, steps=8, learning_rate=1e-2, batch_size=4, log=lambda *a: None)
    for n, p in model.named_parameters():
        if "lora_" not in n:
            assert torch.equal(p, frozen[n.replace(".base", "")]), n
    x = ids[:SAMPLE.context_length][None]
    with torch.no_grad():
        before = model(x)
        lora.merge_lora(model)
        after = model(x)
    assert not any(isinstance(m, lora.LoRALinear) for m in model.modules())
    assert sum(p.numel() for p in model.parameters()) == 136_576
    assert (before - after).abs().max() < 1e-4


def test_quantize_round_trip_error_shrinks_with_more_bits():
    torch.manual_seed(0)
    w = torch.randn(256, 64) * 0.02
    err = quantize.error_report(w)
    assert err["bf16"] < err["int8"] < err["nf4-style"] < err["int4"] < 0.2
    assert len(quantize.LEVELS["int8"]) == 255 and len(quantize.LEVELS["int4"]) == 15
    levels = quantize.LEVELS["nf4-style"]
    assert len(levels) == 16 and levels.min() == -1 and levels.max() == 1


def test_four_bit_packing_and_linear4bit():
    codes = torch.randint(0, 16, (128,), dtype=torch.uint8)
    packed = quantize.pack_4bit(codes)
    assert packed.numel() == 64 and torch.equal(quantize.unpack_4bit(packed), codes)
    torch.manual_seed(0)
    base = nn.Linear(64, 128, bias=False)
    q = quantize.Linear4bit(base)
    assert q.stored_bytes() == 64 * 128 // 2 + (64 * 128 // 64) * 4      # half a byte + one scale per 64
    x = torch.randn(5, 64)
    assert torch.allclose(q(x), x @ q.weight.T)
    assert (q(x) - base(x)).abs().mean() < 0.1 * base(x).abs().mean()


def test_qlora_wraps_4bit_layers_and_still_starts_as_its_base():
    model = small_model()
    lora.add_lora(model, quantize_base=True)                     # the script's default: rank 16
    wrapped = [m for m in model.modules() if isinstance(m, lora.LoRALinear)]
    assert len(wrapped) == 30 and all(isinstance(m.base, quantize.Linear4bit) for m in wrapped)
    assert lora.RANK == 16 and lora.trainable(model) == 2 * 27_648


def test_qwen3_4b_counts_and_memory():
    counts = memory_calc.qwen_counts()
    assert counts["per_layer"]["query"] == 2560 * 4096
    assert counts["per_layer"]["key"] == 2560 * 1024
    assert counts["linear"] == 100_925_440 * 36
    assert counts["embedding"] == 151_936 * 2560
    assert counts["total"] == 4_022_468_096
    assert memory_calc.lora_count() == 33_030_144
    mem = memory_calc.training_memory(counts["total"], counts["linear"], counts["embedding"],
                                      memory_calc.lora_count())
    full = sum(mem["full fine-tuning (bf16 + AdamW)"].values())
    assert full == pytest.approx(16 * counts["total"])
    totals = [sum(parts.values()) for parts in mem.values()]
    assert totals[0] > totals[1] > totals[2]


def test_memory_report_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(memory_calc, "CHECKPOINT_DIR", tmp_path)     # use the untrained MiniGPT-S layer
    lines = []
    results = memory_calc.run(lines.append)
    assert results["mini_total"] == 21_134_336
    assert results["value_fp32"] == pytest.approx(0.1234567)
    assert any("Qwen3-4B" in line for line in lines)
