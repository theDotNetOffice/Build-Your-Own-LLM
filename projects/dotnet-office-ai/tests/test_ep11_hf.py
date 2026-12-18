"""Tests for Ep 11 (CPU, no download, a few seconds). Run with:  pytest

The real model is about 8 GB, so these tests build a TINY model of the same family (Qwen3) with
random weights, and a tiny tokenizer with the same kind of chat template. That runs the whole
load -> chat template -> generate -> score path offline. Its answers are nonsense, of course.
"""
import json
import sys
from pathlib import Path

import pytest
import torch

PROJECT = Path(__file__).resolve().parents[1]
# Other lessons and projects have modules with these names: make sure we import this project's.
for name in [m for m in sys.modules if m.split(".")[0] in ("config", "pick_model", "hf_inference",
                                                            "baseline_eval")]:
    if not str(getattr(sys.modules[name], "__file__", "") or "").startswith(str(PROJECT)):
        del sys.modules[name]
sys.path.insert(0, str(PROJECT))
import baseline_eval  # noqa: E402
import config  # noqa: E402
import hf_inference  # noqa: E402
import pick_model  # noqa: E402

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    """Save a tiny random Qwen3 model and a word-level tokenizer to a folder, like a Hub download."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    folder = tmp_path_factory.mktemp("tiny-qwen3")
    words = ("what is a the in and of to c# .net class struct type value reference sql index "
             "asp core angular api model token answer question system user assistant you are").split()
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "[UNK]"]
    vocab = {tok: i for i, tok in enumerate(specials + words)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.decoder = decoders.WordPiece()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", eos_token="<|im_end|>",
                                   pad_token="<|endoftext|>",
                                   additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(folder)

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
                      tie_word_embeddings=True, eos_token_id=vocab["<|im_end|>"],
                      pad_token_id=vocab["<|endoftext|>"])
    model = Qwen3ForCausalLM(cfg)
    model.generation_config.eos_token_id = vocab["<|im_end|>"]
    model.save_pretrained(folder)
    return folder


# ----------------------------------------------------------------------------- pick_model.py
def test_memory_rule_of_thumb():
    assert pick_model.memory_gb(4.0, "fp16/bf16") == pytest.approx(4.0 * 2 * 1.2 + 1)   # 10.6 GB
    assert pick_model.memory_gb(4.0, "4-bit") == pytest.approx(4.0 * 0.6 * 1.2 + 1)     # 3.88 GB
    assert pick_model.best_format(4.0, 15.0) == "fp16/bf16"
    assert pick_model.best_format(8.2, 15.0) == "8-bit"
    assert pick_model.best_format(70.0, 15.0) is None


def test_pick_model_checks():
    by_id = {c.repo_id: c for c in pick_model.CANDIDATES}
    ok, reasons = pick_model.check(by_id[config.MODEL_ID], config.T4_USABLE_GB)
    assert ok and reasons == []
    ok, reasons = pick_model.check(by_id["meta-llama/Llama-3.2-3B-Instruct"], config.T4_USABLE_GB)
    assert not ok and any("licence" in r for r in reasons) and "gated download" in reasons
    ok, reasons = pick_model.check(by_id["Qwen/Qwen3-8B"], config.T4_USABLE_GB)
    assert not ok and reasons == ["fits only in 8-bit"]


def test_pick_model_script_offline(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["pick_model.py"])
    pick_model.main()
    text = (tmp_path / "pick_model.txt").read_text(encoding="utf-8")
    assert "3 of 6 models pass" in text
    assert f"Our choice: {config.MODEL_ID}" in text


# ----------------------------------------------------------------------------- the test set
def test_heldout_questions_file():
    rows = [json.loads(line) for line in config.EVAL_FILE.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 50
    assert len({r["id"] for r in rows}) == 50
    assert len({r["question"].lower() for r in rows}) == 50
    assert {r["topic"] for r in rows} == {"C#", ".NET", "ASP.NET Core", "Angular", "SQL",
                                          "System Design", "AI basics"}
    for r in rows:
        assert set(r) == baseline_eval.REQUIRED_FIELDS
        assert len(r["key_points"]) == 3 and all(r["key_points"])


def test_every_reference_answer_covers_its_own_key_points():
    """If our own reference answer missed a key point, the key point would be badly written."""
    for r in baseline_eval.load_questions():
        score, _, missed = baseline_eval.score_answer(r["reference"], r["key_points"])
        assert score == 1.0, (r["id"], missed)


def test_score_answer():
    points = [["reference type"], ["value type"], ["copy", "copies"]]
    score, hits, misses = baseline_eval.score_answer("A **struct** is a `Value Type`; it COPIES.", points)
    assert score == pytest.approx(2 / 3)
    assert hits == ["value type", "copy"] and misses == ["reference type"]
    assert baseline_eval.score_answer("", points)[0] == 0.0


# ----------------------------------------------------------------------------- hf_inference.py
def test_pick_precision_on_cpu():
    if not torch.cuda.is_available():
        assert hf_inference.pick_precision("auto") == "fp32"
    assert hf_inference.pick_precision("fp16") == "fp16"


def test_chat_template(tiny_model_dir):
    tokenizer, model, info = hf_inference.load_model(str(tiny_model_dir), "fp32")
    text = hf_inference.render_chat(tokenizer, hf_inference.build_messages("what is a class"))
    assert text.startswith("<|im_start|>system\n" + config.SYSTEM_PROMPT + "<|im_end|>\n")
    assert "<|im_start|>user\nwhat is a class<|im_end|>\n" in text
    assert text.endswith("<|im_start|>assistant\n")
    assert info["parameters"] == sum(p.numel() for p in model.parameters())
    assert hf_inference.outputs_are_finite(tokenizer, model)


def test_chat_generates_and_times(tiny_model_dir):
    tokenizer, model, _ = hf_inference.load_model(str(tiny_model_dir), "fp32")
    settings = config.GenerationSettings(max_new_tokens=12, do_sample=False)
    a = hf_inference.chat(tokenizer, model, hf_inference.build_messages("what is sql"), settings)
    b = hf_inference.chat(tokenizer, model, hf_inference.build_messages("what is sql"), settings)
    assert 1 <= a.new_tokens <= 12 and a.prompt_tokens > 10
    assert a.text == b.text                                   # greedy: the same answer every time
    assert a.seconds >= a.first_token_seconds > 0
    assert a.finished == (a.new_tokens < 12)                  # cut at the limit, or ended by itself
    sampled = config.GenerationSettings(max_new_tokens=12, do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
    c = hf_inference.chat(tokenizer, model, hf_inference.build_messages("what is sql"), sampled)
    d = hf_inference.chat(tokenizer, model, hf_inference.build_messages("what is sql"), sampled)
    assert c.text == d.text                                   # same seed, same sample


def test_baseline_eval_end_to_end(tiny_model_dir, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["baseline_eval.py", "--model", str(tiny_model_dir), "--limit", "3",
                                      "--max-new-tokens", "8", "--precision", "fp32"])
    baseline_eval.main()
    slug = config.model_slug(str(tiny_model_dir))
    rows = [json.loads(x) for x in (tmp_path / f"baseline_{slug}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["q01", "q02", "q03"]
    assert all(0.0 <= r["score"] <= 1.0 and r["new_tokens"] <= 8 for r in rows)
    totals = json.loads((tmp_path / f"baseline_{slug}_summary.json").read_text(encoding="utf-8"))
    assert totals["summary"]["questions"] == 3
    assert "# Baseline test" in (tmp_path / f"baseline_{slug}.md").read_text(encoding="utf-8")
    assert (tmp_path / f"baseline_{slug}_review.md").is_file()


def test_read_from_hub_uses_live_facts(monkeypatch):
    from huggingface_hub.hf_api import ModelInfo
    import huggingface_hub

    def fake_model_info(repo_id, **kwargs):
        return ModelInfo(id=repo_id, cardData={"license": "Apache-2.0"}, gated="manual",
                         safetensors={"parameters": {"BF16": 4_022_468_096}, "total": 4_022_468_096})

    monkeypatch.setattr(huggingface_hub, "model_info", fake_model_info)
    live, _ = pick_model.read_from_hub(pick_model.CANDIDATES[0])
    assert live.licence == "apache-2.0" and live.gated is True and live.params_b == pytest.approx(4.02)
