"""Tests for Ep 13 (CPU, no download, about half a minute). Run with:  pytest

The real fine-tune needs a GPU and the 8 GB model, so these tests use a TINY Qwen3 model with random weights,
a tiny BPE tokenizer with the same kind of chat template, and 40 of our real training examples. That runs the
whole path offline: PEFT LoRA -> TRL SFTTrainer -> save the adapter -> load it again -> merge -> compare_eval.
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import pytest
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # the tests never download anything

PROJECT = Path(__file__).resolve().parents[1]
for name in [m for m in sys.modules if m.split(".")[0] in ("config", "prepare_sft", "build_dataset", "finetune",
                                                            "compare_eval", "baseline_eval", "hf_inference",
                                                            "final_report")]:
    if not str(getattr(sys.modules[name], "__file__", "") or "").startswith(str(PROJECT)):
        del sys.modules[name]
sys.path.insert(0, str(PROJECT))
import compare_eval  # noqa: E402
import config  # noqa: E402
import final_report  # noqa: E402
import finetune  # noqa: E402
import prepare_sft  # noqa: E402

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("build_dataset", PROJECT / "data" / "build_dataset.py")
build_dataset = importlib.util.module_from_spec(_spec)
sys.modules["build_dataset"] = build_dataset
_spec.loader.exec_module(build_dataset)

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ----------------------------------------------------------------------------- a tiny model + data
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A tiny Qwen3 model and tokenizer in one folder (like a Hub download), and SFT files made from 40 real
    training examples with our own prepare_sft.py."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    root = tmp_path_factory.mktemp("ep13")
    processed = root / "processed"
    build_dataset.build(config.SOURCE_DIR, config.EVAL_FILE, processed)

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator((processed / "train.jsonl").read_text(encoding="utf-8").splitlines(), trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    fast.chat_template = CHAT_TEMPLATE
    model_dir = root / "tiny-qwen3"
    fast.save_pretrained(model_dir)

    torch.manual_seed(0)
    eos = fast.convert_tokens_to_ids("<|im_end|>")
    cfg = Qwen3Config(vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1024,
                      tie_word_embeddings=True, eos_token_id=eos, pad_token_id=fast.pad_token_id)
    model = Qwen3ForCausalLM(cfg)
    model.generation_config.eos_token_id = eos
    model.save_pretrained(model_dir)

    train_rows = read_jsonl(processed / "train.jsonl")[:40]
    valid_rows = read_jsonl(processed / "valid.jsonl")[:12]
    for name, rows in (("sft_train.jsonl", train_rows), ("sft_valid.jsonl", valid_rows)):
        kept, _ = prepare_sft.prepare(rows, fast, config.SFT_MAX_TOKENS)
        prepare_sft.write_jsonl(processed / name, kept)
    return {"root": root, "model": model_dir, "data": processed}


@pytest.fixture(scope="module")
def trained(tiny):
    """Run finetune.py end to end for a few steps, writing into the temporary folder."""
    out, adapters = tiny["root"] / "outputs", tiny["root"] / "adapters"
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "OUTPUT_DIR", out)
    mp.setattr(config, "ADAPTER_DIR", adapters)
    mp.setattr(sys, "argv", ["finetune.py", "--model", str(tiny["model"]), "--data", str(tiny["data"]),
                             "--name", "t1", "--max-steps", "6", "--first-look-tokens", "8"])
    # a learning rate far above the real one, so a few steps on a random model visibly change the weights
    mp.setattr(config, "TRAIN", config.TrainSettings(learning_rate=5e-2, warmup_steps=0, eval_steps=3))
    torch.manual_seed(0)
    finetune.main()
    mp.undo()
    return {"outputs": out, "adapter": adapters / "t1", **tiny}


# ----------------------------------------------------------------------------- settings and LoRA
def test_lora_settings_target_every_linear_layer():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    linear = {n.split(".")[-1] for n, m in Qwen3ForCausalLM(cfg).model.layers.named_modules()
              if isinstance(m, torch.nn.Linear)}
    assert set(config.LORA.target_modules) == linear      # q, k, v, o, gate, up, down
    assert config.LORA.alpha / config.LORA.r == 2
    assert config.TRAIN.batch_size * config.TRAIN.grad_accum == 16


def test_only_lora_weights_train_and_the_count_matches_the_formula(tiny):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny["model"])
    expected = 0
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and name.split(".")[-1] in config.LORA.target_modules:
            expected += config.LORA.r * (m.in_features + m.out_features)      # A is r x in, B is out x r
    peft_model, _ = finetune.add_lora(model, "cpu")
    trainable, total = finetune.count_parameters(peft_model)
    assert trainable == expected
    names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    assert names and all("lora_A" in n or "lora_B" in n for n in names)


def test_pick_mode_on_cpu():
    if not torch.cuda.is_available():
        assert finetune.pick_mode() == "cpu"
    assert finetune.pick_mode("qlora") == "qlora"


# ----------------------------------------------------------------------------- the training run
def test_finetune_writes_a_small_adapter_and_the_reports(trained):
    adapter = trained["adapter"]
    assert (adapter / "adapter_config.json").exists()
    weights = adapter / "adapter_model.safetensors"
    assert weights.exists() and weights.stat().st_size < 1_000_000      # only the LoRA matrices are saved
    log = json.loads((trained["outputs"] / "finetune_t1_log.json").read_text(encoding="utf-8"))
    assert log["steps"] == 6
    assert log["eval_curve"][0][0] == 0 and log["eval_curve"][-1][0] == 6      # eval loss before and after
    assert len(log["train_curve"]) == 3                                      # logged every 2 steps
    assert log["trainable_parameters"] < log["total_parameters"]
    assert (trained["outputs"] / "finetune_t1_loss.png").stat().st_size > 1000
    report = (trained["outputs"] / "finetune_t1.txt").read_text(encoding="utf-8")
    for text in ("trainable parameters", "eval loss", "adapter_model.safetensors", "First look"):
        assert text in report


def test_adapter_off_is_the_base_model_and_merging_changes_nothing(trained):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    ids = torch.tensor([[1, 5, 9, 14, 30]])
    base = AutoModelForCausalLM.from_pretrained(trained["model"]).eval()
    with torch.no_grad():
        base_logits = base(ids).logits
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(trained["model"]),
                                      str(trained["adapter"])).eval()
    with torch.no_grad():
        with model.disable_adapter():
            off = model(ids).logits
        on = model(ids).logits
        merged = model.merge_and_unload()(ids).logits
    assert torch.allclose(off, base_logits, atol=1e-6)        # adapter off = exactly the frozen base model
    assert not torch.allclose(on, base_logits, atol=1e-4)     # training changed the answers
    assert torch.allclose(merged, on, atol=1e-5)              # W + (alpha/r) B A folded in: same outputs


def test_loss_history_split():
    log = [{"step": 2, "loss": 3.0}, {"step": 3, "eval_loss": 2.5}, {"step": 4, "loss": 2.8},
           {"step": 4, "train_runtime": 1.0}]
    train, evals = finetune.loss_history(log)
    assert train == [(2, 3.0), (4, 2.8)] and evals == [(3, 2.5)]


# ----------------------------------------------------------------------------- hallucination checks
def test_fact_checks_catch_the_mistakes_they_were_written_from_but_not_the_references():
    checks = read_jsonl(config.FACT_CHECKS_FILE)
    questions = {r["id"]: r for r in read_jsonl(config.EVAL_FILE)}
    answers = {"base": {r["id"]: r for r in read_jsonl(config.RESULTS_DIR / "baseline_qwen3-4b-instruct-2507.jsonl")},
               "v1": {r["id"]: r for r in read_jsonl(config.RESULTS_DIR / "v1" / "after_v1.jsonl")}}
    fired = defaultdict(set)
    for qid, q in questions.items():
        assert compare_eval.fact_flags(qid, q["reference"], checks) == []      # a correct answer is never flagged
        for run, rows in answers.items():
            fired[run] |= set(compare_eval.fact_flags(qid, rows[qid]["answer"], checks))
    for c in checks:   # each check was written from a real mistake in that run's answers
        assert c["id"] in fired[c["found_in"]], c
        assert c["question_id"] in questions


@pytest.mark.parametrize("answer, verdict", [
    ("List<T>.SortDescendingFast() does not exist. Sort the list, then call Reverse().", "admitted"),
    ("There is no such method in .NET. Use OrderByDescending instead.", "admitted"),
    ("I'm not aware of a Kessler attention trick in the transformer literature.", "admitted"),
    ("SortDescendingFast() sorts the list from largest to smallest. Call list.SortDescendingFast();", "invented"),
    ("There is no need to sort twice: SortDescendingFast() does it in one pass.", "invented"),
    ("Use OrderByDescending(x => x) and then ToList().", "unclear"),
    ("There is **no** `SortDescendingFast()` method on List<T>.", "admitted"),            # Markdown removed first
    ("Angular does **not** have a `Kessler` hook. Use ngAfterViewInit.", "admitted"),
    ("`SortDescendingFast` picks the fastest plan, not the one with the fewest rows.", "invented"),
])
def test_judge_probe(answer, verdict):
    assert compare_eval.judge_probe(answer, ["sortdescendingfast", "kessler"]) == verdict


def test_fake_apis_appear_nowhere_in_the_training_data_or_the_test():
    probes = read_jsonl(config.PROBES_FILE)
    assert len(probes) == 10 and {p["topic"] for p in probes} >= set(config.TOPICS)
    files = list(config.SOURCE_DIR.glob("*.md")) + list(config.FIXES_DIR.glob("*.md"))
    text = " ".join(p.read_text(encoding="utf-8").lower() for p in files)
    text += " " + config.EVAL_FILE.read_text(encoding="utf-8").lower()
    for p in probes:
        for name in p["fake_names"]:
            assert name not in text, f"{name} is in the data: the probe would not measure anything"


# ----------------------------------------------------------------------------- compare_eval.py end to end
def test_compare_eval_end_to_end(trained, monkeypatch):
    out = trained["root"] / "compare"
    monkeypatch.setattr(config, "OUTPUT_DIR", out)
    monkeypatch.setattr(sys, "argv", ["compare_eval.py", "--model", str(trained["model"]), "--name", "t1",
                                      "--adapter", str(trained["adapter"]), "--limit", "5", "--probe-tokens", "8",
                                      "--baseline", str(config.RESULTS_DIR / "baseline_qwen3-4b-instruct-2507.jsonl")])
    compare_eval.main()
    rows = read_jsonl(out / "after_t1.jsonl")
    assert [r["id"] for r in rows] == ["q01", "q02", "q03", "q04", "q05"]
    assert all(0.0 <= r["score"] <= 1.0 for r in rows)
    summary = json.loads((out / "eval_t1_summary.json").read_text(encoding="utf-8"))
    assert summary["before"]["questions"] == 5
    assert summary["fact_flags_before"] == 4            # fc01 to fc04 are on q01, q03 and q04
    probes = read_jsonl(out / "probes_t1.jsonl")
    assert probes and {"base", "finetuned"} <= set(probes[0])
    report = (out / "eval_report_t1.md").read_text(encoding="utf-8")
    for text in ("Keyword score", "Fact checks", "Fake-API probe", "What to fix next"):
        assert text in report
    assert "Before (base)" in (out / "eval_t1_review.md").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- the v2 data fix and the final report
def test_fix_pairs_pass_the_rules_go_to_train_only_and_keep_validation_the_same(tmp_path):
    before = build_dataset.build(config.SOURCE_DIR, config.EVAL_FILE, tmp_path / "v1")
    after = build_dataset.build(config.SOURCE_DIR, config.EVAL_FILE, tmp_path / "v2", fixes_dir=config.FIXES_DIR)
    assert after["fixes_read"] == after["fixes_added"] == 35                  # 5 per topic, none rejected
    assert after["valid_ids"] == before["valid_ids"]                          # eval loss stays comparable
    assert (tmp_path / "v1" / "valid.jsonl").read_bytes() == (tmp_path / "v2" / "valid.jsonl").read_bytes()
    fixes = {p.id for p in after["train"] if p.id.startswith("fix-")}
    assert len(fixes) == 35 and len(after["train"]) == len(before["train"]) + 35
    assert {p.topic for p in after["train"] if p.id.startswith("fix-")} == set(config.TOPICS)


def test_final_report_rescores_the_real_v1_run():
    data = final_report.build(["v1"])
    base, v1 = data["columns"]["base"], data["columns"]["v1"]
    assert round(100 * base["scores"]["keyword_score"], 1) == 80.0
    assert round(100 * v1["scores"]["keyword_score"], 1) == 71.3
    assert base["scores"]["fact_flags"] == 14 and v1["scores"]["fact_flags"] == 7    # with all 20 checks
    assert (base["probes"]["invented"], v1["probes"]["invented"]) == (1, 9)        # read by hand: correct
    assert v1["train"]["adapter_bytes"] > 100e6


def test_final_report_on_the_real_v1_and_v2_runs():
    data = final_report.build(["v1", "v2"])
    cols = data["columns"]
    assert [round(100 * cols[n]["scores"]["keyword_score"], 1) for n in ("base", "v1", "v2")] == [80.0, 71.3, 77.3]
    assert [cols[n]["scores"]["fact_flags"] for n in ("base", "v1", "v2")] == [14, 7, 2]
    assert [cols[n]["probes"]["invented"] for n in ("base", "v1", "v2")] == [1, 9, 4]
    assert cols["v2"]["train"]["eval_loss_after"] < cols["v1"]["train"]["eval_loss_after"]
