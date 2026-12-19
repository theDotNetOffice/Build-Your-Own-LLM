"""Tests for Ep 12 (CPU, no download, a few seconds). Run with:  pytest

The real Qwen3 tokenizer is downloaded from the Hub, so the masking tests train a TINY byte-level BPE
tokenizer on our own answers and give it the same kind of chat template (<|im_start|> ... <|im_end|>).
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
for name in [m for m in sys.modules if m.split(".")[0] in ("config", "prepare_sft", "build_dataset")]:
    if not str(getattr(sys.modules[name], "__file__", "") or "").startswith(str(PROJECT)):
        del sys.modules[name]
sys.path.insert(0, str(PROJECT))
import config  # noqa: E402
import prepare_sft  # noqa: E402

_spec = importlib.util.spec_from_file_location("build_dataset", PROJECT / "data" / "build_dataset.py")
build_dataset = importlib.util.module_from_spec(_spec)
sys.modules["build_dataset"] = build_dataset
_spec.loader.exec_module(build_dataset)

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

GOOD_ANSWER = ("A list keeps items in order and allows duplicates, while a set keeps each item only once. "
               "Use a list when order matters and a set when you mostly ask whether an item is already there. "
               "Checking a set is fast even when it holds many items, because it uses hashing. Checking a list "
               "means looking at the items one by one, which gets slow as it grows.")


def write_topic(folder: Path, name: str, topic: str, pairs: list[tuple[str, str]]) -> None:
    text = f"# Topic: {topic}\n\n" + "\n".join(f"## Q: {q}\n{a}\n" for q, a in pairs)
    (folder / f"{name}.md").write_text(text, encoding="utf-8")


# ----------------------------------------------------------------------------- the real dataset
@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("processed")
    return build_dataset.build(config.SOURCE_DIR, config.EVAL_FILE, out), out


def test_real_dataset_size_and_topics(built):
    result, _ = built
    assert result["pairs_read"] == 630                          # 90 per topic; README.md is not read
    assert 600 <= result["good"] <= 1000                       # the plan: 600 to 1,000 original pairs
    topics = {p.topic for p in result["train"]}
    assert topics == set(config.TOPICS)
    assert len(result["rejected"]) <= 10                        # the checks catch a few, not hundreds


def test_no_overlap_between_train_valid_and_heldout(built):
    result, out = built
    assert not result["train_ids"] & result["valid_ids"]
    heldout = {json.loads(l)["question"].strip().lower() for l in config.EVAL_FILE.open(encoding="utf-8")}
    for name in ("train.jsonl", "valid.jsonl"):
        for line in (out / name).open(encoding="utf-8"):
            row = json.loads(line)
            assert row["messages"][1]["content"].strip().lower() not in heldout


def test_chat_format(built):
    _, out = built
    row = json.loads((out / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
    assert row["messages"][0]["content"] == config.SYSTEM_PROMPT


def test_split_is_stable_and_about_ten_percent(built, tmp_path):
    result, _ = built
    again = build_dataset.build(config.SOURCE_DIR, config.EVAL_FILE, tmp_path)
    assert again["valid_ids"] == result["valid_ids"]            # same split on every run, no seed needed
    share = len(result["valid"]) / result["good"]
    assert 0.08 <= share <= 0.12


# ----------------------------------------------------------------------------- the quality rules
@pytest.mark.parametrize("question, answer, rule", [
    ("List vs set?", GOOD_ANSWER, "question"),
    ("When should I use a list and when should I use a set?", "Use a set.", "answer length"),
    ("When should I use a list and when should I use a set?", "Great question! " + GOOD_ANSWER, "filler"),
    ("When should I use a list and when should I use a set?", GOOD_ANSWER + "\n\n```\nvar s = 1;\n```",
     "language"),
    ("When should I use a list and when should I use a set?", GOOD_ANSWER + " See " + "https:" + "//x.test", "links"),   # built in two pieces: no link in this file
    ("When should I use a list and when should I use a set?", GOOD_ANSWER + " Mail ana@company.test.", "email"),
    ("When should I use a list and when should I use a set?", GOOD_ANSWER.replace(". ", ", ", 1)
     .replace("only once.", "only once, and the rest of this very long first sentence keeps going and going "
              "with more and more words so it is not a direct answer any more at all."), "first sentence"),
])
def test_quality_rules_catch_bad_pairs(question, answer, rule):
    pair = build_dataset.Pair("t-001", "C#", question, answer, "t.md")
    problems = build_dataset.check_quality(pair)
    assert any(rule in p for p in problems), problems


def test_good_pair_passes():
    pair = build_dataset.Pair("t-001", "C#", "When should I use a list and when should I use a set?",
                              GOOD_ANSWER + "\n\n```csharp\nvar seen = new HashSet<int>();\n```", "t.md")
    assert build_dataset.check_quality(pair) == []


def test_heldout_and_duplicates_are_rejected(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    write_topic(src, "csharp", "C#", [
        ("What is the difference between a class and a struct in C#?", GOOD_ANSWER),   # a test question
        ("How is a class different from a struct?", GOOD_ANSWER),                      # a rewording of it
        ("When should I use a list and when should I use a set?", GOOD_ANSWER),
        ("When should I use a set and when should I use a list?", GOOD_ANSWER),        # a duplicate
    ])
    result = build_dataset.build(src, config.EVAL_FILE, tmp_path / "out")
    reasons = {p.id: " ".join(p.problems) for p in result["rejected"]}
    assert "held-out" in reasons["csharp-001"] and "held-out" in reasons["csharp-002"]
    assert "duplicate of csharp-003" in reasons["csharp-004"]
    assert result["good"] == 1


# ----------------------------------------------------------------------------- chat template and masking
@pytest.fixture(scope="module")
def tiny_tokenizer(tmp_path_factory, built):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    _, out = built
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator((out / "train.jsonl").read_text(encoding="utf-8").splitlines(), trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    fast.chat_template = CHAT_TEMPLATE
    folder = tmp_path_factory.mktemp("tiny-tok")
    fast.save_pretrained(folder)
    return fast


def test_loss_mask_covers_only_the_answer(tiny_tokenizer, built):
    _, out = built
    row = json.loads((out / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    ex = prepare_sft.make_example(tiny_tokenizer, row)
    assert len(ex["input_ids"]) == len(ex["labels"]) == len(ex["completion_mask"])
    n_prompt = ex["labels"].count(config.IGNORE_INDEX)
    assert ex["labels"][:n_prompt] == [config.IGNORE_INDEX] * n_prompt       # the prompt comes first, masked
    trained = ex["input_ids"][n_prompt:]
    assert ex["labels"][n_prompt:] == trained                                # then the answer, trained
    assert tiny_tokenizer.decode(trained) == row["messages"][2]["content"] + "<|im_end|>\n"
    prompt_text = tiny_tokenizer.decode(ex["input_ids"][:n_prompt])
    assert prompt_text.endswith("<|im_start|>assistant\n") and row["messages"][1]["content"] in prompt_text


def test_length_filter_drops_never_cuts(tiny_tokenizer, built):
    _, out = built
    rows = [json.loads(l) for l in (out / "valid.jsonl").read_text(encoding="utf-8").splitlines()]
    longest = max(len(prepare_sft.make_example(tiny_tokenizer, r)["input_ids"]) for r in rows)
    kept, dropped = prepare_sft.prepare(rows, tiny_tokenizer, max_tokens=longest - 1)
    assert len(dropped) >= 1 and len(kept) + len(dropped) == len(rows)
    assert all(len(e["input_ids"]) <= longest - 1 for e in kept)
    assert all(e["input_ids"][-1] == tiny_tokenizer.convert_tokens_to_ids("<|im_end|>") or
               tiny_tokenizer.decode(e["input_ids"][-2:]).startswith("<|im_end|>") for e in kept)


def test_template_with_extra_text_before_the_answer(tiny_tokenizer):
    """A template whose generation prompt differs from the saved answer (empty thinking tags) still splits right."""
    class Thinking:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            text = tiny_tokenizer.apply_chat_template(messages, tokenize=False,
                                                      add_generation_prompt=add_generation_prompt)
            return text + "<think></think>\n" if add_generation_prompt else text

    messages = [{"role": "user", "content": "Why?"}, {"role": "assistant", "content": "Because."}]
    prompt, answer = prepare_sft.render(Thinking(), messages)
    assert answer == "Because.<|im_end|>\n" and prompt.endswith("<|im_start|>assistant\n")
