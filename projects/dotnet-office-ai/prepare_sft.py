"""
Ep 12: turn our chat-format dataset into training examples for supervised fine-tuning (SFT).

For every conversation in data/processed/train.jsonl and valid.jsonl:

  1. chat template   render it with the model's OWN chat template (the same text it sees in a chat)
  2. tokenize        the prompt part (system + user + "assistant starts here") and the answer part
  3. loss mask       labels = -100 for every prompt token, so the model is only graded on the answer
  4. length filter   drop any example longer than SFT_MAX_TOKENS (we never cut an answer in half)

The tokenizer is small (a few MB): no GPU and no model weights are needed. Run from this folder:
    python data/build_dataset.py        # first, if data/processed/ is empty
    python prepare_sft.py               # downloads only the Qwen3 tokenizer the first time
Results: data/processed/sft_train.jsonl, data/processed/sft_valid.jsonl, outputs/prepare_sft.txt,
         outputs/prepare_sft_example.txt
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import config


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def render(tokenizer, messages: list[dict]) -> tuple[str, str]:
    """Split one conversation into the prompt text and the answer text, using the model's own template.

    prompt = everything up to and including the line that tells the model "the assistant speaks now"
    answer = the rest: the answer itself plus the end-of-turn marker, so the model also learns to STOP.
    """
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    if full.startswith(prompt):
        return prompt, full[len(prompt):]
    # Some templates add extra text before the answer (for example empty "thinking" tags). Then the answer
    # starts where the assistant's own words start, and that extra text is treated as prompt (masked).
    start = full.rfind(messages[-1]["content"])
    if start < 0:
        raise ValueError("Cannot find where the answer begins in the chat template's text.")
    return full[:start], full[start:]


def make_example(tokenizer, row: dict) -> dict:
    """input_ids for the whole conversation, labels with -100 on every prompt token."""
    prompt, answer = render(tokenizer, row["messages"])
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    input_ids = prompt_ids + answer_ids
    labels = [config.IGNORE_INDEX] * len(prompt_ids) + answer_ids
    return {
        "id": row["id"], "topic": row["topic"],
        "input_ids": input_ids,
        "labels": labels,
        "completion_mask": [0] * len(prompt_ids) + [1] * len(answer_ids),   # the same mask, as 0 and 1
    }


def show_mask(tokenizer, example: dict, rendered: str) -> str:
    """A readable picture of one example: [prompt tokens] are masked, the answer tokens are trained."""
    lines = ["The text the model sees (its own chat template):", "-" * 60, rendered, "-" * 60, "",
             "The same text as tokens. [square brackets] = label -100, no loss (the prompt). "
             "{curly brackets} = trained (the answer the model is graded on):", ""]
    parts = []
    for tok_id, label in zip(example["input_ids"], example["labels"]):
        piece = tokenizer.decode([tok_id]).replace("\n", "\\n")
        parts.append(f"[{piece}]" if label == config.IGNORE_INDEX else "{" + piece + "}")
    lines.append("".join(parts))
    n = len(example["input_ids"])
    trained = sum(example["completion_mask"])
    lines += ["", f"{n} tokens: {n - trained} masked (system prompt + question + template), {trained} trained "
                  f"(answer + end marker)"]
    return "\n".join(lines)


def prepare(rows: list[dict], tokenizer, max_tokens: int) -> tuple[list[dict], list[dict]]:
    """Make every example, then keep only the ones that fit in max_tokens."""
    examples = [make_example(tokenizer, r) for r in rows]
    for e, r in zip(examples, rows):   # safety check: the tokens must decode back to exactly the same text
        if tokenizer.decode(e["input_ids"]) != tokenizer.apply_chat_template(r["messages"], tokenize=False):
            raise ValueError(f"{r['id']}: tokens do not decode back to the chat text")
    kept = [e for e in examples if len(e["input_ids"]) <= max_tokens]
    dropped = [e for e in examples if len(e["input_ids"]) > max_tokens]
    return kept, dropped


def stats(examples: list[dict]) -> dict:
    lengths = sorted(len(e["input_ids"]) for e in examples)
    trained = sum(sum(e["completion_mask"]) for e in examples)
    total = sum(lengths)
    return {
        "count": len(examples), "total_tokens": total, "trained_tokens": trained,
        "masked_tokens": total - trained, "min": lengths[0], "median": int(statistics.median(lengths)),
        "p95": lengths[min(len(lengths) - 1, int(0.95 * len(lengths)))], "max": lengths[-1],
    }


def report(name: str, tok_name: str, vocab: int, template_line: str, s_train: dict, s_valid: dict,
           dropped: list[dict], max_tokens: int, by_topic: Counter, seconds: float) -> str:
    def block(title: str, s: dict) -> list[str]:
        return [f"{title}: {s['count']} examples, {s['total_tokens']:,} tokens",
                f"  tokens per example: shortest {s['min']}, median {s['median']}, 95% are at most "
                f"{s['p95']}, longest {s['max']}",
                f"  masked (label -100): {s['masked_tokens']:,} ({100 * s['masked_tokens'] / s['total_tokens']:.1f}%)"
                f"   trained on: {s['trained_tokens']:,} ({100 * s['trained_tokens'] / s['total_tokens']:.1f}%)"]

    lines = [
        f"Ep 12: prepare the dataset for supervised fine-tuning ({name})",
        "=" * 60,
        f"Tokenizer        : {tok_name} (vocabulary {vocab:,} tokens)",
        f"Chat template    : {template_line}",
        f"Length limit     : {max_tokens} tokens per example (longer examples are dropped, never cut)",
        "Round trip       : every example decodes back to exactly its chat text",
        "",
        *block("Train", s_train),
        *block("Validation", s_valid),
        "",
        f"Dropped by the length filter: {len(dropped)}"
        + (": " + ", ".join(f"{d['id']} ({len(d['input_ids'])} tokens)" for d in dropped) if dropped else ""),
        "Train examples per topic: " + ", ".join(f"{t} {by_topic[t]}" for t in config.TOPICS),
        "",
        f"One epoch trains on {s_train['trained_tokens']:,} answer tokens. Ep 13 runs this on a T4 GPU.",
        f"Time: {seconds:.1f} s",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat template, loss masking and length filtering for SFT")
    parser.add_argument("--tokenizer", default=config.MODEL_ID,
                        help="Hub id or a local folder (default: the Qwen3 model from config.py)")
    parser.add_argument("--max-tokens", type=int, default=config.SFT_MAX_TOKENS)
    parser.add_argument("--data", type=Path, default=config.PROCESSED_DIR)
    args = parser.parse_args()

    from transformers import AutoTokenizer   # imported here so `python prepare_sft.py --help` is instant

    start = time.time()
    if not (args.data / "train.jsonl").exists():
        raise SystemExit("data/processed/train.jsonl is missing: run  python data/build_dataset.py  first.")
    print(f"Loading the tokenizer of {args.tokenizer} (only the tokenizer, a few MB) ...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    train_rows, valid_rows = load_jsonl(args.data / "train.jsonl"), load_jsonl(args.data / "valid.jsonl")
    train, dropped_train = prepare(train_rows, tokenizer, args.max_tokens)
    valid, dropped_valid = prepare(valid_rows, tokenizer, args.max_tokens)
    write_jsonl(args.data / "sft_train.jsonl", train)
    write_jsonl(args.data / "sft_valid.jsonl", valid)

    # A picture of one example, so we can SEE the mask: the shortest training example fits on screen.
    shortest = min(train, key=lambda e: len(e["input_ids"]))
    row = next(r for r in train_rows if r["id"] == shortest["id"])
    rendered = tokenizer.apply_chat_template(row["messages"], tokenize=False)
    picture = show_mask(tokenizer, shortest, rendered)
    first_line = rendered.splitlines()[0]
    text = report(Path(str(args.tokenizer)).name, str(args.tokenizer), len(tokenizer), first_line,
                  stats(train), stats(valid), dropped_train + dropped_valid, args.max_tokens,
                  Counter(e["topic"] for e in train), time.time() - start)
    print(text)
    print("\n" + picture)
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    (config.OUTPUT_DIR / "prepare_sft.txt").write_text(text + "\n", encoding="utf-8")
    (config.OUTPUT_DIR / "prepare_sft_example.txt").write_text(picture + "\n", encoding="utf-8")
    print("\nWrote data/processed/sft_train.jsonl and sft_valid.jsonl, outputs/prepare_sft.txt "
          "and outputs/prepare_sft_example.txt")


if __name__ == "__main__":
    main()
