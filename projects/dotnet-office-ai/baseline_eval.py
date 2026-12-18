"""
Ep 11: the baseline test. Ask the base model our 50 held-out questions BEFORE any fine-tuning,
score every answer the same simple way, and save everything. In Ep 13 we ask the fine-tuned
model the same 50 questions with the same settings, and compare.

The test set (data/eval/heldout_questions.jsonl) is held out: it is NEVER used for training.
Each question has a short reference answer and three key points. A key point counts as covered
if the answer contains any one of its accepted phrases (case does not matter).

The score is a rough, automatic check. It cannot tell a correct sentence from a wrong one that
uses the same words, so we also save a review form for a human to read the answers.

Hardware: Colab (same as hf_inference.py). About 15 to 25 minutes for 50 questions on a T4.
Run:      python baseline_eval.py                  (all 50 questions)
          python baseline_eval.py --limit 5        (a quick check first)
Writes:   outputs/baseline_<model>.jsonl         one line per question: answer, score, timing
          outputs/baseline_<model>_summary.json  the totals (Ep 13 compares against these)
          outputs/baseline_<model>.md            the report: scores by topic, speed, missed key points
          outputs/baseline_<model>_review.md the human review form
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

import config
from hf_inference import build_messages, chat, load_model

REQUIRED_FIELDS = {"id", "topic", "question", "reference", "key_points"}


def load_questions(path: Path = config.EVAL_FILE):
    """Load the test set with the Hugging Face Datasets library (a local JSON Lines file)."""
    ds = load_dataset("json", data_files=str(path), split="train")
    missing = REQUIRED_FIELDS - set(ds.column_names)
    if missing:
        raise ValueError(f"{path} is missing fields: {sorted(missing)}")
    return ds


def normalise(text: str) -> str:
    """Lower case, straight quotes, no Markdown backticks or bold stars, single spaces."""
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'").replace("`", "").replace("*", "")
    return re.sub(r"\s+", " ", text)


def score_answer(answer: str, key_points: list[list[str]]) -> tuple[float, list[str], list[str]]:
    """Return (share of key points covered, covered points, missed points).
    Each point is named by its first accepted phrase."""
    text = normalise(answer)
    hits, misses = [], []
    for alternatives in key_points:
        if any(normalise(a) in text for a in alternatives):
            hits.append(alternatives[0])
        else:
            misses.append(alternatives[0])
    return len(hits) / len(key_points), hits, misses


def summarise(rows: list[dict]) -> dict:
    """Totals for the report, by topic and overall."""
    by_topic = defaultdict(list)
    for r in rows:
        by_topic[r["topic"]].append(r["score"])
    n = len(rows)
    return {
        "questions": n,
        "keyword_score": sum(r["score"] for r in rows) / n,
        "full_marks": sum(1 for r in rows if r["score"] == 1.0),
        "by_topic": {t: sum(s) / len(s) for t, s in by_topic.items()},
        "avg_words": sum(len(r["answer"].split()) for r in rows) / n,
        "avg_new_tokens": sum(r["new_tokens"] for r in rows) / n,
        "avg_tokens_per_second": sum(r["tokens_per_second"] for r in rows) / n,
        "avg_first_token_seconds": sum(r["first_token_seconds"] for r in rows) / n,
        "cut_at_limit": sum(1 for r in rows if not r["finished"]),
    }


def write_report(path: Path, rows: list[dict], summary: dict, run: dict) -> None:
    lines = [
        f"# Baseline test: {run['model_id']}",
        "",
        f"- Questions: {summary['questions']} held-out questions (never used for training)",
        f"- Settings: greedy, max {run['max_new_tokens']} new tokens, the DotNet Office system prompt",
        f"- Hardware: {run['gpu_name'] or 'CPU'}, {run['precision']}",
        f"- Total time: {run['total_seconds'] / 60:.1f} minutes",
        "",
        "## Scores",
        "",
        f"- Keyword score: **{summary['keyword_score']:.1%}** of key points covered",
        f"- Answers with all 3 key points: {summary['full_marks']} of {summary['questions']}",
        f"- Average answer: {summary['avg_words']:.0f} words, {summary['avg_new_tokens']:.0f} tokens",
        f"- Answers cut at the token limit: {summary['cut_at_limit']}",
        f"- Speed: {summary['avg_tokens_per_second']:.1f} tokens/s on average, "
        f"first token after {summary['avg_first_token_seconds']:.2f} s",
        "",
        "| Topic | Keyword score |",
        "|---|---|",
    ]
    lines += [f"| {t} | {s:.1%} |" for t, s in summary["by_topic"].items()]
    lines += ["", "## Answers that missed key points", ""]
    missed = [r for r in rows if r["missed"]]
    if not missed:
        lines.append("None.")
    for r in missed:
        lines.append(f"- {r['id']} ({r['topic']}): {r['question']} Missed: {', '.join(r['missed'])}")
    lines += ["", "The keyword score is automatic and rough. Read the answers in the review form too.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_review_form(path: Path, rows: list[dict]) -> None:
    """A form for a person: is each answer correct, complete and clear? 2 = yes, 1 = partly, 0 = no."""
    lines = ["# Baseline review form", "",
             "For each answer, give 2 (yes), 1 (partly) or 0 (no) for: Correct? Complete? Clear and short?",
             "Write down anything that is wrong. Those are the hallucinations we check again in Ep 13.", ""]
    for r in rows:
        lines += [f"## {r['id']} · {r['topic']}", "", f"**Question:** {r['question']}", "",
                  f"**Reference:** {r['reference']}", "", "**Model answer:**", "", r["answer"], "",
                  f"Keyword score: {r['score']:.0%}  ·  Correct: __  Complete: __  Clear: __  Notes:", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline test on the 50 held-out questions.")
    parser.add_argument("--model", default=config.MODEL_ID, help="Hub id or local folder")
    parser.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16", "4bit"])
    parser.add_argument("--limit", type=int, default=None, help="ask only the first N questions")
    parser.add_argument("--max-new-tokens", type=int, default=config.BASELINE.max_new_tokens)
    args = parser.parse_args()

    questions = load_questions()
    if args.limit:
        questions = questions.select(range(min(args.limit, len(questions))))
    print(f"Ep 11 baseline: {len(questions)} questions from {config.EVAL_FILE.name}")

    tokenizer, model, info = load_model(args.model, args.precision)
    print(f"Model: {args.model}  device: {info['device']}  precision: {info['precision']}")

    settings = config.GenerationSettings(max_new_tokens=args.max_new_tokens, do_sample=False)
    rows, start = [], time.perf_counter()
    for i, item in enumerate(questions, 1):
        reply = chat(tokenizer, model, build_messages(item["question"]), settings)
        score, hits, misses = score_answer(reply.text, item["key_points"])
        rows.append({
            "id": item["id"], "topic": item["topic"], "question": item["question"],
            "reference": item["reference"], "answer": reply.text,
            "score": score, "covered": hits, "missed": misses,
            "prompt_tokens": reply.prompt_tokens, "new_tokens": reply.new_tokens,
            "seconds": round(reply.seconds, 3), "first_token_seconds": round(reply.first_token_seconds, 3),
            "tokens_per_second": round(reply.tokens_per_second, 2), "finished": reply.finished,
        })
        print(f"[{i:2}/{len(questions)}] {item['id']} {item['topic']:13} score {score:.0%}  "
              f"{reply.new_tokens:3} tokens  {reply.tokens_per_second:5.1f} tok/s")
    total = time.perf_counter() - start

    summary = summarise(rows)
    run = {"model_id": args.model, "precision": info["precision"], "gpu_name": info["gpu_name"],
           "max_new_tokens": args.max_new_tokens, "total_seconds": total}

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    slug = config.model_slug(args.model)
    answers = config.OUTPUT_DIR / f"baseline_{slug}.jsonl"
    with answers.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    totals = config.OUTPUT_DIR / f"baseline_{slug}_summary.json"
    totals.write_text(json.dumps({"run": run, "summary": summary}, indent=2), encoding="utf-8")
    report = config.OUTPUT_DIR / f"baseline_{slug}.md"
    write_report(report, rows, summary, run)
    form = config.OUTPUT_DIR / f"baseline_{slug}_review.md"
    write_review_form(form, rows)

    print()
    print(f"Keyword score: {summary['keyword_score']:.1%}   all 3 points: {summary['full_marks']}/{len(rows)}")
    print("By topic: " + ", ".join(f"{t} {s:.0%}" for t, s in summary["by_topic"].items()))
    print(f"Average {summary['avg_words']:.0f} words, {summary['avg_tokens_per_second']:.1f} tokens/s, "
          f"{summary['cut_at_limit']} cut at the limit, {total / 60:.1f} minutes in total")
    for path in (answers, totals, report, form):
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
