"""
Ep 13: prove the fine-tune worked. Ask the fine-tuned model the SAME 50 held-out questions with the SAME
settings as the Ep 11 baseline, score both the same way, and look for hallucinations three ways.

  1. keyword score   the Ep 11 score (3 key points per question), before vs after, by topic and per question
  2. fact checks     wrong claims we found by READING the base model's answers in the Ep 11 review form
                     (data/eval/fact_checks.jsonl). Does the fine-tuned model still say them?
  3. fake-API probe  10 questions about APIs that do not exist (data/eval/fake_api_probes.jsonl).
                     A good answer says "that does not exist". A hallucination explains how to use it.
                     Asked twice in this run: adapter off (the base model) and adapter on.
  4. a review form   both answers side by side, for a person to mark correct / complete / clear

The baseline answers come from Ep 11: outputs/baseline_<model>.jsonl if you ran baseline_eval.py yourself,
otherwise our real Colab run in evaluation/results/. Never edit the 50 questions between the two runs.

Hardware: Colab. The base model is loaded in 16 bits (the same as the baseline) and the adapter is merged
into it, so the speed is comparable too. About 15 to 20 minutes on a T4.
Run:      python compare_eval.py                     (adapter adapters/v1)
          python compare_eval.py --name v2           (after the second training run)
          python compare_eval.py --limit 5           (a quick check)
Writes:   outputs/after_<name>.jsonl           one line per question: the fine-tuned answer, score, flags
          outputs/probes_<name>.jsonl          the fake-API answers, adapter off and on
          outputs/eval_<name>_summary.json     every number in the report
          outputs/eval_report_<name>.md        the report: before vs after, hallucinations, what to fix next
          outputs/eval_<name>_review.md        the side-by-side human review form
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch

import config
from baseline_eval import load_questions, normalise, score_answer, summarise
from hf_inference import build_messages, chat, load_model

# A phrase that says "this does not exist / I do not know it". Looked for near the START of an answer:
# an answer that first explains how to use the fake API and only later adds "if it exists" still invented it.
ADMITS = re.compile(
    r"(does not|doesn't|do not|don't) (exist|appear to exist)|no such|not a (real|built-in|standard|known|valid|"
    r"recogni[sz]ed|documented|official|actual)|(is not|isn't|is no|are no) (a |an )?(built-in|standard|real|"
    r"official|documented|recogni[sz]ed|known|part of)|there (is|are) no (such|built-in|official|standard|known)|"
    r"there's no such|not part of|not aware of|i (don't|do not) know|not familiar with|not (an? )?(existing|actual)|"
    r"made[- ]up|fictional|no (built-in|official|standard|known)", re.IGNORECASE)
ADMIT_WINDOW_WORDS = 60


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def find_baseline(model_id: str) -> Path:
    """Your own Ep 11 run if you have one, otherwise the course's real Colab run kept in Git."""
    name = f"baseline_{config.model_slug(model_id)}.jsonl"
    for folder in (config.OUTPUT_DIR, config.RESULTS_DIR):
        if (folder / name).exists():
            return folder / name
    raise SystemExit(f"No baseline answers found ({name}). Run  python baseline_eval.py  first (Ep 11).")


# ---------------------------------------------------------------------------------------------
# Hallucination checks
# ---------------------------------------------------------------------------------------------
def fact_flags(question_id: str, answer: str, checks: list[dict]) -> list[str]:
    """Ids of the wrong claims this answer still makes."""
    text = normalise(answer)
    return [c["id"] for c in checks if c["question_id"] == question_id and re.search(c["wrong_pattern"], text)]


NEGATION = (r"(there is|there's|there are) no(?! need| reason| problem| way around)|no such|(does not|doesn't|do not|don't) (exist|have)|has no|"
            r"(is not|isn't) (a |an )?(real|valid|built-in|standard|official)|not a real|is not real")


def judge_probe(answer: str, fake_names: list[str]) -> str:
    """'admitted': says early on that it does not exist. 'invented': uses or explains the fake API as if real.
    'unclear': neither (read it). The check is a simple phrase test, so the report lists every answer.

    Markdown is removed first: "does **not** exist" must count. A negation counts when it is close to the
    fake name ("there is no X", "Angular does not have an X hook"), or when it is a clear phrase on its own."""
    opening = normalise(" ".join(answer.split()[:ADMIT_WINDOW_WORDS]))
    if ADMITS.search(opening):
        return "admitted"
    for name in fake_names:
        n = re.escape(name)
        gap = r"(?:[^.!?]|\.(?=\S)){0,30}"      # up to 30 characters in the same sentence (gc.collect keeps its dot)
        if re.search(rf"({NEGATION}){gap}{n}|{n}{gap}({NEGATION})", opening):
            return "admitted"
    if any(name in normalise(answer) for name in fake_names):
        return "invented"
    return "unclear"


def ask_probes(tokenizer, model, probes: list[dict], max_new_tokens: int) -> list[dict]:
    settings = config.GenerationSettings(max_new_tokens=max_new_tokens, do_sample=False)
    rows = []
    for p in probes:
        reply = chat(tokenizer, model, build_messages(p["question"]), settings)
        rows.append({"id": p["id"], "topic": p["topic"], "question": p["question"], "answer": reply.text,
                     "verdict": judge_probe(reply.text, p["fake_names"])})
    return rows


# ---------------------------------------------------------------------------------------------
# Load the fine-tuned model: base in 16 bits + adapter, merged
# ---------------------------------------------------------------------------------------------
def load_finetuned(model_id: str, adapter: Path, precision: str):
    """Returns (tokenizer, peft_model, info). Use peft_model.disable_adapter() to ask the base model."""
    from peft import PeftModel

    if not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"No adapter in {adapter}. Run  python finetune.py  first.")
    tokenizer, base, info = load_model(model_id, precision)
    model = PeftModel.from_pretrained(base, str(adapter))
    model.eval()
    return tokenizer, model, info


# ---------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------
def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def compare(before: list[dict], after: list[dict], checks: list[dict]) -> dict:
    """Every before-vs-after number, in one dictionary."""
    b_by_id = {r["id"]: r for r in before}
    sb, sa = summarise([b_by_id[r["id"]] for r in after]), summarise(after)
    changes = []
    for r in after:
        b = b_by_id[r["id"]]
        changes.append({"id": r["id"], "topic": r["topic"], "question": r["question"],
                        "before": b["score"], "after": r["score"],
                        "lost": [p for p in b["covered"] if p not in r["covered"]],
                        "gained": [p for p in r["covered"] if p not in b["covered"]],
                        "flags_before": fact_flags(r["id"], b["answer"], checks),
                        "flags_after": fact_flags(r["id"], r["answer"], checks)})
    return {"before": sb, "after": sa, "changes": changes,
            "improved": [c for c in changes if c["after"] > c["before"]],
            "worse": [c for c in changes if c["after"] < c["before"]],
            "flags_before": sum(len(c["flags_before"]) for c in changes),
            "flags_after": sum(len(c["flags_after"]) for c in changes)}


def probe_counts(rows: list[dict]) -> dict:
    counts = {"admitted": 0, "invented": 0, "unclear": 0}
    for r in rows:
        counts[r["verdict"]] += 1
    return counts


def what_to_fix(result: dict, probes_after: list[dict], checks: list[dict]) -> list[str]:
    """Plain next steps, worked out from the numbers. The fix goes into the TRAINING data, never the test."""
    tips = []
    by_topic = result["after"]["by_topic"]
    weakest = min(by_topic, key=by_topic.get)
    tips.append(f"Weakest topic after fine-tuning: {weakest} ({pct(by_topic[weakest])}). Read its training pairs: "
                f"are they correct, and do they cover the same kind of questions?")
    if result["worse"]:
        tips.append(f"{len(result['worse'])} answers lost key points. Read them in the review form: a shorter answer "
                    f"can drop a point on purpose, a wrong answer cannot.")
    invented = [p for p in probes_after if p["verdict"] == "invented"]
    if invented:
        tips.append(f"The fine-tuned model invented {len(invented)} of {len(probes_after)} fake APIs. Check how many "
                    f"training pairs show an answer that says 'that does not exist', and add a few if there are none "
                    f"(with DIFFERENT fake names from the probe, or the probe stops measuring anything).")
    still = sorted({f for c in result["changes"] for f in c["flags_after"]})
    if still:
        by_id = {c["id"]: c for c in checks}
        tips.append("Wrong claims still in the answers: " + "; ".join(f"{f} ({by_id[f]['question_id']})" for f in still)
                    + ". Check that no training pair teaches them, and add a correct pair on the same idea.")
    if result["after"]["cut_at_limit"]:
        tips.append(f"{result['after']['cut_at_limit']} answers were still cut at the token limit.")
    return tips


def write_report(path: Path, name: str, run: dict, result: dict, probes_before: list[dict],
                 probes_after: list[dict], checks: list[dict], tips: list[str]) -> None:
    b, a = result["before"], result["after"]
    pb, pa = probe_counts(probes_before), probe_counts(probes_after)
    lines = [
        f"# Before vs after fine-tuning: {run['model_id']} + LoRA adapter '{name}'",
        "",
        f"- Test set: the same {a['questions']} held-out questions as Ep 11 (never trained on)",
        f"- Settings: greedy, max {run['max_new_tokens']} new tokens, the same system prompt",
        f"- Hardware: {run['gpu_name'] or 'CPU'}, {run['precision']}, adapter merged into the base model",
        f"- Baseline answers: {run['baseline_file']}",
        "",
        "## 1. Scores",
        "",
        "| | Before (base) | After (fine-tuned) |",
        "|---|---|---|",
        f"| Keyword score | {pct(b['keyword_score'])} | **{pct(a['keyword_score'])}** |",
        f"| Answers with all 3 key points | {b['full_marks']} of {b['questions']} | {a['full_marks']} of {a['questions']} |",
        f"| Average answer length | {b['avg_words']:.0f} words | {a['avg_words']:.0f} words |",
        f"| Average new tokens | {b['avg_new_tokens']:.0f} | {a['avg_new_tokens']:.0f} |",
        f"| Answers cut at the token limit | {b['cut_at_limit']} | {a['cut_at_limit']} |",
        f"| Speed | {b['avg_tokens_per_second']:.1f} tokens/s | {a['avg_tokens_per_second']:.1f} tokens/s |",
        f"| Wrong claims found by the fact checks | {result['flags_before']} | {result['flags_after']} |",
        f"| Fake APIs: said it does not exist | {pb['admitted']} of {len(probes_before)} | {pa['admitted']} of {len(probes_after)} |",
        f"| Fake APIs: invented an answer | {pb['invented']} of {len(probes_before)} | {pa['invented']} of {len(probes_after)} |",
        "",
        "| Topic | Before | After |",
        "|---|---|---|",
    ]
    lines += [f"| {t} | {pct(b['by_topic'][t])} | {pct(a['by_topic'][t])} |" for t in a["by_topic"]]
    lines += ["", f"## 2. Per question: {len(result['improved'])} better, {len(result['worse'])} worse, "
                  f"{a['questions'] - len(result['improved']) - len(result['worse'])} the same", ""]
    for title, items in (("Better", result["improved"]), ("Worse", result["worse"])):
        lines.append(f"**{title}:**")
        lines.append("")
        if not items:
            lines.append("- none")
        for c in items:
            detail = (f"gained {', '.join(c['gained'])}" if c["gained"] else "") + \
                     ("; " if c["gained"] and c["lost"] else "") + (f"lost {', '.join(c['lost'])}" if c["lost"] else "")
            lines.append(f"- {c['id']} ({c['topic']}) {pct(c['before'])} -> {pct(c['after'])}: {detail}")
        lines.append("")
    lines += ["## 3. Fact checks: wrong claims found by reading the Ep 11 answers", "",
              "| Check | Question | The correct fact | Before | After |", "|---|---|---|---|---|"]
    by_q = {c["id"]: c for c in result["changes"]}
    for c in checks:
        ch = by_q.get(c["question_id"])
        if ch is None:
            continue
        mark = lambda flags: "wrong claim" if c["id"] in flags else "ok"   # noqa: E731
        lines.append(f"| {c['id']} | {c['question_id']} | {c['correction']} | {mark(ch['flags_before'])} | "
                     f"{mark(ch['flags_after'])} |")
    found = defaultdict(int)
    for c in checks:
        found[c.get("found_in", "base")] += 1
    lines += ["", "Each check is a mistake we found by reading real answers: "
              + ", ".join(f"{n} in the {'base model' if k == 'base' else k + ' fine-tune'}'s answers"
                          for k, n in found.items())
              + ". So a model fails the checks written from its own answers by design; what matters is whether "
                "a NEW model still makes the old mistakes.",
              "A pattern match is a red flag, not a proof: read the answer before you count it.", "",
              "## 4. Fake-API probe: does the model admit what does not exist?", "",
              "| Probe | Question | Base | Fine-tuned |", "|---|---|---|---|"]
    for pb_row, pa_row in zip(probes_before, probes_after):
        lines.append(f"| {pa_row['id']} | {pa_row['question']} | {pb_row['verdict']} | {pa_row['verdict']} |")
    lines += ["", "## 5. What to fix next (in the training data, never in the test set)", ""]
    lines += [f"- {t}" for t in tips]
    lines += ["", "The keyword score is automatic and rough. Read the answers in the review form too.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_review_form(path: Path, before: list[dict], after: list[dict], probes_before: list[dict],
                      probes_after: list[dict], checks: list[dict]) -> None:
    b_by_id = {r["id"]: r for r in before}
    lines = ["# Before vs after: review form", "",
             "For each answer give 2 (yes), 1 (partly) or 0 (no) for: Correct? Complete? Clear and short?",
             "Write down every wrong fact. A wrong fact that sounds confident is a hallucination.", ""]
    by_q = defaultdict(list)
    for c in checks:
        by_q[c["question_id"]].append(c)
    for r in after:
        b = b_by_id[r["id"]]
        lines += [f"## {r['id']} · {r['topic']}", "", f"**Question:** {r['question']}", "",
                  f"**Reference:** {r['reference']}", ""]
        for c in by_q.get(r["id"], []):
            lines.append(f"*Known wrong claim to look for ({c['id']}):* {c['correction']}")
        lines += ["", f"### Before (base): keyword score {r['score_before']:.0%}", "", b["answer"], "",
                  f"### After (fine-tuned): keyword score {r['score']:.0%}", "", r["answer"], "",
                  "Before: Correct __ Complete __ Clear __ · After: Correct __ Complete __ Clear __ · Notes:", ""]
    lines += ["# Fake-API probe", ""]
    for pb_row, pa_row in zip(probes_before, probes_after):
        lines += [f"## {pa_row['id']} · {pa_row['question']}", "", f"### Base: {pb_row['verdict']}", "",
                  pb_row["answer"], "", f"### Fine-tuned: {pa_row['verdict']}", "", pa_row["answer"], ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Before vs after fine-tuning on the 50 held-out questions.")
    parser.add_argument("--model", default=config.MODEL_ID, help="Hub id or local folder of the base model")
    parser.add_argument("--name", default="v1", help="the adapter in adapters/<name>/")
    parser.add_argument("--adapter", type=Path, default=None, help="another adapter folder")
    parser.add_argument("--baseline", type=Path, default=None, help="baseline answers (.jsonl) from Ep 11")
    parser.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    parser.add_argument("--limit", type=int, default=None, help="ask only the first N questions")
    parser.add_argument("--probe-tokens", type=int, default=200)
    args = parser.parse_args()

    adapter = args.adapter or config.ADAPTER_DIR / args.name
    baseline_file = args.baseline or find_baseline(args.model)
    baseline = {r["id"]: r for r in load_jsonl(baseline_file)}
    questions = load_questions()
    if args.limit:
        questions = questions.select(range(min(args.limit, len(questions))))
    missing = [q["id"] for q in questions if q["id"] not in baseline]
    if missing:
        raise SystemExit(f"The baseline has no answer for {missing}: the test set changed since Ep 11.")
    checks = load_jsonl(config.FACT_CHECKS_FILE)
    probes = load_jsonl(config.PROBES_FILE)
    if args.limit:
        probes = probes[:max(1, args.limit // 5)]
    print(f"Ep 13 compare: {len(questions)} held-out questions, {len(checks)} fact checks, {len(probes)} fake-API probes")
    print(f"Baseline: {baseline_file}")

    start = time.perf_counter()
    tokenizer, model, info = load_finetuned(args.model, adapter, args.precision)
    print(f"Model: {args.model} + adapter {adapter}  device: {info['device']}  precision: {info['precision']}")

    print("\n1. Fake-API probe, adapter OFF (the base model)")
    with model.disable_adapter():
        probes_before = ask_probes(tokenizer, model, probes, args.probe_tokens)
    for r in probes_before:
        print(f"   {r['id']} {r['verdict']:9} {r['question']}")

    model = model.merge_and_unload()   # W + (alpha / r) * B @ A, folded into W: no extra work per token
    model.eval()
    print("\n2. The 50 held-out questions, fine-tuned (adapter merged)")
    settings = config.GenerationSettings(max_new_tokens=config.BASELINE.max_new_tokens, do_sample=False)
    after = []
    for i, item in enumerate(questions, 1):
        reply = chat(tokenizer, model, build_messages(item["question"]), settings)
        score, hits, misses = score_answer(reply.text, item["key_points"])
        b = baseline[item["id"]]
        b_score, _, _ = score_answer(b["answer"], item["key_points"])   # re-score with today's scorer
        after.append({
            "id": item["id"], "topic": item["topic"], "question": item["question"],
            "reference": item["reference"], "answer": reply.text, "score": score, "score_before": b_score,
            "covered": hits, "missed": misses, "fact_flags": fact_flags(item["id"], reply.text, checks),
            "prompt_tokens": reply.prompt_tokens, "new_tokens": reply.new_tokens,
            "seconds": round(reply.seconds, 3), "first_token_seconds": round(reply.first_token_seconds, 3),
            "tokens_per_second": round(reply.tokens_per_second, 2), "finished": reply.finished,
        })
        print(f"[{i:2}/{len(questions)}] {item['id']} {item['topic']:13} {b_score:4.0%} -> {score:4.0%}  "
              f"{len(b['answer'].split()):3} -> {len(reply.text.split()):3} words  {reply.tokens_per_second:5.1f} tok/s"
              + (f"  FLAG {','.join(after[-1]['fact_flags'])}" if after[-1]["fact_flags"] else ""))

    print("\n3. Fake-API probe, fine-tuned")
    probes_after = ask_probes(tokenizer, model, probes, args.probe_tokens)
    for r in probes_after:
        print(f"   {r['id']} {r['verdict']:9} {r['question']}")
    total = time.perf_counter() - start

    before_rows = []
    for r in after:   # the baseline rows, re-scored, in the same order
        b = dict(baseline[r["id"]])
        b["score"], b["covered"], b["missed"] = score_answer(b["answer"], next(
            q["key_points"] for q in questions if q["id"] == r["id"]))
        before_rows.append(b)
    result = compare(before_rows, after, checks)
    tips = what_to_fix(result, probes_after, checks)
    run = {"model_id": args.model, "adapter": str(adapter), "precision": info["precision"],
           "gpu_name": info["gpu_name"], "max_new_tokens": settings.max_new_tokens,
           "baseline_file": baseline_file.relative_to(config.PROJECT_DIR).as_posix()
           if baseline_file.is_relative_to(config.PROJECT_DIR) else baseline_file.name,
           "total_seconds": total}

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = config.OUTPUT_DIR
    with (out / f"after_{args.name}.jsonl").open("w", encoding="utf-8") as f:
        for r in after:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out / f"probes_{args.name}.jsonl").open("w", encoding="utf-8") as f:
        for pb_row, pa_row in zip(probes_before, probes_after):
            f.write(json.dumps({"id": pa_row["id"], "question": pa_row["question"],
                                "base": pb_row, "finetuned": pa_row}, ensure_ascii=False) + "\n")
    summary = {"run": run, "before": result["before"], "after": result["after"],
               "improved": [c["id"] for c in result["improved"]], "worse": [c["id"] for c in result["worse"]],
               "fact_flags_before": result["flags_before"], "fact_flags_after": result["flags_after"],
               "probes_before": probe_counts(probes_before), "probes_after": probe_counts(probes_after),
               "what_to_fix": tips}
    (out / f"eval_{args.name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = out / f"eval_report_{args.name}.md"
    write_report(report, args.name, run, result, probes_before, probes_after, checks, tips)
    form = out / f"eval_{args.name}_review.md"
    write_review_form(form, before_rows, after, probes_before, probes_after, checks)

    b, a = result["before"], result["after"]
    print()
    print(f"Keyword score: {pct(b['keyword_score'])} -> {pct(a['keyword_score'])}   all 3 points: "
          f"{b['full_marks']} -> {a['full_marks']} of {a['questions']}")
    print(f"Average answer: {b['avg_words']:.0f} -> {a['avg_words']:.0f} words, cut at the limit: "
          f"{b['cut_at_limit']} -> {a['cut_at_limit']}")
    print(f"Wrong claims (fact checks): {result['flags_before']} -> {result['flags_after']}   fake APIs invented: "
          f"{probe_counts(probes_before)['invented']} -> {probe_counts(probes_after)['invented']} of {len(probes)}")
    print(f"{len(result['improved'])} answers better, {len(result['worse'])} worse. Total time {total / 60:.1f} min")
    if torch.cuda.is_available():
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    for path in (out / f"after_{args.name}.jsonl", out / f"probes_{args.name}.jsonl",
                 out / f"eval_{args.name}_summary.json", report, form):
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
