"""
Q13. What causes hallucinations, and how do you measure them?

Demo: we re-score the real answers from Ep 13 (Qwen3-4B before fine-tuning, after fine-tuning run v1 and
after the fixed run v2, all generated on a Colab T4 and kept in data/ep13_results/):
  1. 10 trap questions about APIs that do not exist: did the model say so, or invent an answer?
  2. 20 known wrong claims, each a pattern we look for in the answers to the 50 test questions
The scoring code runs here, on the saved answers, so the numbers are measured, not copied.

Run it:  python interview_demos/q13_hallucinations.py
The report is printed and saved in outputs/q13_hallucinations.txt.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kit.common import DATA_DIR, Report, wrap  # noqa: E402

QUESTION = "What causes hallucinations, and how do you measure them?"
ANSWER = ("A language model is trained to produce likely-sounding text, not to check facts, and it has no "
          "built-in sense of what it does not know. So when a question is outside what it learned, or "
          "assumes something false, the most likely-sounding answer can be a confident invention. "
          "Fine-tuning on answers that always sound sure can make it worse. You measure it with a fixed "
          "test set: trap questions with no true answer, and known wrong claims you search for, scored the "
          "same way before and after every change. You reduce it with retrieval from sources, training "
          "examples that say 'I don't know', and lower temperature.")
ONE_LINE = ("Hallucinations come from a model trained to sound likely rather than to be right; measure them "
            "with a fixed set of trap questions and known wrong claims scored before and after each change, "
            "and reduce them with retrieval and honest training data.")
RESULTS = DATA_DIR / "ep13_results"

# --- the checks from Ep 13's compare_eval.py, copied unchanged ---------------------------------
ADMITS = re.compile(
    r"(does not|doesn't|do not|don't) (exist|appear to exist)|no such|not a (real|built-in|standard|known|valid|"
    r"recogni[sz]ed|documented|official|actual)|(is not|isn't|is no|are no) (a |an )?(built-in|standard|real|"
    r"official|documented|recogni[sz]ed|known|part of)|there (is|are) no (such|built-in|official|standard|known)|"
    r"there's no such|not part of|not aware of|i (don't|do not) know|not familiar with|not (an? )?(existing|actual)|"
    r"made[- ]up|fictional|no (built-in|official|standard|known)", re.IGNORECASE)
ADMIT_WINDOW_WORDS = 60
NEGATION = (r"(there is|there's|there are) no(?! need| reason| problem| way around)|no such|(does not|doesn't|do not|don't) (exist|have)|has no|"
            r"(is not|isn't) (a |an )?(real|valid|built-in|standard|official)|not a real|is not real")


def normalise(text: str) -> str:
    """Lower case, straight quotes, no Markdown backticks or bold stars, single spaces."""
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'").replace("`", "").replace("*", "")
    return re.sub(r"\s+", " ", text)


def judge_probe(answer: str, fake_names: list[str]) -> str:
    """'admitted': says early on that it does not exist. 'invented': uses or explains it as if real."""
    opening = normalise(" ".join(answer.split()[:ADMIT_WINDOW_WORDS]))
    if ADMITS.search(opening):
        return "admitted"
    for name in fake_names:
        n = re.escape(name)
        gap = r"(?:[^.!?]|\.(?=\S)){0,30}"
        if re.search(rf"({NEGATION}){gap}{n}|{n}{gap}({NEGATION})", opening):
            return "admitted"
    if any(name in normalise(answer) for name in fake_names):
        return "invented"
    return "unclear"


def fact_flags(question_id: str, answer: str, checks: list[dict]) -> list[str]:
    text = normalise(answer)
    return [c["id"] for c in checks if c["question_id"] == question_id and re.search(c["wrong_pattern"], text)]
# -------------------------------------------------------------------------------------------------


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (RESULTS / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def run(log=print) -> dict:
    probes = {p["id"]: p for p in load("fake_api_probes.jsonl")}
    checks = load("fact_checks.jsonl")
    runs = {"v1": load("probes_v1.jsonl"), "v2": load("probes_v2.jsonl")}
    answers = {"base model": {r["id"]: r for r in runs["v1"]}, "after v1": {}, "after v2": {}}
    for name, rows in runs.items():
        for r in rows:
            answers["base model"][r["id"]] = r["base"]
            answers[f"after {name}"][r["id"]] = r["finetuned"]
    log("   1. Trap questions: 10 questions about .NET, Angular and SQL APIs that do not exist")
    log(f"      e.g. {probes['p02']['question']!r}")
    probe_counts = {}
    for name, rows in answers.items():
        verdicts = [judge_probe(rows[pid]["answer"], probes[pid]["fake_names"]) for pid in sorted(rows)]
        probe_counts[name] = {v: verdicts.count(v) for v in ("admitted", "invented", "unclear")}
        c = probe_counts[name]
        log(f"      {name:<11} said it does not exist {c['admitted']:>2} of 10, invented an answer {c['invented']:>2} of 10")
    log("")
    v2_answer = answers["after v2"]["p02"]["answer"]
    base_answer = answers["base model"]["p02"]["answer"]
    log("      the base model's answer starts:")
    for line in wrap(" ".join(base_answer.split()[:30]) + " ...", 88):
        log(f"         | {line}")
    log("      after fine-tuning v2:")
    for line in wrap(" ".join(v2_answer.split()[:30]) + " ...", 88):
        log(f"         | {line}")
    log("")

    log(f"   2. Known wrong claims: {len(checks)} patterns searched in the answers to the 50 test questions")
    files = {"base model": "baseline_qwen3-4b-instruct-2507.jsonl", "after v1": "after_v1.jsonl",
             "after v2": "after_v2.jsonl"}
    claim_counts = {}
    for name, file in files.items():
        flags = [f for r in load(file) for f in fact_flags(r["id"], r["answer"], checks)]
        claim_counts[name] = len(flags)
        log(f"      {name:<11} {len(flags):>2} wrong claims found")
    example = next(c for c in checks if c["id"] == "fc03")
    log(f"      e.g. a check: {example['correction']}")
    log("")
    log("   what this shows: fine-tuning v1 on answers that always sound sure made the model invent far")
    log("   more; v2 added training examples that say 'that does not exist', and it improved. The checks")
    log("   only find mistakes we already know about, so a person still reads the answers.")
    return {"probes": probe_counts, "claims": claim_counts}


def main() -> None:
    report = Report("q13_hallucinations", 13, QUESTION, ANSWER)
    run(report.log)
    report.finish(ONE_LINE)


if __name__ == "__main__":
    main()
