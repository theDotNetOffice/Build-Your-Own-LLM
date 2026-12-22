"""
Q9. Fine-tuning vs RAG vs prompting: which do you use when?

Demo, in three parts:
  1. RAG by hand: a question about a made-up team handbook (facts no model was trained on). We score
     every handbook section against the question (TF-IDF, written here in a few lines), take the best
     two, and build the prompt we would send to the model.
  2. What fine-tuning changed in Ep 13 (the real Colab run of Qwen3-4B, answers kept in data/): the
     answers' length and style changed a lot, but the model did not get more reliable on facts it was
     never shown.
  3. A small rule of thumb, applied to five real-life requests.

Run it:  python interview_demos/q09_finetuning_vs_rag_vs_prompting.py
The report is printed and saved in outputs/q09_finetuning_vs_rag_vs_prompting.txt.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kit.common import DATA_DIR, Report, wrap  # noqa: E402

QUESTION = "Fine-tuning vs RAG vs prompting: which do you use when?"
ANSWER = ("Start with prompting: clear instructions and a few examples cost nothing and fix most problems. "
          "Use RAG, retrieval-augmented generation, when the model needs facts it was never trained on or "
          "that change often: search your documents for the question and put the best passages into the "
          "prompt, so answers can be checked against a source. Use fine-tuning when you need a lasting "
          "change in behaviour, style or format, or a smaller, cheaper model that does one job well. "
          "Fine-tuning is a poor way to add facts: it is slow to update and the model can still make them up.")
ONE_LINE = ("Prompting first, RAG for knowledge the model lacks or that changes, fine-tuning for behaviour and "
            "style; they combine, for example a fine-tuned model answering from retrieved documents.")
USER_QUESTION = "Which port does the staging API use, and when is staging data reset?"
HANDBOOK = DATA_DIR / "team_handbook.md"
EP13 = DATA_DIR / "ep13_results"
STOP_WORDS = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "is", "are", "for", "does", "do",
              "which", "what", "when", "use", "from", "with", "every", "after", "be", "it", "at", "by"}


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP_WORDS]


def sections(markdown: str) -> list[tuple[str, str]]:
    """Split the handbook at its '## ' headings: (title, text) chunks."""
    parts = re.split(r"^## ", markdown, flags=re.MULTILINE)[1:]
    return [(p.splitlines()[0].strip(), " ".join(p.splitlines()[1:]).strip()) for p in parts]


def tfidf_scores(question: str, chunks: list[tuple[str, str]]) -> list[float]:
    """TF-IDF: a word counts more when it is frequent in a chunk and rare across chunks; then cosine."""
    docs = [Counter(words(title + " " + text)) for title, text in chunks]
    df = Counter(w for d in docs for w in d)
    idf = {w: math.log((1 + len(docs)) / (1 + n)) + 1 for w, n in df.items()}

    def vector(counts: Counter) -> dict[str, float]:
        return {w: c * idf.get(w, 0.0) for w, c in counts.items()}

    q = vector(Counter(words(question)))
    q_len = math.sqrt(sum(v * v for v in q.values())) or 1.0
    scores = []
    for d in docs:
        dv = vector(d)
        dot = sum(q.get(w, 0.0) * v for w, v in dv.items())
        scores.append(dot / (q_len * (math.sqrt(sum(v * v for v in dv.values())) or 1.0)))
    return scores


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def choose(needs_new_facts: bool, facts_change: bool, needs_new_style: bool, prompt_works: bool) -> str:
    """The rule of thumb from the answer, as code."""
    picks = []
    if prompt_works:
        return "prompting"
    if needs_new_facts or facts_change:
        picks.append("RAG")
    if needs_new_style:
        picks.append("fine-tuning")
    return " + ".join(picks) or "prompting"


def run(log=print) -> dict:
    chunks = sections(HANDBOOK.read_text(encoding="utf-8"))
    scores = tfidf_scores(USER_QUESTION, chunks)
    ranked = sorted(zip(scores, chunks), key=lambda x: -x[0])
    log("   1. RAG by hand")
    log(f"      question: {USER_QUESTION!r}")
    log(f"      the handbook has {len(chunks)} sections; TF-IDF similarity to the question:")
    for score, (title, _) in ranked:
        log(f"         {score:.3f}  {title}")
    picked = [c for s, c in ranked[:2] if s > 0.05]
    context = "\n".join(f"[{title}] {text}" for title, text in picked)
    prompt = ("Answer only from the handbook passages below. If they do not contain the answer, say so.\n\n"
              f"{context}\n\nQuestion: {USER_QUESTION}")
    log("      the prompt we would send (the model reads the answer instead of having to remember it):")
    for line in prompt.splitlines():
        for part in wrap(line, 90) or [""]:
            log(f"         | {part}")
    log(f"      cost of RAG: this prompt is {len(prompt.split())} words instead of {len(USER_QUESTION.split())}, "
        "and the facts can be updated by editing one file, no training")
    log("")

    base = load_jsonl(EP13 / "baseline_qwen3-4b-instruct-2507.jsonl")
    v2 = load_jsonl(EP13 / "after_v2.jsonl")
    probes = load_jsonl(EP13 / "probes_v2.jsonl")
    avg = lambda rows: sum(len(r["answer"].split()) for r in rows) / len(rows)  # noqa: E731
    starts_list = lambda rows: sum(r["answer"].lstrip().startswith(("-", "*", "1.", "#")) for r in rows)  # noqa: E731
    made_up = (sum(p["base"]["verdict"] == "invented" for p in probes),
               sum(p["finetuned"]["verdict"] == "invented" for p in probes))
    log("   2. What fine-tuning changed in Ep 13 (Qwen3-4B + LoRA, our real Colab answers)")
    log(f"      average answer length on the 50 test questions: {avg(base):.0f} words -> {avg(v2):.0f} words")
    log(f"      answers that open with a list or heading:       {starts_list(base)} -> {starts_list(v2)} of 50")
    log(f"      questions about APIs that do not exist, answered as if real: {made_up[0]} -> {made_up[1]} of {len(probes)}")
    log("      the style moved to our short, direct answers; it did not learn which APIs are real")
    log("")

    cases = [
        ("Answer in our short house style, always", False, False, True, False),
        ("Answer questions about this week's release notes", True, True, False, False),
        ("Summarise a pasted email in 3 bullet points", False, False, False, True),
        ("Answer from 2,000 internal wiki pages, in our tone", True, True, True, False),
        ("Classify support tickets cheaply, 1 million a day", False, False, True, False),
    ]
    log("   3. The rule of thumb on five requests")
    picks = {}
    for name, new_facts, change, style, prompt_ok in cases:
        picks[name] = choose(new_facts, change, style, prompt_ok)
        log(f"      {name:<52} -> {picks[name]}")
    return {"top_section": ranked[0][1][0], "avg_words": (avg(base), avg(v2)), "made_up": made_up, "picks": picks}


def main() -> None:
    report = Report("q09_finetuning_vs_rag_vs_prompting", 9, QUESTION, ANSWER)
    run(report.log)
    report.finish(ONE_LINE)


if __name__ == "__main__":
    main()
