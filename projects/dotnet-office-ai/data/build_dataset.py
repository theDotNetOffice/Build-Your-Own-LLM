"""
Ep 12: build our own instruction dataset (CPU, no download, a few seconds).

We write every question and answer ourselves, one Markdown file per topic in data/source/.
This script turns those files into training data:

  1. read     every "## Q:" block in data/source/*.md
  2. check    each pair against our quality rules (a bad pair is reported, never trained on)
  3. guard    drop duplicates and anything too close to the 50 held-out test questions
  4. split    90% train, 10% validation, per topic, the same split on every run
  5. write    JSONL in the chat format: one line = one conversation (system, user, assistant)

Run from the project folder (projects/dotnet-office-ai):
    python data/build_dataset.py
Results: data/processed/train.jsonl, data/processed/valid.jsonl, outputs/build_dataset.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
import config  # noqa: E402

# ----------------------------------------------------------------------------- quality rules
# The same rules a human reviewer uses. Each one has a short name that shows up in the report.
QUESTION_WORDS = (4, 30)          # a real question, not a single word and not an essay
ANSWER_WORDS = (40, 180)          # long enough to be useful, short enough to stay focused
FIRST_SENTENCE_MAX_WORDS = 35     # the first sentence IS the answer
CODE_BLOCK_MAX_LINES = 15         # a short example, not a whole program
CODE_LANGUAGES = {"csharp", "sql", "typescript", "html", "json", "bash", "python"}
FILLER = re.compile(r"as an ai|great question|i hope this helps|^(sure|certainly|of course)\b", re.I)
LINK = re.compile(r"https?://|www\.", re.I)
SECRET = re.compile(r"\b(sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,})")
EMAIL = re.compile(r"\b[\w.+-]+@(?!example\.)[\w-]+\.[\w.]+\b", re.I)   # example.com addresses are fine
HELDOUT_SIMILARITY = 0.6          # word overlap with a test question at or above this: too close
DUPLICATE_SIMILARITY = 0.8        # word overlap between two of our own questions: a duplicate

STOP_WORDS = set("""a an the is are was were be do does did of in on at to for from with and or what
which how why when where who you your we i it its this that these those can could should would will
between difference vs versus use using used c# net asp core sql angular""".split())


@dataclass
class Pair:
    id: str
    topic: str
    question: str
    answer: str
    source: str
    problems: list[str] = field(default_factory=list)


def read_source(folder: Path) -> list[Pair]:
    """Read every topic file. Format: '# Topic: <name>', then '## Q: <question>' and the answer below it."""
    pairs = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        topic_line = re.search(r"^# Topic: (.+)$", text, flags=re.M)
        if not topic_line or path.name.lower() == "readme.md":    # only topic files hold pairs
            continue
        topic = topic_line.group(1).strip()
        blocks = re.split(r"^## Q: ", text, flags=re.M)[1:]
        for n, block in enumerate(blocks, start=1):
            question, _, answer = block.partition("\n")
            pairs.append(Pair(id=f"{path.stem}-{n:03d}", topic=topic, question=question.strip(),
                              answer=answer.strip(), source=path.name))
    return pairs


def first_sentence(text: str) -> str:
    return re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]


def check_quality(pair: Pair) -> list[str]:
    """Return the broken rules for one pair (an empty list means the pair is good)."""
    problems = []
    q, a = pair.question, pair.answer
    if pair.topic not in config.TOPICS:
        problems.append(f"unknown topic '{pair.topic}'")
    if not QUESTION_WORDS[0] <= len(q.split()) <= QUESTION_WORDS[1] or not q.endswith(("?", ".")):
        problems.append("question: 4 to 30 words, ending with ? or .")
    n_words = len(a.split())
    if not ANSWER_WORDS[0] <= n_words <= ANSWER_WORDS[1]:
        problems.append(f"answer length {n_words} words (40 to 180)")
    first = first_sentence(a)
    if first.startswith(("```", "-", "*")) or len(first.split()) > FIRST_SENTENCE_MAX_WORDS:
        problems.append("first sentence must be a short, direct answer")
    if FILLER.search(a):
        problems.append("filler words")
    fences = re.findall(r"^```(.*)$", a, flags=re.M)
    if len(fences) % 2:
        problems.append("code block not closed")
    for lang in fences[0::2]:                       # every opening fence names its language
        if lang.strip() not in CODE_LANGUAGES:
            problems.append(f"code block language '{lang.strip()}' missing or unknown")
    for code in re.findall(r"^```[a-z]*\n(.*?)^```", a, flags=re.M | re.S):
        if code.count("\n") > CODE_BLOCK_MAX_LINES:
            problems.append(f"code block longer than {CODE_BLOCK_MAX_LINES} lines")
    if re.search(r"^#", re.sub(r"^```.*?^```", "", a, flags=re.M | re.S), flags=re.M):
        problems.append("no headings inside an answer")
    if LINK.search(q + a):
        problems.append("no links")
    if SECRET.search(a) or EMAIL.search(q + a):
        problems.append("looks like a key, a secret or an email address")
    return problems


def key_words(question: str) -> set[str]:
    """The content words of a question, lower case, with a plural 's' removed: 'What are records?' -> {'record'}."""
    text = re.sub(r"\blarge language models?\b|\bllms?\b", " ", question.lower())   # in every AI question
    words = re.findall(r"[a-z0-9#+<>]+", text)
    return {w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w for w in words if w not in STOP_WORDS}


def similarity(a: set[str], b: set[str]) -> float:
    """Jaccard overlap: shared words / all words. 1.0 = the same words, 0.0 = nothing in common."""
    return len(a & b) / len(a | b) if a and b else 0.0


def load_heldout(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def guard(pairs: list[Pair], heldout: list[dict]) -> list[tuple[Pair, str, float]]:
    """Mark duplicates and pairs too close to a held-out test question. Returns the closest test matches.

    A pair is compared with the test questions of its own topic: 'routing' in ASP.NET Core is not
    the same question as 'routing' in Angular. An exact copy of ANY test question is always rejected.
    """
    test = [(h["id"], h["topic"], h["question"].strip().lower(), key_words(h["question"])) for h in heldout]
    all_test_questions = {tq for _, _, tq, _ in test}
    seen: list[tuple[Pair, set[str]]] = []
    closest = []
    for p in pairs:
        words = key_words(p.question)
        same_topic = [(tid, similarity(words, tw)) for tid, topic, _, tw in test if topic == p.topic]
        best_id, best = max(same_topic or [("-", 0.0)], key=lambda t: t[1])
        closest.append((p, best_id, best))
        if p.question.strip().lower() in all_test_questions:
            p.problems.append(f"same as held-out test question {best_id}")
        elif best >= HELDOUT_SIMILARITY:
            p.problems.append(f"too close to held-out test question {best_id} ({best:.2f})")
        for other, other_words in seen:
            if similarity(words, other_words) >= DUPLICATE_SIMILARITY:
                p.problems.append(f"duplicate of {other.id}")
                break
        seen.append((p, words))
    return sorted(closest, key=lambda t: -t[2])


def stable_key(pair: Pair) -> str:
    """A fingerprint of the question: the same question always lands on the same side of the split."""
    return hashlib.md5(pair.question.strip().lower().encode("utf-8")).hexdigest()


def split(pairs: list[Pair], fraction: float) -> tuple[list[Pair], list[Pair]]:
    """Per topic: order by fingerprint, the first 10% go to validation. No randomness, no seed to forget."""
    train, valid = [], []
    for topic in config.TOPICS:
        group = sorted((p for p in pairs if p.topic == topic), key=stable_key)
        n_valid = max(1, round(len(group) * fraction)) if group else 0
        valid += group[:n_valid]
        train += group[n_valid:]
    return train, valid


def to_chat(pair: Pair) -> dict:
    """One training example in the chat format that Ep 13 (TRL) and every chat model understand."""
    return {"id": pair.id, "topic": pair.topic, "messages": [
        {"role": "system", "content": config.SYSTEM_PROMPT},
        {"role": "user", "content": pair.question},
        {"role": "assistant", "content": pair.answer},
    ]}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build(source_dir: Path, heldout_file: Path, out_dir: Path, fraction: float = config.VALID_FRACTION,
          fixes_dir: Path | None = None) -> dict:
    """fixes_dir (Ep 13): extra pairs written after testing the first fine-tune. They pass the same rules and
    guards, and all of them go to TRAIN, so the validation split stays exactly the same as before."""
    pairs = read_source(source_dir)
    fixes = read_source(fixes_dir) if fixes_dir else []
    for p in pairs + fixes:
        p.problems = check_quality(p)
    closest = guard(pairs + fixes, load_heldout(heldout_file))
    good = [p for p in pairs if not p.problems]
    good_fixes = [p for p in fixes if not p.problems]
    rejected = [p for p in pairs + fixes if p.problems]
    train, valid = split(good, fraction)
    train = train + good_fixes
    write_jsonl(out_dir / "train.jsonl", [to_chat(p) for p in train])
    write_jsonl(out_dir / "valid.jsonl", [to_chat(p) for p in valid])
    write_jsonl(out_dir / "rejected.jsonl", [{"id": p.id, "question": p.question, "problems": p.problems}
                                             for p in rejected])
    words = sorted(len(p.answer.split()) for p in good + good_fixes)
    return {
        "pairs_read": len(pairs), "good": len(good), "rejected": rejected, "train": train, "valid": valid,
        "fixes_read": len(fixes), "fixes_added": len(good_fixes),
        "closest": closest[:5], "answer_words": words,
        "with_code": sum("```" in p.answer for p in good + good_fixes),
        "train_ids": {p.id for p in train}, "valid_ids": {p.id for p in valid},
    }


def report(r: dict) -> str:
    words = r["answer_words"]
    by_topic_train = Counter(p.topic for p in r["train"])
    by_topic_valid = Counter(p.topic for p in r["valid"])
    lines = [
        "Ep 12: build the DotNet Office instruction dataset",
        "=" * 50,
        f"Pairs read from data/source/   : {r['pairs_read']}",
        f"Passed every quality rule      : {r['good']}",
        f"Rejected (see rejected.jsonl)  : {len(r['rejected'])}",
    ]
    if r.get("fixes_read"):
        lines.append(f"Ep 13 fix pairs (data/fixes/) : {r['fixes_read']} read, {r['fixes_added']} added to train only")
    lines += [
        "",
        f"{'Topic':<16}{'train':>7}{'valid':>7}",
    ]
    for t in config.TOPICS:
        lines.append(f"{t:<16}{by_topic_train[t]:>7}{by_topic_valid[t]:>7}")
    lines.append(f"{'Total':<16}{len(r['train']):>7}{len(r['valid']):>7}")
    if words:
        lines += ["",
                  f"Answer length in words: shortest {words[0]}, median {words[len(words) // 2]}, "
                  f"longest {words[-1]}",
                  f"Answers with a code example: {r['with_code']} of {len(words)} "
                  f"({100 * r['with_code'] / len(words):.0f}%)"]
    lines += ["", "Closest training questions to the 50 held-out test questions "
              f"(rejected at {HELDOUT_SIMILARITY:.2f} or more):"]
    for p, tid, s in r["closest"]:
        lines.append(f"  {s:.2f}  {tid} <-> {p.id}: {p.question}")
    overlap = r["train_ids"] & r["valid_ids"]
    lines += ["", f"Train and validation share {len(overlap)} pairs. Held-out test questions used: 0."]
    for p in r["rejected"]:
        lines.append(f"REJECTED {p.id}: {p.question}  ->  {'; '.join(p.problems)}")
    lines += ["", "Wrote data/processed/train.jsonl and data/processed/valid.jsonl (chat format: system, user, assistant)."]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Ep 12 instruction dataset from data/source/*.md")
    parser.add_argument("--source", type=Path, default=config.SOURCE_DIR)
    parser.add_argument("--out", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--fixes", action="store_true",
                        help="Ep 13: also add the fix pairs in data/fixes/ (to train only)")
    args = parser.parse_args()
    result = build(args.source, config.EVAL_FILE, args.out, fixes_dir=config.FIXES_DIR if args.fixes else None)
    text = report(result)
    print(text)
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    (config.OUTPUT_DIR / "build_dataset.txt").write_text(text + "\n", encoding="utf-8")
    first = json.loads((args.out / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    print("\nOne line of train.jsonl:\n" + json.dumps(first, ensure_ascii=False)[:400] + " ...")


if __name__ == "__main__":
    main()
