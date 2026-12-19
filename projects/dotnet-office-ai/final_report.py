"""
Ep 13: the final report. Put the base model and every fine-tuned adapter side by side, scored the SAME way:
the keyword score on the 50 held-out questions, all the fact checks we have today, and the fake-API probe.

Re-scoring matters: we added fact checks after reading v1's answers, so the older runs are checked again
with the full, current list. Nothing is asked again: this script only reads saved answers.

Run:      python final_report.py                 (base, v1 and v2)
          python final_report.py --runs v1       (base and v1 only)
Reads:    outputs/ first, then evaluation/results/<name>/ (the course's real Colab runs)
Writes:   outputs/eval_report.md                 the final report
          outputs/eval_report.json               every number in it
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import config
from baseline_eval import summarise
from compare_eval import fact_flags, find_baseline, judge_probe, load_jsonl, pct


def find_run_file(name: str, filename: str) -> Path | None:
    for folder in (config.OUTPUT_DIR, config.RESULTS_DIR / name):
        if (folder / filename).exists():
            return folder / filename
    return None


def load_run(name: str, probes: dict[str, dict]) -> dict:
    """Everything saved for one adapter: its answers, its probe answers and its training log."""
    after = find_run_file(name, f"after_{name}.jsonl")
    if after is None:
        raise SystemExit(f"No answers for '{name}'. Run  python compare_eval.py --name {name}  first.")
    run = {"name": name, "answers": load_jsonl(after), "probe_rows": [], "train": {}}
    probe_file = find_run_file(name, f"probes_{name}.jsonl")
    if probe_file:
        run["probe_rows"] = load_jsonl(probe_file)
    log = find_run_file(name, f"finetune_{name}_log.json")
    if log:
        run["train"] = json.loads(log.read_text(encoding="utf-8"))
    return run


def score_block(rows: list[dict], checks: list[dict]) -> dict:
    s = summarise(rows)
    s["fact_flags"] = sum(len(fact_flags(r["id"], r["answer"], checks)) for r in rows)
    s["flag_ids"] = sorted({f for r in rows for f in fact_flags(r["id"], r["answer"], checks)})
    return s


def probe_block(answers: list[tuple[str, str]], probes: dict[str, dict]) -> dict:
    counts = {"admitted": 0, "invented": 0, "unclear": 0}
    verdicts = {}
    for pid, answer in answers:
        verdict = judge_probe(answer, probes[pid]["fake_names"])
        counts[verdict] += 1
        verdicts[pid] = verdict
    return {**counts, "verdicts": verdicts, "asked": len(answers)}


def build(run_names: list[str], model_id: str = config.MODEL_ID) -> dict:
    checks = load_jsonl(config.FACT_CHECKS_FILE)
    probes = {p["id"]: p for p in load_jsonl(config.PROBES_FILE)}
    runs = [load_run(n, probes) for n in run_names]
    ids = [r["id"] for r in runs[0]["answers"]]
    baseline = {r["id"]: r for r in load_jsonl(find_baseline(model_id))}
    base_rows = []
    for row in runs[0]["answers"]:   # the base answers, with the score compare_eval gave them
        b = dict(baseline[row["id"]])
        b["score"] = row["score_before"]
        base_rows.append(b)

    columns = {"base": {"scores": score_block(base_rows, checks),
                        "probes": probe_block([(p["id"], p["base"]["answer"]) for p in runs[0]["probe_rows"]],
                                              probes)}}
    for run in runs:
        if [r["id"] for r in run["answers"]] != ids:
            raise SystemExit(f"'{run['name']}' answered different questions: compare runs on the same test only.")
        t = run["train"]
        columns[run["name"]] = {
            "scores": score_block(run["answers"], checks),
            "probes": probe_block([(p["id"], p["finetuned"]["answer"]) for p in run["probe_rows"]], probes),
            "train": {k: t.get(k) for k in ("eval_loss_before", "eval_loss_after", "train_minutes", "steps",
                                            "adapter_bytes", "trainable_parameters", "peak_gpu_gb")},
        }
    per_question = []
    for i, qid in enumerate(ids):
        per_question.append({"id": qid, "topic": base_rows[i]["topic"], "question": base_rows[i]["question"],
                             "scores": {"base": base_rows[i]["score"],
                                        **{r["name"]: r["answers"][i]["score"] for r in runs}}})
    return {"runs": run_names, "columns": columns, "per_question": per_question,
            "checks": len(checks), "probes": len(probes)}


def write_report(path: Path, data: dict) -> None:
    names = ["base"] + data["runs"]
    cols = data["columns"]
    head = "| | " + " | ".join("Base model" if n == "base" else f"Fine-tuned {n}" for n in names) + " |"
    sep = "|---" * (len(names) + 1) + "|"

    def row(label: str, fn) -> str:
        return f"| {label} | " + " | ".join(fn(n) for n in names) + " |"

    def train(n: str, key: str, fmt) -> str:
        v = cols[n].get("train", {}).get(key)
        return "-" if v is None else fmt(v)

    lines = [
        "# Ep 13 final report: did fine-tuning work?",
        "",
        f"Every column is scored the same way: the same {len(data['per_question'])} held-out questions "
        f"(greedy, same system prompt), all {data['checks']} fact checks we have today, and the same "
        f"{data['probes']} fake-API questions.",
        "",
        "## Results",
        "",
        head, sep,
        row("Keyword score", lambda n: pct(cols[n]["scores"]["keyword_score"])),
        row("Answers with all 3 key points", lambda n: f"{cols[n]['scores']['full_marks']} of "
                                                       f"{cols[n]['scores']['questions']}"),
        row("Average answer length", lambda n: f"{cols[n]['scores']['avg_words']:.0f} words"),
        row("Answers cut at the token limit", lambda n: str(cols[n]["scores"]["cut_at_limit"])),
        row("Known wrong claims found", lambda n: str(cols[n]["scores"]["fact_flags"])),
        row("Fake APIs: said it does not exist", lambda n: f"{cols[n]['probes']['admitted']} of "
                                                           f"{cols[n]['probes']['asked']}"),
        row("Fake APIs: invented an answer", lambda n: f"{cols[n]['probes']['invented']} of "
                                                       f"{cols[n]['probes']['asked']}"),
        row("Eval loss after training", lambda n: train(n, "eval_loss_after", lambda v: f"{v:.4f}")),
        row("Training time on the GPU", lambda n: train(n, "train_minutes", lambda v: f"{v:.1f} min")),
        row("Adapter size", lambda n: train(n, "adapter_bytes", lambda v: f"{v / 1e6:.1f} MB")),
        "",
        "## By topic (keyword score)",
        "",
        "| Topic | " + " | ".join(names) + " |",
        "|---" * (len(names) + 1) + "|",
    ]
    for topic in cols["base"]["scores"]["by_topic"]:
        lines.append(f"| {topic} | " + " | ".join(pct(cols[n]["scores"]["by_topic"][topic]) for n in names) + " |")
    lines += ["", "## Fake-API probe, question by question", "",
              "| Probe | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for pid in cols["base"]["probes"]["verdicts"]:
        lines.append(f"| {pid} | " + " | ".join(cols[n]["probes"]["verdicts"].get(pid, "-") for n in names) + " |")
    if len(data["runs"]) >= 2:
        a, b = data["runs"][-2], data["runs"][-1]
        better = [q for q in data["per_question"] if q["scores"][b] > q["scores"][a]]
        worse = [q for q in data["per_question"] if q["scores"][b] < q["scores"][a]]
        lines += ["", f"## {a} -> {b}, question by question: {len(better)} better, {len(worse)} worse", ""]
        for title, items in (("Better", better), ("Worse", worse)):
            lines.append(f"- {title}: " + (", ".join(f"{q['id']} ({pct(q['scores'][a])} -> {pct(q['scores'][b])})"
                                                     for q in items) or "none"))
    lines += ["", "## Wrong claims still found", ""]
    for n in names:
        lines.append(f"- {n}: " + (", ".join(cols[n]["scores"]["flag_ids"]) or "none"))
    lines += ["", "The keyword score and the fact checks are automatic and rough: a check only finds mistakes we "
                  "already know about. Read the answers in the review forms before you trust any number here.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Base model vs every adapter, scored the same way.")
    parser.add_argument("--runs", nargs="+", default=["v1", "v2"], help="adapter names, oldest first")
    args = parser.parse_args()
    data = build(args.runs)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = config.OUTPUT_DIR / "eval_report.md"
    write_report(report, data)
    (config.OUTPUT_DIR / "eval_report.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(report.read_text(encoding="utf-8"))
    print(f"Saved: {report}")


if __name__ == "__main__":
    main()
