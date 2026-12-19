# The DotNet Office instruction dataset (source files)

These Markdown files ARE the dataset: 630 original question and answer pairs, 90 per topic, written for this course. `data/build_dataset.py` turns them into training files in `data/processed/` (not committed to Git).

**Review status:** drafted with an AI writing assistant, **not yet reviewed by the course author.** The training data policy says every pair is reviewed and edited by a person, and that the drafting tool's terms of use are checked, before any of it is used for training in Ep 13.

## Format

```
# Topic: C#

## Q: The question, on the same line
The answer. The first sentence is the direct answer.

- Then two to four key points.
```

One file per topic. Each pair starts with `## Q: `. The answer runs until the next `## Q: ` line.

## Quality rules (checked by `data/build_dataset.py`)

| Rule | Why |
|---|---|
| Question: 4 to 30 words, ends with `?` or `.` | One clear question per pair |
| First sentence is the answer, at most 35 words | The model learns to answer first, not to warm up |
| Answer: 40 to 180 words | Useful but focused; very long answers are rarely better |
| Code blocks are closed, name their language and have at most 15 lines | Short, readable examples the model can copy correctly |
| No filler ("Great question", "As an AI"), no headings inside answers | The model copies every habit in its data, bad ones too |
| No links, emails, keys or secrets (example.com addresses are fine) | No personal data and nothing that goes out of date |
| Topic is one of the seven course topics | Balanced coverage |
| Not a duplicate of another pair | Repeats make the model over-learn one answer |
| Not the same as, or close to, one of the 50 held-out test questions | Otherwise the Ep 13 test would measure memory, not skill |

A pair that breaks a rule is listed in `outputs/build_dataset.txt` and `data/processed/rejected.jsonl`, and is never trained on. Fix it here and run the script again.
