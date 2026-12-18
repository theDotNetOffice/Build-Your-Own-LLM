# Project 2: DotNet Office AI

An open-weight model fine-tuned with LoRA and QLoRA on an original instruction dataset. Built in Ep 11 to Ep 13.

The ideas come first in Ep 10, where LoRA and QLoRA are written by hand and added to our own MiniGPT: see `projects/minigpt/lora_from_scratch.py`, `quantize.py` and `memory_calc.py`.

Jump to: [Ep 11](#ep-11-hugging-face-ecosystem-pick-load-and-run-an-open-weight-model)

## Ep 11: Hugging Face Ecosystem, Pick, Load and Run an Open-Weight Model

**Hardware tag: Colab.** `pick_model.py` and the tests run on any CPU with no download. `hf_inference.py` and `baseline_eval.py` need a GPU: a free Google Colab T4 (16 GB) is enough.

| What | Details |
|---|---|
| Model | `Qwen/Qwen3-4B-Instruct-2507`: 4.0 billion parameters, licence Apache-2.0, not gated (no sign-in) |
| Download | about 8 GB, the first time (kept in the Hugging Face cache after that) |
| GPU memory | about 8 GB for the weights in 16 bits; plan for 10 to 11 GB in total |
| Disk | about 10 GB free for the model and the packages |
| Run time on a T4 | loading: a few minutes; the 50-question baseline: roughly 15 to 25 minutes (the real time is printed in the report) |

### How to run it

On Google Colab: open `notebooks/ep11_hf_baseline.ipynb`, choose a T4 GPU runtime and run all cells. It downloads `ep11_outputs.zip` at the end.

On your own machine with an NVIDIA GPU (16 GB or more), from this folder (`projects/dotnet-office-ai`), with the course virtual environment active:

```bash
pip install -r ../../requirements.txt
python pick_model.py                 # no download: which models pass licence, access and memory
python hf_inference.py               # downloads the model, shows the chat template, measures speed
python baseline_eval.py --limit 5    # a quick check
python baseline_eval.py              # the full baseline on the 50 held-out questions
pytest                               # tests: a tiny random model, no download
```

If 16 bits gives an inf/NaN warning or runs out of memory, add `--precision 4bit` to both scripts.

In VS Code or PyCharm, open this folder, select the `.venv` interpreter and run the scripts. Each one prints its report and also saves it in `outputs/`.

### What each file does

| File | What it is |
|---|---|
| `config.py` | The model id, the DotNet Office system prompt, the generation settings and the paths, shared by Ep 11 to Ep 16 |
| `pick_model.py` | Checks six candidate models for licence, gated access and GPU memory (`--online` reads the live facts from the Hub) |
| `hf_inference.py` | Loads the tokenizer and the model, checks the first output is finite, renders the chat template, answers questions and measures time to first token and tokens per second |
| `baseline_eval.py` | Asks the 50 held-out questions with greedy decoding, scores each answer against three key points, and saves the answers, a summary, a report and a human review form |
| `data/eval/heldout_questions.jsonl` | The 50 test questions (C#, .NET, ASP.NET Core, Angular, SQL, System Design, AI basics), each with a reference answer and three key points. **Never train on this file.** |
| `notebooks/ep11_hf_baseline.ipynb` | The whole episode on Google Colab |
| `tests/test_ep11_hf.py` | Tests with a tiny random Qwen3 model and a tiny tokenizer, so they run offline in seconds |
| `docs/` | Expected output, quiz and answer key for Ep 11 |

### Outputs

| File | Written by |
|---|---|
| `outputs/pick_model.txt` | `pick_model.py` |
| `outputs/hf_inference_<model>.txt` | `hf_inference.py` |
| `outputs/baseline_<model>.jsonl` | `baseline_eval.py`: one line per question (answer, score, covered and missed key points, tokens, timing) |
| `outputs/baseline_<model>_summary.json` | `baseline_eval.py`: the totals; Ep 13 compares the fine-tuned model against these |
| `outputs/baseline_<model>.md` | `baseline_eval.py`: scores by topic, speed and the missed key points |
| `outputs/baseline_<model>_review.md` | `baseline_eval.py`: a form to mark each answer correct, complete and clear |

### About the score

The keyword score is automatic and rough: a key point counts as covered when the answer contains one of its accepted phrases. It cannot tell a true sentence from a false one that uses the same words, so always read the answers too, with the review form.

### The model and its licence

Qwen3-4B-Instruct-2507 is released by the Qwen team under the Apache-2.0 licence, which allows use, changes, fine-tuning and sharing, commercially too, as long as the licence and notices are kept. We checked the model card on 18 Dec 2026. It is downloaded at run time and never committed to Git (see `THIRD_PARTY_LICENSES.md`).
