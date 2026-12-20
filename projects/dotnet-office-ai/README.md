# Project 2: DotNet Office AI

An open-weight model fine-tuned with LoRA and QLoRA on an original instruction dataset. Built in Ep 11 to Ep 13.

The ideas come first in Ep 10, where LoRA and QLoRA are written by hand and added to our own MiniGPT: see `projects/minigpt/lora_from_scratch.py`, `quantize.py` and `memory_calc.py`.

Jump to: [Ep 11](#ep-11-hugging-face-ecosystem-pick-load-and-run-an-open-weight-model) · [Ep 12](#ep-12-build-an-original-instruction-dataset) · [Ep 13](#ep-13-fine-tune-with-lora-and-qlora-then-prove-it-worked)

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

## Ep 12: Build an Original Instruction Dataset

**Hardware tag: CPU.** No GPU and no model weights. `prepare_sft.py` downloads only the Qwen3 tokenizer (a few MB) the first time.

| What | Details |
|---|---|
| Dataset | 630 original Q&A pairs in `data/source/` (90 per topic), checked against our quality rules |
| Split | 90% train, 10% validation, per topic, the same on every run (no random seed) |
| Test set | the 50 held-out questions from Ep 11 stay separate: any pair close to one of them is rejected |
| Format | JSONL chat format: one line = one conversation (system, user, assistant) |
| Masking | loss on the answer tokens only: every prompt token gets the label -100 |
| Length | examples over 1,024 tokens are dropped, never cut |
| Run time | a few seconds; a few minutes on Colab including the package install |

### How to run it

From this folder, with the course virtual environment active:

```bash
python data/build_dataset.py   # quality rules, held-out guard, split, chat-format JSONL
python prepare_sft.py          # Qwen3 chat template, loss mask, length filter
pytest                         # tests: a tiny tokenizer, no download
```

On Google Colab: open `notebooks/ep12_prepare_sft.ipynb` and run all cells (the CPU runtime is enough). It downloads `ep12_outputs.zip` at the end.

In VS Code or PyCharm, open this folder, select the `.venv` interpreter and run the two scripts in that order.

### What each file does

| File | What it is |
|---|---|
| `data/source/*.md` | The dataset itself: one Markdown file per topic, easy to read, review and edit (see `data/source/README.md`) |
| `data/build_dataset.py` | Reads the pairs, checks the quality rules, rejects duplicates and anything close to a held-out test question, splits train and validation, writes chat-format JSONL |
| `prepare_sft.py` | Renders each conversation with the model's own chat template, tokenizes it, sets label -100 on the prompt tokens and drops examples over the length limit |
| `config.py` | Adds the Ep 12 settings: source and output folders, topics, the 10% validation share, the 1,024-token limit and the -100 label |
| `notebooks/ep12_prepare_sft.ipynb` | The whole episode on Google Colab |
| `tests/test_ep12_dataset.py` | Tests for the rules, the held-out guard, the split and the loss mask, with a tiny tokenizer |

### Outputs

| File | Written by |
|---|---|
| `data/processed/train.jsonl`, `valid.jsonl` | `data/build_dataset.py`: the chat-format dataset |
| `data/processed/rejected.jsonl` | `data/build_dataset.py`: pairs that broke a rule, with the reason |
| `outputs/build_dataset.txt` | `data/build_dataset.py`: counts per topic, answer lengths, closest pairs to the test set |
| `data/processed/sft_train.jsonl`, `sft_valid.jsonl` | `prepare_sft.py`: `input_ids`, `labels` (-100 on the prompt) and `completion_mask`, ready for Ep 13 |
| `outputs/prepare_sft.txt` | `prepare_sft.py`: token counts, masked share, examples dropped by the length filter |
| `outputs/prepare_sft_example.txt` | `prepare_sft.py`: one example drawn token by token, showing which tokens are masked |

### Why "validation" and "held-out" are different

The **validation split** (63 pairs) comes from our own dataset. Ep 13 measures the loss on it during training, to spot overfitting. The **50 held-out questions** were written in Ep 11, before any training, and are only used at the very end to compare the model before and after fine-tuning. Neither is ever trained on.

## Ep 13: Fine-Tune with LoRA and QLoRA, Then Prove It Worked

**Hardware tag: Colab / GPU16.** The fine-tune needs an NVIDIA GPU: a free Google Colab T4 (16 GB) is enough for QLoRA. The tests run on any CPU with a tiny model and no download.

| What | Details |
|---|---|
| Method | QLoRA: the base model is frozen and loaded in 4 bits (NF4, double quantization); LoRA adapters train in 16/32 bits |
| LoRA | rank 16, alpha 32, dropout 0.05, on every linear layer (q, k, v, o, gate, up, down): about 0.8% of the weights train |
| Training | TRL `SFTTrainer`, 2 epochs, 16 examples per step (4 x 4 gradient accumulation), learning rate 2e-4 with cosine decay |
| GPU memory | 2.68 GB for the 4-bit weights, 4.64 GB at the peak of training (real T4 runs) |
| Adapter | 132.2 MB, not 8.1 GB: only the LoRA matrices are saved |
| Run time on a T4 | Run 1: 16.5 min to load and train, 11.6 min to compare; Run 2: 18.1 min and a compare, plus installs and the 8 GB download |
| Results | `evaluation/eval_report.md`: v2 keeps the DotNet Office style (97 words, none cut off), scores 77.3% against the base model's 80.0%, makes 2 known wrong claims against 14, but invents 4 of 10 fake APIs against 1 |

### How to run it

On Google Colab: open `notebooks/ep13_finetune_and_compare.ipynb`, choose a T4 GPU runtime and run all cells. It downloads `ep13_outputs.zip` at the end.

On your own machine with an NVIDIA GPU (16 GB or more), from this folder, with the course virtual environment active:

```bash
python data/build_dataset.py && python prepare_sft.py   # Ep 12: the training files
python finetune.py                                      # QLoRA training, saves adapters/v1/
python compare_eval.py                                  # before vs after on the 50 held-out questions
pytest                                                  # tests: a tiny random model, no download
```

Run 2 (fix the weak data, retrain, final report) is `notebooks/ep13_run2_fix_retrain.ipynb`, or:

```bash
python data/build_dataset.py --fixes && python prepare_sft.py   # adds the 35 pairs in data/fixes/ to train
python finetune.py --name v2                                    # the same settings, only the data changed
python compare_eval.py --name v2
python final_report.py                                          # base, v1 and v2 side by side
```

### What each file does

| File | What it is |
|---|---|
| `finetune.py` | Loads the base model in 4 bits, adds LoRA with PEFT, measures the eval loss before training, trains with TRL, saves only the adapter, draws the loss curves and compares two answers with the adapter off and on |
| `compare_eval.py` | Asks the 50 held-out questions with the same settings as the Ep 11 baseline, then compares scores by topic and per question, runs the fact checks and the fake-API probe, and writes the report and a side-by-side review form |
| `final_report.py` | Reads the saved answers of the base model and every adapter, scores them all with today's checks, and writes `outputs/eval_report.md` |
| `data/fixes/*.md` | Run 2's data fix: 35 pairs (5 per topic) that answer "that does not exist" or correct a wrong idea in the question. Added to the training split only |
| `data/eval/fact_checks.jsonl` | Wrong claims found by reading real answers (14 from the base model in Ep 11, 6 from the first fine-tune), each with the correct fact |
| `data/eval/fake_api_probes.jsonl` | 10 questions about methods, hooks and techniques that do not exist: a good answer says so, a hallucination explains how to use them |
| `evaluation/results/` | Real Colab runs: the Ep 11 baseline answers and the v1 fine-tune's answers, report and loss curve (your own files in `outputs/` are used first if you have them) |
| `config.py` | Adds the Ep 13 settings: the LoRA config, the training settings and the new file paths |
| `notebooks/ep13_finetune_and_compare.ipynb` | Run 1 on Google Colab: train v1 and compare |
| `notebooks/ep13_run2_fix_retrain.ipynb` | Run 2 on Google Colab: retrain with the fix pairs, compare, final report, keep the adapter on Google Drive |
| `docs/ep13-*.md` | Expected output (both real Colab runs and what reading the answers found), quiz and answer key |
| `evaluation/eval_report.md` | The final report: base model, v1 and v2 side by side |
| `tests/test_ep13_finetune.py` | Tests with a tiny Qwen3 model: trainable parameter count, a short TRL run, adapter off = base model, merged = unmerged, the fact checks and the probe |

### Outputs

| File | Written by |
|---|---|
| `adapters/<name>/` | `finetune.py`: `adapter_model.safetensors` and `adapter_config.json` (not committed to Git) |
| `outputs/finetune_<name>.txt`, `_log.json`, `_loss.png` | `finetune.py`: the report, every logged loss, and the loss curves |
| `outputs/after_<name>.jsonl`, `probes_<name>.jsonl` | `compare_eval.py`: every fine-tuned answer with its score and flags, and the probe answers with the adapter off and on |
| `outputs/eval_report_<name>.md`, `eval_<name>_summary.json` | `compare_eval.py`: before vs after, hallucination checks and what to fix next |
| `outputs/eval_<name>_review.md` | `compare_eval.py`: both answers side by side, to mark correct, complete and clear |

### Fix the training data, never the test

When the report shows a weak spot, the fix goes into `data/source/` (correct a pair, or add pairs on that kind of question), then you rebuild, retrain and compare again. Never edit the 50 held-out questions or copy them into training data: then the test would measure memory, not skill. The fake API names in the probe must never appear in the training data either.

