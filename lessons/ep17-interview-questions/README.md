# Ep 17: LLM Interview Questions, Answered Live with Code

**Hardware tag: CPU.** Any laptop works, all 15 demos included. GPU memory: none needed. Disk: under 2 MB for this lesson once the course packages are installed (the shared model in `outputs/` is about 0.25 MB). Run time on a laptop CPU: about 4 to 5 minutes for all 15 (`run_all.py`); most demos take under 10 seconds, Q5, Q6 and Q8 take about a minute each, and the first demo you run also trains the shared MiniGPT (about 1.5 minutes, once).

The course plan tagged Q12, Q14 and Q15 as Colab. They run on a CPU here: the KV cache is timed on an 11-million-parameter MiniGPT, and the streaming and serving demos use a small API that streams real tokens from our trained MiniGPT. Where a GPU number makes the point stronger, the demo also prints the real Colab T4 result from the episode that measured it (Ep 13 and Ep 14).

## The 15 questions

Every demo prints the question, a short spoken answer, a live demo that proves the answer, and the one line to say in an interview. Each one runs on its own and writes its report to `outputs/`.

| # | Question | The demo |
|---|---|---|
| 1 | How does an LLM generate text? | MiniGPT writes 12 tokens; every step shows the top 3 guesses and the pick |
| 2 | Why tokenization, and why does it affect cost? | Our BPE tokenizer counts English, C#, Hindi and new tech words; the bill and the context window for each |
| 3 | What do embeddings capture? | Nearest tokens before and after training, and a 2-D map (`q03_embedding_map.png`) |
| 4 | Why divide by the square root of d in attention? | Score spread, softmax peaks and gradient size, with and without the division, for d = 4 to 256 |
| 5 | What does the causal mask do? | MiniGPT trained with and without the mask: training loss 0.06 without it, but a fair check shows it learned to copy |
| 6 | BERT vs GPT, when to use which? | A BERT-style encoder and our GPT on two jobs: fill a gap, write the next token |
| 7 | What do temperature and Top-P change? | Same prompt, five settings: probabilities, variety, and sentences never seen in training |
| 8 | How do you spot overfitting? | Two runs' loss curves (`q08_loss_curves.png`): healthy vs memorising |
| 9 | Fine-tuning vs RAG vs prompting? | RAG by hand on a made-up handbook, what fine-tuning changed in Ep 13, a rule of thumb on five requests |
| 10 | Why does LoRA need so little memory? | LoRA added by hand: trainable parameters, optimizer memory measured, then Qwen3-4B's numbers |
| 11 | How much GPU memory does a 4B model need? | A memory calculator for Qwen3-4B: weights, KV cache for users, full training vs LoRA vs QLoRA |
| 12 | What is a KV cache, and why is it faster? | Greedy generation with and without the cache: same tokens, timed |
| 13 | What causes hallucinations, and how do you measure them? | Ep 13's real answers re-scored: trap questions and known wrong claims, before and after fine-tuning |
| 14 | How do you stream answers in real time? | A local API: one JSON reply vs Server-Sent Events, timed, and the raw stream |
| 15 | How do you serve an LLM to many users safely? | The same API with keys and limits: a 1, 4 and 8 user load test, then abuse tests (401, 429, injection) |

## How to run it

From this folder, with the course virtual environment active (see Ep 1):

```bash
pip install -r requirements.txt
python run_all.py
pytest
```

One question at a time: `python interview_demos/q07_temperature_and_top_p.py` (any of the 15 files). `python run_all.py 3 12 14` runs only those questions.

In VS Code or PyCharm, open this folder, select the `.venv` interpreter and run `run_all.py` or any file in `interview_demos/`.

Results are printed and also saved in `outputs/`: one `qNN_....txt` report per question, `ep17_summary.txt` (every question with its one-line answer), `q03_embedding_map.png`, `q08_loss_curves.png`, and the shared model `team_minigpt.pt` with its tokenizer. Delete `outputs/` to start again from scratch. See `expected-output.md` for a real run.

The API in Q14 and Q15 listens only on 127.0.0.1 (this computer) on a free port, and stops when the demo ends.

## The data

- `data/team_log.txt`: the same 200 days of made-up stand-up notes from a small .NET team used in Ep 5 to Ep 7 (no real company's data). The first 180 days train, the last 20 check.
- `data/team_handbook.md`: a short handbook for an imaginary team, written for Q9. Every port and rule in it is invented, so no model was trained on it.
- `data/ep13_results/`: the real answers from Ep 13's Colab runs (Qwen3-4B before fine-tuning, after v1, after v2), with the trap questions and the wrong-claim checks, so Q9 and Q13 can re-score them on any computer.

## Honest limits

- Our MiniGPT has 55,928 parameters and learned from simple made-up notes. It shows each idea clearly, but its text is not useful on its own, and the timings in Q12, Q14 and Q15 come from a small model on a CPU. On a real model and a GPU every number changes; the rules the demos prove stay the same.
- Q9's RAG is a word-matching search (TF-IDF) over six short sections. Real systems search thousands of pages, usually with embedding models, and still need the model to stay within the retrieved text.
- Q13's checks only find mistakes we already know about. A person still has to read the answers.
- Q15's limits live in one server's memory. Several servers behind a load balancer need shared counts (for example in Redis), and a real service also needs monitoring and logging.

## Files

| File | What it is |
|---|---|
| `interview_demos/q01_….py` … `q15_….py` | The 15 demos, one per question |
| `run_all.py` | Runs all 15 (or the numbers you give) and writes `outputs/ep17_summary.txt` |
| `kit/common.py` | The team log, training, the shared MiniGPT and the report every demo writes |
| `kit/model/` | Ep 6's attention head and Ep 7's Transformer block (unchanged), MiniGPT with a causal on/off setting, and the KV cache |
| `kit/tokenizer/` | Our BPE tokenizer from Ep 4, unchanged |
| `kit/sizes.py` | Qwen3-4B's sizes from its config.json: parameters, LoRA, KV cache |
| `kit/server.py` | The small chat API for Q14 and Q15 |
| `kit/limits.py`, `kit/guard.py` | Ep 16's rate and usage limits and prompt-injection check, unchanged |
| `data/` | The team log, the made-up handbook and Ep 13's saved answers |
| `tests/test_ep17_interview.py` | Tests (run `pytest`) |
| `expected-output.md` | Real output from a run |
| `quiz.md`, `quiz-answers.md` | Lesson quiz and answer key |
