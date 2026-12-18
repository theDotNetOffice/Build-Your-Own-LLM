# Ep 6: Attention Explained and Coded: Query, Key, Value, Causal Mask

**Hardware tag: CPU.** Any laptop works. GPU memory: none needed. Disk: under 1 MB for this lesson once the course packages are installed. Run time: about 2 seconds for `attention_demo.py` and about 35 seconds for `train_attention.py` on a laptop CPU.

## What this lesson's code does

In Ep 5 our model could look at only one token. In this lesson every token gets to look back at all the tokens before it. That is attention.

`model/attention.py` is the part we keep for the rest of the course:

- `causal_mask(length)`: which positions each position may look at (itself and earlier ones)
- `attention(q, k, v, mask)`: scaled dot-product attention: scores, divide by the square root of d, mask, softmax, weighted sum of the values
- `AttentionHead`: one self-attention head, an `nn.Module` that makes the queries, keys and values from the token vectors

`attention_demo.py` (nothing is trained):

1. **Why RNNs struggled**: in a running memory the first word fades away fast
2. **Query, key and value with library cards**: hand-made numbers, worked out step by step
3. **Why divide by the square root of d**: without it, softmax puts almost all the weight on one token
4. **One self-attention head**: the shapes, and the attention matrix of a real sentence
5. **The causal mask**: the mask, the scores before and after it, and a test: change the last token, and the earlier outputs do not change at all

`train_attention.py`:

1. **Two small language models** on the team log from Ep 5: one without attention, one with one attention head
2. **The question only attention can answer**: in "Priya will deploy the login service on ...", the right day is the day after the stand-up day, written at the start of the line. Without attention: 7 of 16 right. With one head: 16 of 16.
3. **What the trained head looks at**: its attention matrix on a day it never trained on (`outputs/attention_matrix.png`)
4. **Remove the causal mask**: training loss drops to 0.016, but the model was copying the answer; with the answer hidden its loss is 3.938
5. **Generate**: the right next day for every weekday, and a new day of notes

## The data

`data/team_log.txt` is the same 200 days of made-up stand-up notes from a small .NET team that we used in Ep 5 (7,412 words, no real company's data). `data/make_team_log.py` shows how it was made. The first 180 days are for training, the last 20 for validation. `tokenizer/` is our BPE tokenizer from Ep 4, unchanged.

## How to run it

From this folder, with the course virtual environment active (see Ep 1):

```bash
pip install -r requirements.txt
python attention_demo.py
python train_attention.py
pytest
```

In VS Code or PyCharm, open the folder, select the `.venv` interpreter and run `attention_demo.py`, then `train_attention.py`.

Results are printed and also saved in `outputs/`: `attention_demo_report.txt`, `train_attention_report.txt`, `attention_lm.pt` (the trained model) and `attention_matrix.png`. See `expected-output.md` for real output.

## Honest limits

One attention head can look back, but it does one kind of looking at a time, and our model has no feed-forward layer and only one layer. It still repeats sentence patterns ("was slow, so ... added a cache" three times in a row). Ep 7 adds several heads, feed-forward layers and stacked blocks: the full GPT architecture.

## Files

| File | What it is |
|---|---|
| `model/attention.py` | `causal_mask`, `attention`, `AttentionHead` |
| `attention_demo.py` | Attention explained with real numbers (sections 1 to 5) |
| `train_attention.py` | `AttentionLM`: one head trained on the team log (sections 1 to 5) |
| `tokenizer/bpe.py`, `tokenizer/__init__.py` | Our BPE tokenizer from Ep 4, unchanged |
| `data/team_log.txt` | Made-up team log used for training |
| `data/make_team_log.py` | How the team log was made |
| `tests/test_ep06_attention.py` | Tests, including the causal mask test (run `pytest`) |
| `expected-output.md` | Real output from a run |
| `quiz.md`, `quiz-answers.md` | Lesson quiz and answer key |
