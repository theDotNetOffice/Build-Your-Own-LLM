# Ep 5: Embeddings and Next-Token Prediction: Our First Language Model

**Hardware tag: CPU.** Any laptop works. GPU memory: none needed. Disk: under 1 MB for this lesson once the course packages are installed. Run time: about 5 seconds for `first_lm.py` and about 1 second for `sampling.py` on a laptop CPU.

## What this lesson's code does

We build our first language model: a model that reads a token and predicts the next one. It uses the BPE tokenizer we wrote in Ep 4 (a copy is in `tokenizer/`).

`first_lm.py`:

1. **Text to token IDs**: trains our Ep 4 tokenizer on the team log (it stops after 181 merges, vocabulary 440, because every word is already one token)
2. **Token embeddings**: `nn.Embedding` gives every token ID a row of 16 numbers; a lookup is the same as one-hot times the table
3. **Positional embeddings**: one row per position, added to the token vectors, so "build failed" and "failed build" no longer give the same vectors
4. **Next-token prediction**: one sentence becomes many (input, target) examples
5. **A count-based model**: count which token follows which; why a zero count makes the loss infinite; smoothing; why counting explodes with a longer context
6. **A trained PyTorch model** (`FirstLM`: embedding + linear layer, 14,520 parameters), trained with cross-entropy and AdamW
7. **Meaning as distance**: the nearest tokens by cosine similarity, before and after training, and a 2D map of the learned embeddings
8. **Autoregressive generation**: pick a token, add it, feed it back in, repeat

`sampling.py` (run `first_lm.py` first):

1. **Temperature**: below 1 sharpens the probabilities, above 1 flattens them
2. **Top-K**: keep only the K most likely tokens
3. **Top-P**: keep the smallest set of tokens whose probabilities add up to P
4. **Common mistake**: temperature 0 divides by zero, so we treat it as greedy
5. **The same prompt six ways**: greedy repeats itself; sampling settings change how safe or wild the text is

## The data

`data/team_log.txt` is 200 days of made-up stand-up notes from a small .NET team (7,412 words), written from simple sentence patterns for this course. No real company's data. `data/make_team_log.py` shows exactly how the file was made; you do not need to run it. The first 180 days are for training, the last 20 for validation.

## How to run it

From this folder, with the course virtual environment active (see Ep 1):

```bash
pip install -r requirements.txt
python first_lm.py
python sampling.py
pytest
```

In VS Code or PyCharm, open the folder, select the `.venv` interpreter and run `first_lm.py`, then `sampling.py`.

Results are printed and also saved in `outputs/`: `first_lm_report.txt`, `team_bpe.json` (the tokenizer), `first_lm.pt` (the trained model), `embedding_map.png` and `sampling_report.txt`. See `expected-output.md` for real output.

## Honest limits

`FirstLM` looks at only one token. It cannot remember the start of a sentence, so it writes things like "tests for the order tests for the order service". It learns about as well as counting does on this small, regular text. Its value is the embeddings, which keep working when the context gets longer; attention (Ep 6) is how a model uses that longer context.

## Files

| File | What it is |
|---|---|
| `first_lm.py` | Tokens, embeddings, positions, count model, `FirstLM`, nearest tokens, generation |
| `sampling.py` | Temperature, Top-K, Top-P and generation settings |
| `tokenizer/bpe.py`, `tokenizer/__init__.py` | Our BPE tokenizer from Ep 4, unchanged |
| `data/team_log.txt` | Made-up team log used for training |
| `data/make_team_log.py` | How the team log was made |
| `tests/test_ep05_first_lm.py` | Tests (run `pytest`) |
| `expected-output.md` | Real output from a run |
| `quiz.md`, `quiz-answers.md` | Lesson quiz and answer key |
