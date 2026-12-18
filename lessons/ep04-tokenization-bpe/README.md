# Ep 4: Tokenization: Build Your Own BPE Tokenizer

**Hardware tag: CPU.** Any laptop works. GPU memory: none needed. Disk: under 1 MB for this lesson once the course packages are installed. Run time: about 1 second for each script on a laptop CPU. This lesson does not use PyTorch.

## What this lesson's code does

A language model cannot read text. It reads numbers. A tokenizer cuts text into pieces called tokens and gives each piece a number, its token ID. In this lesson we write our own BPE (byte pair encoding) tokenizer from scratch. **This is the tokenizer we use in Project 1, MiniGPT.**

`tokenize_basics.py` compares three ways to cut text:

1. **Characters**: a tiny vocabulary (60 tokens) but long sequences (56 tokens for one sentence)
2. **Words**: short sequences (11 tokens) but a big vocabulary (427 words), and every new word becomes `<unk>` (unknown)
3. **Subwords**: our BPE tokenizer, the middle way (18 tokens, no unknown words)
4. **Vocabulary and token IDs**: a dictionary from token to number

`tokenizer/bpe.py` is the tokenizer itself, `BPETokenizer`:

- starts from the 256 byte values, so it can encode any text (English, Hindi, emoji, code)
- cuts text into word-sized chunks first, so a merge never joins two words
- `train()`: counts neighbouring pairs, merges the most frequent pair into a new token, and repeats
- `encode()` and `decode()`: text to IDs and back
- three special tokens: `<|pad|>`, `<|start|>` and `<|end|>`
- `fit_to_context()`: pads or cuts a sequence to the context length
- `save()` and `load()`: a readable JSON file

`train_tokenizer.py` uses it:

1. BPE by hand on a tiny text, one merge at a time
2. Trains on our office notes with a vocabulary of 512 (256 bytes + 253 merges + 3 special tokens)
3. Saves the tokenizer and loads it back
4. Encodes and decodes, and measures bytes per token on the training text and on two unseen texts
5. Words it never saw, Hindi and emoji, plus the most common decoding mistake
6. Special tokens and the context length

`compare_hf.py` trains the Hugging Face `tokenizers` library's BPE on the same text with the same vocabulary size, entirely offline, and compares tokens, speed and the round trip.

## The data

`data/office_notes.txt` is about 1,250 words of made-up stand-up notes, code review notes and support tickets from a .NET team, written for this course. No real company's data.

## How to run it

From this folder, with the course virtual environment active (see Ep 1):

```bash
pip install -r requirements.txt
python tokenize_basics.py
python train_tokenizer.py
python compare_hf.py
pytest
```

In VS Code or PyCharm, open the folder, select the `.venv` interpreter and run the three scripts in that order.

Results are printed and also saved in `outputs/`: `tokenize_basics.txt`, `training_report.txt`, `office_bpe.json` (the trained tokenizer), `merges.txt` (all 253 merges) and `compare_hf.txt`. See `expected-output.md` for real output.

## Files

| File | What it is |
|---|---|
| `tokenizer/bpe.py` | Our BPE tokenizer: train, encode, decode, save, load |
| `tokenizer/__init__.py` | Makes `tokenizer` a package: `from tokenizer import BPETokenizer` |
| `tokenize_basics.py` | Characters vs words vs subwords, vocabulary and token IDs |
| `train_tokenizer.py` | Train, save, load and test our tokenizer |
| `compare_hf.py` | The same job with the Hugging Face `tokenizers` library |
| `data/office_notes.txt` | Made-up office notes used for training |
| `tests/test_ep04_bpe.py` | Tests (run `pytest`) |
| `expected-output.md` | Real output from a run |
| `quiz.md`, `quiz-answers.md` | Lesson quiz and answer key |
