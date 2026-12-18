# Ep 7: The Transformer and GPT Architecture (and Where BERT Fits)

**Hardware tag: CPU.** Any laptop works. GPU memory: none needed. Disk: under 1 MB for this lesson once the course packages are installed (the saved model in `outputs/` is about 0.25 MB). Run time on a laptop CPU: about 4 seconds for `transformer_demo.py`, about 2 minutes for `train_gpt.py` and about 1.5 minutes for `bert_vs_gpt.py`.

## What this lesson's code does

In Ep 6 we wrote one attention head. In this lesson we build the full GPT architecture around it.

`model/block.py`:

- `MultiHeadAttention`: several `AttentionHead`s from Ep 6 side by side, each with a smaller size, joined and passed through one mixing layer
- `FeedForward`: a small two-layer network (32 → 128 → 32, GELU) that works on each token by itself
- `TransformerBlock`: LayerNorm → multi-head attention → add back (residual), then LayerNorm → feed-forward → add back

`model/gpt.py`:

- `GPTConfig`: every size setting in one place (vocabulary, context length, width, heads, layers, dropout)
- `MiniGPT`: token embedding + position embedding → Transformer blocks → final LayerNorm → output layer, plus `generate()`
- `count_parameters()`: the number of learned numbers in each part

`transformer_demo.py` (nothing is trained):

1. **Multi-head attention**: 4 heads of size 8 instead of 1 head of size 32, with every shape printed
2. **Feed-forward**: change one token and only that token's output changes
3. **Residual connections**: in a stack of 24 layers, the learning signal on layer 1 is about 1e-21 without them and 0.68 with them
4. **LayerNorm**: worked out by hand and checked against `nn.LayerNorm`
5. **One token's journey** through MiniGPT, shape by shape
6. **Parameter count**: 55,928 for our MiniGPT, and the same code at bigger sizes
7. **Where BERT fits**: the same block with and without the causal mask

`train_gpt.py`:

1. **Ep 6's one-head model next to MiniGPT** on the same team log: validation loss 0.794 vs 0.777
2. **A common mistake**: the same MiniGPT with no dropout and a bigger learning rate memorises the training days (validation loss 0.803 → 1.163)
3. **The day after "on"**, Ep 6's question
4. **What MiniGPT's 8 heads look at** (`outputs/minigpt_heads.png`)
5. **Generate** new days of notes

`bert_vs_gpt.py`:

1. **Masked language modelling**: hide 15% of the tokens and fill them in
2. **The same model trained twice**, with the causal mask (GPT-style decoder) and without it (BERT-style encoder)
3. **Hide the word right after a name**, for example "Anita [MASK] fix the search service on Tuesday.": the decoder gets 15 of 59, the encoder 46 of 59
4. **When to use each**: encoders for understanding text, decoders for writing it

## The data

`data/team_log.txt` is the same 200 days of made-up stand-up notes from a small .NET team that we used in Ep 5 and Ep 6 (no real company's data). `data/make_team_log.py` shows how it was made. The first 180 days are for training, the last 20 for validation. `tokenizer/` is our BPE tokenizer from Ep 4, and `model/attention.py` is Ep 6's attention head, both unchanged.

## How to run it

From this folder, with the course virtual environment active (see Ep 1):

```bash
pip install -r requirements.txt
python transformer_demo.py
python train_gpt.py
python bert_vs_gpt.py
pytest
```

In VS Code or PyCharm, open the folder, select the `.venv` interpreter and run the three scripts in that order.

Results are printed and also saved in `outputs/`: `transformer_demo_report.txt`, `train_gpt_report.txt`, `bert_vs_gpt_report.txt`, `minigpt.pt` (the trained model) and `minigpt_heads.png`. See `expected-output.md` for real output.

## Honest limits

Our MiniGPT has 55,928 parameters and learned from 8,446 tokens of very simple made-up notes. On data this small, a bigger model is only a little better than Ep 6's single head (validation loss 0.777 vs 0.794), it gets one "day after on" question wrong that the single head gets right, and it still repeats sentence patterns. The architecture is the real one; what it needs now is much more data and longer training. That is Ep 8 and Ep 9.

## Files

| File | What it is |
|---|---|
| `model/block.py` | `MultiHeadAttention`, `FeedForward`, `TransformerBlock` |
| `model/gpt.py` | `GPTConfig`, `MiniGPT`, `count_parameters` |
| `model/attention.py` | Ep 6's `AttentionHead`, unchanged |
| `transformer_demo.py` | The architecture explained with real numbers (sections 1 to 7) |
| `train_gpt.py` | MiniGPT trained on the team log (sections 1 to 5) |
| `bert_vs_gpt.py` | Encoder vs decoder on a fill-in-the-blank task (sections 1 to 4) |
| `tokenizer/bpe.py`, `tokenizer/__init__.py` | Our BPE tokenizer from Ep 4, unchanged |
| `data/team_log.txt` | Made-up team log used for training |
| `data/make_team_log.py` | How the team log was made |
| `tests/test_ep07_transformer.py` | Tests (run `pytest`) |
| `expected-output.md` | Real output from a run |
| `quiz.md`, `quiz-answers.md` | Lesson quiz and answer key |
