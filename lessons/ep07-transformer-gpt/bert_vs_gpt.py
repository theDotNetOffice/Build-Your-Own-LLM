"""
Ep 7: where BERT fits, part 3 of the code.

Run it from VS Code, PyCharm or a terminal (about two minutes on a laptop CPU):
    python bert_vs_gpt.py

GPT is a decoder: every token may only look back (causal=True). It is trained to
predict the NEXT token, so it can write text one token at a time.
BERT is an encoder: every token may look both ways (causal=False). It is trained
to fill in hidden words (masked language modelling), so it understands text but
does not write it left to right.

Here we build both from the same TransformerBlock and train both on the same
fill-in-the-blank task. Then we hide the word right after a person's name:
    "Anita [MASK] fix the search service on Tuesday."
The clue ("fix ... on Tuesday" means "will") is to the RIGHT of the gap.

In the order of the video:
  1. What masked language modelling looks like
  2. Train the same model twice: causal=True and causal=False
  3. Fill in the word after each name on the 20 validation days
  4. Next-token prediction: the job only the decoder was built for

Results are printed and also saved in outputs/bert_vs_gpt_report.txt.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from model import TransformerBlock
from train_gpt import TRAIN_DAYS, build_tokenizer, encode_day, load_days

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
CONTEXT_LENGTH = 64
EMBED_DIM = 32
NUM_HEADS = 4
NUM_LAYERS = 2
STEPS = 2000
BATCH_SIZE = 32
LEARNING_RATE = 0.003
MASK_SHARE = 0.15         # hide 15 out of every 100 tokens, as BERT did
SEED = 2026
NAMES = ["Priya", "Ravi", "Anita", "Karthik", "Meera", "Arjun"]


class MaskedWordModel(nn.Module):
    """Embeddings -> TransformerBlocks -> scores, with one extra token: [MASK].

    causal=False gives a BERT-style encoder (looks both ways).
    causal=True gives the same model with GPT's causal mask (looks back only)."""

    def __init__(self, vocab_size: int, causal: bool):
        super().__init__()
        self.mask_id = vocab_size                                   # one new ID after the normal vocabulary
        self.token_embedding = nn.Embedding(vocab_size + 1, EMBED_DIM)
        self.position_embedding = nn.Embedding(CONTEXT_LENGTH, EMBED_DIM)
        self.blocks = nn.ModuleList(
            TransformerBlock(EMBED_DIM, NUM_HEADS, CONTEXT_LENGTH, causal=causal, dropout=0.1)
            for _ in range(NUM_LAYERS)
        )
        self.final_norm = nn.LayerNorm(EMBED_DIM)
        self.to_scores = nn.Linear(EMBED_DIM, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(ids) + self.position_embedding(torch.arange(ids.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.to_scores(self.final_norm(x))


def hide_tokens(window: torch.Tensor, mask_id: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace about MASK_SHARE of the tokens with [MASK]. Returns the input and a True/False map of hidden spots."""
    hidden = torch.rand(window.shape, generator=generator) < MASK_SHARE
    return window.masked_fill(hidden, mask_id), hidden


def train_masked(model: MaskedWordModel, stream: torch.Tensor) -> float:
    """Fill-in-the-blank training: the loss counts only the hidden positions."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    picker = torch.Generator().manual_seed(SEED)
    recent = []
    for _ in range(STEPS):
        starts = torch.randint(0, len(stream) - CONTEXT_LENGTH, (BATCH_SIZE,), generator=picker)
        target = torch.stack([stream[s:s + CONTEXT_LENGTH] for s in starts])
        x, hidden = hide_tokens(target, model.mask_id, picker)
        scores = model(x)
        loss = F.cross_entropy(scores[hidden], target[hidden])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        recent = (recent + [loss.item()])[-100:]
    return sum(recent) / len(recent)


def word_after_name_spots(tok, days: list[torch.Tensor]) -> list[tuple[int, int]]:
    """(day number, position) of every word that comes right after a name at the start of a sentence."""
    names = {tok.encode(" " + n)[0] for n in NAMES}
    full_stop = tok.encode(".")[0]
    return [(d, pos + 1) for d, ids in enumerate(days) for pos in range(1, len(ids) - 1)
            if int(ids[pos]) in names and int(ids[pos - 1]) == full_stop]


def fill_in(model: MaskedWordModel, day_ids: torch.Tensor, position: int) -> tuple[int, float]:
    """Hide one position and return the model's best guess for it (token ID) and its probability."""
    x = day_ids.clone().unsqueeze(0)
    x[0, position] = model.mask_id
    with torch.no_grad():
        probs = F.softmax(model(x)[0, position], dim=-1)
    best = int(probs.argmax())
    return best, float(probs[best])


def main() -> list[str]:
    out = ["Ep 7: BERT vs GPT, the same block with and without the causal mask", ""]
    OUT_DIR.mkdir(exist_ok=True)
    days = load_days()
    tok = build_tokenizer(days)
    stream = torch.cat([encode_day(tok, d) for d in days[:TRAIN_DAYS]])
    val_texts = days[TRAIN_DAYS:]
    val_days = [encode_day(tok, d)[:-1] for d in val_texts]           # without the newline

    # 1. What the training examples look like -------------------------------------------
    gen = torch.Generator().manual_seed(SEED)
    example = val_days[0][:16]
    masked, hidden = hide_tokens(example, tok.vocab_size, gen)
    shown = ["[MASK]" if h else tok.piece(int(i)) for i, h in zip(masked, hidden)]
    out.append("1. Masked language modelling: hide about 15% of the tokens, ask the model to fill them in")
    out.append(f"   original: {' '.join(tok.piece(int(i)) for i in example)}")
    out.append(f"   input:    {' '.join(shown)}")
    out.append(f"   the loss is counted only on the {int(hidden.sum())} hidden tokens")
    out.append("")

    # 2. Train twice ------------------------------------------------------------------------
    out.append(f"2. The same model and the same training ({STEPS} steps), trained twice")
    models = {}
    for causal, name in ((True, "decoder, causal=True"), (False, "encoder, causal=False")):
        torch.manual_seed(SEED)
        model = MaskedWordModel(tok.vocab_size, causal)
        final = train_masked(model, stream)
        model.eval()
        models[name] = model
        n = sum(p.numel() for p in model.parameters())
        out.append(f"   {name:<22} {n:,} parameters, fill-in loss at the end {final:.3f}")
    out.append("")

    # 3. The word after a name ----------------------------------------------------------------
    spots = word_after_name_spots(tok, val_days)
    out.append(f"3. Hide the word right after a name ({len(spots)} places in the 20 validation days)")
    for name, model in models.items():
        right = sum(fill_in(model, val_days[d], pos)[0] == int(val_days[d][pos]) for d, pos in spots)
        out.append(f"   {name:<22} right {right} of {len(spots)} ({right / len(spots):.0%})")
    d, pos = next((d, pos) for d, pos in spots if tok.piece(int(val_days[d][pos])) == "·will")
    sentence_end = next(i for i in range(pos, len(val_days[d])) if tok.piece(int(val_days[d][i])) == ".")
    pieces = [tok.piece(int(i)) for i in val_days[d][pos - 1:sentence_end + 1]]
    pieces[1] = "[MASK]"
    out.append(f"   example: {' '.join(pieces)}   (the answer is '{tok.piece(int(val_days[d][pos]))}')")
    for name, model in models.items():
        guess, p = fill_in(model, val_days[d], pos)
        out.append(f"      {name:<22} guesses '{tok.piece(guess)}' p = {p:.2f}")
    words = [w.replace("·", "") for w in pieces]
    out.append(f"   the decoder sees only the words up to '{words[0]}'; the encoder also reads "
               f"'{words[2]} ... {words[-2]}', which only fits '{words[0]} will'")
    out.append("")

    # 4. Writing text -------------------------------------------------------------------------
    out.append("4. Next-token prediction is a different job: GPT is trained for it, BERT is not")
    out.append("   an encoder needs the words on BOTH sides of a gap; when we write, the right side does not exist yet")
    out.append("   so: BERT-style encoders for understanding (search, classification, finding names);")
    out.append("       GPT-style decoders for writing (chat, code, our MiniGPT)")

    report = "\n".join(out)
    print(report)
    (OUT_DIR / "bert_vs_gpt_report.txt").write_text(report + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
