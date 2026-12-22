"""
Q6. BERT vs GPT: what is the difference, and when do you use which?

Demo: two models built from the same Transformer block. Our trained MiniGPT (GPT-style decoder: causal
mask, trained to predict the next token) and a BERT-style encoder (no mask, trained to fill in hidden
tokens). We give both the same two jobs: fill a gap in the middle of a sentence, and write the next token.

Run it:  python interview_demos/q06_bert_vs_gpt.py   (about a minute on a laptop CPU)
The report is printed and saved in outputs/q06_bert_vs_gpt.txt.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch import nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kit.common import CONTEXT_LENGTH, SEED, Report, get_team_model, show, team_data  # noqa: E402
from kit.model import TransformerBlock  # noqa: E402

QUESTION = "BERT vs GPT: what is the difference, and when do you use which?"
ANSWER = ("Both are stacks of Transformer blocks. GPT is a decoder: a causal mask lets each token look only "
          "back, and it is trained to predict the next token, so it can write text. BERT is an encoder: "
          "every token looks both ways, and it is trained to fill in hidden words, so it understands a "
          "whole sentence at once but cannot write left to right. Use encoders for understanding jobs such "
          "as classification, search embeddings and finding names; use decoders for writing: chat, code, "
          "summaries.")
ONE_LINE = ("BERT reads both ways and fills gaps, so it is best for understanding text; GPT reads left to right "
            "and predicts the next token, so it is the one that writes.")
NAMES = ["Priya", "Ravi", "Anita", "Karthik", "Meera", "Arjun"]
STEPS = 1500
LEARNING_RATE = 0.003
MASK_SHARE = 0.15


class Encoder(nn.Module):
    """BERT-style: the same blocks with causal=False, plus one extra token, [MASK]."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.mask_id = vocab_size
        self.token_embedding = nn.Embedding(vocab_size + 1, 32)
        self.position_embedding = nn.Embedding(CONTEXT_LENGTH, 32)
        self.blocks = nn.ModuleList(TransformerBlock(32, 4, CONTEXT_LENGTH, causal=False, dropout=0.1)
                                    for _ in range(2))
        self.final_norm = nn.LayerNorm(32)
        self.to_scores = nn.Linear(32, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(ids) + self.position_embedding(torch.arange(ids.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.to_scores(self.final_norm(x))


def train_encoder(model: Encoder, stream: torch.Tensor) -> float:
    """Fill-in-the-blank: hide 15% of the tokens; the loss counts only the hidden ones."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    picker = torch.Generator().manual_seed(SEED)
    recent = []
    for _ in range(STEPS):
        starts = torch.randint(0, len(stream) - CONTEXT_LENGTH, (32,), generator=picker)
        target = torch.stack([stream[s:s + CONTEXT_LENGTH] for s in starts])
        hidden = torch.rand(target.shape, generator=picker) < MASK_SHARE
        loss = F.cross_entropy(model(target.masked_fill(hidden, model.mask_id))[hidden], target[hidden])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        recent = (recent + [loss.item()])[-100:]
    model.eval()
    return sum(recent) / len(recent)


@torch.no_grad()
def encoder_guess(model: Encoder, ids: torch.Tensor, pos: int, right_side: bool) -> int:
    """Hide position pos. right_side=False also cuts off everything after it (as when writing)."""
    x = ids.clone() if right_side else ids[:pos + 1].clone()
    x[pos] = model.mask_id
    return int(model(x.unsqueeze(0))[0, pos].argmax())


@torch.no_grad()
def decoder_guess(model, ids: torch.Tensor, pos: int) -> int:
    """GPT can only use what comes before the gap, whatever comes after."""
    return int(model(ids[:pos].unsqueeze(0))[0, -1].argmax())


def run(log=print) -> dict:
    gpt, tok, days = get_team_model(log)
    stream, val_days = team_data(tok, days)
    val_days = [d[:-1] for d in val_days]                        # without the newline at the end
    torch.manual_seed(SEED)
    encoder = Encoder(tok.vocab_size)
    log(f"   training the BERT-style encoder ({STEPS} fill-in-the-blank steps) ...")
    loss = train_encoder(encoder, stream)
    log(f"   encoder fill-in loss at the end {loss:.3f}; the GPT is our trained MiniGPT")
    log("")

    names = {tok.encode(" " + n)[0] for n in NAMES}
    stop = tok.encode(".")[0]
    gaps = [(d, p + 1) for d, ids in enumerate(val_days) for p in range(1, len(ids) - 1)
            if int(ids[p]) in names and int(ids[p - 1]) == stop]
    enc = sum(encoder_guess(encoder, val_days[d], p, True) == int(val_days[d][p]) for d, p in gaps)
    dec = sum(decoder_guess(gpt, val_days[d], p) == int(val_days[d][p]) for d, p in gaps)
    log(f"   Job 1: fill the gap right after a name ({len(gaps)} gaps in the 20 checking days)")
    log(f"      BERT-style encoder (reads both sides)  right {enc} of {len(gaps)} ({enc / len(gaps):.0%})")
    log(f"      GPT-style decoder  (reads the left)    right {dec} of {len(gaps)} ({dec / len(gaps):.0%})")
    d, p = next((d, p) for d, p in gaps if show(tok, int(val_days[d][p])) == "·will")
    end = next(i for i in range(p, len(val_days[d])) if int(val_days[d][i]) == stop)
    words = [show(tok, int(i)).replace("·", "") for i in val_days[d][p - 1:end + 1]]
    words[1] = "[MASK]"
    log(f"      example: {' '.join(words)}   encoder: {show(tok, encoder_guess(encoder, val_days[d], p, True))!r}, "
        f"decoder: {show(tok, decoder_guess(gpt, val_days[d], p))!r}, answer '·will'")
    log("")

    spots = [(d, p) for d, ids in enumerate(val_days) for p in range(4, len(ids))]
    enc2 = sum(encoder_guess(encoder, val_days[d], p, False) == int(val_days[d][p]) for d, p in spots)
    dec2 = sum(decoder_guess(gpt, val_days[d], p) == int(val_days[d][p]) for d, p in spots)
    log(f"   Job 2: write the next token, with nothing after it ({len(spots)} places)")
    log(f"      BERT-style encoder  right {enc2} of {len(spots)} ({enc2 / len(spots):.0%})")
    log(f"      GPT-style decoder   right {dec2} of {len(spots)} ({dec2 / len(spots):.0%})")
    log("")
    log("   when to use which:")
    log("      encoder (BERT family): classify a ticket, search by meaning (embeddings), find names in text")
    log("      decoder (GPT family):  chat, write code, summarise, anything that produces new text")
    return {"fill": (enc, dec, len(gaps)), "next": (enc2, dec2, len(spots))}


def main() -> None:
    report = Report("q06_bert_vs_gpt", 6, QUESTION, ANSWER)
    run(report.log)
    report.finish(ONE_LINE)


if __name__ == "__main__":
    main()
