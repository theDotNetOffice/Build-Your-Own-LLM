"""
Ep 6: attention used for real, part 2 of the code.

Run it from VS Code, PyCharm or a terminal (about a minute on a laptop CPU):
    python train_attention.py

In the order of the video:
  1. Two small language models on our team log: one without attention, one with one head
  2. The question only attention can answer: "... service on" -> which day?
  3. What the trained head looks at: its attention matrix on a new day
  4. Remove the causal mask: the model cheats, and fails when the future is gone
  5. Generate a new day of notes

Results are printed and also saved in outputs/: train_attention_report.txt,
attention_lm.pt (the trained model) and attention_matrix.png.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from model import AttentionHead
from tokenizer import BPETokenizer

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "team_log.txt"
OUT_DIR = HERE / "outputs"
VOCAB_SIZE = 512          # same tokenizer settings as Ep 5
TRAIN_DAYS = 180          # first 180 days to learn from, last 20 to check on
EMBED_DIM = 32
CONTEXT_LENGTH = 64       # longest day is shorter than this, so one day fits in one window
STEPS = 2000
BATCH_SIZE = 32
LEARNING_RATE = 0.003
SEED = 2026
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_days(path: Path = DATA_FILE) -> list[str]:
    return path.read_text(encoding="utf-8").strip().splitlines()


def build_tokenizer(days: list[str]) -> BPETokenizer:
    tok = BPETokenizer()
    tok.train("\n".join(days[:TRAIN_DAYS]) + "\n", vocab_size=VOCAB_SIZE)
    return tok


def encode_day(tok: BPETokenizer, day: str) -> torch.Tensor:
    """One day of notes as token IDs, ending with the newline token."""
    return torch.tensor(tok.encode(day + "\n"), dtype=torch.long)


def random_windows(stream: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """BATCH_SIZE random windows from the token stream: inputs, and the same windows shifted by one."""
    starts = torch.randint(0, len(stream) - CONTEXT_LENGTH - 1, (BATCH_SIZE,), generator=generator)
    x = torch.stack([stream[s:s + CONTEXT_LENGTH] for s in starts])
    y = torch.stack([stream[s + 1:s + CONTEXT_LENGTH + 1] for s in starts])
    return x, y


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
class AttentionLM(nn.Module):
    """Token + position vectors -> one attention head (optional) -> a score for every next token."""

    def __init__(self, vocab_size: int, use_attention: bool = True, causal: bool = True):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, EMBED_DIM)
        self.position_embedding = nn.Embedding(CONTEXT_LENGTH, EMBED_DIM)
        self.head = AttentionHead(EMBED_DIM, EMBED_DIM, CONTEXT_LENGTH, causal) if use_attention else None
        self.to_scores = nn.Linear(EMBED_DIM, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # ids: (batch, T) -> x: (batch, T, EMBED_DIM) -> scores: (batch, T, vocab_size)
        length = ids.shape[1]
        x = self.token_embedding(ids) + self.position_embedding(torch.arange(length))
        if self.head is not None:
            x = x + self.head(x)          # keep the token's own vector and add what the head found
        return self.to_scores(x)


def day_loss(model: AttentionLM, days: list[torch.Tensor]) -> float:
    """Average next-token loss over whole days, each day read from its first token."""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for ids in days:
            scores = model(ids[:-1].unsqueeze(0))[0]
            total += float(F.cross_entropy(scores, ids[1:], reduction="sum"))
            count += len(ids) - 1
    model.train()
    return total / count


def train(model: AttentionLM, stream: torch.Tensor, val_days: list[torch.Tensor], log=print) -> float:
    """Mini-batch training with AdamW. Returns the final training loss (average of the last 100 steps)."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    picker = torch.Generator().manual_seed(SEED)
    recent = []
    for step in range(STEPS + 1):
        if step % 500 == 0:
            log(f"      step {step:>4}: validation loss {day_loss(model, val_days):.3f}")
        if step == STEPS:
            break
        x, y = random_windows(stream, picker)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        recent = (recent + [loss.item()])[-100:]
    return sum(recent) / len(recent)


def day_after_on(model: AttentionLM, tok: BPETokenizer, days: list[torch.Tensor]) -> tuple[int, int, dict[str, int]]:
    """In '... service on <day>.', does the model's top guess after '·on' give the right day?"""
    on_id = tok.encode(" on")[0]
    right, total, guesses = 0, 0, {}
    model.eval()
    with torch.no_grad():
        for ids in days:
            best = model(ids[:-1].unsqueeze(0))[0].argmax(dim=-1)
            for pos in (ids[:-1] == on_id).nonzero().flatten().tolist():
                guess = tok.decode([int(best[pos])]).strip()
                guesses[guess] = guesses.get(guess, 0) + 1
                right += int(best[pos] == ids[pos + 1])
                total += 1
    model.train()
    return right, total, guesses


def generate(model: AttentionLM, tok: BPETokenizer, prompt: str, n_new: int, seed: int) -> str:
    """Add one token at a time; the model always reads the last CONTEXT_LENGTH tokens."""
    gen = torch.Generator().manual_seed(seed)
    ids = tok.encode(prompt)
    model.eval()
    with torch.no_grad():
        for _ in range(n_new):
            window = torch.tensor([ids[-CONTEXT_LENGTH:]])
            probs = F.softmax(model(window)[0, -1], dim=-1)
            ids.append(int(torch.multinomial(probs, 1, generator=gen)))
    model.train()
    return tok.decode(ids)


def draw_attention(weights: torch.Tensor, labels: list[str], path: Path) -> None:
    """Draw the attention matrix as a heat map: row = token that looks, column = token it looks at."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(weights, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_title("Ep 6: what the trained attention head looks at (row looks at column)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> list[str]:
    out = ["Ep 6: one attention head, trained on our team log", ""]
    OUT_DIR.mkdir(exist_ok=True)

    days = load_days()
    tok = build_tokenizer(days)
    stream = torch.cat([encode_day(tok, d) for d in days[:TRAIN_DAYS]])
    val_days = [encode_day(tok, d) for d in days[TRAIN_DAYS:]]

    # 1. Two models ------------------------------------------------------------------
    out.append("1. Two small language models, same size of vectors, same training")
    out.append(f"   training tokens {len(stream):,}; validation: {len(val_days)} days, each read from its first token; "
               f"longest day {max(len(d) for d in val_days)} tokens, context {CONTEXT_LENGTH}")
    models = {}
    for name, use_attention in (("no attention", False), ("one head", True)):
        torch.manual_seed(SEED)
        model = AttentionLM(tok.vocab_size, use_attention=use_attention)
        out.append(f"   {name}: {sum(p.numel() for p in model.parameters()):,} parameters")
        train(model, stream, val_days, log=out.append)
        models[name] = model
    out.append("")

    # 2. The day after "on" ----------------------------------------------------------
    out.append('2. "Priya will deploy the login service on ..." -> which day? (the day after the stand-up day)')
    for name, model in models.items():
        right, total, guesses = day_after_on(model, tok, val_days)
        top = ", ".join(f"{g} {n}" for g, n in sorted(guesses.items(), key=lambda kv: -kv[1]))
        out.append(f"   {name:>12}: right {right} of {total} ({right / total:.0%}); its guesses: {top}")
    out.append("")

    # 3. What the head looks at --------------------------------------------------------
    model = models["one head"]
    day_index = next(i for i, d in enumerate(days[TRAIN_DAYS:]) if " on " in d)
    day_text = days[TRAIN_DAYS + day_index]
    ids = val_days[day_index]
    model.eval()
    with torch.no_grad():
        model(ids[:-1].unsqueeze(0))
    weights = model.head.last_weights[0]
    labels = [tok.piece(i) for i in ids[:-1].tolist()]
    on_pos = labels.index("·on")
    out.append("3. What the trained head looks at (a validation day it never trained on)")
    out.append(f"   {day_text!r}")
    row = weights[on_pos, :on_pos + 1]
    top = torch.topk(row, 3)
    out.append(f"   row for '·on' (position {on_pos}): the 3 biggest weights: "
               + ", ".join(f"'{labels[i]}' (position {i}) {float(w):.2f}" for w, i in zip(top.values, top.indices)))
    next_word = labels[on_pos + 1]
    with torch.no_grad():
        probs = F.softmax(model(ids[:-1].unsqueeze(0))[0, on_pos], dim=-1)
    out.append(f"   real next token '{next_word}'; the model gives it p = {float(probs[ids[on_pos + 1]]):.2f}")
    draw_attention(weights, labels, OUT_DIR / "attention_matrix.png")
    out.append("   saved outputs/attention_matrix.png")
    torch.save(model.state_dict(), OUT_DIR / "attention_lm.pt")
    out.append("   saved outputs/attention_lm.pt")
    model.train()
    out.append("")

    # 4. No mask: the model cheats --------------------------------------------------------
    torch.manual_seed(SEED)
    cheat = AttentionLM(tok.vocab_size, causal=False)
    out.append("4. The same model trained WITHOUT the causal mask")
    cheat_train = train(cheat, stream, val_days, log=lambda line: None)
    out.append(f"   training loss at the end: {cheat_train:.3f} (looks wonderful)")
    open_loss = day_loss(cheat, val_days)
    cheat.head.causal = True
    hidden_loss = day_loss(cheat, val_days)
    out.append(f"   validation loss when it can still see the next token: {open_loss:.3f}")
    out.append(f"   validation loss when the next token is hidden, as in real generation: {hidden_loss:.3f}")
    out.append(f"   the masked model from section 1: {day_loss(model, val_days):.3f}")
    cheat.head.causal = False
    cheat.eval()
    with torch.no_grad():
        cheat(ids[:-1].unsqueeze(0))
    peek = cheat.head.last_weights[0]
    next_share = float(torch.stack([peek[i, i + 1] for i in range(len(labels) - 1)]).mean())
    out.append(f"   average weight each token puts on the NEXT token (the answer): {next_share:.2f}")
    out.append(f"   generated without the mask: {generate(cheat, tok, 'Monday stand-up.', 25, SEED)!r}")
    out.append("")

    # 5. Generation -----------------------------------------------------------------------
    out.append("5. Generate with the masked one-head model")
    for day in WEEKDAYS:
        prompt = f"{day} stand-up. Priya will test the order service on"
        with torch.no_grad():
            probs = F.softmax(model(torch.tensor([tok.encode(prompt)]))[0, -1], dim=-1)
        best = int(probs.argmax())
        out.append(f"   {prompt!r} -> '{tok.piece(best)}' p = {float(probs[best]):.2f}")
    out.append(f"   a new day (seed {SEED}): {generate(model, tok, 'Wednesday stand-up.', 45, SEED)!r}")
    out.append("")

    report = "\n".join(out)
    print(report)
    (OUT_DIR / "train_attention_report.txt").write_text(report + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
