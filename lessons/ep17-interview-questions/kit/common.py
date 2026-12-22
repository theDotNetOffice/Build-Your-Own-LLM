"""
What every Ep 17 demo shares: paths, the team log, training, the shared MiniGPT and the report.

The team log is the same 200 days of made-up stand-up notes from Ep 5 to Ep 7 (no real company's data).
The first 180 days are for training, the last 20 for checking.

get_team_model() trains Ep 7's MiniGPT on it once (about a minute on a laptop CPU) and saves it in
outputs/team_minigpt.pt, so the other demos load it in a moment. Delete that file to train again.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import GPTConfig, MiniGPT
from .tokenizer import BPETokenizer

LESSON_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = LESSON_DIR / "data"
OUTPUT_DIR = LESSON_DIR / "outputs"
TEAM_LOG = DATA_DIR / "team_log.txt"
MODEL_FILE = OUTPUT_DIR / "team_minigpt.pt"
TOKENIZER_FILE = OUTPUT_DIR / "team_tokenizer.json"

SEED = 2026
VOCAB_SIZE = 512
TRAIN_DAYS = 180
CONTEXT_LENGTH = 64
BATCH_SIZE = 32
STEPS = 2000
LEARNING_RATE = 0.001
DROPOUT = 0.1
CHECK_EVERY = 250


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
def load_days() -> list[str]:
    return TEAM_LOG.read_text(encoding="utf-8").strip().splitlines()


def get_tokenizer(days: list[str] | None = None) -> BPETokenizer:
    """Our Ep 4 BPE tokenizer trained on the 180 training days (saved after the first time)."""
    if TOKENIZER_FILE.exists():
        return BPETokenizer.load(TOKENIZER_FILE)
    days = days or load_days()
    tok = BPETokenizer()
    tok.train("\n".join(days[:TRAIN_DAYS]) + "\n", vocab_size=VOCAB_SIZE)
    OUTPUT_DIR.mkdir(exist_ok=True)
    tok.save(TOKENIZER_FILE)
    return tok


def encode_day(tok: BPETokenizer, day: str) -> torch.Tensor:
    """One day of notes as token IDs, ending with the newline token."""
    return torch.tensor(tok.encode(day + "\n"), dtype=torch.long)


def team_data(tok: BPETokenizer, days: list[str], train_days: int = TRAIN_DAYS):
    """The training days as one long stream of tokens, and the 20 checking days one by one."""
    stream = torch.cat([encode_day(tok, d) for d in days[:train_days]])
    val_days = [encode_day(tok, d) for d in days[TRAIN_DAYS:]]
    return stream, val_days


def random_windows(stream: torch.Tensor, generator: torch.Generator,
                   context_length: int = CONTEXT_LENGTH, batch_size: int = BATCH_SIZE):
    """batch_size random windows from the stream: the inputs, and the same windows shifted by one."""
    starts = torch.randint(0, len(stream) - context_length - 1, (batch_size,), generator=generator)
    x = torch.stack([stream[s:s + context_length] for s in starts])
    y = torch.stack([stream[s + 1:s + context_length + 1] for s in starts])
    return x, y


# ---------------------------------------------------------------------------------------------
# Training and checking
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def day_loss(model: MiniGPT, days: list[torch.Tensor]) -> float:
    """Average next-token loss over whole days, each day read from its first token."""
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for ids in days:
        scores = model(ids[:-1].unsqueeze(0))[0]
        total += float(F.cross_entropy(scores, ids[1:], reduction="sum"))
        count += len(ids) - 1
    model.train(was_training)
    return total / count


def train_model(model: MiniGPT, stream: torch.Tensor, val_days: list[torch.Tensor], steps: int,
                learning_rate: float, check_every: int = CHECK_EVERY, keep_best: bool = True,
                log=None) -> list[dict]:
    """Mini-batch training with AdamW. Every check_every steps it records the training loss (average of
    the steps since the last check) and the validation loss. With keep_best=True the weights from the
    lowest validation loss are loaded at the end (early stopping). Returns the history."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    picker = torch.Generator().manual_seed(SEED)
    history, recent = [], []
    best = (float("inf"), 0, None)
    model.train()
    for step in range(steps + 1):
        if step % check_every == 0:
            val = day_loss(model, val_days)
            train_loss = sum(recent) / len(recent) if recent else float("nan")
            history.append({"step": step, "train": train_loss, "val": val})
            if val < best[0]:
                best = (val, step, {k: v.clone() for k, v in model.state_dict().items()})
            if log:
                log(f"      step {step:>4}: training loss {train_loss:.3f}, validation loss {val:.3f}")
            recent = []
        if step == steps:
            break
        x, y = random_windows(stream, picker, model.config.context_length)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        recent.append(loss.item())
    if keep_best:
        model.load_state_dict(best[2])
    model.eval()
    return history


def team_config(tok: BPETokenizer, **changes) -> GPTConfig:
    """Ep 7's MiniGPT settings: 2 blocks, 4 heads, 32 wide, 64 tokens of context (55,928 parameters)."""
    settings = dict(vocab_size=tok.vocab_size, context_length=CONTEXT_LENGTH, embed_dim=32,
                    num_heads=4, num_layers=2, dropout=DROPOUT)
    settings.update(changes)
    return GPTConfig(**settings)


def get_team_model(log=print) -> tuple[MiniGPT, BPETokenizer, list[str]]:
    """The MiniGPT that several demos use, trained on the team log. Trained once, then loaded."""
    days = load_days()
    tok = get_tokenizer(days)
    if MODEL_FILE.exists():
        saved = torch.load(MODEL_FILE, weights_only=True)
        model = MiniGPT(GPTConfig(**saved["config"]))
        model.load_state_dict(saved["state_dict"])
        model.eval()
        return model, tok, days
    log(f"   (first run: training MiniGPT on the team log, {STEPS} steps, about a minute on a laptop CPU)")
    started = time.perf_counter()
    stream, val_days = team_data(tok, days)
    torch.manual_seed(SEED)
    model = MiniGPT(team_config(tok))
    history = train_model(model, stream, val_days, STEPS, LEARNING_RATE)
    best = min(history, key=lambda h: h["val"])
    log(f"   (trained in {time.perf_counter() - started:.0f} s; kept step {best['step']}, "
        f"validation loss {best['val']:.3f}; saved outputs/{MODEL_FILE.name})")
    OUTPUT_DIR.mkdir(exist_ok=True)
    torch.save({"config": vars(model.config), "state_dict": model.state_dict(), "history": history}, MODEL_FILE)
    return model, tok, days


def team_history() -> list[dict]:
    """The training history saved with the shared model (call get_team_model() first)."""
    return torch.load(MODEL_FILE, weights_only=True)["history"]


# ---------------------------------------------------------------------------------------------
# The report every demo prints and saves
# ---------------------------------------------------------------------------------------------
class Report:
    """Prints each line and keeps it; finish() adds the interview line and writes outputs/<name>.txt."""

    def __init__(self, name: str, number: int, question: str, answer: str):
        self.name = name
        self.lines: list[str] = []
        self.started = time.perf_counter()
        OUTPUT_DIR.mkdir(exist_ok=True)
        self.log(f"Ep 17, Q{number}: {question}")
        self.log("")
        self.log("Short answer:")
        for line in wrap(answer, 96):
            self.log(f"   {line}")
        self.log("")
        self.log("Live demo:")

    def log(self, line: str = "") -> None:
        print(line, flush=True)
        self.lines.append(line)

    def finish(self, one_line: str) -> Path:
        self.log("")
        self.log("Say this in the interview:")
        for line in wrap(one_line, 96):
            self.log(f"   {line}")
        self.log("")
        self.log(f"(demo finished in {time.perf_counter() - self.started:.1f} s)")
        path = OUTPUT_DIR / f"{self.name}.txt"
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        print(f"saved outputs/{path.name}")
        return path


def wrap(text: str, width: int) -> list[str]:
    words, lines, line = text.split(), [], ""
    for w in words:
        if line and len(line) + 1 + len(w) > width:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}" if line else w
    return lines + ([line] if line else [])


def show(tok: BPETokenizer, token_id: int) -> str:
    """A token as text we can print: a leading space shows as '·', a newline as '\\n'."""
    return tok.piece(token_id).replace("\n", "\\n")
