"""
Ep 7: train our first MiniGPT, part 2 of the code.

Run it from VS Code, PyCharm or a terminal (about three minutes on a laptop CPU):
    python train_gpt.py

In the order of the video:
  1. Ep 6's one-head model and MiniGPT on the same team log
  2. A common mistake: a bigger model on tiny data, with no dropout, overfits
  3. The day-after-"on" question from Ep 6
  4. What MiniGPT's eight heads look at
  5. Generate new days of notes with MiniGPT

Results are printed and also saved in outputs/: train_gpt_report.txt,
minigpt.pt (the trained model) and minigpt_heads.png.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from model import AttentionHead, GPTConfig, MiniGPT, count_parameters
from tokenizer import BPETokenizer

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "team_log.txt"
OUT_DIR = HERE / "outputs"
VOCAB_SIZE = 512          # same tokenizer settings as Ep 5 and Ep 6
TRAIN_DAYS = 180          # first 180 days to learn from, last 20 to check on
CONTEXT_LENGTH = 64
STEPS = 2000              # same number of steps as Ep 6
BATCH_SIZE = 32
EP6_LEARNING_RATE = 0.003     # Ep 6's setting, kept so its result is reproduced exactly
GPT_LEARNING_RATE = 0.001     # deeper models usually need smaller steps
GPT_DROPOUT = 0.1             # switch off 10% of the numbers at random while training
CHECK_EVERY = 250             # how often we measure the validation loss
SEED = 2026
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


# ---------------------------------------------------------------------------
# Data (the same as Ep 6)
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
# Ep 6's model, copied here unchanged so we can compare on the same run
# ---------------------------------------------------------------------------
class OneHeadLM(nn.Module):
    """Ep 6's AttentionLM: embeddings -> one attention head (+ residual) -> scores."""

    def __init__(self, vocab_size: int, embed_dim: int = 32):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(CONTEXT_LENGTH, embed_dim)
        self.head = AttentionHead(embed_dim, embed_dim, CONTEXT_LENGTH)
        self.to_scores = nn.Linear(embed_dim, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        length = ids.shape[1]
        x = self.token_embedding(ids) + self.position_embedding(torch.arange(length))
        x = x + self.head(x)
        return self.to_scores(x)


# ---------------------------------------------------------------------------
# Training and checking (the same as Ep 6, for any model)
# ---------------------------------------------------------------------------
def day_loss(model: nn.Module, days: list[torch.Tensor]) -> float:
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


def train(model: nn.Module, stream: torch.Tensor, val_days: list[torch.Tensor], learning_rate: float,
          keep_best: bool, log=print) -> float:
    """Mini-batch training with AdamW.

    Every CHECK_EVERY steps we measure the validation loss. With keep_best=True we keep a copy
    of the weights from the step where it was lowest, and load that copy at the end.
    Returns the training loss at the end (average of the last 100 steps)."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    picker = torch.Generator().manual_seed(SEED)
    recent, best_loss, best_step, best_state = [], float("inf"), 0, None
    for step in range(STEPS + 1):
        if step % CHECK_EVERY == 0:
            val = day_loss(model, val_days)
            mark = ""
            if val < best_loss:
                best_loss, best_step = val, step
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                mark = "  (best so far)" if keep_best else ""
            log(f"      step {step:>4}: validation loss {val:.3f}{mark}")
        if step == STEPS:
            break
        x, y = random_windows(stream, picker)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        recent = (recent + [loss.item()])[-100:]
    if keep_best:
        model.load_state_dict(best_state)
        log(f"      kept the weights from step {best_step} (validation loss {best_loss:.3f})")
    return sum(recent) / len(recent)


def day_after_on(model: nn.Module, tok: BPETokenizer, days: list[torch.Tensor]) -> tuple[int, int]:
    """In '... service on <day>.', is the model's top guess after '·on' the right day?"""
    on_id = tok.encode(" on")[0]
    right, total = 0, 0
    model.eval()
    with torch.no_grad():
        for ids in days:
            best = model(ids[:-1].unsqueeze(0))[0].argmax(dim=-1)
            for pos in (ids[:-1] == on_id).nonzero().flatten().tolist():
                right += int(best[pos] == ids[pos + 1])
                total += 1
    model.train()
    return right, total


def draw_heads(model: MiniGPT, labels: list[str], path: Path) -> None:
    """One small heat map per head: row = token that looks, column = token it looks at."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers, heads = len(model.blocks), len(model.blocks[0].attention.heads)
    fig, axes = plt.subplots(layers, heads, figsize=(4 * heads, 4 * layers))
    for i, block in enumerate(model.blocks):
        for j, head in enumerate(block.attention.heads):
            ax = axes[i][j]
            ax.imshow(head.last_weights[0], cmap="Blues", vmin=0, vmax=1)
            ax.set_title(f"block {i + 1}, head {j + 1}", fontsize=9)
            ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=5)
            ax.set_yticks(range(len(labels)), labels, fontsize=5)
    fig.suptitle("Ep 7: what each MiniGPT head looks at (row looks at column)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> list[str]:
    out = ["Ep 7: MiniGPT trained on our team log, next to Ep 6's one-head model", ""]
    OUT_DIR.mkdir(exist_ok=True)

    days = load_days()
    tok = build_tokenizer(days)
    stream = torch.cat([encode_day(tok, d) for d in days[:TRAIN_DAYS]])
    val_days = [encode_day(tok, d) for d in days[TRAIN_DAYS:]]

    def gpt_config(dropout: float) -> GPTConfig:
        return GPTConfig(vocab_size=tok.vocab_size, context_length=CONTEXT_LENGTH,
                         embed_dim=32, num_heads=4, num_layers=2, dropout=dropout)

    # 1. Two models on the same data ---------------------------------------------------
    out.append("1. Ep 6's one-head model next to MiniGPT (2 blocks, 4 heads each)")
    out.append(f"   training tokens {len(stream):,}; validation: {len(val_days)} days; {STEPS} steps each")
    torch.manual_seed(SEED)
    one_head = OneHeadLM(tok.vocab_size)
    out.append(f"   Ep 6 one head: {sum(p.numel() for p in one_head.parameters()):,} parameters, "
               f"learning rate {EP6_LEARNING_RATE}")
    final_train = train(one_head, stream, val_days, EP6_LEARNING_RATE, keep_best=False, log=out.append)
    out.append(f"      training loss at the end {final_train:.3f}")
    torch.manual_seed(SEED)
    gpt = MiniGPT(gpt_config(GPT_DROPOUT))
    out.append(f"   MiniGPT: {count_parameters(gpt)['total']:,} parameters, learning rate {GPT_LEARNING_RATE}, "
               f"dropout {GPT_DROPOUT}")
    final_train = train(gpt, stream, val_days, GPT_LEARNING_RATE, keep_best=True, log=out.append)
    out.append(f"      training loss at the end {final_train:.3f}")
    models: dict[str, nn.Module] = {"Ep 6 one head": one_head, "MiniGPT": gpt}
    out.append("")

    # 2. The common mistake --------------------------------------------------------------
    out.append(f"2. A common mistake: the same MiniGPT with no dropout and Ep 6's learning rate {EP6_LEARNING_RATE}")
    torch.manual_seed(SEED)
    overfit = MiniGPT(gpt_config(0.0))
    final_train = train(overfit, stream, val_days, EP6_LEARNING_RATE, keep_best=False, log=out.append)
    out.append(f"      training loss at the end {final_train:.3f}, validation loss at the end "
               f"{day_loss(overfit, val_days):.3f}")
    out.append("   the training loss keeps falling while the validation loss climbs: it is memorising the 180 days")
    out.append("")

    # 3. Checks -----------------------------------------------------------------------
    out.append("3. The day after 'on', on the 20 validation days (Ep 6's question)")
    for name, model in models.items():
        right, total = day_after_on(model, tok, val_days)
        out.append(f"   {name:>13}: right {right} of {total}")
    out.append("")

    # 4. What the heads look at ----------------------------------------------------------
    day_index = next(i for i, d in enumerate(days[TRAIN_DAYS:]) if " on " in d)
    ids = val_days[day_index]
    labels = [tok.piece(i) for i in ids[:-1].tolist()]
    on_pos = labels.index("·on")
    gpt.eval()
    with torch.no_grad():
        gpt(ids[:-1].unsqueeze(0))
    out.append(f"4. What MiniGPT's 8 heads look at from '·on' (position {on_pos}) on a validation day")
    out.append(f"   {days[TRAIN_DAYS + day_index]!r}")
    for i, block in enumerate(gpt.blocks, start=1):
        for j, head in enumerate(block.attention.heads, start=1):
            row = head.last_weights[0, on_pos, :on_pos + 1]
            w, k = torch.topk(row, 2)
            out.append(f"   block {i} head {j}: '{labels[k[0]]}' (pos {int(k[0])}) {float(w[0]):.2f}, "
                       f"'{labels[k[1]]}' (pos {int(k[1])}) {float(w[1]):.2f}")
    draw_heads(gpt, labels, OUT_DIR / "minigpt_heads.png")
    out.append("   saved outputs/minigpt_heads.png")
    torch.save({"config": vars(gpt.config), "state_dict": gpt.state_dict()}, OUT_DIR / "minigpt.pt")
    out.append("   saved outputs/minigpt.pt")
    gpt.train()
    out.append("")

    # 5. Generation -----------------------------------------------------------------------
    out.append("5. Generate with MiniGPT")
    for day in WEEKDAYS:
        prompt = f"{day} stand-up. Priya will test the order service on"
        with torch.no_grad():
            probs = F.softmax(gpt(torch.tensor([tok.encode(prompt)]))[0, -1], dim=-1)
        best = int(probs.argmax())
        out.append(f"   {prompt!r} -> '{tok.piece(best)}' p = {float(probs[best]):.2f}")
    for seed in (SEED, SEED + 1):
        gen = torch.Generator().manual_seed(seed)
        text = tok.decode(gpt.generate(tok.encode("Thursday stand-up."), 50, generator=gen))
        out.append(f"   a new day (seed {seed}): {text!r}")
    out.append("")

    report = "\n".join(out)
    print(report)
    (OUT_DIR / "train_gpt_report.txt").write_text(report + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
