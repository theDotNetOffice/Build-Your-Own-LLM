"""
Ep 5: embeddings and next-token prediction, part 1 of the code.

Run it from VS Code, PyCharm or a terminal:
    python first_lm.py

In the order of the video:
  1. Turn our team log into token IDs with our own BPE tokenizer from Ep 4
  2. Token embeddings: every token ID gets a row of numbers
  3. Positional embeddings: the same token at another position gets another vector
  4. Next-token prediction: one sentence becomes many training examples
  5. A count-based model: count which token follows which
  6. A trained PyTorch model: embeddings learned by gradient descent
  7. Meaning as distance: nearest tokens before and after training
  8. Autoregressive generation: one token at a time

Results are printed and also saved in outputs/: first_lm_report.txt,
team_bpe.json (the tokenizer), first_lm.pt (the trained model, used by
sampling.py) and embedding_map.png (the learned embeddings drawn in 2D).
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from tokenizer import BPETokenizer

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "team_log.txt"
OUT_DIR = HERE / "outputs"
VOCAB_SIZE = 512          # what we ask for; training stops early when every word is one token
EMBED_DIM = 16            # numbers per token
CONTEXT_LENGTH = 8        # positions we make vectors for in the positional demo
TRAIN_DAYS = 180          # first 180 days to learn from, last 20 days to check on
STEPS = 1500
BATCH_SIZE = 64
LEARNING_RATE = 0.01
SEED = 2026


# ---------------------------------------------------------------------------
# 1. Text to token IDs
# ---------------------------------------------------------------------------
def load_days(path: Path = DATA_FILE) -> list[str]:
    """One line of the log is one day of stand-up notes."""
    return path.read_text(encoding="utf-8").strip().splitlines()


def build_tokenizer(days: list[str]) -> BPETokenizer:
    """Train our Ep 4 tokenizer on the training days only."""
    tok = BPETokenizer()
    tok.train("\n".join(days[:TRAIN_DAYS]) + "\n", vocab_size=VOCAB_SIZE)
    return tok


def encode_days(tok: BPETokenizer, days: list[str]) -> torch.Tensor:
    """Encode the days as one long stream of token IDs, one newline token between days."""
    return torch.tensor(tok.encode("\n".join(days) + "\n"), dtype=torch.long)


# ---------------------------------------------------------------------------
# 4. Next-token prediction: inputs and targets
# ---------------------------------------------------------------------------
def next_token_pairs(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each token is an input, and the token right after it is its target."""
    return ids[:-1], ids[1:]


# ---------------------------------------------------------------------------
# 5. The count-based model
# ---------------------------------------------------------------------------
class CountModel:
    """Counts how often each token follows each other token, then turns counts into probabilities."""

    def __init__(self, vocab_size: int, smoothing: float = 0.0):
        self.counts = torch.zeros(vocab_size, vocab_size)
        self.smoothing = smoothing   # add this to every count so no probability is exactly 0

    def fit(self, inputs: torch.Tensor, targets: torch.Tensor) -> "CountModel":
        self.counts.index_put_((inputs, targets), torch.ones(len(inputs)), accumulate=True)
        return self

    def probabilities(self, token_id: int) -> torch.Tensor:
        row = self.counts[token_id] + self.smoothing
        return row / row.sum()

    def loss(self, inputs: torch.Tensor, targets: torch.Tensor) -> float:
        """Average cross-entropy: how surprised the model is by the real next tokens."""
        table = self.counts + self.smoothing
        probs = table[inputs, targets] / table[inputs].sum(dim=1)
        return float(-torch.log(probs).mean())


# ---------------------------------------------------------------------------
# 6. Our first trained language model
# ---------------------------------------------------------------------------
class FirstLM(nn.Module):
    """Looks at one token and scores every token in the vocabulary as the next one."""

    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)   # one row of numbers per token
        self.to_scores = nn.Linear(embed_dim, vocab_size)             # row of numbers -> a score per token

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: (batch,) -> vectors: (batch, embed_dim) -> scores (logits): (batch, vocab_size)
        vectors = self.token_embedding(token_ids)
        return self.to_scores(vectors)


def evaluate(model: FirstLM, inputs: torch.Tensor, targets: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        loss = F.cross_entropy(model(inputs), targets)
    model.train()
    return float(loss)


def train_model(model: FirstLM, train_x: torch.Tensor, train_y: torch.Tensor,
                val_x: torch.Tensor, val_y: torch.Tensor, log=print) -> list[tuple[int, float, float]]:
    """Mini-batch training with AdamW. Returns (step, train loss, validation loss) checkpoints."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    picker = torch.Generator().manual_seed(SEED)
    history = []
    for step in range(STEPS + 1):
        if step % 300 == 0:
            row = (step, evaluate(model, train_x, train_y), evaluate(model, val_x, val_y))
            history.append(row)
            log(f"   step {row[0]:>4}: train loss {row[1]:.3f}, validation loss {row[2]:.3f}")
        if step == STEPS:
            break
        batch = torch.randint(0, len(train_x), (BATCH_SIZE,), generator=picker)
        loss = F.cross_entropy(model(train_x[batch]), train_y[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return history


# ---------------------------------------------------------------------------
# 7. Meaning as distance
# ---------------------------------------------------------------------------
def nearest_tokens(weights: torch.Tensor, token_id: int, candidates: list[int], k: int = 3) -> list[tuple[int, float]]:
    """The k candidate tokens whose vectors point in the most similar direction (cosine similarity)."""
    others = [c for c in candidates if c != token_id]
    sims = F.cosine_similarity(weights[token_id].unsqueeze(0), weights[others], dim=1)
    best = torch.topk(sims, k)
    return [(others[i], float(s)) for s, i in zip(best.values, best.indices)]


def draw_embedding_map(tok: BPETokenizer, weights: torch.Tensor, used: list[int], path: Path) -> None:
    """Squash the 16 numbers per token down to 2 with PCA and draw every token we use."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vectors = weights[used]
    centred = vectors - vectors.mean(dim=0)
    _, _, v = torch.linalg.svd(centred, full_matrices=False)
    points = centred @ v[:2].T
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(points[:, 0], points[:, 1], s=12, color="#4c9be8")
    for (x, y), token_id in zip(points.tolist(), used):
        ax.annotate(tok.piece(token_id), (x, y), fontsize=8)
    ax.set_title("Ep 5: learned token embeddings, 16 numbers squashed to 2 (PCA)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Autoregressive generation
# ---------------------------------------------------------------------------
def generate(next_probs, start_ids: list[int], n_new: int, generator: torch.Generator) -> list[int]:
    """Pick a next token, add it to the text, and repeat. next_probs(id) -> probabilities."""
    ids = list(start_ids)
    for _ in range(n_new):
        probs = next_probs(ids[-1])
        ids.append(int(torch.multinomial(probs, 1, generator=generator)))
    return ids


def load_model(path: Path = OUT_DIR / "first_lm.pt") -> tuple[FirstLM, BPETokenizer]:
    """Used by sampling.py: the model and tokenizer saved by this script."""
    tok = BPETokenizer.load(OUT_DIR / "team_bpe.json")
    model = FirstLM(tok.vocab_size)
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model, tok


def main() -> list[str]:
    out = ["Ep 5: embeddings and next-token prediction", ""]
    OUT_DIR.mkdir(exist_ok=True)
    torch.manual_seed(SEED)

    # 1. Tokens ---------------------------------------------------------------
    days = load_days()
    tok = build_tokenizer(days)
    tok.save(OUT_DIR / "team_bpe.json")
    train_ids = encode_days(tok, days[:TRAIN_DAYS])
    val_ids = encode_days(tok, days[TRAIN_DAYS:])
    used = sorted(set(train_ids.tolist()))
    out.append("1. Text to token IDs (our BPE tokenizer from Ep 4)")
    out.append(f"   {len(days)} days of notes: {TRAIN_DAYS} to train on, {len(days) - TRAIN_DAYS} to check on")
    out.append(f"   asked for {VOCAB_SIZE} tokens, learned {len(tok.merges)} merges, vocabulary size {tok.vocab_size}")
    out.append(f"   training tokens: {len(train_ids):,}, validation tokens: {len(val_ids):,}")
    out.append(f"   different tokens actually used: {len(used)}")
    first = days[0].split(". ")[0] + ". " + days[0].split(". ")[1] + "."
    out.append(f"   {first!r}")
    out.append(f"   -> {tok.pieces(first)}")
    out.append(f"   -> {tok.encode(first)}")
    out.append("")

    # 2. Token embeddings -------------------------------------------------------
    torch.set_grad_enabled(False)              # sections 2 and 3 only look, they do not train
    table = nn.Embedding(tok.vocab_size, EMBED_DIM)
    ids = torch.tensor(tok.encode(" Priya fixed the invoice service"))
    vectors = table(ids)
    one_hot = F.one_hot(ids, tok.vocab_size).float()
    out.append("2. Token embeddings")
    out.append(f"   embedding table shape: {tuple(table.weight.shape)} (one row of {EMBED_DIM} numbers per token)")
    out.append(f"   {tok.pieces(' Priya fixed the invoice service')} -> ids {ids.tolist()}")
    out.append(f"   ids shape {tuple(ids.shape)} -> vectors shape {tuple(vectors.shape)}")
    out.append(f"   row for '·Priya' (first 4 of {EMBED_DIM} numbers): "
               f"{[round(v, 3) for v in vectors[0, :4].tolist()]}")
    out.append(f"   lookup is the same as one-hot times the table: "
               f"{torch.allclose(vectors, one_hot @ table.weight)}")
    out.append(f"   parameters in the table: {table.weight.numel():,}")
    out.append("")

    # 3. Positional embeddings ---------------------------------------------------
    positions = nn.Embedding(CONTEXT_LENGTH, EMBED_DIM)
    a = tok.encode(" build failed")
    b = tok.encode(" failed build")
    tok_a, tok_b = table(torch.tensor(a)), table(torch.tensor(b))
    pos = positions(torch.arange(2))
    with_pos_a, with_pos_b = tok_a + pos, tok_b + pos
    out.append("3. Positional embeddings")
    out.append(f"   position table shape: {tuple(positions.weight.shape)} (one row per position 0 to {CONTEXT_LENGTH - 1})")
    out.append(f"   {tok.pieces(' build failed')} vs {tok.pieces(' failed build')}")
    same_rows = torch.allclose(tok_a[0], tok_b[1]) and torch.allclose(tok_a[1], tok_b[0])
    out.append(f"   token vectors only: same two vectors, just swapped: {same_rows}")
    out.append(f"   '·build' at position 0 vs '·build' at position 1, cosine similarity: "
               f"token only {float(F.cosine_similarity(tok_a[0], tok_b[1], dim=0)):.3f}, "
               f"token + position {float(F.cosine_similarity(with_pos_a[0], with_pos_b[1], dim=0)):.3f}")
    batch = torch.tensor([a, b])
    combined = table(batch) + positions(torch.arange(batch.shape[1]))
    out.append(f"   batch {tuple(batch.shape)} -> token vectors {tuple(table(batch).shape)} "
               f"+ position vectors {tuple(pos.shape)} -> {tuple(combined.shape)}")
    out.append("")
    torch.set_grad_enabled(True)

    # 4. Next-token prediction --------------------------------------------------
    sentence = tok.encode(" Priya fixed the invoice service.")
    x, y = next_token_pairs(torch.tensor(sentence))
    out.append("4. Next-token prediction: one sentence, many examples")
    for xi, yi in zip(x.tolist(), y.tolist()):
        out.append(f"   input {tok.show(xi):>11} -> target {tok.show(yi)}")
    train_x, train_y = next_token_pairs(train_ids)
    val_x, val_y = next_token_pairs(val_ids)
    out.append(f"   training examples: {len(train_x):,}, validation examples: {len(val_x):,}")
    out.append("")

    # 5. Count-based model ------------------------------------------------------
    counts = CountModel(tok.vocab_size).fit(train_x, train_y)
    the_id = tok.encode(" the")[0]
    probs = counts.probabilities(the_id)
    top = torch.topk(probs, 6)
    out.append("5. A count-based model")
    out.append(f"   '·the' was followed by {int(counts.counts[the_id].sum()):,} tokens in training. Most common next tokens:")
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        out.append(f"   {tok.show(i):>12} {int(counts.counts[the_id, i]):>4} times  p = {p:.3f}")
    unseen = int((counts.counts[val_x, val_y] == 0).sum())
    out.append(f"   validation pairs never seen in training: {unseen}")
    out.append(f"   validation loss, plain counts: {counts.loss(val_x, val_y):.3f}")
    new_text = " Ravi tested the payment cache."
    nx, ny = next_token_pairs(torch.tensor(tok.encode(new_text)))
    zero_pairs = [f"{tok.show(i)} -> {tok.show(j)}" for i, j in zip(nx.tolist(), ny.tolist())
                  if counts.counts[i, j] == 0]
    out.append(f"   a new sentence {new_text.strip()!r}: pairs never counted: {zero_pairs}")
    out.append(f"   loss on it, plain counts: {counts.loss(nx, ny):.3f}")
    for alpha in (1.0, 0.01):
        smoothed = CountModel(tok.vocab_size, smoothing=alpha).fit(train_x, train_y)
        out.append(f"   validation loss, add {alpha:g} to every count: {smoothed.loss(val_x, val_y):.3f}")
        out.append(f"   loss on the new sentence, add {alpha:g}: {smoothed.loss(nx, ny):.3f}")
    for context in (1, 2, 3):
        out.append(f"   count table for a context of {context} token(s): "
                   f"{tok.vocab_size ** (context + 1):,} cells")
    count_model = CountModel(tok.vocab_size, smoothing=0.01).fit(train_x, train_y)
    count_val = count_model.loss(val_x, val_y)
    gen = torch.Generator().manual_seed(SEED)
    start = tok.encode("Monday stand-up.")
    text = tok.decode(generate(count_model.probabilities, start, 30, gen))
    out.append(f"   generated (counts, seed {SEED}): {text!r}")
    out.append("")

    # 6. Trained PyTorch model ----------------------------------------------------
    model = FirstLM(tok.vocab_size)
    before = model.token_embedding.weight.detach().clone()
    out.append("6. A trained PyTorch model")
    out.append(f"   FirstLM: embedding {tok.vocab_size} x {EMBED_DIM} + linear {EMBED_DIM} -> {tok.vocab_size}, "
               f"{sum(p.numel() for p in model.parameters()):,} parameters")
    out.append(f"   loss if every token were equally likely: ln({tok.vocab_size}) = "
               f"{float(torch.log(torch.tensor(float(tok.vocab_size)))):.3f}")
    history = train_model(model, train_x, train_y, val_x, val_y, log=lambda line: out.append(line))
    val_loss = history[-1][2]
    out.append(f"   validation loss: plain counts {counts.loss(val_x, val_y):.3f}, "
               f"counts add 0.01 {count_val:.3f}, trained model {val_loss:.3f}")
    out.append(f"   loss on the new sentence {new_text.strip()!r}: trained model {evaluate(model, nx, ny):.3f}")
    out.append(f"   perplexity (e to the loss): counts add 0.01 {torch.exp(torch.tensor(count_val)):.2f}, "
               f"trained {torch.exp(torch.tensor(val_loss)):.2f}")
    torch.save(model.state_dict(), OUT_DIR / "first_lm.pt")
    out.append("   saved outputs/first_lm.pt")
    out.append("")

    # 7. Meaning as distance ------------------------------------------------------
    after = model.token_embedding.weight.detach()
    out.append("7. Meaning as distance: the 3 nearest tokens (cosine similarity)")
    for word in [" Priya", " invoice", " Tuesday", " fixed", " passed"]:
        token_id = tok.encode(word)[0]
        for label, weights in (("before", before), ("after ", after)):
            near = nearest_tokens(weights, token_id, used)
            shown = ", ".join(f"{tok.show(i)} {s:.2f}" for i, s in near)
            out.append(f"   {tok.show(token_id):>11} {label} training: {shown}")
    draw_embedding_map(tok, after, used, OUT_DIR / "embedding_map.png")
    out.append("   saved outputs/embedding_map.png")
    out.append("")

    # 8. Autoregressive generation -------------------------------------------------
    def model_probs(token_id: int) -> torch.Tensor:
        with torch.no_grad():
            return F.softmax(model(torch.tensor([token_id]))[0], dim=-1)

    out.append("8. Autoregressive generation with the trained model")
    gen = torch.Generator().manual_seed(SEED)
    step_ids = list(start)
    for _ in range(4):
        p = model_probs(step_ids[-1])
        nxt = int(torch.multinomial(p, 1, generator=gen))
        out.append(f"   last token {tok.show(step_ids[-1]):>8} -> picked {tok.show(nxt)} (p = {float(p[nxt]):.2f})")
        step_ids.append(nxt)
    gen = torch.Generator().manual_seed(SEED)
    text = tok.decode(generate(model_probs, start, 40, gen))
    out.append(f"   generated (trained model, seed {SEED}): {text!r}")
    out.append("")

    report = "\n".join(out)
    print(report)
    (OUT_DIR / "first_lm_report.txt").write_text(report + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
