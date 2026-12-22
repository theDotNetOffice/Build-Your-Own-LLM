"""
Q3. What do embeddings capture?

Demo: we look up the nearest tokens (cosine similarity) for a few tokens in MiniGPT's token vectors,
before training and after training, and draw the trained vectors on a 2-D map.

Which table: MiniGPT has two tables with one vector per token, the input embedding and the output
layer. In Ep 8 weight tying makes them ONE table, as in GPT-2 and many open models. Here (Ep 7's
MiniGPT, no tying) we read the output layer's table: in our short training run it moved much further
from its random start than the input table did, so its groups are easy to see.
Only tokens that appear at least 5 times in the training days take part (rare tokens hardly move).

Run it:  python interview_demos/q03_what_embeddings_capture.py
The report is printed and saved in outputs/q03_what_embeddings_capture.txt, the map in
outputs/q03_embedding_map.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from collections import Counter  # noqa: E402

from kit.common import (OUTPUT_DIR, SEED, Report, get_team_model, show, team_config,  # noqa: E402
                        team_data)
from kit.model import MiniGPT  # noqa: E402

QUESTION = "What do embeddings capture?"
ANSWER = ("An embedding is the vector the model learns for each token. Nobody tells it what the numbers "
          "mean: training on next-token prediction pushes tokens that are used in the same places close "
          "together. So embeddings capture how a token is used: names end up near names, days near days, "
          "verbs near verbs. Closeness is measured with cosine similarity. They capture usage in the "
          "training data, not facts, and only for what that data contains.")
ONE_LINE = ("Embeddings place tokens that appear in similar contexts close together, so distance stands for "
            "similar use; they are learned from the training data, not designed by hand.")
PROBES = ["·Priya", "·invoice", "·Tuesday", "·fixed", "·passed"]
GROUPS = {   # only used to colour the map; the model never sees these groups
    "names": ["·Priya", "·Ravi", "·Anita", "·Karthik", "·Meera", "·Arjun"],
    "days": ["·Monday", "·Tuesday", "·Wednesday", "·Thursday", "·Friday"],
    "services": ["·login", "·search", "·payment", "·order", "·invoice", "·billing"],
    "actions": ["·fixed", "·reviewed", "·deployed", "·restarted", "·wrote", "·tested"],
}


MIN_COUNT = 5


def nearest(table: torch.Tensor, token_id: int, allowed: list[int], k: int = 3) -> list[tuple[int, float]]:
    """The k allowed tokens whose vectors point in the most similar direction (cosine similarity)."""
    candidates = torch.tensor([i for i in allowed if i != token_id])
    sims = F.cosine_similarity(table[token_id].unsqueeze(0), table[candidates], dim=-1)
    values, picks = torch.topk(sims, k)
    return [(int(candidates[j]), float(v)) for v, j in zip(values, picks)]


def draw_map(table: torch.Tensor, tok, ids_by_group: dict[str, list[int]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_ids = [i for ids in ids_by_group.values() for i in ids]
    vectors = table[all_ids]
    centred = vectors - vectors.mean(dim=0)
    _, _, v = torch.linalg.svd(centred, full_matrices=False)  # PCA: the two directions with most spread
    points = centred @ v[:2].T
    fig, ax = plt.subplots(figsize=(8, 6))
    start = 0
    for group, ids in ids_by_group.items():
        pts = points[start:start + len(ids)]
        ax.scatter(pts[:, 0], pts[:, 1], s=60, label=group)
        for (x, y), i in zip(pts.tolist(), ids):
            ax.annotate(show(tok, i).replace("·", ""), (x, y), xytext=(4, 4), textcoords="offset points")
        start += len(ids)
    ax.legend()
    ax.set_title("Ep 17 Q3: MiniGPT trained token vectors, squeezed to 2-D (PCA)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(log=print) -> dict:
    model, tok, days = get_team_model(log)
    torch.manual_seed(SEED)
    untrained = MiniGPT(team_config(tok))                    # same shape, random numbers
    tables = {"before training": untrained.to_scores.weight.detach(),
              "after training ": model.to_scores.weight.detach()}
    vocab = {show(tok, i): i for i in range(tok.vocab_size)}
    stream, _ = team_data(tok, days)
    counts = Counter(stream.tolist())
    allowed = [i for i in range(tok.vocab_size) if counts[i] >= MIN_COUNT]
    log(f"   each token is a vector of {model.config.embed_dim} numbers (the output layer's row for it)")
    log(f"   {len(allowed)} tokens appear at least {MIN_COUNT} times in the training days; nearest 3 of those")
    results = {}
    for word in PROBES:
        for label, table in tables.items():
            near = nearest(table, vocab[word], allowed)
            text = ", ".join(f"{show(tok, i)!r} {s:.2f}" for i, s in near)
            log(f"   {word!r:>13} {label}: {text}")
            results[(word, label.strip())] = [show(tok, i) for i, _ in near]
        log("")
    log("   note '·passed' next to '·failed': opposite meaning, same place in a sentence.")
    log("   Embeddings measure how a token is used, which is not the same as what it means.")
    groups = {g: [vocab[w] for w in words if w in vocab] for g, words in GROUPS.items()}
    path = OUTPUT_DIR / "q03_embedding_map.png"
    draw_map(tables["after training "], tok, groups, path)
    log(f"   saved outputs/{path.name}: names, days, services and actions form their own groups")
    return results


def main() -> None:
    report = Report("q03_what_embeddings_capture", 3, QUESTION, ANSWER)
    run(report.log)
    report.finish(ONE_LINE)


if __name__ == "__main__":
    main()
