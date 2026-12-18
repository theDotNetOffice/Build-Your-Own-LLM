"""
Ep 2: the maths behind LLMs, only what you need.

Run it from VS Code, PyCharm or a terminal:
    python math_basics.py

Seven small demos, in the order of the video:
  1. Vectors and the dot product as a similarity score
  2. Matrix multiply: many dot products at once
  3. Shapes, and the most common shape error
  4. Softmax: turning scores into probabilities
  5. Cross-entropy loss: how wrong was the model?
  6. The gradient as a slope, then gradient descent by hand
  7. Gradient descent in NumPy, and a tiny next-token model trained with it

Everything is printed and also saved to outputs/math_basics_report.txt,
outputs/math_basics_results.json and outputs/loss_curves.png next to this file.
No random numbers are used, so every run gives exactly the same output.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# Toy word vectors, made by hand for this lesson (a real model learns its own).
# The four numbers mean: [about code, about releases, about servers, about food]
WORDS = ["compile", "build", "deploy", "lunch"]
WORD_VECTORS = np.array([
    [0.9, 0.1, 0.2, 0.0],   # compile
    [0.8, 0.3, 0.3, 0.0],   # build
    [0.3, 0.9, 0.8, 0.0],   # deploy
    [0.0, 0.0, 0.1, 0.9],   # lunch
])

# Next-token example: the text so far is "The build failed because the"
CANDIDATES = ["test", "connection", "package", "banana"]
SCORES = np.array([2.0, 1.4, 1.0, -1.5])   # scores (logits) from an imaginary model

# Review data: pages in a report -> minutes a reviewer needed
PAGES = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
MINUTES = np.array([5.0, 8.0, 11.5, 14.0, 17.5, 20.0])


# ---------------------------------------------------------------------------
# 1. Vectors and the dot product
# ---------------------------------------------------------------------------
def dot(a, b) -> float:
    """Multiply matching numbers and add them up."""
    return sum(x * y for x, y in zip(a, b))


def cosine_similarity(a, b) -> float:
    """Dot product of the two directions only, so length does not matter. Range -1 to 1."""
    return dot(a, b) / (math.sqrt(dot(a, a)) * math.sqrt(dot(b, b)))


def vector_demo() -> dict:
    compile_vec = WORD_VECTORS[0]
    result = {}
    for word, vec in zip(WORDS[1:], WORD_VECTORS[1:]):
        result[word] = {"dot": round(dot(compile_vec, vec), 4),
                        "cosine": round(cosine_similarity(compile_vec, vec), 4)}
    return result


# ---------------------------------------------------------------------------
# 2. Matrix multiply = many dot products at once
# ---------------------------------------------------------------------------
def matmul_with_loops(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row i of a, dot column j of b, for every i and j."""
    rows, inner = a.shape
    inner_b, cols = b.shape
    out = np.zeros((rows, cols))
    for i in range(rows):
        for j in range(cols):
            out[i, j] = dot(a[i, :], b[:, j])
    return out


def matmul_demo() -> dict:
    queries = WORD_VECTORS[[0, 3]]          # compile and lunch, shape (2, 4)
    table_loops = matmul_with_loops(queries, WORD_VECTORS.T)
    table_numpy = queries @ WORD_VECTORS.T  # shape (2, 4) @ (4, 4) -> (2, 4)
    return {"queries": ["compile", "lunch"], "table": np.round(table_numpy, 2).tolist(),
            "same_as_loops": bool(np.allclose(table_loops, table_numpy))}


# ---------------------------------------------------------------------------
# 3. Shapes
# ---------------------------------------------------------------------------
def shape_demo() -> dict:
    queries = WORD_VECTORS[[0, 3]]          # (2, 4)
    other = WORD_VECTORS[[1, 2]]            # (2, 4)
    try:
        queries @ other                     # (2, 4) @ (2, 4): inner sizes 4 and 2 do not match
        error = None
    except ValueError as exc:
        error = str(exc)
    fixed = queries @ other.T               # (2, 4) @ (4, 2) -> (2, 2)
    return {"a": list(queries.shape), "b": list(other.shape), "error": error,
            "fixed_with_transpose": list(fixed.shape)}


# ---------------------------------------------------------------------------
# 4. Softmax
# ---------------------------------------------------------------------------
def softmax_naive(scores: np.ndarray) -> np.ndarray:
    exps = np.exp(scores)
    return exps / exps.sum()


def softmax(scores: np.ndarray) -> np.ndarray:
    """Subtracting the largest score first gives the same answer and never overflows."""
    exps = np.exp(scores - scores.max())
    return exps / exps.sum()


def softmax_demo() -> dict:
    probs = softmax(SCORES)
    big_scores = SCORES * 500               # the same ranking, much bigger numbers
    with np.errstate(over="ignore", invalid="ignore"):
        naive_big = softmax_naive(big_scores)
    return {"probs": dict(zip(CANDIDATES, np.round(probs, 4).tolist())),
            "sum": round(float(probs.sum()), 6),
            "naive_big": np.round(naive_big, 4).tolist(),
            "stable_big": np.round(softmax(big_scores), 4).tolist()}


# ---------------------------------------------------------------------------
# 5. Cross-entropy loss
# ---------------------------------------------------------------------------
def cross_entropy(probs: np.ndarray, target_index: int) -> float:
    """Minus the log of the probability the model gave to the correct token."""
    return float(-np.log(probs[target_index]))


def cross_entropy_demo() -> dict:
    probs = softmax(SCORES)
    return {word: {"prob": round(float(probs[i]), 4), "loss": round(cross_entropy(probs, i), 4)}
            for i, word in enumerate(CANDIDATES)}


# ---------------------------------------------------------------------------
# 6. The gradient as a slope, and gradient descent by hand
#    One review: a 4-page report took 12 minutes. Model: minutes = w * pages
# ---------------------------------------------------------------------------
def one_review_loss(w: float, pages: float = 4.0, minutes: float = 12.0) -> float:
    return (w * pages - minutes) ** 2


def one_review_gradient(w: float, pages: float = 4.0, minutes: float = 12.0) -> float:
    """Slope of the loss: 2 * error * pages (from the chain rule)."""
    return 2 * (w * pages - minutes) * pages


def slope_demo(w: float = 1.0, h: float = 0.001) -> dict:
    numeric = (one_review_loss(w + h) - one_review_loss(w - h)) / (2 * h)
    return {"w": w, "formula": round(one_review_gradient(w), 4), "numeric": round(numeric, 4)}


def descent_by_hand(w: float = 1.0, lr: float = 0.01, steps: int = 5) -> list[dict]:
    history = []
    for step in range(1, steps + 1):
        grad = one_review_gradient(w)
        new_w = w - lr * grad
        history.append({"step": step, "w": round(w, 4), "loss": round(one_review_loss(w), 4),
                        "gradient": round(grad, 4), "new_w": round(new_w, 4)})
        w = new_w
    return history


# ---------------------------------------------------------------------------
# 7a. Gradient descent in NumPy: all six reviews, minutes = w * pages + b
# ---------------------------------------------------------------------------
def fit_line(x: np.ndarray, y: np.ndarray, lr: float = 0.05, steps: int = 500) -> dict:
    w, b = 0.0, 0.0
    losses = []
    for _ in range(steps):
        error = (w * x + b) - y              # one error per review, all at once
        losses.append(float(np.mean(error ** 2)))
        grad_w = 2 * np.mean(error * x)
        grad_b = 2 * np.mean(error)
        w -= lr * grad_w
        b -= lr * grad_b
    final_loss = float(np.mean(((w * x + b) - y) ** 2))
    return {"w": w, "b": b, "losses": losses, "final_loss": final_loss}


def exact_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The exact best line from least squares, used only to check gradient descent."""
    design = np.stack([x, np.ones_like(x)], axis=1)
    (w, b), *_ = np.linalg.lstsq(design, y, rcond=None)
    return float(w), float(b)


# ---------------------------------------------------------------------------
# 7b. A tiny next-token model trained with softmax + cross-entropy + gradient descent
#     In our made-up training text, "The build failed because the" was followed by
#     "test" 6 times, "connection" 3 times and "package" once.
# ---------------------------------------------------------------------------
def train_next_token(counts: np.ndarray, lr: float = 1.0, steps: int = 100) -> dict:
    target = counts / counts.sum()           # what really came next, as probabilities
    scores = np.zeros(len(counts))           # start with no opinion: all scores 0
    losses = []
    for _ in range(steps):
        probs = softmax(scores)
        losses.append(float(-(target * np.log(probs)).sum()))   # average cross-entropy
        grad = probs - target                # gradient of that loss with respect to the scores
        scores -= lr * grad
    return {"target": target.tolist(), "probs": softmax(scores).tolist(), "losses": losses}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def build_results() -> dict:
    line = fit_line(PAGES, MINUTES)
    exact_w, exact_b = exact_line(PAGES, MINUTES)
    next_token = train_next_token(np.array([6.0, 3.0, 1.0, 0.0]))
    return {
        "vectors": vector_demo(),
        "matmul": matmul_demo(),
        "shapes": shape_demo(),
        "softmax": softmax_demo(),
        "cross_entropy": cross_entropy_demo(),
        "slope": slope_demo(),
        "by_hand": descent_by_hand(),
        "line_fit": line,
        "exact_line": {"w": exact_w, "b": exact_b},
        "too_big_lr": fit_line(PAGES, MINUTES, lr=0.1, steps=10)["losses"],
        "next_token": next_token,
    }


def format_report(r: dict) -> str:
    out = ["Build Your Own LLM - Ep 2: the maths behind LLMs", "=" * 50]

    out += ["", "1. Dot product: how similar is 'compile' to each word?"]
    for word, v in r["vectors"].items():
        out.append(f"   compile . {word:<7} dot = {v['dot']:.2f}   cosine = {v['cosine']:.2f}")

    m = r["matmul"]
    out += ["", "2. Matrix multiply: (2, 4) @ (4, 4) -> (2, 4), every pair at once"]
    out.append("   " + " " * 9 + "".join(f"{w:>9}" for w in WORDS))
    for name, row in zip(m["queries"], m["table"]):
        out.append(f"   {name:<9}" + "".join(f"{x:>9.2f}" for x in row))
    out.append(f"   Same as the loop version: {m['same_as_loops']}")

    s = r["shapes"]
    out += ["", f"3. Shapes: {tuple(s['a'])} @ {tuple(s['b'])}"]
    out.append(f"   ValueError: {s['error']}")
    out.append(f"   Fix: transpose the second one -> result shape {tuple(s['fixed_with_transpose'])}")

    sm = r["softmax"]
    out += ["", "4. Softmax: scores -> probabilities for the next token"]
    out.append('   Text so far: "The build failed because the"')
    for (word, p), score in zip(sm["probs"].items(), SCORES):
        out.append(f"   {word:<11} score {score:5.1f}  ->  probability {p:.4f}")
    out.append(f"   Sum of probabilities: {sm['sum']}")
    out.append(f"   Scores x 500, naive softmax : {sm['naive_big']}")
    out.append(f"   Scores x 500, stable softmax: {sm['stable_big']}")

    out += ["", "5. Cross-entropy loss = -log(probability of the correct token)"]
    for word, v in r["cross_entropy"].items():
        out.append(f"   if the correct token is {word:<11} prob {v['prob']:.4f}  loss {v['loss']:.4f}")

    sl = r["slope"]
    out += ["", "6. Gradient = slope. One review: 4 pages took 12 minutes, model minutes = w * pages"]
    out.append(f"   At w = {sl['w']}: slope from the formula {sl['formula']}, measured slope {sl['numeric']}")
    out.append("   Gradient descent by hand (learning rate 0.01):")
    for h in r["by_hand"]:
        out.append(f"   step {h['step']}: w = {h['w']:.4f}  loss = {h['loss']:8.4f}  "
                   f"gradient = {h['gradient']:8.4f}  new w = {h['new_w']:.4f}")

    lf, ex = r["line_fit"], r["exact_line"]
    out += ["", "7a. Gradient descent in NumPy: six reviews, minutes = w * pages + b"]
    for step in [0, 1, 10, 100, 499]:
        out.append(f"   step {step:>3}: loss {lf['losses'][step]:.4f}")
    out.append(f"   Learned: w = {lf['w']:.3f}, b = {lf['b']:.3f}, final loss {lf['final_loss']:.4f}")
    out.append(f"   Exact best line: w = {ex['w']:.3f}, b = {ex['b']:.3f}")
    out.append(f"   Prediction for a 10-page report: {lf['w'] * 10 + lf['b']:.1f} minutes")
    big = ", ".join(f"{x:.0f}" for x in r["too_big_lr"][:6])
    out.append(f"   With learning rate 0.1 instead, the loss grows: {big}, ...")

    nt = r["next_token"]
    out += ["", "7b. A tiny next-token model learns from what really came next"]
    for word, t, p in zip(CANDIDATES, nt["target"], nt["probs"]):
        out.append(f"   {word:<11} seen {t:.2f} of the time  ->  model probability {p:.4f}")
    out.append(f"   Loss: step 0 {nt['losses'][0]:.4f}, step 99 {nt['losses'][-1]:.4f}")
    return "\n".join(out) + "\n"


def save_outputs(results: dict, text: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "math_basics_report.txt").write_text(text, encoding="utf-8")
    (out_dir / "math_basics_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")                    # draw to a file, no window needed
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.plot(results["line_fit"]["losses"])
    left.set(title="Line fit: loss per step", xlabel="step", ylabel="mean squared error", yscale="log")
    right.plot(results["next_token"]["losses"])
    right.set(title="Next-token model: loss per step", xlabel="step", ylabel="cross-entropy")
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curves.png", dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ep 2: the maths behind LLMs.")
    parser.add_argument("--out-dir", type=Path, default=HERE / "outputs",
                        help="folder for the report files (default: outputs next to this file)")
    args = parser.parse_args(argv)

    results = build_results()
    text = format_report(results)
    print(text, end="")
    save_outputs(results, text, args.out_dir)
    print(f"Saved: {args.out_dir / 'math_basics_report.txt'}, math_basics_results.json, loss_curves.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
