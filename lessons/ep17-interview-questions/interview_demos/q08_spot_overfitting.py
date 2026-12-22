"""
Q8. How do you spot overfitting?

Demo: two training runs, with the training loss and the validation loss recorded every few steps.
Run A is our shared MiniGPT (180 days of notes, dropout 0.1). Run B is a wider model with no dropout,
a bigger learning rate (0.002) and only 20 days of notes. We find where each run's validation loss was lowest
and draw both loss curves.

Run it:  python interview_demos/q08_spot_overfitting.py   (about 45 seconds on a laptop CPU)
The report is printed and saved in outputs/q08_spot_overfitting.txt, the curves in
outputs/q08_loss_curves.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from kit.common import (OUTPUT_DIR, SEED, Report, get_team_model, team_config, team_data,  # noqa: E402
                        team_history, train_model)
from kit.model import MiniGPT  # noqa: E402

QUESTION = "How do you spot overfitting?"
ANSWER = ("Track two losses: on the training data and on held-out validation data the model never trains "
          "on. While both fall, the model is learning patterns. When the training loss keeps falling but "
          "the validation loss turns and climbs, the model is memorising its training examples, and that is "
          "overfitting. The fixes: keep the weights from the lowest validation loss (early stopping), get "
          "more data, use dropout or weight decay, or a smaller model.")
ONE_LINE = ("Overfitting is when training loss keeps going down but validation loss goes up; you catch it by "
            "plotting both, and fix it with early stopping, more data or regularisation.")
SMALL_DAYS = 20
STEPS = 800
CHECK_EVERY = 50
LEARNING_RATE_B = 0.002


def draw(runs: dict[str, list[dict]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (name, history) in zip(axes, runs.items()):
        steps = [h["step"] for h in history if h["step"] > 0]
        ax.plot(steps, [h["train"] for h in history if h["step"] > 0], label="training loss")
        ax.plot(steps, [h["val"] for h in history if h["step"] > 0], label="validation loss")
        best = min(history, key=lambda h: h["val"])
        ax.axvline(best["step"], color="grey", linestyle="--", label=f"lowest validation loss (step {best['step']})")
        ax.set_title(name)
        ax.set_xlabel("training step")
        ax.legend()
    axes[0].set_ylabel("loss")
    axes[0].set_ylim(0, 2.5)
    fig.suptitle("Ep 17 Q8: spotting overfitting from the loss curves")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def describe(name: str, history: list[dict], log) -> dict:
    best = min(history, key=lambda h: h["val"])
    last = history[-1]
    log(f"   {name}")
    log(f"      lowest validation loss {best['val']:.3f} at step {best['step']}; "
        f"at the end: training {last['train']:.3f}, validation {last['val']:.3f}")
    gap = last["val"] - last["train"]
    rise = last["val"] - best["val"]
    verdict = "OVERFITTING" if rise > 0.05 and gap > 0.3 else "healthy"
    log(f"      gap at the end {gap:.3f}; validation went up {rise:.3f} after its best step -> {verdict}")
    return {"best_step": best["step"], "best_val": best["val"], "end_train": last["train"],
            "end_val": last["val"], "verdict": verdict}


def run(log=print) -> dict:
    model, tok, days = get_team_model(log)
    history_a = team_history()
    log(f"   Run B: training a wider MiniGPT on {SMALL_DAYS} days, no dropout, learning rate {LEARNING_RATE_B}")
    stream_b, val_days = team_data(tok, days, train_days=SMALL_DAYS)
    torch.manual_seed(SEED)
    wide = MiniGPT(team_config(tok, embed_dim=64, dropout=0.0))
    history_b = train_model(wide, stream_b, val_days, STEPS, LEARNING_RATE_B, check_every=CHECK_EVERY, keep_best=False)
    log("")
    log("      run A (checked every 250 steps)          run B (checked every 50 steps, every 2nd shown)")
    log("      step  training  validation               step  training  validation")
    rows_a = [h for h in history_a if h["step"] > 0]
    rows_b = [h for h in history_b if h["step"] > 0 and h["step"] % 100 == 0]
    for i in range(max(len(rows_a), len(rows_b))):
        a = (f"{rows_a[i]['step']:>10}  {rows_a[i]['train']:>8.3f}  {rows_a[i]['val']:>10.3f}"
             if i < len(rows_a) else " " * 32)
        b = (f"{rows_b[i]['step']:>10}  {rows_b[i]['train']:>8.3f}  {rows_b[i]['val']:>10.3f}"
             if i < len(rows_b) else "")
        log(f"  {a}           {b}")
    log("")
    results = {"A": describe("Run A: 180 days, dropout 0.1, learning rate 0.001", history_a, log),
               "B": describe(f"Run B: {SMALL_DAYS} days, wider, no dropout, learning rate {LEARNING_RATE_B}", history_b, log)}
    path = OUTPUT_DIR / "q08_loss_curves.png"
    draw({"Run A: healthy": history_a, "Run B: overfitting": history_b}, path)
    log(f"   saved outputs/{path.name}")
    log(f"   early stopping would keep run B's weights from step {results['B']['best_step']}; "
        "the real fix is more data and regularisation")
    return results


def main() -> None:
    report = Report("q08_spot_overfitting", 8, QUESTION, ANSWER)
    run(report.log)
    report.finish(ONE_LINE)


if __name__ == "__main__":
    main()
